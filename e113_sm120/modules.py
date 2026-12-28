"""Drop-in PyTorch nn.Module wrappers for SM120a fused blocks with .from_pytorch() converters."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from .ops import sm120_rev_silu_mlp, sm120_silu_mlp, sm120_swiglu_ffn


class SM120SwiGLUFFN(nn.Module):
    """Drop-in twice-differentiable RMSNorm + GLU/SwiGLU FFN + Residual module.

    Supports both first-order and second-order (`create_graph=True`) differentiation,
    hardware crossover ``mode="auto"`` (recompute for D<=384, act_quant for D>=512),
    and graceful PyTorch fallback on any shape/device.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        *,
        mode: str = "auto",
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else 2 * self.dim
        self.mode = str(mode)
        self.eps = float(eps)

        factory_kwargs = {"device": device, "dtype": dtype}
        self.gamma = nn.Parameter(torch.ones(self.dim, **factory_kwargs))
        self.w1 = nn.Parameter(torch.empty(2 * self.hidden_dim, self.dim, **factory_kwargs))
        self.b1 = nn.Parameter(torch.zeros(2 * self.hidden_dim, **factory_kwargs))
        self.w2 = nn.Parameter(torch.empty(self.dim, self.hidden_dim, **factory_kwargs))
        self.b2 = nn.Parameter(torch.zeros(self.dim, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.gamma)
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.zeros_(self.b1)
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return sm120_swiglu_ffn(
            x, self.gamma, self.w1, self.b1, self.w2, self.b2,
            mode=self.mode, eps=self.eps,
        )

    @classmethod
    def from_pytorch(
        cls,
        module: nn.Module,
        *,
        mode: str = "auto",
        eps: float | None = None,
        copy_weights: bool = False,
    ) -> "SM120SwiGLUFFN":
        """Convert an existing PyTorch FFN module (e.g. FieldSense PointwiseFFN) into SM120SwiGLUFFN.

        Recognizes attribute names:
          - norm: ``norm`` | ``rms_norm`` | ``layer_norm`` (with ``.weight`` and optional ``.eps``)
          - up proj: ``w_in`` | ``w1`` | ``fc1`` (``nn.Linear``)
          - down proj: ``w_out`` | ``w2`` | ``fc2`` (``nn.Linear``)
        """
        norm = next((getattr(module, k) for k in ("norm", "rms_norm", "layer_norm") if hasattr(module, k)), None)
        w_in = next((getattr(module, k) for k in ("w_in", "w1", "fc1") if hasattr(module, k)), None)
        w_out = next((getattr(module, k) for k in ("w_out", "w2", "fc2") if hasattr(module, k)), None)
        if norm is None or w_in is None or w_out is None:
            raise TypeError(
                f"Cannot convert {type(module).__name__} to SM120SwiGLUFFN: expected "
                f"(norm/rms_norm, w_in/w1/fc1, w_out/w2/fc2) submodules."
            )
        dim = int(w_in.in_features)
        if w_in.out_features % 2 != 0:
            raise ValueError(f"Expected even w_in.out_features (2*H), got {w_in.out_features}")
        hidden_dim = int(w_in.out_features // 2)
        if w_out.in_features != hidden_dim or w_out.out_features != dim:
            raise ValueError(
                f"w_out shape ({w_out.out_features}, {w_out.in_features}) incompatible with (D={dim}, H={hidden_dim})"
            )
        eff_eps = float(eps) if eps is not None else float(getattr(norm, "eps", 1e-5))
        dev = w_in.weight.device
        dt = w_in.weight.dtype
        inst = cls(dim, hidden_dim, mode=mode, eps=eff_eps, device=dev, dtype=dt)

        def _assign(param_name: str, src: torch.Tensor | None, zeros_shape: tuple[int, ...]) -> None:
            if src is None:
                p = nn.Parameter(torch.zeros(zeros_shape, device=dev, dtype=dt))
            elif copy_weights:
                p = nn.Parameter(src.detach().clone())
            else:
                p = src if isinstance(src, nn.Parameter) else nn.Parameter(src)
            setattr(inst, param_name, p)

        _assign("gamma", getattr(norm, "weight", None), (dim,))
        _assign("w1", w_in.weight, (2 * hidden_dim, dim))
        _assign("b1", w_in.bias, (2 * hidden_dim,))
        _assign("w2", w_out.weight, (dim, hidden_dim))
        _assign("b2", w_out.bias, (dim,))
        return inst

    def extra_repr(self) -> str:
        return f"dim={self.dim}, hidden_dim={self.hidden_dim}, mode={self.mode!r}, eps={self.eps}"


class SM120SiLUMLP(nn.Module):
    """Drop-in twice-differentiable 2-layer SM120a SiLU MLP (with optional LayerNorm for Rev-MLP).

    When ``use_layernorm=False`` (default):
        ``y = (residual +) Linear(SiLU(Linear(x, w1, b1)), w2, b2)`` via ``sm120_silu_mlp``.
    When ``use_layernorm=True`` (Rev-MLP variant):
        ``y = residual + Linear(SiLU(Linear(LayerNorm(x), w1, b1)), w2, b2)`` via ``sm120_rev_silu_mlp``.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int | None = None,
        *,
        mode: str = "act_quant",
        use_layernorm: bool = False,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.out_features = int(out_features) if out_features is not None else self.in_features
        self.mode = str(mode)
        self.use_layernorm = bool(use_layernorm)
        self.eps = float(eps)

        factory_kwargs = {"device": device, "dtype": dtype}
        if self.use_layernorm:
            self.ln_w: nn.Parameter | None = nn.Parameter(torch.ones(self.in_features, **factory_kwargs))
            self.ln_b: nn.Parameter | None = nn.Parameter(torch.zeros(self.in_features, **factory_kwargs))
        else:
            self.register_parameter("ln_w", None)
            self.register_parameter("ln_b", None)

        self.w1 = nn.Parameter(torch.empty(self.hidden_features, self.in_features, **factory_kwargs))
        self.b1 = nn.Parameter(torch.zeros(self.hidden_features, **factory_kwargs))
        self.w2 = nn.Parameter(torch.empty(self.out_features, self.hidden_features, **factory_kwargs))
        self.b2 = nn.Parameter(torch.zeros(self.out_features, **factory_kwargs))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.ln_w is not None:
            nn.init.ones_(self.ln_w)
        if self.ln_b is not None:
            nn.init.zeros_(self.ln_b)
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.zeros_(self.b1)
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        nn.init.zeros_(self.b2)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_layernorm:
            res = residual if residual is not None else torch.zeros(
                (x.shape[0], self.out_features), device=x.device, dtype=x.dtype
            )
            assert self.ln_w is not None and self.ln_b is not None
            return sm120_rev_silu_mlp(
                x, res, self.ln_w, self.ln_b, self.w1, self.b1, self.w2, self.b2,
                eps=self.eps, mode=self.mode,
            )
        return sm120_silu_mlp(
            x, self.w1, self.b1, self.w2, self.b2,
            mode=self.mode, residual=residual,
        )

    @classmethod
    def from_pytorch(
        cls,
        module: nn.Module,
        *,
        mode: str = "act_quant",
        copy_weights: bool = False,
    ) -> "SM120SiLUMLP":
        """Convert an nn.Sequential(Linear, SiLU, Linear), nn.Sequential(LayerNorm, Linear, SiLU, Linear),
        or a module with (.norm, .mlp) such as FieldSense ReverseFusion into SM120SiLUMLP.
        """
        ln: nn.LayerNorm | None = None
        linears: list[nn.Linear] = []

        if isinstance(module, nn.Sequential):
            for child in module:
                if isinstance(child, nn.LayerNorm):
                    ln = child
                elif isinstance(child, nn.Linear):
                    linears.append(child)
        elif hasattr(module, "mlp") and isinstance(module.mlp, nn.Sequential):
            if hasattr(module, "norm") and isinstance(module.norm, nn.LayerNorm):
                ln = module.norm
            for child in module.mlp:
                if isinstance(child, nn.Linear):
                    linears.append(child)
        else:
            raise TypeError(
                f"Cannot convert {type(module).__name__} to SM120SiLUMLP: expected nn.Sequential "
                f"or a module with .mlp Sequential containing 2 nn.Linear layers."
            )

        if len(linears) != 2:
            raise ValueError(f"Expected exactly 2 nn.Linear layers in MLP, found {len(linears)}")
        l1, l2 = linears
        dev = l1.weight.device
        dt = l1.weight.dtype
        inst = cls(
            l1.in_features,
            l1.out_features,
            l2.out_features,
            mode=mode,
            use_layernorm=(ln is not None),
            eps=float(ln.eps) if ln is not None else 1e-5,
            device=dev,
            dtype=dt,
        )

        def _assign(param_name: str, src: torch.Tensor | None, zeros_shape: tuple[int, ...]) -> None:
            if src is None:
                p = nn.Parameter(torch.zeros(zeros_shape, device=dev, dtype=dt))
            elif copy_weights:
                p = nn.Parameter(src.detach().clone())
            else:
                p = src if isinstance(src, nn.Parameter) else nn.Parameter(src)
            setattr(inst, param_name, p)

        if ln is not None:
            _assign("ln_w", ln.weight, (l1.in_features,))
            _assign("ln_b", ln.bias, (l1.in_features,))
        _assign("w1", l1.weight, (l1.out_features, l1.in_features))
        _assign("b1", l1.bias, (l1.out_features,))
        _assign("w2", l2.weight, (l2.out_features, l2.in_features))
        _assign("b2", l2.bias, (l2.out_features,))
        return inst

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, hid={self.hidden_features}, out={self.out_features}, "
            f"mode={self.mode!r}, use_layernorm={self.use_layernorm}"
        )
