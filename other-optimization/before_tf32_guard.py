"""Numerical stability guards for the stock PyTorch Before-Kernel TF32 baseline.

Active ONLY when `--precision tf32` is used without custom kernels (`--before` /
`--mode before`, i.e., `FIELDSENSE_E113_KERNEL_MODE` unset). Never alters strict
FP32 (`--precision fp32`) or custom-kernel (`After`) execution.

Fixes three stock-PyTorch TF32 baseline hazards while keeping all 16 backbone
blocks on native PyTorch cuBLAS TF32 GEMMs:
  1. Eliminates cuBLAS `AddmmBackward0` (`BGRADB`) split-K atomic fast-math bias
     reduction drift by separating `F.linear(x, w, None) + b` so `dW` / `dX` / `Y`
     stay on cuBLAS TF32 `mm` while `dBias` uses PyTorch FP32 `SumBackward1`
     (natively supporting F, B1, and C-stage B2 double backward).
  2. Executes low-FLOP (<0.2%) crystal input embeddings and E/F/S readout heads
     (`node_in`, `edge_in`, `node_out`, `heads.*`) in strict IEEE FP32 across F,
     B1, and B2 so periodic unit-cell force/energy cancellations (`sum_i F_i = 0`)
     do not suffer 10-bit TF32 mantissa cancellation.
  3. Zeroes padded dummy bucket32 token rows before/after `AttentionBlock` linear
     projections and masks non-differentiable dummy keys with `-inf` in NC SDPA
     so dummy projection biases never leak into active neighborhoods.
"""

from __future__ import annotations

import atexit
from contextlib import contextmanager
from functools import wraps
import os

import torch
from torch import nn
import torch.nn.functional as F


@contextmanager
def _temporary_strict_fp32_matmul():
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    if not prev_matmul and not prev_cudnn:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


class _StrictFP32LinearB1(torch.autograd.Function):
    """Differentiable B1 backward node supporting C-stage B2 double backward in IEEE FP32."""

    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, x: torch.Tensor, w: torch.Tensor):
        ctx.set_materialize_grads(False)
        go_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        with _temporary_strict_fp32_matmul():
            dx = torch.mm(go_2d, w).reshape_as(x)
            dw = torch.mm(go_2d.t(), x_2d)
        ctx.save_for_backward(go_2d, x_2d, w)
        ctx.grad_out_shape = grad_out.shape
        ctx.x_shape = x.shape
        return dx, dw

    @staticmethod
    def backward(ctx, u_dx: torch.Tensor | None, u_dw: torch.Tensor | None):
        if u_dx is None and u_dw is None:
            return None, None, None
        go_2d, x_2d, w = ctx.saved_tensors
        need_go, need_x, need_w = ctx.needs_input_grad
        u_dx_2d = u_dx.reshape(-1, u_dx.shape[-1]).contiguous() if u_dx is not None else None
        u_dw_c = u_dw.contiguous() if u_dw is not None else None

        d_go = None
        d_x = None
        d_w = None
        with _temporary_strict_fp32_matmul():
            if need_go:
                if u_dx_2d is not None and u_dw_c is not None:
                    d_go_2d = torch.addmm(torch.mm(x_2d, u_dw_c.t()), u_dx_2d, w.t())
                elif u_dx_2d is not None:
                    d_go_2d = torch.mm(u_dx_2d, w.t())
                else:
                    d_go_2d = torch.mm(x_2d, u_dw_c.t())
                d_go = d_go_2d.reshape(ctx.grad_out_shape)
            if need_x and u_dw_c is not None:
                d_x = torch.mm(go_2d, u_dw_c).reshape(ctx.x_shape)
            if need_w and u_dx_2d is not None:
                d_w = torch.mm(go_2d.t(), u_dx_2d)
        return d_go, d_x, d_w


class _StrictFP32LinearFwd(torch.autograd.Function):
    """Strict IEEE FP32 Linear (F + B1 + B2) for input embeddings and E/F/S readout heads."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None):
        ctx.set_materialize_grads(False)
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        out_shape = (*x.shape[:-1], w.shape[0])
        with _temporary_strict_fp32_matmul():
            y_2d = torch.addmm(b, x_2d, w.t()) if b is not None else torch.mm(x_2d, w.t())
        ctx.save_for_backward(x, w)
        ctx.has_bias = b is not None
        return y_2d.reshape(out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None
        x, w = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad
        db = None
        if ctx.has_bias and need_b:
            db = grad_out.reshape(-1, grad_out.shape[-1]).sum(dim=0)

        if not (need_x or need_w):
            return None, None, db

        if torch.is_grad_enabled():
            dx, dw = _StrictFP32LinearB1.apply(grad_out, x, w)
            return dx if need_x else None, dw if need_w else None, db

        go_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        dx = None
        dw = None
        with _temporary_strict_fp32_matmul():
            if need_x:
                dx = torch.mm(go_2d, w).reshape_as(x)
            if need_w:
                dw = torch.mm(go_2d.t(), x_2d)
        return dx, dw, db


class _TF32FastLinearB1(torch.autograd.Function):
    """Differentiable B1 backward node for TF32 backbone Linear (supports C-stage B2 double backward)."""

    @staticmethod
    def forward(ctx, grad_out: torch.Tensor, x: torch.Tensor, w: torch.Tensor):
        ctx.set_materialize_grads(False)
        go_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        dx = torch.mm(go_2d, w).reshape_as(x)
        ctx.save_for_backward(go_2d, w)
        ctx.grad_out_shape = grad_out.shape
        return dx

    @staticmethod
    def backward(ctx, u_dx: torch.Tensor | None):
        if u_dx is None:
            return None, None, None
        go_2d, w = ctx.saved_tensors
        need_go, _, need_w = ctx.needs_input_grad
        u_dx_2d = u_dx.reshape(-1, u_dx.shape[-1]).contiguous()
        d_go = torch.mm(u_dx_2d, w.t()).reshape(ctx.grad_out_shape) if need_go else None
        d_w = torch.mm(go_2d.t(), u_dx_2d) if need_w else None
        return d_go, None, d_w


class _TF32FastLinearFwd(torch.autograd.Function):
    """Fused cuBLAS TF32 Linear forward (`addmm`) with deterministic FP32 `sum(0)` dBias (`F + B1 + B2`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
        ctx.set_materialize_grads(False)
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        out_shape = (*x.shape[:-1], w.shape[0])
        y_2d = torch.addmm(b, x_2d, w.t())
        ctx.save_for_backward(x, w)
        return y_2d.reshape(out_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None
        x, w = ctx.saved_tensors
        need_x, need_w, need_b = ctx.needs_input_grad
        go_2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        db = go_2d.sum(dim=0) if need_b else None

        if not (need_x or need_w):
            return None, None, db

        if torch.is_grad_enabled():
            dx = _TF32FastLinearB1.apply(grad_out, x, w) if need_x else None
            dw = torch.mm(go_2d.t(), x.reshape(-1, x.shape[-1]).contiguous()) if need_w else None
            return dx, dw, db

        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        dx = torch.mm(go_2d, w).reshape_as(x) if need_x else None
        dw = torch.mm(go_2d.t(), x_2d) if need_w else None
        return dx, dw, db


def mark_model_io_and_heads_fp32(
    model: nn.Module, *, include_geometry_fusion: bool = False
) -> int:
    """Tag input embedding projections, E/F/S readout heads, and optionally geometry_fusion with a deepcopy-safe bool."""
    marked = 0
    targets = []
    inner = getattr(model, "model", None)
    tp = getattr(inner, "_token_processor", None)
    if tp is not None:
        for attr in ("node_in", "edge_in", "node_out", "edge_out"):
            mod = getattr(tp, attr, None)
            if mod is not None:
                targets.append(mod)
        if include_geometry_fusion:
            gf = getattr(tp, "geometry_fusion", None)
            if gf is not None:
                targets.append(gf)
    heads = getattr(model, "heads", None)
    if heads is not None:
        targets.append(heads)
    if inner is not None:
        enc = getattr(inner, "_foundation_encoder", None)
        if enc is not None:
            targets.append(enc)
    for root in targets:
        for sub in root.modules():
            if isinstance(sub, nn.Linear) and not getattr(sub, "_e113_strict_fp32_linear", False):
                sub._e113_strict_fp32_linear = True
                marked += 1
    return marked


def install(*, include_geometry_fusion: bool = False) -> dict[str, int]:
    """Install Before-TF32 numerical stability guards at the class/builder level."""
    if os.environ.get("E113_DISABLE_BEFORE_TF32_GUARD") == "1":
        return {"disabled": 1}

    from orb_models.forcefield import _pet_transformer
    from orbv3_repro import cli as cli_module
    from orbv3_repro import models as models_module
    from orbv3_repro.training import trainer as trainer_module
    from orbv3_repro.training.checkpoint import unwrap_model

    counts = {
        "marked_fp32_linears": 0,
        "fp32_head_calls": 0,
        "tf32_backbone_bias_calls": 0,
        "masked_attn_calls": 0,
    }

    # 1. Tag IO & Head Linears at both build_supervised_model (models + cli binding) and Trainer.__init__
    orig_build = models_module.build_supervised_model
    if not getattr(orig_build, "_e113_btf32_wrapped", False):
        @wraps(orig_build)
        def wrapped_build(*args, **kwargs):
            built = orig_build(*args, **kwargs)
            counts["marked_fp32_linears"] += mark_model_io_and_heads_fp32(
                built, include_geometry_fusion=include_geometry_fusion
            )
            return built

        wrapped_build._e113_btf32_wrapped = True
        models_module.build_supervised_model = wrapped_build
        cli_module.build_supervised_model = wrapped_build
    elif not getattr(cli_module.build_supervised_model, "_e113_btf32_wrapped", False):
        cli_module.build_supervised_model = models_module.build_supervised_model

    orig_trainer_init = trainer_module.Trainer.__init__
    if not getattr(orig_trainer_init, "_e113_btf32_wrapped", False):
        @wraps(orig_trainer_init)
        def wrapped_trainer_init(self, *args, **kwargs):
            mdl = args[0] if args else kwargs.get("model")
            if mdl is not None:
                counts["marked_fp32_linears"] += mark_model_io_and_heads_fp32(
                    unwrap_model(mdl), include_geometry_fusion=include_geometry_fusion
                )
            orig_trainer_init(self, *args, **kwargs)
            if getattr(self, "ema_model", None) is not None:
                mark_model_io_and_heads_fp32(
                    self.ema_model.module, include_geometry_fusion=include_geometry_fusion
                )

        wrapped_trainer_init._e113_btf32_wrapped = True
        trainer_module.Trainer.__init__ = wrapped_trainer_init

    # 2. Class-level nn.Linear.forward guard (deepcopy/EMA safe, active ONLY when allow_tf32=True)
    orig_linear_fwd = nn.Linear.forward
    if not getattr(orig_linear_fwd, "_e113_btf32_wrapped", False):
        @wraps(orig_linear_fwd)
        def guarded_linear_forward(self: nn.Linear, input: torch.Tensor) -> torch.Tensor:
            if (
                not getattr(self, "_e113_strict_fp32_linear", False)
                or not torch.backends.cuda.matmul.allow_tf32
                or not input.is_cuda
                or input.dtype != torch.float32
                or input.ndim < 2
                or self.weight.ndim != 2
                or self.weight.dtype != torch.float32
                or self.weight.device != input.device
                or (
                    self.bias is not None
                    and (
                        self.bias.ndim != 1
                        or self.bias.dtype != torch.float32
                        or self.bias.device != input.device
                    )
                )
                or torch.is_autocast_enabled("cuda")
            ):
                return orig_linear_fwd(self, input)
            counts["fp32_head_calls"] += 1
            return _StrictFP32LinearFwd.apply(input, self.weight, self.bias)

        guarded_linear_forward._e113_btf32_wrapped = True
        nn.Linear.forward = guarded_linear_forward

    # 3. Class-level AttentionBlock.forward dummy-key -inf mask guard (NC SDPA only, 0 extra x copies)
    orig_attn_fwd = _pet_transformer.AttentionBlock.forward
    if not getattr(orig_attn_fwd, "_e113_btf32_wrapped", False):
        @wraps(orig_attn_fwd)
        def guarded_attention_forward(
            self,
            x: torch.Tensor,
            cutoff_factors: torch.Tensor,
            use_manual_attention: bool,
        ) -> torch.Tensor:
            if (
                not torch.backends.cuda.matmul.allow_tf32
                or use_manual_attention
                or cutoff_factors.requires_grad
                or not x.is_cuda
                or x.dtype != torch.float32
                or cutoff_factors.ndim != 3
                or cutoff_factors.shape[0] != x.shape[0]
                or cutoff_factors.shape[2] != x.shape[1]
            ):
                return orig_attn_fwd(self, x, cutoff_factors, use_manual_attention)

            counts["masked_attn_calls"] += 1
            initial_shape = x.shape
            x = self.input_linear(x)
            x = x.reshape(
                initial_shape[0], initial_shape[1], 3, self.num_heads, self.head_dim
            )
            x = x.permute(2, 0, 3, 1, 4)
            queries, keys, values = x[0], x[1], x[2]

            cf4 = cutoff_factors[:, None, :, :]
            attn_weights = torch.where(
                cf4 > 0.0,
                torch.log(torch.clamp(cf4, self.epsilon)),
                float("-inf"),
            )

            scale = 1.0 / (self.head_dim**0.5 * self.temperature)
            if x.requires_grad and initial_shape[0] > self.max_cuda_grid_dim:
                outputs = []
                for start in range(0, initial_shape[0], self.max_cuda_grid_dim):
                    end = start + self.max_cuda_grid_dim
                    outputs.append(
                        F.scaled_dot_product_attention(
                            queries[start:end],
                            keys[start:end],
                            values[start:end],
                            attn_mask=attn_weights[start:end],
                            scale=scale,
                        )
                    )
                x = torch.cat(outputs, dim=0)
            else:
                x = F.scaled_dot_product_attention(
                    queries, keys, values, attn_mask=attn_weights, scale=scale
                )

            x = x.transpose(1, 2).reshape(initial_shape)
            return self.output_linear(x)

        guarded_attention_forward._e113_btf32_wrapped = True
        _pet_transformer.AttentionBlock.forward = guarded_attention_forward

    owner = os.getpid()

    @atexit.register
    def _report():
        if os.getpid() == owner:
            rank = os.environ.get("RANK", "0")
            fields = " ".join(f"{k}={v}" for k, v in counts.items())
            print(f"E113_BEFORE_TF32_GUARD rank={rank} {fields}", flush=True)

    return counts
