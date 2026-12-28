"""Strict-FP32 single-pass 2D-split RMSNorm backward, fast dbias reduction, and zero-atomic injective gather."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_api


_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")


@lru_cache(maxsize=1)
def load_nc_b1_library(path: str | Path | None = None):
    if path is None:
        path = (
            Path(__file__).resolve().parents[5]
            / "other-optimization"
            / "captures"
            / "nc-rms-norm-b1-sm120.so"
        )
    resolved = Path(path).resolve(strict=True)
    torch.ops.load_library(str(resolved))
    return torch.ops.e113_nc_rms_norm_b1


def _dense_aligned_fp32(t: torch.Tensor, device: torch.device) -> bool:
    return (
        type(t) in (torch.Tensor, nn.Parameter)
        and t.device == device
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.is_conj()
        and not t.is_neg()
        and not t._is_zerotensor()
        and t.data_ptr() % 16 == 0
    )


def eligible_nc_rms_b1(upstream: torch.Tensor, value: torch.Tensor, weight: torch.Tensor, inv_rms: torch.Tensor) -> bool:
    width = value.shape[-1]
    rows = value.numel() // width
    device = value.device
    return (
        not torch.is_grad_enabled()
        and device.type == "cuda"
        and not torch.is_autocast_enabled("cuda")
        and value.ndim in (2, 3)
        and width in (256, 1024)
        and 1 <= rows <= 524288
        and upstream.shape == value.shape
        and weight.shape == (width,)
        and inv_rms.numel() == rows
        and all(_dense_aligned_fp32(t, device) for t in (upstream, value, weight))
        and type(inv_rms) is torch.Tensor
        and inv_rms.device == device
        and inv_rms.dtype == torch.float32
        and inv_rms.is_contiguous()
    )


def rms_norm_backward_fp32(
    upstream: torch.Tensor,
    value: torch.Tensor,
    weight: torch.Tensor,
    inv_rms: torch.Tensor,
    needs_value: bool,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    ops = load_nc_b1_library()
    dx, dgamma = ops.rms_norm_backward(upstream, value, weight, inv_rms, bool(needs_value))
    return (dx if needs_value else None), dgamma


class _FastBiasLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        ctx.set_materialize_grads(False)
        out = torch.addmm(bias, x, weight.t())
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None
        if torch.is_grad_enabled():
            raise RuntimeError("_FastBiasLinearFunction is first-order NC only")
        x, weight = ctx.saved_tensors
        g = grad_out.contiguous()
        grad_x = torch.mm(g, weight) if ctx.needs_input_grad[0] else None
        grad_w = torch.mm(g.t(), x) if ctx.needs_input_grad[1] else None
        grad_b = load_nc_b1_library().col_sum_fp32(g) if ctx.needs_input_grad[2] else None
        return grad_x, grad_w, grad_b


def fast_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    if (
        bias is not None
        and torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and type(x) is torch.Tensor
        and x.is_cuda
        and x.ndim == 2
        and x.shape[0] >= 1
        and weight.ndim == 2
        and weight.shape[0] >= 4
        and weight.shape[0] % 4 == 0
        and weight.shape[1] == x.shape[1]
        and bias.shape == (weight.shape[0],)
        and (
            torch.get_float32_matmul_precision() in ("high", "highest")
            if torch.backends.cuda.matmul.allow_tf32
            else torch.get_float32_matmul_precision() == "highest"
        )
        and all(_dense_aligned_fp32(t, x.device) for t in (x, weight, bias))
    ):
        if (
            torch.backends.cuda.matmul.allow_tf32
            and weight.shape[1] % 4 == 0
            and hasattr(torch.ops.e113_unpadded_nc, "nc_linear_tf32_autograd")
        ):
            return torch.ops.e113_unpadded_nc.nc_linear_tf32_autograd(x, weight, bias)
        return _FastBiasLinearFunction.apply(x, weight, bias)
    return F.linear(x, weight, bias)


def fast_linear_module(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        type(layer) is nn.Linear
        and not getattr(layer, "_e113_strict_fp32_linear", False)
        and layer.training
        and layer.bias is not None
        and getattr(layer.forward, "__func__", None) is nn.Linear.forward
        and not any(getattr(layer, name, None) or getattr(module_api, f"_global{name}", None) for name in _HOOKS)
    ):
        return fast_linear(x, layer.weight, layer.bias)
    return layer(x)


class _InjectiveGatherW256Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src: torch.Tensor, indices: torch.Tensor, starts: torch.Tensor | None):
        ctx.set_materialize_grads(False)
        out = load_nc_b1_library().injective_gather_w256_forward(src, indices)
        if starts is not None:
            ctx.save_for_backward(indices, starts)
            ctx.has_starts = True
        else:
            ctx.save_for_backward(indices)
            ctx.has_starts = False
        ctx.dense_rows = src.shape[0]
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None or not ctx.needs_input_grad[0]:
            return None, None, None
        if torch.is_grad_enabled():
            raise RuntimeError("_InjectiveGatherW256Function is first-order NC only")
        if ctx.has_starts:
            indices, starts = ctx.saved_tensors
        else:
            (indices,) = ctx.saved_tensors
            starts = None
        g = grad_out.contiguous()
        grad_src = load_nc_b1_library().injective_gather_w256_backward(g, indices, starts, ctx.dense_rows)
        return grad_src, None, None


def injective_gather_w256(src: torch.Tensor, indices: torch.Tensor, *, starts: torch.Tensor | None = None) -> torch.Tensor:
    if (
        torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and not torch.is_autocast_enabled("cuda")
        and type(src) is torch.Tensor
        and src.is_cuda
        and src.ndim == 2
        and src.shape[1] == 256
        and _dense_aligned_fp32(src, src.device)
        and type(indices) is torch.Tensor
        and indices.device == src.device
        and indices.dtype == torch.long
        and indices.ndim == 1
        and indices.is_contiguous()
        and (starts is None or (type(starts) is torch.Tensor and starts.device == src.device and starts.dtype == torch.int32 and starts.is_contiguous()))
    ):
        return _InjectiveGatherW256Function.apply(src, indices, starts)
    return src.index_select(0, indices)
