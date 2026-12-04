"""Opt-in edge callback for the frozen NC pointwise FFN."""

import atexit
from collections import Counter
from functools import cache
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks

from ..rms_norm_columns import TORCH_COMMIT


_WIDTH = 256


def _dense(value, device):
    return (type(value) in (torch.Tensor, torch.nn.Parameter)
            and value.device == device and value.dtype == torch.float32
            and value.layout == torch.strided and value.is_contiguous()
            and not value.is_neg() and not value.is_conj() and not value._is_zerotensor()
            and value.data_ptr() % 16 == 0)


def _native_vjp(value, weight, eps, inv, upstream, needs_value, needs_weight):
    if value.is_cuda and not torch.is_grad_enabled():
        return torch.ops.aten._fused_rms_norm_backward.default(
            upstream, value, [_WIDTH], inv, weight, [needs_value, needs_weight])
    create_graph = torch.is_grad_enabled()
    selected = tuple(tensor for tensor, needed in ((value, needs_value), (weight, needs_weight)) if needed)
    with torch.enable_grad():
        normalized = F.rms_norm(value, [_WIDTH], weight, eps)
        gradients = iter(torch.autograd.grad(normalized, selected, upstream, create_graph=create_graph))
    return next(gradients) if needs_value else None, next(gradients) if needs_weight else None


class _NormAndSkip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, eps, counts):
        normalized, inv = torch.ops.aten._fused_rms_norm.default(value, [_WIDTH], weight, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(value, weight, inv)
        ctx.eps = eps
        ctx.counts = counts
        return normalized, value.view_as(value)

    @staticmethod
    def backward(ctx, upstream, residual):
        needs_value, needs_weight = ctx.needs_input_grad[:2]
        if upstream is None or not (needs_value or needs_weight):
            ctx.counts["pass_through"] += 1
            return residual if needs_value else None, None, None, None

        value, weight, inv = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        if (not higher and value.is_cuda and needs_value and needs_weight and residual is not None
                and _dense(upstream, value.device) and _dense(residual, value.device)):
            dx, dw = torch.ops.e113_ffn_rms_residual.first(
                upstream, value, weight, inv, residual, 8, True)
            ctx.counts["fused_b1"] += 1
        else:
            dx, dw = _native_vjp(value, weight, ctx.eps, inv, upstream, needs_value, needs_weight)
            if dx is not None and residual is not None:
                dx = residual + dx
            ctx.counts["higher" if higher else "native_b1"] += 1
        return dx, dw, None, None


def _stock_forward():
    forward = torch.nn.RMSNorm.forward
    code = getattr(forward, "__code__", None)
    if (code is not None and forward.__module__ == "torch.nn.modules.normalization"
            and getattr(forward, "__wrapped__", None) is None
            and code.co_names == ("F", "rms_norm", "normalized_shape", "weight", "eps")
            and F.rms_norm.__module__ == "torch.nn.functional" and not hasattr(F.rms_norm, "__wrapped__")):
        return forward
    return None


def _plain_norm(norm, forward):
    return (type(norm) is torch.nn.RMSNorm and "forward" not in norm.__dict__
            and torch.nn.RMSNorm.forward is forward and forward is not None
            and not (norm._forward_pre_hooks or norm._forward_hooks or norm._backward_pre_hooks or norm._backward_hooks
                     or module_hooks._global_forward_pre_hooks or module_hooks._global_forward_hooks
                     or module_hooks._global_backward_pre_hooks or module_hooks._global_backward_hooks))


@cache
def _device_supported(device):
    properties = torch.cuda.get_device_properties(device)
    return (properties.major, properties.minor) == (12, 0) and properties.multi_processor_count // 2 > 8


def _eligible(module, value, forward):
    norm = module.edge_norm
    if not _plain_norm(norm, forward):
        return False
    weight = norm.weight
    return (module.training and norm.training and torch.is_grad_enabled()
            and type(value) is torch.Tensor and value.is_cuda and value.ndim == 2
            and 65536 < value.shape[0] <= 131072 and value.shape[1] == _WIDTH
            and value.requires_grad and _dense(value, value.device)
            and weight is not None and weight.requires_grad and weight.shape == (_WIDTH,)
            and _dense(weight, value.device) and tuple(norm.normalized_shape) == (_WIDTH,)
            and getattr(module.edge, "is_swiglu", False) and not getattr(module.edge, "standard_swiglu", True)
            and not torch.is_autocast_enabled("cuda") and _device_supported(value.device))


def edge_operation(library, *, fuse_forward=False):
    """Return `(native_edge_ffn, pointwise_module, edges) -> edge_result`."""
    from orb_models.forcefield.local_recipe_processor import PointwiseFFN

    supported = torch.version.git_version == TORCH_COMMIT
    if supported:
        torch.ops.load_library(str(Path(library).resolve(strict=True)))
    forward = _stock_forward() if supported else None
    native_functional = F.rms_norm
    counts = Counter()
    owner = os.getpid()
    forward_only = None
    if fuse_forward:
        from ..edge_ffn_residual.ops import edge_operation as residual_operation
        from ..edge_ffn_residual.ops import scale_add

        forward_only = residual_operation()

    def edge(native_edge_ffn, module, value):
        if (forward is None or F.rms_norm is not native_functional or type(module) is not PointwiseFFN
                or not _eligible(module, value, forward)):
            counts["fallback"] += 1
            if forward_only is not None:
                return forward_only(native_edge_ffn, module, value)
            return native_edge_ffn(module, value)
        counts["active"] += 1
        norm = module.edge_norm
        normalized, skip = _NormAndSkip.apply(value, norm.weight, norm.eps, counts)
        scale = module.edge_scale
        delta = module.edge(normalized)
        if fuse_forward:
            return scale_add(skip, delta, scale, config=(256, 4))
        return skip + scale * delta

    @atexit.register
    def report():
        if os.getpid() == owner:
            fields = " ".join(f"{name}={counts[name]}" for name in
                              ("active", "fallback", "fused_b1", "native_b1", "higher", "pass_through"))
            print(f"E113_NC_FFN_RMS_RESIDUAL rank={os.environ.get('RANK', '0')} {fields}", flush=True)

    edge.counts = counts
    return edge
