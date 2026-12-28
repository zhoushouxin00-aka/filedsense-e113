"""Install the columns kernel at the two measured E113 NC RMSNorm sites."""

import atexit
from collections import Counter
from functools import partial, wraps
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import (
    TORCH_COMMIT, _columns_first_vjp, _dense_fp32, _eligible_first_vjp, _native_first_vjp,
)
from .nc_fused_b1 import eligible_nc_rms_b1, load_nc_b1_library, rms_norm_backward_fp32


_SITES = {"attention": (3, 256), "center_ffn": (2, 1024)}
_STAGES = ("forward", "native_forward", "b1", "native_b1", "higher_ad")
_activity = None


def activation_counts():
    """Return call counts for the worker that installed the prototype."""
    if _activity is None:
        raise RuntimeError("RMSNorm columns have not been installed")
    return {site: {stage: _activity[site, stage] for stage in _STAGES} for site in _SITES}


def _higher_native_vjp(upstream, value, weight, eps, needs_value, needs_weight):
    inputs = tuple(tensor for tensor, needed in ((value, needs_value), (weight, needs_weight)) if needed)
    result = F.rms_norm(value, [value.shape[-1]], weight, eps)
    derivatives = iter(torch.autograd.grad(result, inputs, upstream, create_graph=True))
    return next(derivatives) if needs_value else None, next(derivatives) if needs_weight else None


class _ColumnsRmsNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, eps, site):
        result, inv_rms = torch.ops.aten._fused_rms_norm.default(value, [value.shape[-1]], weight, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(value, weight, inv_rms)
        ctx.eps = eps
        ctx.site = site
        return result

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None, None, None
        value, weight, inv_rms = ctx.saved_tensors
        needs_value, needs_weight = ctx.needs_input_grad[:2]
        if torch.is_grad_enabled():
            _activity[ctx.site, "higher_ad"] += 1
            dx, dw = _higher_native_vjp(upstream, value, weight, ctx.eps, needs_value, needs_weight)
        elif needs_weight and eligible_nc_rms_b1(upstream, value, weight, inv_rms):
            dx, dw = rms_norm_backward_fp32(upstream, value, weight, inv_rms, needs_value)
            _activity[ctx.site, "b1"] += 1
        elif needs_weight and _eligible_first_vjp(upstream, value, weight, inv_rms, columns=8):
            dx, dw = _columns_first_vjp(upstream, value, weight, inv_rms, needs_value, columns=8)
            _activity[ctx.site, "b1"] += 1
        else:
            _activity[ctx.site, "native_b1"] += 1
            dx, dw = _native_first_vjp(upstream, value, weight, inv_rms, needs_value, needs_weight)
        return dx, dw, None, None


def _norm_forward(norm, site, value):
    if _activity is None:
        return torch.nn.RMSNorm.forward(norm, value)
    rank, width = _SITES[site]
    weight = norm.weight
    if (norm.training and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
            and type(value) is torch.Tensor and value.is_cuda and value.ndim in (2, rank) and value.shape[-1] == width
            and 1 <= value.numel() // width <= 524288
            and _dense_fp32(value, value.device) and _dense_fp32(weight, value.device)
            and weight.shape == (width,) and weight.requires_grad):
        _activity[site, "forward"] += 1
        return _ColumnsRmsNorm.apply(value, weight, norm.eps, site)
    _activity[site, "native_forward"] += 1
    return torch.nn.RMSNorm.forward(norm, value)


def _register_norm(layer, site):
    _, width = _SITES[site]
    if (type(layer) is not torch.nn.RMSNorm or tuple(layer.normalized_shape) != (width,)
            or layer.weight is None or "forward" in layer.__dict__):
        raise RuntimeError(f"Unexpected frozen E113 RMSNorm at {site}")
    # EMA deep-copies the model. Bind the module as a partial argument so the
    # copied forward reads the copied parameters.
    layer.forward = partial(_norm_forward, layer, site)


def install(library, *, phase):
    """Call once in an NC worker before constructing the model."""
    from orb_models.forcefield import local_recipe_processor as recipe

    global _activity
    if phase != "nc" or torch.version.git_version != TORCH_COMMIT or _activity is not None:
        raise RuntimeError("Expected one installation in a frozen NC E113 worker")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    load_nc_b1_library()
    _activity = Counter()
    original = recipe.LocalRecipeProcessor.__init__
    owner = os.getpid()

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if (type(self) is not recipe.LocalRecipeProcessor or self.sequence != "SFR-DFR"
                or self.recipe != "pet" or self.attention_kernel != "sdpa" or self.attention_layout != "bucket32"
                or (self.edge_width, self.node_width, self.num_gnn_blocks) != (256, 1024, 16)):
            return
        modules = [layer for macro in self.macros for layer in macro]
        attention = [layer.norm for layer in modules if type(layer) is recipe.LocalAttention]
        center_ffn = [layer.node_norm for layer in modules if type(layer) is recipe.PointwiseFFN]
        if len(attention) != 16 or len(center_ffn) != 16:
            raise RuntimeError("Expected 16 attention and 16 center FFN RMSNorm instances")
        for site, norms in (("attention", attention), ("center_ffn", center_ffn)):
            for norm in norms:
                _register_norm(norm, site)

    recipe.LocalRecipeProcessor.__init__ = initialize

    @atexit.register
    def report():
        if os.getpid() == owner:
            counts = " ".join(f"{site}_{stage}={count}"
                              for site, stages in activation_counts().items() for stage, count in stages.items())
            print(f"E113_RMS_NORM_COLUMNS rank={os.getenv('RANK', '0')} {counts}", flush=True)
