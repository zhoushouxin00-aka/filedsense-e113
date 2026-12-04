"""Isolated edge FFN residual forward and its native backward."""

import atexit
from importlib.util import find_spec
import os

import torch
from torch.nn.modules import module as module_hooks

from ..ffn_rms_residual.route import _dense, _plain_norm, _stock_forward
from ..rms_norm_columns import TORCH_COMMIT


CONFIGS = ((256, 4), (512, 4), (1024, 4), (2048, 8), (4096, 8))
_STOCK_NORM = _stock_forward()
_HAS_TRITON = find_spec("triton") is not None


def native(skip, delta, scale):
    return skip + scale * delta


class _ScaleAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip, delta, scale, config):
        ctx.set_materialize_grads(False)
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(scale)
        if skip.is_cuda:
            from .triton_impl import launch

            return launch(skip, delta, scale, config)
        return native(skip, delta, scale)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None, None, None
        skip_grad = upstream if ctx.needs_input_grad[0] else None
        delta_grad = upstream * ctx.saved_tensors[0] if ctx.needs_input_grad[1] else None
        return skip_grad, delta_grad, None, None


def _eligible(skip, delta, scale):
    return (torch.version.git_version == TORCH_COMMIT and _HAS_TRITON
            and type(skip) is torch.Tensor and skip.is_cuda and skip.ndim == 2
            and 65536 < skip.shape[0] <= 131072 and skip.shape[1] == 256
            and type(delta) is torch.Tensor and type(scale) is torch.Tensor
            and delta.shape == skip.shape and scale.ndim == 0 and not scale.requires_grad
            and not torch.is_autocast_enabled("cuda")
            and all(_dense(value, skip.device) for value in (skip, delta, scale)))


def scale_add(skip, delta, scale, *, config=(1024, 4)):
    """Use one forward launch for guarded FP32 operands and a fixed scalar tensor."""
    if config not in CONFIGS:
        raise ValueError("Unsupported edge residual launch tile")
    if not _eligible(skip, delta, scale):
        return native(skip, delta, scale)
    return _ScaleAdd.apply(skip, delta, scale, config)


def _plain_branch(module):
    from orb_models.forcefield.local_recipe_processor import PointwiseFFN

    return (type(module) is PointwiseFFN and module.training
            and "edge_scale" in module._non_persistent_buffers_set
            and getattr(module.edge, "is_swiglu", False) and not getattr(module.edge, "standard_swiglu", True)
            and _plain_norm(module.edge_norm, _STOCK_NORM)
            and not (module._forward_pre_hooks or module._forward_hooks
                     or module._backward_pre_hooks or module._backward_hooks
                     or module_hooks._global_forward_pre_hooks or module_hooks._global_forward_hooks))


def edge_result(module, skip, delta):
    """Final-expression helper for the original scoped PointwiseFFN edge route."""
    scale = module.edge_scale
    if _plain_branch(module) and module._buffers.get("edge_scale") is scale:
        return scale_add(skip, delta, scale)
    return native(skip, delta, scale)


def edge_operation():
    """Keep the native edge norm and FFN on the existing pointwise stream."""
    active = 0
    owner = os.getpid()

    def edge(native_edge_ffn, module, skip):
        nonlocal active
        if not _plain_branch(module):
            return native_edge_ffn(module, skip)
        scale = module.edge_scale
        delta = module.edge(module.edge_norm(skip))
        if not _eligible(skip, delta, scale):
            return native(skip, delta, scale)
        active += 1
        return _ScaleAdd.apply(skip, delta, scale, (256, 4))

    @atexit.register
    def report():
        if os.getpid() == owner:
            print(f"E113_EDGE_FFN_RESIDUAL rank={os.getenv('RANK', '0')} active={active}", flush=True)

    return edge
