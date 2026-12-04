"""Use the native SiLU forward and fuse its differentiable FP32 backward."""

from importlib.util import find_spec

import torch
from torch.nn import functional as F


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_HAS_TRITON = find_spec("triton") is not None
_activity = None


def _record(stage, x):
    if _activity is not None:
        _activity[x.shape[-1], stage] += 1


def _native_first(x, upstream):
    sigmoid = x.sigmoid()
    return (upstream * sigmoid) * (1.0 + x * (1.0 - sigmoid))


def _native_second(x, upstream, direction):
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        x = x if x.requires_grad else x.detach().requires_grad_()
        upstream = upstream if upstream.requires_grad else upstream.detach().requires_grad_()
        return torch.autograd.grad(_native_first(x, upstream), (x, upstream), direction, create_graph=create_graph)


def _plain(tensor, like):
    return (type(tensor) is torch.Tensor and tensor.device == like.device and tensor.dtype == torch.float32
            and tensor.is_contiguous() and not tensor.is_neg() and not tensor.is_conj() and not tensor._is_zerotensor())


class _First(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, upstream, projected=None):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, upstream)
        _record("b1", x)
        if projected is not None:
            # Stage 1 supplies dY without an extra autograd input edge.
            result, = projected
            return result
        from .triton_impl import first

        return first(x, upstream)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            grads = (None, None)
        else:
            x, upstream = ctx.saved_tensors
            if torch.is_grad_enabled() or not _plain(direction, x):
                grads = _native_second(x, upstream, direction)
            else:
                from .triton_impl import second

                _record("b2", x)
                grads = second(x, upstream, direction, *ctx.needs_input_grad[:2])
        return grads if len(ctx.needs_input_grad) == 2 else (*grads, None)


class _SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, projected=None):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x)
        _record("forward", x)
        if projected is None:
            return F.silu(x)
        # The C W1 epilogue supplies a detached buffer in a non-Tensor
        # payload. Only x is a differentiable input to the SiLU node.
        result, = projected
        return result

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            grad = None
        else:
            x, = ctx.saved_tensors
            if not torch.is_grad_enabled():
                grad = torch.ops.aten.silu_backward.default(upstream, x)
            elif not _plain(upstream, x):
                grad = _native_first(x, upstream)
            else:
                grad = _First.apply(x, upstream)
        return grad if len(ctx.needs_input_grad) == 1 else (grad, None)


def silu(x):
    """Use the fused derivative chain on large measured FP32 matrices."""
    if (_HAS_TRITON and _plain(x, x) and x.is_cuda and x.ndim == 2 and x.shape[-1] in (256, 512)
            and 4096 <= x.numel() < 2**31 and torch.version.git_version == _TORCH_COMMIT and x.requires_grad
            and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")):
        return _SiLU.apply(x)
    return F.silu(x)
