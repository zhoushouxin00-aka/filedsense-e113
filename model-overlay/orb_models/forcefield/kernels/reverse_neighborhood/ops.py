"""Autograd for the E113 reverse neighborhood's masked linear feature map."""

from importlib.util import find_spec

import torch

from ..reverse_edge_pack.ops import _eligible_tensor
from ..reverse_edge_pack_op import reverse_edge_pack, reverse_edge_pack_backward


_HAS_TRITON = find_spec("triton") is not None


def native_prepare(edges, baseline, cutoff, reverse, valid, *, verified=False):
    masked = torch.where((cutoff > 0)[:, None], edges, 0.0)
    return reverse_edge_pack(masked, reverse, valid, verified=verified), baseline + masked


def _plain(tensor, device):
    return (type(tensor) is torch.Tensor and tensor.device == device and tensor.layout == torch.strided
            and tensor.dtype == torch.float32 and not tensor.is_neg() and not tensor.is_conj()
            and not tensor._is_zerotensor())


def _native_transpose(packed, residual, cutoff, reverse, valid):
    if packed is None:
        contribution = residual
    else:
        contribution = reverse_edge_pack_backward(packed, reverse, valid, verified=True)
        if residual is not None:
            contribution = contribution + residual
    return torch.where((cutoff > 0)[:, None], contribution, 0.0)


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, residual, cutoff, reverse, valid):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cutoff, reverse, valid)
        from .triton_impl import transpose

        return transpose(packed, residual, cutoff, reverse, valid)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None, None, None, None
        cutoff, reverse, valid = ctx.saved_tensors
        needs_pack, needs_residual = ctx.needs_input_grad[:2]
        if (torch.is_grad_enabled() or not _plain(direction, cutoff.device) or not direction.is_contiguous()):
            masked = torch.where((cutoff > 0)[:, None], direction, 0.0)
            packed = reverse_edge_pack(masked, reverse, valid, verified=True) if needs_pack else None
            residual = masked if needs_residual else None
        else:
            from .triton_impl import prepare

            packed, residual = prepare(
                direction, None, cutoff, reverse, valid, write_packed=needs_pack, write_residual=needs_residual,
            )
        return packed, residual, None, None, None


class _Prepare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, baseline, cutoff, reverse, valid):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cutoff, reverse, valid)
        from .triton_impl import prepare

        return prepare(edges, baseline, cutoff, reverse, valid)

    @staticmethod
    def backward(ctx, packed, residual):
        if not ctx.needs_input_grad[0] or packed is None and residual is None:
            return None, residual, None, None, None
        cutoff, reverse, valid = ctx.saved_tensors
        if all(value is None or _plain(value, cutoff.device) for value in (packed, residual)):
            edge_grad = _Transpose.apply(packed, residual, cutoff, reverse, valid)
        else:
            edge_grad = _native_transpose(packed, residual, cutoff, reverse, valid)
        return edge_grad, residual, None, None, None


def prepare_reverse(edges, baseline, cutoff, reverse, valid, *, verified=False):
    """Return the packed LayerNorm input and the first reverse residual sum."""
    if (_HAS_TRITON and verified and _eligible_tensor(edges, reverse, valid) and edges.is_cuda
            and edges.shape[1] == 256 and _plain(edges, edges.device)
            and _plain(baseline, edges.device) and baseline.is_contiguous() and baseline.shape == edges.shape
            and _plain(cutoff, edges.device) and cutoff.is_contiguous() and cutoff.shape == edges.shape[:1]
            and not torch.is_autocast_enabled("cuda")):
        return _Prepare.apply(edges, baseline, cutoff, reverse, valid)
    return native_prepare(edges, baseline, cutoff, reverse, valid, verified=verified)
