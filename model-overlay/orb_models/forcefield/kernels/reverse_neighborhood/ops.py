"""Autograd for the E113 reverse neighborhood's masked linear feature map."""

from contextvars import ContextVar
from importlib.util import find_spec

import torch

from ..reverse_edge_pack.ops import _eligible_tensor
from ..reverse_edge_pack_op import reverse_edge_pack, reverse_edge_pack_backward
from ..shape_routes import capture_site, enabled as routes_enabled, record
from ..unpadded_attention.unpadded_c_attention import ensure_c_unpadded_loaded


_HAS_TRITON = find_spec("triton") is not None
# Only the C _Prepare node supplies an origin. NC also calls the transpose
# entry points directly from its reverse-pair adjoints.
_transpose_origin = ContextVar("e113_reverse_neighborhood_transpose_origin", default=None)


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
    result = torch.where((cutoff > 0)[:, None], contribution, 0.0)
    record("reverse_neighborhood", "B1", "native", "eager_transpose_mask",
           (packed, residual, cutoff, reverse, valid), site=_transpose_origin.get())
    return result


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, residual, cutoff, reverse, valid):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cutoff, reverse, valid)
        ctx.audit_site = _transpose_origin.get()
        from .triton_impl import transpose

        result = transpose(packed, residual, cutoff, reverse, valid)
        record("reverse_neighborhood", "B1", "custom_kernel", "triton_transpose",
               (packed, residual, cutoff, reverse, valid), site=ctx.audit_site)
        return result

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
            record("reverse_neighborhood", "B2", "native", "eager_mask_pack", (direction, cutoff, reverse, valid),
                   context=(needs_pack, needs_residual), site=ctx.audit_site)
        else:
            from .triton_impl import prepare

            packed, residual = prepare(
                direction, None, cutoff, reverse, valid, write_packed=needs_pack, write_residual=needs_residual,
            )
            record("reverse_neighborhood", "B2", "custom_kernel", "triton_prepare", (direction, cutoff, reverse, valid),
                   context=(needs_pack, needs_residual), site=ctx.audit_site)
        return packed, residual, None, None, None


class _Prepare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, baseline, cutoff, reverse, valid):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cutoff, reverse, valid)
        ctx.audit_site = capture_site(phase="c")
        from .triton_impl import prepare

        result = prepare(edges, baseline, cutoff, reverse, valid)
        record("reverse_neighborhood", "F", "custom_kernel", "triton_prepare", (edges, baseline, cutoff, reverse, valid))
        return result

    @staticmethod
    def backward(ctx, packed, residual):
        if not ctx.needs_input_grad[0] or packed is None and residual is None:
            return None, residual, None, None, None
        cutoff, reverse, valid = ctx.saved_tensors
        site = ctx.audit_site
        if site is None and capture_site(phase="c") is not None:
            site = ()
        token = _transpose_origin.set(site) if site is not None else None
        try:
            if all(value is None or _plain(value, cutoff.device) for value in (packed, residual)):
                edge_grad = _Transpose.apply(packed, residual, cutoff, reverse, valid)
            else:
                edge_grad = _native_transpose(packed, residual, cutoff, reverse, valid)
        finally:
            if token is not None:
                _transpose_origin.reset(token)
        return edge_grad, residual, None, None, None


def prepare_reverse(edges, baseline, cutoff, reverse, valid, *, verified=False):
    """Return the packed LayerNorm input and the first reverse residual sum."""
    if (_HAS_TRITON and verified and _eligible_tensor(edges, reverse, valid) and edges.is_cuda
            and edges.shape[1] == 256 and _plain(edges, edges.device)
            and _plain(baseline, edges.device) and baseline.is_contiguous() and baseline.shape == edges.shape
            and _plain(cutoff, edges.device) and cutoff.is_contiguous() and cutoff.shape == edges.shape[:1]
            and not torch.is_autocast_enabled("cuda")):
        if not routes_enabled() and edges.is_contiguous() and ensure_c_unpadded_loaded():
            return torch.ops.e113_unpadded_c.c_reverse_prepare_autograd(
                edges, baseline, cutoff, reverse, valid
            )
        return _Prepare.apply(edges, baseline, cutoff, reverse, valid)
    result = native_prepare(edges, baseline, cutoff, reverse, valid, verified=verified)
    record("reverse_neighborhood", "F", "native", "eager_mask_pack", (edges, baseline, cutoff, reverse, valid),
           context=(verified,))
    return result
