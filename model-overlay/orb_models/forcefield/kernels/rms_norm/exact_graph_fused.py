"""Opt-in exact graph with a fused terminal statistic VJP."""

import torch

from ..shape_routes import record
from .exact_graph import _ExactGraphRmsNorm
from .native import first_vjp


def _compatible(x, weight, inv_rms, upstream, inv_rms_grad):
    values = (x, weight, inv_rms, inv_rms_grad) if upstream is None else (
        x, weight, inv_rms, inv_rms_grad, upstream,
    )
    return (
        x.ndim in (2, 3) and x.shape[-1] in (256, 1024)
        and 0 < x.numel() < 2**31 - 1024
        and weight.shape == (x.shape[-1],)
        and inv_rms.numel() == inv_rms_grad.numel() == x.numel() // x.shape[-1]
        and (upstream is None or upstream.shape == x.shape)
        and x.is_cuda and not torch.is_autocast_enabled("cuda")
        and all(type(value) in (torch.Tensor, torch.nn.Parameter)
                and value.device == x.device and value.dtype == torch.float32
                and value.is_contiguous() and not value.is_conj() and not value.is_neg()
                and not value._is_zerotensor() for value in values)
    )


class _FusedTerminalRmsNorm(_ExactGraphRmsNorm):
    @staticmethod
    def backward(ctx, upstream, inv_rms_grad):
        return _FusedTerminalRmsNorm._backward(ctx, upstream, inv_rms_grad, first_vjp)

    @staticmethod
    def _backward(ctx, upstream, inv_rms_grad, graph_first_vjp):
        if torch.is_grad_enabled() or inv_rms_grad is None:
            return _ExactGraphRmsNorm._backward(ctx, upstream, inv_rms_grad, graph_first_vjp)

        x, weight, inv_rms = ctx.saved_tensors
        if not _compatible(x, weight, inv_rms, upstream, inv_rms_grad):
            return _ExactGraphRmsNorm.backward(ctx, upstream, inv_rms_grad)

        from .statistic_terminal_kernels import terminal_vjp

        needs_x, needs_weight = ctx.needs_input_grad[:2]
        record("c_rms_norm", "B2", "custom_kernel", "triton_statistic_terminal_vjp",
               (x, weight, upstream, inv_rms, inv_rms_grad), context=(needs_x, needs_weight), site=ctx.route_site)
        grad_x, grad_weight = terminal_vjp(
            x, weight, inv_rms, upstream, inv_rms_grad, needs_x=needs_x, needs_weight=needs_weight,
        )
        return grad_x, grad_weight, None, None, None


def rms_norm(x, weight, eps, *, prune_affine=False, outer_columns=False):
    affine = weight.view_as(weight) if prune_affine else weight
    output, _ = _FusedTerminalRmsNorm.apply(x, affine, eps, prune_affine, outer_columns)
    return output
