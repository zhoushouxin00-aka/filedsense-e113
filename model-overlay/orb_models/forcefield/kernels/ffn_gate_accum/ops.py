"""Combine the direct and force-path gradient contributions at the gate boundary."""

import torch

from ..ffn_gate_op import _GateBackward, _reference_backward, ffn_gate, reference


def _can_fuse(gradient):
    return (type(gradient) is torch.Tensor and gradient.layout == torch.strided
            and gradient.dtype == torch.float32 and not gradient.is_neg() and not gradient.is_conj()
            and not gradient._is_zerotensor())


class _GateWithProjectedOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, prefilled=None):
        if prefilled is not None:
            # The fused W1 forward passes the detached H as metadata. The
            # only differentiable input is still the native Addmm result.
            output, = prefilled
        elif projected.is_cuda:
            from ..ffn_gate.triton_kernel import forward

            output = forward(projected)
        else:
            output = reference(projected)
        projected_output = projected.view_as(projected)
        ctx.set_materialize_grads(False)
        # Saving this output routes the first VJP's projected-input gradient
        # back to this node along with the direct gradient of the gate result.
        ctx.save_for_backward(projected_output)
        return output, projected_output

    @staticmethod
    def backward(ctx, upstream, projected_adjoint):
        gradient = _GateWithProjectedOutput._input_gradient(ctx, upstream, projected_adjoint)
        return gradient if len(ctx.needs_input_grad) == 1 else (gradient, None)

    @staticmethod
    def _input_gradient(ctx, upstream, projected_adjoint):
        if upstream is None:
            return projected_adjoint
        projected, = ctx.saved_tensors
        if (projected.is_cuda and not torch.is_grad_enabled() and _can_fuse(upstream)
                and _can_fuse(projected_adjoint) and projected_adjoint.is_contiguous()):
            from .triton_impl import accumulate_first_vjp

            return accumulate_first_vjp(projected, upstream, projected_adjoint)
        if projected.is_cuda and upstream.layout == torch.strided:
            direct = _GateBackward.apply(projected, upstream)
        else:
            direct = _reference_backward(projected, upstream)
        return direct if projected_adjoint is None else direct + projected_adjoint


def ffn_gate_accum(projected, standard=False):
    """Retain the incumbent's gate and fuse its two first-order contributions when available."""
    if (standard or type(projected) is not torch.Tensor or not projected.is_cuda
            or projected.dtype != torch.float32 or projected.ndim != 2
            or projected.shape[0] == 0 or projected.shape[1] not in (1024, 4096)
            or not projected.is_contiguous() or projected.is_neg() or projected.is_conj()
            or projected._is_zerotensor() or torch.is_autocast_enabled("cuda")
            or not torch.is_grad_enabled() or not projected.requires_grad):
        return ffn_gate(projected, standard)
    output, _ = _GateWithProjectedOutput.apply(projected)
    return output
