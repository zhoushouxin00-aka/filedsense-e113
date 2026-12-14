"""Combine the direct and force-path gradient contributions at the gate boundary."""

import torch

from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded
from ..ffn_gate_op import _GateBackward, _reference_backward, ffn_gate, reference
from ..shape_routes import capture_site, enabled, record, restore_site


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
            record("c_gate_accum", "F", "custom_kernel", "prefilled_gate", (projected,))
        elif projected.is_cuda:
            from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

            if ensure_c_pointwise_loaded():
                output = torch.ops.e113_c_pointwise_exact.gate_forward(projected)
            else:
                from ..ffn_gate.triton_kernel import forward

                output = forward(projected)
            record("c_gate_accum", "F", "custom_graph", "gate_with_projection_output", (projected,))
        else:
            output = reference(projected)
            record("c_gate_accum", "F", "native", "device", (projected,))
        projected_output = projected.view_as(projected)
        ctx.set_materialize_grads(False)
        ctx.audit_site = capture_site()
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
            from ..ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

            record("c_gate_accum", "B1", "custom_kernel", "accumulate_first",
                   (projected, upstream, projected_adjoint), site=ctx.audit_site or ())
            if ensure_c_pointwise_loaded():
                return torch.ops.e113_c_pointwise_exact.gate_accum_first(
                    projected, upstream, projected_adjoint
                )
            from .triton_impl import accumulate_first_vjp

            return accumulate_first_vjp(projected, upstream, projected_adjoint)
        record("c_gate_accum", "B1", "delegated", "separate_first",
               (projected, upstream, projected_adjoint), site=ctx.audit_site or ())
        if projected.is_cuda and upstream.layout == torch.strided:
            if enabled():
                with restore_site(ctx.audit_site or ()):
                    direct = _GateBackward.apply(projected, upstream)
            else:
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
        record("c_gate_accum", "F", "delegated", "runtime_guard", (projected,))
        return ffn_gate(projected, standard)
    if not enabled() and ensure_c_pointwise_loaded():
        return torch.ops.e113_c_pointwise_exact.gate_accum_autograd(projected)
    output, _ = _GateWithProjectedOutput.apply(projected)
    return output
