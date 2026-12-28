"""Fused historical PET sigmoid gate with explicit first and second VJPs."""

import torch
from torch.nn import functional as F
from .ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded
from .shape_routes import capture_site, enabled as routes_enabled, record, restore_site


def reference(projected, standard=False):
    value, gate = projected.chunk(2, dim=-1)
    return value * (F.silu(gate) if standard else torch.sigmoid(gate))


def _reference_backward(projected, upstream):
    value, gate = projected.chunk(2, dim=-1)
    sigma = torch.sigmoid(gate)
    gate_grad = torch.ops.aten.sigmoid_backward.default(upstream * value, sigma)
    return torch.cat((upstream * sigma, gate_grad), dim=-1)


def _native_double_backward(projected, upstream, direction):
    create_graph = torch.is_grad_enabled()
    with torch.enable_grad():
        projected = projected if projected.requires_grad else projected.detach().requires_grad_()
        upstream = upstream if upstream.requires_grad else upstream.detach().requires_grad_()
        result = _reference_backward(projected, upstream)
        return torch.autograd.grad(result, (projected, upstream), direction, create_graph=create_graph)


class _GateBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, upstream):
        from .ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

        ctx.set_materialize_grads(False)
        ctx.audit_site = capture_site()
        ctx.save_for_backward(projected, upstream)
        record("ffn_sigmoid_gate", "B1", "custom_kernel", "first_backward", (projected, upstream))
        if ensure_c_pointwise_loaded():
            return torch.ops.e113_c_pointwise_exact.gate_backward(projected, upstream)
        from .ffn_gate.triton_kernel import first_backward

        return first_backward(projected, upstream)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None
        projected, upstream = ctx.saved_tensors
        if torch.is_grad_enabled() or direction.layout != torch.strided:
            record("ffn_sigmoid_gate", "B2", "native", "higher_or_layout", (projected, upstream, direction),
                   site=ctx.audit_site)
            return _native_double_backward(projected, upstream, direction)
        from .ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

        record("ffn_sigmoid_gate", "B2", "custom_kernel", "second_backward", (projected, upstream, direction),
               site=ctx.audit_site)
        if ensure_c_pointwise_loaded():
            return torch.ops.e113_c_pointwise_exact.gate_double_backward(projected, upstream, direction)
        from .ffn_gate.triton_kernel import second_backward

        return second_backward(projected, upstream, direction)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected):
        from .ffn_gate.c_pointwise_lib import ensure_c_pointwise_loaded

        ctx.set_materialize_grads(False)
        ctx.audit_site = capture_site()
        ctx.save_for_backward(projected)
        record("ffn_sigmoid_gate", "F", "custom_kernel", "gate", (projected,))
        if ensure_c_pointwise_loaded():
            return torch.ops.e113_c_pointwise_exact.gate_forward(projected)
        from .ffn_gate.triton_kernel import forward

        return forward(projected)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None
        projected, = ctx.saved_tensors
        if upstream.layout != torch.strided:
            record("ffn_sigmoid_gate", "B1", "native", "upstream_layout", (projected, upstream), site=ctx.audit_site)
            return _reference_backward(projected, upstream)
        if ctx.audit_site is not None:
            with restore_site(ctx.audit_site):
                return _GateBackward.apply(projected, upstream)
        return _GateBackward.apply(projected, upstream)


def ffn_gate(projected, standard=False):
    """Evaluate the original PET gate unless the measured FP32 layouts apply."""
    if (standard or type(projected) is not torch.Tensor or not projected.is_cuda
            or projected.dtype != torch.float32 or projected.ndim != 2
            or projected.shape[0] == 0 or projected.shape[1] not in (1024, 4096)
            or not projected.is_contiguous() or torch.is_autocast_enabled("cuda")):
        record("ffn_sigmoid_gate", "F", "native", "standard_or_runtime_guard", (projected,))
        return reference(projected, standard)
    if not routes_enabled() and ensure_c_pointwise_loaded():
        return torch.ops.e113_c_pointwise_exact.gate_autograd(projected)
    return _Gate.apply(projected)
