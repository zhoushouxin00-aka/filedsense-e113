"""Fused historical PET sigmoid gate with explicit first and second VJPs."""

import torch
from torch.nn import functional as F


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
        from .ffn_gate.triton_kernel import first_backward

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(projected, upstream)
        return first_backward(projected, upstream)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return None, None
        projected, upstream = ctx.saved_tensors
        if torch.is_grad_enabled() or direction.layout != torch.strided:
            return _native_double_backward(projected, upstream, direction)
        from .ffn_gate.triton_kernel import second_backward

        return second_backward(projected, upstream, direction)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected):
        from .ffn_gate.triton_kernel import forward

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(projected)
        return forward(projected)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None
        projected, = ctx.saved_tensors
        if upstream.layout != torch.strided:
            return _reference_backward(projected, upstream)
        return _GateBackward.apply(projected, upstream)


def ffn_gate(projected, standard=False):
    """Evaluate the original PET gate unless the measured FP32 layouts apply."""
    if (standard or type(projected) is not torch.Tensor or not projected.is_cuda
            or projected.dtype != torch.float32 or projected.ndim != 2
            or projected.shape[0] == 0 or projected.shape[1] not in (1024, 4096)
            or not projected.is_contiguous() or torch.is_autocast_enabled("cuda")):
        return reference(projected, standard)
    return _Gate.apply(projected)
