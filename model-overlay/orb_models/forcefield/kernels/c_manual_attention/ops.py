"""A staged strict-FP32 attention prototype with explicit double backward."""

from importlib.util import find_spec
from functools import partial
import math

import torch

from ..shape_routes import capture_site, enabled, record


_HAS_TRITON = find_spec("triton") is not None


def native_manual_attention(q, k, v, bias, temperature):
    logits = torch.matmul(q, k.transpose(-2, -1)) / (k.size(-1) ** 0.5 * temperature)
    return torch.matmul((logits + bias).softmax(-1), v)


def _native_probabilities(scores, bias, divisor):
    return (scores / divisor + bias).softmax(-1)


def _native_adjoint(grad, probabilities):
    return torch.ops.aten._softmax_backward_data(grad, probabilities, -1, probabilities.dtype)


def _eligible(scores, bias):
    if (type(scores) is not torch.Tensor or type(bias) is not torch.Tensor
            or scores.ndim != 4 or bias.ndim != 4 or scores.dtype != torch.float32
            or bias.dtype != scores.dtype or bias.device != scores.device
            or not scores.is_contiguous() or not bias.is_contiguous()
            or scores.is_neg() or bias.is_neg() or scores.is_conj() or bias.is_conj()):
        return False
    batch, heads, queries, width = scores.shape
    return (batch > 0 and heads == 8 and queries == width and 17 <= width <= 160
            and bias.shape[:2] == (batch, 1) and bias.shape[2] in (1, width)
            and bias.shape[3] == width and scores.numel() < 2**31)


@torch.library.custom_op("e113_kernels::c_weighted_softmax", mutates_args=())
def _probabilities(scores: torch.Tensor, bias: torch.Tensor, divisor: float) -> torch.Tensor:
    if _HAS_TRITON and scores.is_cuda and _eligible(scores, bias):
        from .triton_impl import launch_probabilities

        return launch_probabilities(scores, bias, 1.0 / divisor)
    return _native_probabilities(scores, bias, divisor)


@torch.library.custom_op("e113_kernels::c_weighted_softmax_adjoint", mutates_args=())
def _adjoint(grad: torch.Tensor, probabilities: torch.Tensor,
             divisor: float) -> tuple[torch.Tensor, torch.Tensor]:
    if (_HAS_TRITON and grad.is_cuda and grad.is_contiguous() and probabilities.is_contiguous()
            and grad.shape == probabilities.shape and grad.dtype == probabilities.dtype == torch.float32
            and not grad.is_neg() and not grad.is_conj() and 17 <= grad.shape[-1] <= 160
            and grad.numel() < 2**31):
        from .triton_impl import launch_adjoint

        return launch_adjoint(grad, probabilities, 1.0 / divisor)
    logits_grad = _native_adjoint(grad, probabilities)
    return logits_grad / divisor, logits_grad


@_probabilities.register_fake
def _fake_probabilities(scores, bias, divisor):
    return scores.new_empty(scores.shape)


@_adjoint.register_fake
def _fake_adjoint(grad, probabilities, divisor):
    return probabilities.new_empty(probabilities.shape), probabilities.new_empty(probabilities.shape)


def _setup_probabilities(ctx, inputs, output):
    _, bias, ctx.divisor = inputs
    ctx.bias_shape = bias.shape
    ctx.save_for_backward(output)
    ctx.set_materialize_grads(False)


def _probabilities_backward(ctx, grad):
    if grad is None:
        return None, None, None
    probabilities, = ctx.saved_tensors
    score_grad, logit_grad = _adjoint(grad, probabilities, ctx.divisor)
    bias_grad = logit_grad.sum_to_size(ctx.bias_shape) if ctx.needs_input_grad[1] else None
    return score_grad if ctx.needs_input_grad[0] else None, bias_grad, None


def _setup_adjoint(ctx, inputs, output):
    grad, probabilities, ctx.divisor = inputs
    ctx.save_for_backward(grad, probabilities)
    ctx.set_materialize_grads(False)


def _adjoint_backward(ctx, score_direction, logit_direction):
    if score_direction is None and logit_direction is None:
        return None, None, None
    grad, probabilities = ctx.saved_tensors
    if (_HAS_TRITON and grad.is_cuda and not torch.is_grad_enabled()
            and _eligible_second(grad, probabilities, score_direction, logit_direction)):
        from .triton_impl import launch_second

        grad_grad, grad_probability = launch_second(
            grad, probabilities, score_direction, logit_direction, 1.0 / ctx.divisor,
            need_grad=ctx.needs_input_grad[0], need_probability=ctx.needs_input_grad[1],
        )
        return grad_grad, grad_probability, None
    direction = score_direction / ctx.divisor if score_direction is not None else logit_direction
    if score_direction is not None and logit_direction is not None:
        direction = direction + logit_direction
    # Preserve both of ATen's original sum trees and the original subtraction order.
    grad_grad = _native_adjoint(direction, probabilities) if ctx.needs_input_grad[0] else None
    grad_probability = None
    if ctx.needs_input_grad[1]:
        correction_for_direction = (probabilities * grad).sum(-1, True) * direction
        correction_for_grad = grad * (probabilities * direction).sum(-1, True)
        grad_probability = (grad * direction - correction_for_direction) - correction_for_grad
    return grad_grad, grad_probability, None


def _eligible_second(grad, probabilities, score_direction, logit_direction):
    if (probabilities.ndim != 4 or probabilities.numel() >= 2**31
            or not grad.is_contiguous() or not probabilities.is_contiguous()
            or (score_direction is not None and not score_direction.is_contiguous())):
        return False
    for tensor in (grad, score_direction, logit_direction):
        if tensor is None:
            continue
        if (type(tensor) is not torch.Tensor or tensor.is_neg() or tensor.is_conj()
                or tensor.layout != torch.strided or tensor.device != probabilities.device
                or tensor.dtype != probabilities.dtype or tensor.shape != probabilities.shape
                or min(tensor.stride()) < 0 or max(tensor.stride()) >= 2**31
                or sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) >= 2**31):
            return False
    return True


_probabilities.register_autograd(_probabilities_backward, setup_context=_setup_probabilities)
_adjoint.register_autograd(_adjoint_backward, setup_context=_setup_adjoint)


@torch.library.custom_op("e113_kernels::c_attention_qkv_pack", mutates_args=())
def _pack_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    batch, heads, width, depth = q.shape
    expected_stride = (3 * width * heads * depth, depth, 3 * heads * depth, 1)
    if (_HAS_TRITON and q.is_cuda and (heads, depth) == (8, 32)
            and q.numel() < 2**31 // 3 and all(x.stride() == expected_stride and not x.is_conj()
                                             and not x.is_neg() for x in (q, k, v))):
        from .triton_impl import launch_qkv

        record("c_attention_qkv_pack", "F", "custom_kernel", "pack_interleaved_qkv", (q, k, v))
        return launch_qkv(q, k, v)
    record("c_attention_qkv_pack", "F", "native", "stack_layout_guard", (q, k, v))
    return torch.stack((q, k, v))


@_pack_qkv.register_fake
def _fake_pack_qkv(q, k, v):
    return q.new_empty((3, *q.shape))


def _setup_qkv_site(ctx, inputs, output):
    ctx.audit_site = capture_site()


def _record_pack_second(grad_inputs, grad_outputs, *, site):
    record("c_attention_qkv_pack", "B2", "native", "unbind_adjoint",
           (*grad_inputs, *grad_outputs), site=site)


def _qkv_backward(ctx, packed_grad):
    if packed_grad is None:
        return None, None, None
    site = ctx.audit_site
    record("c_attention_qkv_pack", "B1", "native", "unbind_views", (packed_grad,),
           context=(torch.is_grad_enabled(),), site=site)
    views = packed_grad.unbind(0)
    if enabled() and views[0].grad_fn is not None:
        views[0].grad_fn.register_hook(partial(_record_pack_second, site=site))
    return views


_pack_qkv.register_autograd(_qkv_backward, setup_context=_setup_qkv_site)


def weighted_softmax(scores, bias, divisor):
    """Combine the score affine transform and row softmax on qualified tensors."""
    if (type(divisor) in (int, float) and divisor > 0 and math.isfinite(divisor)
            and _eligible(scores, bias)
            and (not scores.is_cuda or not torch.is_autocast_enabled("cuda"))):
        return _probabilities(scores, bias, float(divisor))
    return _native_probabilities(scores, bias, divisor)


def c_manual_attention(q, k, v, bias, temperature, *, compact_qkv=False):
    """Use native FP32 matmuls and the fused probability path in the C recipe."""
    divisor = k.size(-1) ** 0.5 * temperature
    if not compact_qkv:
        scores = torch.matmul(q, k.transpose(-2, -1))
        return torch.matmul(weighted_softmax(scores, bias, divisor), v)
    if not (all(type(x) is torch.Tensor and x.layout == torch.strided for x in (q, k, v))
            and q.ndim == 4 and q.shape == k.shape == v.shape
            and q.dtype == k.dtype == v.dtype == torch.float32 and q.device == k.device == v.device):
        return native_manual_attention(q, k, v, bias, temperature)
    batch, heads, width, _ = q.shape
    q, k, v = _pack_qkv(q, k, v).flatten(1, 2).unbind(0)
    scores = torch.bmm(q, k.transpose(-2, -1)).reshape(batch, heads, width, width)
    probabilities = weighted_softmax(scores, bias, divisor)
    return torch.bmm(probabilities.flatten(0, 1), v).unflatten(0, (batch, heads))
