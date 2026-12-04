"""Experimental joint A1 with an explicit native-operation A2 reference."""

import torch

from .ops import _HAS_TRITON, native_manual_attention
from .strict_simt_autograd import _add_if_present, _native_bmm_adjoint, _native_forward, _setup_forward, _use_simt


def _bmm(left, right):
    result = torch.bmm(left.flatten(0, 1), right.flatten(0, 1))
    return result.unflatten(0, left.shape[:2])


def _softmax_adjoint(grad, probability):
    return torch.ops.aten._softmax_backward_data(grad, probability, -1, probability.dtype)


def _native_first(g, q, k, v, p):
    grad_p = _bmm(g, v.transpose(-2, -1))
    grad_logits = _softmax_adjoint(grad_p, p)
    grad_scores = grad_logits / (32**0.5)
    grad_q = _bmm(grad_scores, k)
    grad_kt = _bmm(q.transpose(-2, -1), grad_scores)
    grad_v = _bmm(p.transpose(-2, -1), g)
    return grad_q, grad_kt, grad_v, grad_logits, grad_p, grad_scores


def _first_eligible(g, q, k, v, p):
    if not (_HAS_TRITON and q.is_cuda and q.ndim == 4 and q.shape == k.shape == v.shape == g.shape
            and p.is_contiguous() and all(type(x) is torch.Tensor and x.dtype == torch.float32
                                         and x.device == q.device and not x.is_neg() and not x.is_conj()
                                         for x in (g, q, k, v, p))):
        return False
    batch, heads, width, depth = q.shape
    stride = (3 * width * 8 * 32, 32, 3 * 8 * 32, 1)
    return ((heads, depth) == (8, 32) and 17 <= width <= 64
            and q.numel() < 2**31 // 3 and p.numel() < 2**31
            and p.shape == (batch, heads, width, width) and all(x.stride() == stride for x in (q, k, v))
            and all(0 <= s < 2**31 for s in g.stride())
            and sum((size - 1) * s for size, s in zip(g.shape, g.stride())) < 2**31)


@torch.library.custom_op("e113_kernels::c_strict_simt_first_adjoint", mutates_args=())
def _first(g: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p: torch.Tensor,
           fma: bool, grouped_second: bool
           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _first_eligible(g, q, k, v, p):
        from .strict_simt_adjoint import launch_first

        return launch_first(g, q, k, v, p, fma=fma)
    return _native_first(g, q, k, v, p)


@_first.register_fake
def _fake_first(g, q, k, v, p, fma, grouped_second):
    return (q.new_empty(q.shape), k.new_empty(k.transpose(-2, -1).shape), v.new_empty(v.shape),
            p.new_empty(p.shape), p.new_empty(p.shape), p.new_empty(p.shape))


def _setup_first(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5], output[4], output[5])
    ctx.fma, ctx.grouped_second = inputs[5:]
    ctx.set_materialize_grads(False)


def _second(ctx, dir_q, dir_kt, dir_v, dir_logits, dir_prob, dir_scores):
    g, q, k, v, p, grad_p, grad_scores = ctx.saved_tensors
    if (ctx.grouped_second and not torch.is_grad_enabled()
            and dir_prob is None and dir_scores is None and _first_eligible(g, q, k, v, p)
            and grad_p.is_contiguous() and grad_scores.is_contiguous()
            and _valid_directions(q, k, v, p, dir_q, dir_kt, dir_v, dir_logits)):
        from .strict_simt_second import launch_second

        result = launch_second(g, q, k, v, p, grad_p, grad_scores, dir_q, dir_kt, dir_v, dir_logits, fma=ctx.fma)
        requested = tuple(value if needed else None for value, needed in zip(result, ctx.needs_input_grad[:5]))
        return *requested, None, None
    grad_q = grad_k = grad_v = grad_g = grad_p_input = None
    if dir_q is not None:
        dir_scores = _add_if_present(dir_scores, _bmm(dir_q, k.transpose(-2, -1)))
        if ctx.needs_input_grad[2]:
            grad_k = _bmm(dir_q.transpose(-2, -1), grad_scores).transpose(-2, -1)
    if dir_kt is not None:
        dir_scores = _add_if_present(dir_scores, _bmm(q, dir_kt))
        if ctx.needs_input_grad[1]:
            grad_q = _bmm(grad_scores, dir_kt.transpose(-2, -1))
    if dir_scores is not None:
        dir_logits = _add_if_present(dir_logits, dir_scores / (32**0.5))
    if dir_logits is not None:
        dir_prob = _add_if_present(dir_prob, _softmax_adjoint(dir_logits, p))
        if ctx.needs_input_grad[4]:
            correction_dir = (p * grad_p).sum(-1, True) * dir_logits
            correction_grad = grad_p * (p * dir_logits).sum(-1, True)
            grad_p_input = (grad_p * dir_logits - correction_dir) - correction_grad
    if dir_prob is not None:
        if ctx.needs_input_grad[0]:
            grad_g = _bmm(dir_prob, v)
        if ctx.needs_input_grad[3]:
            grad_v = _bmm(g.transpose(-2, -1), dir_prob).transpose(-2, -1)
    if dir_v is not None:
        if ctx.needs_input_grad[0]:
            grad_g = _add_if_present(grad_g, _bmm(p, dir_v))
        if ctx.needs_input_grad[4]:
            grad_p_input = _add_if_present(grad_p_input, _bmm(g, dir_v.transpose(-2, -1)))
    return grad_g, grad_q, grad_k, grad_v, grad_p_input, None, None


def _valid_directions(q, k, v, p, dir_q, dir_kt, dir_v, dir_logits):
    if any(x is None for x in (dir_q, dir_kt, dir_v, dir_logits)):
        return False
    candidates = ((q, dir_q), (k.transpose(-2, -1), dir_kt), (v, dir_v), (p, dir_logits))
    for value, direction in candidates:
        if (type(direction) is not torch.Tensor or direction.device != value.device
                or direction.dtype != value.dtype or direction.shape != value.shape
                or direction.is_neg() or direction.is_conj() or direction.layout != torch.strided
                or not all(0 <= stride < 2**31 for stride in direction.stride())
                or sum((size - 1) * stride for size, stride in zip(direction.shape, direction.stride())) >= 2**31):
            return False
    return True


_first.register_autograd(_second, setup_context=_setup_first)


@torch.library.custom_op("e113_kernels::c_strict_simt_joint", mutates_args=())
def _joint(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
           temperature: float, fma: bool, grouped_second: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_TRITON and q.is_cuda:
        from .strict_simt_forward import eligible, launch_forward

        if eligible(q, k, v, bias, temperature):
            return launch_forward(q, k, v, bias, temperature)
    return _native_forward(q, k, v, bias, temperature)


@_joint.register_fake
def _fake_joint(q, k, v, bias, temperature, fma, grouped_second):
    return q.new_empty(q.shape), q.new_empty((*q.shape[:3], k.shape[2]))


def _setup_joint(ctx, inputs, output):
    _setup_forward(ctx, inputs[:5], output)
    ctx.fma, ctx.grouped_second = inputs[5:]


def _joint_backward(ctx, grad_output, grad_prob):
    if grad_output is None or grad_prob is not None or ctx.divisor != 32**0.5:
        return (*_native_bmm_adjoint(ctx, grad_output, grad_prob), None, None)
    q, k, v, probability = ctx.saved_tensors
    grad_q, grad_kt, grad_v, grad_logits, _, _ = _first(
        grad_output, q, k, v, probability, ctx.fma, ctx.grouped_second,
    )
    bias_grad = grad_logits.sum_to_size(ctx.bias_shape) if ctx.needs_input_grad[3] else None
    return grad_q, grad_kt.transpose(-2, -1), grad_v, bias_grad, None, None, None


_joint.register_autograd(_joint_backward, setup_context=_setup_joint)


def joint_attention(q, k, v, bias, temperature, *, fma=True, grouped_second=False):
    """Test F and all first and second derivative paths together."""
    return _joint(q, k, v, bias, temperature, fma, grouped_second)[0]


def manual_fused_deep_attention(q, k, v, bias, temperature, *, native_fallback=native_manual_attention):
    """Experimental F, A1 and grouped A2 entry for the verified medium widths."""
    if _use_simt(q, k, v, bias, temperature) and q.shape[2] in (62, 63, 64):
        return joint_attention(q, k, v, bias, temperature, grouped_second=True)
    return native_fallback(q, k, v, bias, temperature)
