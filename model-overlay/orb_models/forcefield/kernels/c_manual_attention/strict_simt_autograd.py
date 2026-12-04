"""Differentiable dense SIMT forward with the native FP32 adjoint operations."""

import torch

from .ops import _HAS_TRITON, native_manual_attention


def _native_forward(q, k, v, bias, temperature):
    divisor = k.shape[-1] ** 0.5 * temperature
    probabilities = ((q @ k.transpose(-2, -1)) / divisor + bias).softmax(-1)
    return probabilities @ v, probabilities


@torch.library.custom_op("e113_kernels::c_strict_simt_attention", mutates_args=())
def _fused_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
                   temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_TRITON and q.is_cuda:
        from .strict_simt_forward import eligible, launch_forward

        if eligible(q, k, v, bias, temperature):
            return launch_forward(q, k, v, bias, temperature)
    return _native_forward(q, k, v, bias, temperature)


@_fused_forward.register_fake
def _fake_forward(q, k, v, bias, temperature):
    batch, heads, tokens, _ = q.shape
    return q.new_empty((*q.shape[:-1], v.shape[-1])), q.new_empty((batch, heads, tokens, k.shape[-2]))


def _setup_forward(ctx, inputs, output):
    q, k, v, bias, temperature = inputs
    ctx.save_for_backward(q, k, v, output[1])
    ctx.operands_packed = False
    ctx.bias_shape = bias.shape
    ctx.divisor = k.shape[-1] ** 0.5 * temperature
    ctx.set_materialize_grads(False)


def _native_bmm_adjoint(ctx, output_grad, saved_probability_grad):
    if output_grad is None and saved_probability_grad is None:
        return (None,) * 5
    q, k, v, probability = ctx.saved_tensors
    # Keep the flattened operands and transposes seen by the corresponding ATen bmm.
    # These views must be made under grad mode when C records the first adjoint.
    needs_q, needs_k, needs_v, needs_bias = ctx.needs_input_grad[:4]
    grad_v = None
    grad_probability = saved_probability_grad
    if output_grad is not None:
        flat_output_grad = output_grad.flatten(0, 1)
        if needs_v:
            grad_v = torch.bmm(probability.flatten(0, 1).transpose(1, 2), flat_output_grad).reshape(v.shape)
        if needs_q or needs_k or needs_bias:
            flat_value = v.flatten(0, 1)
            from_value_product = torch.bmm(flat_output_grad, flat_value.transpose(1, 2)).reshape(probability.shape)
            grad_probability = (from_value_product if grad_probability is None
                                else grad_probability + from_value_product)
    if grad_probability is None or not (needs_q or needs_k or needs_bias):
        return None, None, grad_v, None, None

    grad_logits = torch.ops.aten._softmax_backward_data(grad_probability, probability, -1, probability.dtype)
    grad_bias = grad_logits.sum_to_size(ctx.bias_shape) if needs_bias else None
    grad_q = grad_k = None
    if needs_q or needs_k:
        grad_scores = (grad_logits / ctx.divisor).flatten(0, 1)
        kt = k if ctx.operands_packed else k.transpose(-2, -1)
        if needs_q:
            flat_kt = kt.flatten(0, 1)
            grad_q = torch.bmm(grad_scores, flat_kt.transpose(1, 2)).reshape(q.shape)
        if needs_k:
            flat_q = q.flatten(0, 1)
            grad_kt = torch.bmm(flat_q.transpose(1, 2), grad_scores)
            grad_k = grad_kt.reshape(kt.shape).transpose(-2, -1)
    return grad_q, grad_k, grad_v, grad_bias, None


_fused_forward.register_autograd(_native_bmm_adjoint, setup_context=_setup_forward)


@torch.library.custom_op("e113_kernels::c_strict_simt_attention_saved", mutates_args=())
def _saved_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor,
                   temperature: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if _HAS_TRITON and q.is_cuda:
        from .strict_simt_forward import eligible, launch_forward

        if eligible(q, k, v, bias, temperature):
            return launch_forward(q, k, v, bias, temperature, save_operands=True)
    output, probability = _native_forward(q, k, v, bias, temperature)
    kt = k.transpose(-2, -1)
    copies = [x.clone(memory_format=torch.contiguous_format) for x in (q, kt, v)]
    return output, probability, *copies


@_saved_forward.register_fake
def _fake_saved_forward(q, k, v, bias, temperature):
    output, probability = _fake_forward(q, k, v, bias, temperature)
    return output, probability, q.new_empty(q.shape), k.new_empty(k.transpose(-2, -1).shape), v.new_empty(v.shape)


def _setup_saved(ctx, inputs, output):
    _, k, _, bias, temperature = inputs
    _, probability, packed_q, packed_kt, packed_v = output
    ctx.save_for_backward(packed_q, packed_kt, packed_v, probability)
    ctx.operands_packed = True
    ctx.bias_shape = bias.shape
    ctx.divisor = k.shape[-1] ** 0.5 * temperature
    ctx.set_materialize_grads(False)


def _add_if_present(first, second):
    if first is None:
        return second
    return first if second is None else first + second


def _saved_backward(ctx, output_grad, probability_grad, q_grad, kt_grad, v_grad):
    from_q, from_k, from_v, from_bias, _ = _native_bmm_adjoint(ctx, output_grad, probability_grad)
    k_grad = kt_grad.transpose(-2, -1) if kt_grad is not None else None
    return (_add_if_present(from_q, q_grad), _add_if_present(from_k, k_grad),
            _add_if_present(from_v, v_grad), from_bias, None)


_saved_forward.register_autograd(_saved_backward, setup_context=_setup_saved)


def experimental_attention(q, k, v, bias, temperature):
    """Run the registered map so the saved probability retains its gradient edge."""
    return _fused_forward(q, k, v, bias, temperature)[0]


def experimental_saved_attention(q, k, v, bias, temperature):
    """Reuse the native matmul operand layouts without copying them during A1."""
    return _saved_forward(q, k, v, bias, temperature)[0]


def _use_simt(q, k, v, bias, temperature):
    if (_HAS_TRITON and all(type(x) is torch.Tensor and x.ndim == 4 and x.layout == torch.strided
                            and not x.is_neg() and not x.is_conj() for x in (q, k, v, bias))
            and q.is_cuda and not torch.is_autocast_enabled("cuda") and q.shape[0] >= 90):
        from .strict_simt_forward import eligible

        return eligible(q, k, v, bias, temperature)
    return False


def manual_fused_attention(q, k, v, bias, temperature):
    """Model entry for fused forward and separately native A1 and A2 mathematics."""
    if _use_simt(q, k, v, bias, temperature):
        return experimental_attention(q, k, v, bias, temperature)
    return native_manual_attention(q, k, v, bias, temperature)


def manual_fused_saved_attention(q, k, v, bias, temperature):
    """Fused forward that retains original native-QKV layouts for the adjoints."""
    if _use_simt(q, k, v, bias, temperature):
        return experimental_saved_attention(q, k, v, bias, temperature)
    return native_manual_attention(q, k, v, bias, temperature)
