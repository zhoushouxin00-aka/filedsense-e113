"""Shared FP32 PyTorch autograd entry for compact width-32 attention."""

from importlib.util import find_spec

import torch
from torch.nn.functional import scaled_dot_product_attention

from ..shape_routes import record

_HAS_TRITON = find_spec("triton") is not None


def native_compact_attention(qkv, key_bias, padding, lengths, *, efficient=False):
    rows, width = key_bias.shape
    real = torch.arange(width, device=lengths.device)[None, :] < lengths[:, None]
    positions = torch.nonzero(real.flatten(), as_tuple=False).flatten()
    padding_qkv = torch.cat((torch.zeros_like(padding[:1]), padding))
    dense = padding_qkv.expand(rows * width, -1, -1, -1).index_copy(0, positions, qkv)
    q, k, v = dense.reshape(rows, width, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind()
    # Padded weights come from the fixed epsilon floor and have no key-bias gradient.
    key_bias = torch.where(real, key_bias, key_bias.detach())
    key_bias = key_bias[:, None, None, :]
    if efficient:
        result = scaled_dot_product_attention(q, k, v, attn_mask=key_bias, scale=1.0 / (32**0.5))
    else:
        p = ((q @ k.transpose(-1, -2)) / (32**0.5) + key_bias).softmax(-1)
        result = p @ v
    return result.permute(0, 2, 1, 3)[real]


def _padding_qkv(padding):
    return torch.cat((torch.zeros_like(padding[:1]), padding))


def _groups(lengths, offsets, row_ids, width):
    return lengths, offsets, ((width, row_ids),)


class _FirstAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, bias, padding, upstream, lengths, offsets, row_ids):
        from .triton_backward import first_vjp

        ctx.set_materialize_grads(False)
        ctx.save_for_backward(qkv, bias, padding, upstream, lengths, offsets, row_ids)
        return first_vjp(qkv, bias, _padding_qkv(padding), upstream.contiguous(),
                         _groups(lengths, offsets, row_ids, bias.shape[-1]), key_bias_only=True)

    @staticmethod
    def backward(ctx, qkv_direction, bias_direction, pad_direction):
        if all(direction is None for direction in (qkv_direction, bias_direction, pad_direction)):
            return (None,) * 7
        qkv, bias, padding, upstream, lengths, offsets, row_ids = ctx.saved_tensors
        directions = tuple(torch.zeros_like(value) if direction is None else direction.contiguous()
                           for value, direction in zip((qkv, bias, padding),
                                                       (qkv_direction, bias_direction, pad_direction), strict=True))
        if torch.is_grad_enabled():
            leaves = tuple(value if value.requires_grad else value.detach().requires_grad_()
                           for value in (qkv, bias, padding, upstream))
            result = native_compact_attention(*leaves[:3], lengths)
            first = torch.autograd.grad(result, leaves[:3], leaves[3], create_graph=True)
            gradients = torch.autograd.grad(first, leaves, directions, create_graph=True, allow_unused=True)
        else:
            from .triton_double_backward import second_vjp

            gradients = second_vjp(qkv, bias, _padding_qkv(padding), upstream.contiguous(), *directions,
                                   _groups(lengths, offsets, row_ids, bias.shape[-1]))
        return (*gradients, None, None, None)


class _CompactAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, bias, padding, lengths, offsets, row_ids, efficient):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(qkv, bias, padding, lengths, offsets, row_ids)
        if efficient:
            return native_compact_attention(qkv, bias, padding, lengths, efficient=True)
        from .triton_forward import forward

        return forward(qkv, bias, _padding_qkv(padding), _groups(lengths, offsets, row_ids, bias.shape[-1]))

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return (None,) * 7
        qkv, bias, padding, lengths, offsets, row_ids = ctx.saved_tensors
        dqkv, dbias, dpad = _FirstAdjoint.apply(qkv, bias, padding, upstream, lengths, offsets, row_ids)
        return dqkv, dbias, dpad, None, None, None, None


def compact_attention(qkv, bias, padding, lengths, offsets, row_ids, *, verified=False, efficient=False):
    """Use the CUDA path when the caller verifies the live prefix and row plan."""
    if (_HAS_TRITON and verified and qkv.is_cuda and not torch.is_autocast_enabled("cuda")
            and qkv.shape[1:] == (3, 8, 32) and padding.shape == (2, 8, 32)
            and bias.ndim == 2 and bias.shape[0] == len(lengths) and bias.shape[1] in (32, 64)
            and len(lengths) > 0 and qkv.numel() < 2**31
            and all(tensor.device == qkv.device and tensor.dtype == torch.float32 and tensor.is_contiguous()
                    for tensor in (qkv, bias, padding))
            and all(tensor.device == qkv.device and tensor.dtype == torch.int32 and tensor.is_contiguous()
                    and tensor.shape == lengths.shape for tensor in (lengths, offsets, row_ids))):
        return _CompactAttention.apply(qkv, bias, padding, lengths, offsets, row_ids, efficient)
    return native_compact_attention(qkv, bias, padding, lengths, efficient=efficient)


def _dense_sdpa(qkv, bias):
    rows, width = bias.shape
    q, k, v = qkv.view(rows, width, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind()
    return scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None, None, :],
                                       scale=1.0 / 32**0.5).transpose(1, 2)


class _DenseSdpaCompactAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, bias, padding, live, lengths, offsets, row_ids, optimized):
        ctx.set_materialize_grads(False)
        ctx.optimized = optimized
        width = bias.size(-1)
        if (width > 64 or optimized and width == 64) and torch.backends.cuda.mem_efficient_sdp_enabled():
            from .triton_dense_sdpa_adjoint import native_forward_with_state

            record("nc_dense_attention", "F", "native", "efficient_sdpa_with_state", (qkv, bias))
            output, normalizer = native_forward_with_state(qkv, bias)
            ctx.save_for_backward(qkv, bias, padding, live, lengths, offsets, row_ids, output, normalizer)
            return output
        ctx.save_for_backward(qkv, bias, padding, live, lengths, offsets, row_ids)
        record("nc_dense_attention", "F", "native", "dense_sdpa", (qkv, bias))
        return _dense_sdpa(qkv, bias)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return (None,) * 8
        qkv, bias, padding, live, lengths, offsets, row_ids, *state = ctx.saved_tensors
        operands = (qkv, bias, padding, upstream, lengths)
        if torch.is_grad_enabled():
            compact = qkv.index_select(0, live)
            selected = upstream.reshape(-1, 8, 32).index_select(0, live)
            if bias.size(-1) <= 64:
                record("nc_dense_attention", "B1", "custom_kernel", "compact_autograd_vjp", operands)
                dq, db, dp = _FirstAdjoint.apply(compact, bias, padding, selected, lengths, offsets, row_ids)
            else:
                record("nc_dense_attention", "B1", "native", "compact_higher_ad_eager", operands)
                operands = tuple(t if t.requires_grad else t.detach().requires_grad_()
                                 for t in (compact, bias, padding))
                result = native_compact_attention(*operands, lengths)
                dq, db, dp = torch.autograd.grad(result, operands, selected, create_graph=True)
            dq = torch.zeros_like(qkv).index_copy_(0, live, dq)
        elif bias.size(-1) > 64:
            from .triton_dense_sdpa_adjoint import wide_first_vjp

            record("nc_dense_attention", "B1", "custom_kernel", "wide_sdpa_vjp", operands)
            dq, db, dp = wide_first_vjp(qkv, bias, padding, upstream, lengths, state=state,
                                        needs_bias=ctx.needs_input_grad[1], needs_pad=ctx.needs_input_grad[2])
        elif ctx.optimized:
            from .triton_dense_sdpa_adjoint import first_vjp

            record("nc_dense_attention", "B1", "custom_kernel", "sdpa_vjp_with_state", operands)
            dq, db, dp = first_vjp(qkv, bias, padding, upstream, lengths,
                                   state=state or None, warps=4,
                                   needs_bias=ctx.needs_input_grad[1], needs_pad=ctx.needs_input_grad[2])
        else:
            from .triton_backward import first_vjp

            record("nc_dense_attention", "B1", "custom_kernel", "dense_replay_vjp", operands)
            dq, db, dp = first_vjp(qkv, bias, padding, upstream.contiguous(),
                                   _groups(lengths, offsets, row_ids, bias.shape[-1]),
                                   key_bias_only=True, dense=True)
        return dq, db, dp, None, None, None, None, None


def dense_sdpa_compact_adjoint(qkv, bias, padding, live, lengths, offsets, row_ids, *, optimized=False):
    """For verified prefix buckets whose consumers only read live output rows.

    The caller supplies the shared projection bias for padded K/V. The dense
    projection's padding therefore contributes to that bias alone, rather than
    to the gradient of the dense QKV input.
    """
    return _DenseSdpaCompactAdjoint.apply(qkv, bias, padding, live, lengths, offsets, row_ids, optimized)
