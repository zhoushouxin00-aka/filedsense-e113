"""Compute one strict-FP32 attention head in a single CUDA tile."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .triton_impl import _warp_max, _warp_sum


@triton.jit(do_not_specialize=("width",))
def _forward_head(q, k, v, bias, output, probabilities, packed_q, packed_kt, packed_v,
                  width, TILE: tl.constexpr, SAVE_OPERANDS: tl.constexpr):
    batch_head = tl.program_id(0)
    batch, head = batch_head // 8, batch_head % 8
    token = tl.arange(0, TILE)
    channel = tl.arange(0, 32)
    valid_token = token < width
    qkv_offset = ((batch * width + token[:, None]) * 24 + head) * 32 + channel[None, :]
    q_tile = tl.load(q + qkv_offset, valid_token[:, None], other=0.0)
    k_tile = tl.load(k + qkv_offset, valid_token[:, None], other=0.0)
    v_tile = tl.load(v + qkv_offset, valid_token[:, None], other=0.0)
    output_offset = (batch_head * width + token[:, None]) * 32 + channel[None, :]
    if SAVE_OPERANDS:
        tl.store(packed_q + output_offset, q_tile, valid_token[:, None])
        tl.store(packed_v + output_offset, v_tile, valid_token[:, None])
        key_offset = (batch_head * 32 + channel[:, None]) * width + token[None, :]
        tl.store(packed_kt + key_offset, tl.trans(k_tile), valid_token[None, :])
    scores = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee", out_dtype=tl.float32)
    valid = valid_token[:, None] & valid_token[None, :]
    bias_offset = (batch * width + token[:, None]) * width + token[None, :]
    mask = tl.load(bias + bias_offset, valid, other=0.0)
    logits = tl.where(valid, scores * 0.17677669529663687 + mask, -float("inf"))
    if TILE == 32:
        maximum = _warp_max(logits, channel, token)
        exponent = libdevice.exp(logits - maximum)
        total = _warp_sum(exponent, channel, token)
        p = tl.div_rn(exponent, total)
    else:
        lo, hi = tl.split(tl.permute(tl.reshape(logits, (TILE, 2, 32)), (0, 2, 1)))
        maximum = _warp_max(tl.where(lo > hi, lo, hi), channel, token)
        exponent_lo = libdevice.exp(lo - maximum)
        exponent_hi = libdevice.exp(hi - maximum)
        total = _warp_sum(exponent_lo + exponent_hi, channel, token)
        p = tl.reshape(tl.permute(tl.join(tl.div_rn(exponent_lo, total),
                                          tl.div_rn(exponent_hi, total)), (0, 2, 1)), (TILE, TILE))
    p = tl.where(valid, p, 0.0)
    out = tl.dot(p, v_tile, input_precision="ieee", out_dtype=tl.float32)
    tl.store(probabilities + (batch_head * width + token[:, None]) * width + token[None, :], p, valid)
    tl.store(output + output_offset, out, valid_token[:, None])


def eligible(q, k, v, bias, temperature):
    batch, heads, width, depth = q.shape
    native_strides = (3 * width * 8 * 32, 32, 3 * 8 * 32, 1)
    return (temperature == 1.0 and (heads, depth) == (8, 32) and 17 <= width <= 64
            and all(x.is_cuda and x.dtype == torch.float32 and x.device == q.device for x in (q, k, v, bias))
            and all(x.shape == q.shape and x.stride() == native_strides for x in (k, v))
            and q.stride() == native_strides and bias.shape == (batch, 1, width, width) and bias.is_contiguous()
            and q.numel() < 2**31 // 3 and not torch.backends.cuda.matmul.allow_tf32)


def launch_forward(q, k, v, bias, temperature=1.0, *, num_warps=4, save_operands=False):
    """Return both the value result and saved probabilities for a named GPU probe."""
    if not eligible(q, k, v, bias, temperature):
        raise ValueError("The strict SIMT probe requires actual C attention shapes with 17 <= W <= 64")
    batch, heads, width, depth = q.shape
    output = q.new_empty((batch, heads, width, depth))
    probability = q.new_empty((batch, heads, width, width))
    packed = ((q.new_empty(q.shape), q.new_empty((batch, heads, depth, width)), v.new_empty(v.shape))
              if save_operands else (output, output, output))
    _forward_head[(batch * heads,)](
        q, k, v, bias, output, probability, *packed, width, triton.next_power_of_2(width), save_operands,
        num_warps=num_warps, enable_fp_fusion=False,
    )
    if save_operands:
        return output, probability, *packed
    return output, probability
