"""Double adjoint of a compact attention head with a broadcast key bias."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _softmax_vjp(gradient, probability):
    return probability * (gradient - tl.sum(gradient * probability, axis=1, keep_dims=True))


@triton.jit
def _compact_second(qkv, padding, bias, upstream, qkv_direction, key_direction, pad_direction,
                    row_ids, lengths, offsets, grad_qkv, grad_bias, grad_padding, grad_upstream, scratch,
                    BATCH, WIDTH: tl.constexpr, TILE: tl.constexpr, BROADCAST_BIAS: tl.constexpr,
                    STAGE: tl.constexpr):
    owner = tl.program_id(0)
    batch = tl.load(row_ids + owner // 8)
    head = owner % 8
    count = tl.load(lengths + batch)
    offset = tl.load(offsets + batch)
    token = tl.arange(0, TILE)
    feature = tl.arange(0, 32)
    real = token < count
    virtual = (token == count) & (count < WIDTH)
    qkv_index = (offset + token[:, None]) * 768 + head * 32 + feature[None, :]
    q = tl.load(qkv + qkv_index, real[:, None], other=0.0)
    k = tl.load(qkv + qkv_index + 256, real[:, None], other=0.0)
    v = tl.load(qkv + qkv_index + 512, real[:, None], other=0.0)
    a_q = tl.load(qkv_direction + qkv_index, real[:, None], other=0.0)
    a_k = tl.load(qkv_direction + qkv_index + 256, real[:, None], other=0.0)
    a_v = tl.load(qkv_direction + qkv_index + 512, real[:, None], other=0.0)
    pad_index = head * 32 + feature
    k = tl.where(virtual[:, None], tl.load(padding + 256 + pad_index)[None, :], k)
    v = tl.where(virtual[:, None], tl.load(padding + 512 + pad_index)[None, :], v)
    a_k = tl.where(virtual[:, None], tl.load(pad_direction + pad_index)[None, :], a_k)
    a_v = tl.where(virtual[:, None], tl.load(pad_direction + 256 + pad_index)[None, :], a_v)

    out_index = (offset + token[:, None]) * 256 + head * 32 + feature[None, :]
    u = tl.load(upstream + out_index, real[:, None], other=0.0)
    valid = real[:, None] & (real | virtual)[None, :]
    slot = ((batch * 8 + head) * WIDTH + token[:, None]) * WIDTH + token[None, :]
    scratch_stride = BATCH * 8 * WIDTH * WIDTH
    if STAGE < 2:
        a_bias = tl.load(key_direction + batch * WIDTH + token, real, other=0.0)
        raw = tl.dot(q, tl.trans(k), input_precision="ieee")
        if BROADCAST_BIAS:
            weights = tl.load(bias + batch * WIDTH + token, real | virtual, other=0.0)[None, :]
        else:
            bias_index = (batch * WIDTH + token[:, None]) * WIDTH + token[None, :]
            weights = tl.load(bias + bias_index, valid, other=0.0)
        repeat = libdevice.log(tl.maximum(WIDTH - count, 1).to(tl.float32))
        logits = raw * 0.17677669529663687 + (weights + tl.where(virtual[None, :], repeat, 0.0))
        scores = tl.where(valid, logits, -float("inf"))
        maximum = tl.where(real[:, None], tl.max(scores, axis=1, keep_dims=True), 0.0)
        exponent = libdevice.exp(scores - maximum)
        total = tl.where(real[:, None], tl.sum(exponent, axis=1, keep_dims=True), 1.0)
        p = tl.div_rn(exponent, total)
        dp = tl.dot(u, tl.trans(v), input_precision="ieee")
        ds = _softmax_vjp(dp, p) * 0.17677669529663687
        a_scores_q = tl.dot(a_q, tl.trans(k), input_precision="ieee")
        a_scores_k = tl.dot(q, tl.trans(a_k), input_precision="ieee")
        a_logits = (a_scores_q + a_scores_k) * 0.17677669529663687 + a_bias[None, :]
        ddp = _softmax_vjp(a_logits, p)
        direction_correction = tl.sum(p * dp, axis=1, keep_dims=True) * a_logits
        grad_correction = dp * tl.sum(p * a_logits, axis=1, keep_dims=True)
        ap = ((dp * a_logits - direction_correction) - grad_correction)
        ap += tl.dot(u, tl.trans(a_v), input_precision="ieee")
        d_logits = _softmax_vjp(ap, p)
        dds = d_logits * 0.17677669529663687
        grad_key = tl.where(real, tl.sum(d_logits, axis=0), 0.0)
        tl.store(grad_bias + (batch * 8 + head) * WIDTH + token, grad_key, token < WIDTH)
    else:
        p = tl.load(scratch + slot, valid, other=0.0)
        ds = tl.load(scratch + scratch_stride + slot, valid, other=0.0)
        ddp = tl.load(scratch + 2 * scratch_stride + slot, valid, other=0.0)
        dds = tl.load(scratch + 3 * scratch_stride + slot, valid, other=0.0)
    if STAGE == 1:
        tl.store(scratch + slot, p, valid)
        tl.store(scratch + scratch_stride + slot, ds, valid)
        tl.store(scratch + 2 * scratch_stride + slot, ddp, valid)
        tl.store(scratch + 3 * scratch_stride + slot, dds, valid)
    if STAGE == 0 or STAGE == 2:
        dq = (tl.dot(dds, k, input_precision="ieee")
              + tl.dot(ds, a_k, input_precision="ieee"))
        dk = (tl.dot(tl.trans(dds), q, input_precision="ieee")
              + tl.dot(tl.trans(ds), a_q, input_precision="ieee"))
        tl.store(grad_qkv + qkv_index, dq, real[:, None])
        tl.store(grad_qkv + qkv_index + 256, dk, real[:, None])
        pad_offset = (batch * 16 + head) * 32 + feature
        tl.store(grad_padding + pad_offset, tl.sum(tl.where(virtual[:, None], dk, 0.0), axis=0))
    if STAGE == 0 or STAGE == 3:
        dv = tl.dot(tl.trans(ddp), u, input_precision="ieee")
        du = (tl.dot(ddp, v, input_precision="ieee")
              + tl.dot(p, a_v, input_precision="ieee"))
        tl.store(grad_qkv + qkv_index + 512, dv, real[:, None])
        tl.store(grad_upstream + out_index, du, real[:, None])
        pad_offset = (batch * 16 + head) * 32 + feature
        tl.store(grad_padding + pad_offset + 256, tl.sum(tl.where(virtual[:, None], dv, 0.0), axis=0))


def second_vjp(qkv, bias, padding, upstream, qkv_direction, key_direction, pad_direction, groups,
               *, num_warps=4):
    count, offsets, launches = groups
    width = bias.shape[-1]
    dqkv = torch.empty_like(qkv)
    du = torch.empty_like(upstream)
    dbias = bias.new_zeros((len(count), 8, width))
    dpad = padding.new_empty((len(count), 2, 8, 32))
    scratch = (bias.new_empty((4, len(count), 8, width, width))
               if any(tile > 32 for tile, _ in launches) else qkv)
    for tile, rows in launches:
        warps = max(num_warps, 8) if tile >= 64 else num_warps
        for stage in ((1, 2, 3) if tile > 32 else (0,)):
            _compact_second[(len(rows) * 8,)](
                qkv, padding, bias, upstream, qkv_direction, key_direction, pad_direction,
                rows, count, offsets, dqkv, dbias, dpad, du, scratch, len(count), width, tile, bias.ndim == 2, stage,
                num_warps=warps, enable_fp_fusion=False,
            )
    return dqkv, dbias.sum(1), dpad.sum(0), du
