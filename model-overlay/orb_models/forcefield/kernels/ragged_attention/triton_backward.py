"""First adjoint prototype for compact conservative attention heads."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _compact_first(qkv, padding, bias, upstream, row_ids, lengths, offsets,
                   grad_qkv, grad_bias, grad_padding,
                   WIDTH: tl.constexpr, TILE: tl.constexpr, KEY_BIAS_ONLY: tl.constexpr,
                   BROADCAST_BIAS: tl.constexpr, DENSE_ROWS: tl.constexpr,
                   PAD_STRIDE: tl.constexpr):
    owner = tl.program_id(0)
    batch = tl.load(row_ids + owner // 8)
    head = owner % 8
    count = tl.load(lengths + batch)
    if DENSE_ROWS:
        offset = batch * WIDTH
    else:
        offset = tl.load(offsets + batch)
    token = tl.arange(0, TILE)
    feature = tl.arange(0, 32)
    real = token < count
    extra_key = (token == count) & (count < WIDTH)
    qkv_index = (offset + token[:, None]) * 768 + head * 32 + feature[None, :]
    q = tl.load(qkv + qkv_index, real[:, None], other=0.0)
    k = tl.load(qkv + qkv_index + 256, real[:, None], other=0.0)
    v = tl.load(qkv + qkv_index + 512, real[:, None], other=0.0)
    pad_k = tl.load(padding + PAD_STRIDE + head * 32 + feature)
    pad_v = tl.load(padding + PAD_STRIDE + 256 + head * 32 + feature)
    k = tl.where(extra_key[:, None], pad_k[None, :], k)
    v = tl.where(extra_key[:, None], pad_v[None, :], v)
    out_index = (offset + token[:, None]) * 256 + head * 32 + feature[None, :]
    dpv = tl.load(upstream + out_index, real[:, None], other=0.0)

    raw = tl.dot(q, tl.trans(k), input_precision="ieee")
    valid = real[:, None] & (real | extra_key)[None, :]
    if BROADCAST_BIAS:
        weights = tl.load(bias + batch * WIDTH + token, real | extra_key, other=0.0)[None, :]
    else:
        bias_index = (batch * WIDTH + token[:, None]) * WIDTH + token[None, :]
        weights = tl.load(bias + bias_index, valid, other=0.0)
    repeat = libdevice.log(tl.maximum(WIDTH - count, 1).to(tl.float32))
    logits = raw * 0.17677669529663687 + (weights + tl.where(extra_key[None, :], repeat, 0.0))
    masked = tl.where(valid, logits, -float("inf"))
    maximum = tl.where(real[:, None], tl.max(masked, axis=1, keep_dims=True), 0.0)
    exponent = libdevice.exp(masked - maximum)
    total = tl.where(real[:, None], tl.sum(exponent, axis=1, keep_dims=True), 1.0)
    p = tl.div_rn(exponent, total)

    dp = tl.dot(dpv, tl.trans(v), input_precision="ieee")
    d_logits = p * (dp - tl.sum(dp * p, axis=1, keep_dims=True))
    d_scores = d_logits * 0.17677669529663687
    dq = tl.dot(d_scores, k, input_precision="ieee")
    dk = tl.dot(tl.trans(d_scores), q, input_precision="ieee")
    dv = tl.dot(tl.trans(p), dpv, input_precision="ieee")

    if DENSE_ROWS:
        tl.store(grad_qkv + qkv_index, tl.where(real[:, None], dq, 0.0), token[:, None] < WIDTH)
        tl.store(grad_qkv + qkv_index + 256, tl.where(real[:, None], dk, 0.0), token[:, None] < WIDTH)
        tl.store(grad_qkv + qkv_index + 512, tl.where(real[:, None], dv, 0.0), token[:, None] < WIDTH)
    else:
        tl.store(grad_qkv + qkv_index, dq, real[:, None])
        tl.store(grad_qkv + qkv_index + 256, dk, real[:, None])
        tl.store(grad_qkv + qkv_index + 512, dv, real[:, None])
    if KEY_BIAS_ONLY:
        grad_key = tl.where(real, tl.sum(d_logits, axis=0), 0.0)
        tl.store(grad_bias + (batch * 8 + head) * WIDTH + token, grad_key, token < WIDTH)
    else:
        grad_bias_index = ((batch * 8 + head) * WIDTH + token[:, None]) * WIDTH + token[None, :]
        tl.store(grad_bias + grad_bias_index, d_logits, real[:, None] & real[None, :])
    pad_offset = (batch * 16 + head) * 32 + feature
    dk_virtual = tl.sum(tl.where(extra_key[:, None], dk, 0.0), axis=0)
    dv_virtual = tl.sum(tl.where(extra_key[:, None], dv, 0.0), axis=0)
    tl.store(grad_padding + pad_offset, dk_virtual)
    tl.store(grad_padding + pad_offset + 256, dv_virtual)


def first_vjp(qkv, bias, padding, upstream, groups, *, num_warps=4, key_bias_only=False, dense=False):
    count, offsets, launches = groups
    width = bias.shape[-1]
    dqkv = torch.empty_like(qkv)
    # A tile may be shorter than the original width. Keep the unvisited tail zero.
    dbias_shape = (len(count), 8, width) if key_bias_only else (len(count), 8, width, width)
    dbias = bias.new_empty(dbias_shape) if dense else bias.new_zeros(dbias_shape)
    dpad = padding.new_empty((len(count), 2, 8, 32))
    for tile, rows in launches:
        warps = max(num_warps, 8) if tile >= 64 else num_warps
        _compact_first[(len(rows) * 8,)](
            qkv, padding, bias, upstream, rows, count, offsets, dqkv, dbias, dpad, width, tile, key_bias_only,
            bias.ndim == 2, dense, 0 if dense else 256,
            num_warps=warps, enable_fp_fusion=False,
        )
    return dqkv, dbias.sum(1, keepdim=not key_bias_only), dpad.sum(0)
