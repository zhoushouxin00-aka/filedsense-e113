"""W32 attention kernels that read and write the existing dense Linear layout."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..ragged_attention.triton_double_backward import _softmax_vjp


@triton.jit
def _layout(lengths, row_ids):
    owner = tl.program_id(0)
    batch = tl.load(row_ids + owner // 8)
    head = owner % 8
    count = tl.load(lengths + batch)
    token = tl.arange(0, 32)
    feature = tl.arange(0, 32)
    real = token < count
    dense_row = batch * 32 + token[:, None]
    pad = head * 32 + feature
    qkv_index = dense_row * 768 + pad[None, :]
    out_index = dense_row * 256 + pad[None, :]
    return batch, head, count, token, real, pad, qkv_index, out_index


@triton.jit
def _inputs(qkv, padding, qkv_index, real, pad):
    q = tl.load(qkv + qkv_index, real[:, None], other=0.0)
    k = tl.load(qkv + qkv_index + 256, real[:, None], other=0.0)
    v = tl.load(qkv + qkv_index + 512, real[:, None], other=0.0)
    k = tl.where(real[:, None], k, tl.load(padding + pad)[None, :])
    v = tl.where(real[:, None], v, tl.load(padding + 256 + pad)[None, :])
    return q, k, v


@triton.jit
def _probability(q, k, bias, batch, token, real):
    weights = tl.load(bias + batch * 32 + token)
    raw = tl.dot(q, tl.trans(k), input_precision="ieee")
    logits = tl.div_rn(raw, 5.656854248046875) + weights[None, :]
    maximum = tl.max(logits, axis=1, keep_dims=True)
    exponent = libdevice.exp(logits - maximum)
    total = tl.sum(exponent, axis=1, keep_dims=True)
    return tl.where(real[:, None], tl.div_rn(exponent, total), 0.0)


@triton.jit
def _dense_forward(qkv, padding, bias, lengths, row_ids, output):
    batch, head, count, token, real, pad, qkv_index, out_index = _layout(lengths, row_ids)
    q, k, v = _inputs(qkv, padding, qkv_index, real, pad)
    probability = _probability(q, k, bias, batch, token, real)
    projected = tl.dot(probability, v, input_precision="ieee")
    tl.store(output + out_index, projected)


@triton.jit
def _dense_first(qkv, padding, bias, upstream, lengths, row_ids, grad_qkv, grad_bias, grad_padding):
    batch, head, count, token, real, pad, qkv_index, out_index = _layout(lengths, row_ids)
    q, k, v = _inputs(qkv, padding, qkv_index, real, pad)
    u = tl.load(upstream + out_index, real[:, None], other=0.0)
    p = _probability(q, k, bias, batch, token, real)
    dp = tl.dot(u, tl.trans(v), input_precision="ieee")
    d_logits = _softmax_vjp(dp, p)
    d_scores = tl.div_rn(d_logits, 5.656854248046875)
    dq = tl.dot(d_scores, k, input_precision="ieee")
    dk = tl.dot(tl.trans(d_scores), q, input_precision="ieee")
    dv = tl.dot(tl.trans(p), u, input_precision="ieee")
    tl.store(grad_qkv + qkv_index, tl.where(real[:, None], dq, 0.0))
    tl.store(grad_qkv + qkv_index + 256, tl.where(real[:, None], dk, 0.0))
    tl.store(grad_qkv + qkv_index + 512, tl.where(real[:, None], dv, 0.0))
    grad_key = tl.where(real, tl.sum(d_logits, axis=0), 0.0)
    tl.store(grad_bias + (batch * 8 + head) * 32 + token, grad_key)
    pad_offset = batch * 512 + pad
    tl.store(grad_padding + pad_offset, tl.sum(tl.where((~real)[:, None], dk, 0.0), axis=0))
    tl.store(grad_padding + pad_offset + 256, tl.sum(tl.where((~real)[:, None], dv, 0.0), axis=0))


@triton.jit
def _dense_second(qkv, padding, bias, upstream, qkv_direction, key_direction, pad_direction,
                  lengths, row_ids, grad_qkv, grad_bias, grad_padding, grad_upstream):
    batch, head, count, token, real, pad, qkv_index, out_index = _layout(lengths, row_ids)
    q, k, v = _inputs(qkv, padding, qkv_index, real, pad)
    a_q, a_k, a_v = _inputs(qkv_direction, pad_direction, qkv_index, real, pad)

    u = tl.load(upstream + out_index, real[:, None], other=0.0)
    a_bias = tl.load(key_direction + batch * 32 + token, real, other=0.0)
    p = _probability(q, k, bias, batch, token, real)
    dp = tl.dot(u, tl.trans(v), input_precision="ieee")
    ds = tl.div_rn(_softmax_vjp(dp, p), 5.656854248046875)
    a_scores_q = tl.dot(a_q, tl.trans(k), input_precision="ieee")
    a_scores_k = tl.dot(q, tl.trans(a_k), input_precision="ieee")
    a_logits = tl.div_rn(a_scores_q + a_scores_k, 5.656854248046875) + a_bias[None, :]
    ddp = _softmax_vjp(a_logits, p)
    direction_correction = tl.sum(p * dp, axis=1, keep_dims=True) * a_logits
    grad_correction = dp * tl.sum(p * a_logits, axis=1, keep_dims=True)
    ap = ((dp * a_logits - direction_correction) - grad_correction)
    ap += tl.dot(u, tl.trans(a_v), input_precision="ieee")
    d_logits = _softmax_vjp(ap, p)
    dds = tl.div_rn(d_logits, 5.656854248046875)
    grad_key = tl.where(real, tl.sum(d_logits, axis=0), 0.0)
    tl.store(grad_bias + (batch * 8 + head) * 32 + token, grad_key)

    dq = tl.dot(dds, k, input_precision="ieee") + tl.dot(ds, a_k, input_precision="ieee")
    dk = tl.dot(tl.trans(dds), q, input_precision="ieee") + tl.dot(tl.trans(ds), a_q, input_precision="ieee")
    dv = tl.dot(tl.trans(ddp), u, input_precision="ieee")
    du = tl.dot(ddp, v, input_precision="ieee") + tl.dot(p, a_v, input_precision="ieee")
    tl.store(grad_qkv + qkv_index, tl.where(real[:, None], dq, 0.0))
    tl.store(grad_qkv + qkv_index + 256, tl.where(real[:, None], dk, 0.0))
    tl.store(grad_qkv + qkv_index + 512, tl.where(real[:, None], dv, 0.0))
    tl.store(grad_upstream + out_index, tl.where(real[:, None], du, 0.0))
    pad_offset = batch * 512 + pad
    tl.store(grad_padding + pad_offset, tl.sum(tl.where((~real)[:, None], dk, 0.0), axis=0))
    tl.store(grad_padding + pad_offset + 256, tl.sum(tl.where((~real)[:, None], dv, 0.0), axis=0))


def forward(qkv, bias, padding, lengths, rows):
    result = qkv.new_empty((len(qkv), 8, 32))
    _dense_forward[(len(rows) * 8,)](qkv, padding, bias, lengths, rows, result,
                                   num_warps=4, enable_fp_fusion=False)
    return result


def first(qkv, bias, padding, upstream, lengths, rows, *, warps=4):
    dqkv = torch.empty_like(qkv)
    dbias = bias.new_empty((len(lengths), 8, 32))
    dpad = padding.new_empty((len(lengths), 2, 8, 32))
    _dense_first[(len(rows) * 8,)](qkv, padding, bias, upstream, lengths, rows,
                                 dqkv, dbias, dpad, num_warps=warps, enable_fp_fusion=False)
    return dqkv, dbias.sum(1), dpad.sum(0)


def second(qkv, bias, padding, upstream, qkv_direction, key_direction, pad_direction, lengths, rows, *, warps):
    dqkv = torch.empty_like(qkv)
    dbias = bias.new_empty((len(lengths), 8, 32))
    dpad = padding.new_empty((len(lengths), 2, 8, 32))
    du = torch.empty_like(upstream)
    _dense_second[(len(rows) * 8,)](qkv, padding, bias, upstream, qkv_direction, key_direction, pad_direction,
                                  lengths, rows, dqkv, dbias, dpad, du, num_warps=warps, enable_fp_fusion=False)
    return dqkv, dbias.sum(1), dpad.sum(0), du
