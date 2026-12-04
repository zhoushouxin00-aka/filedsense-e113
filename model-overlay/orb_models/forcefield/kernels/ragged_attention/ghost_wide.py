"""Compact FP32 adjoints for wide NC attention without cross-CTA partials."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _query(
    qkv, context, upstream, lse, tile, row, head, start, count, width, lse_stride,
):
    features = tl.arange(0, 32)
    active = tile < count
    packed = (start + tile[:, None]) * 256 + head * 32 + features[None, :]
    dense = (row * width + tile[:, None]) * 256 + head * 32 + features[None, :]
    q = tl.load(qkv + (start + tile[:, None]) * 768 + head * 32 + features[None, :],
                active[:, None], other=0.0)
    y = tl.load(context + packed, active[:, None], other=0.0)
    dy = tl.load(upstream + dense, active[:, None], other=0.0)
    normalizer = tl.load(lse + (row * 8 + head) * lse_stride + tile, active, other=0.0)
    return q, dy, normalizer, tl.sum(y * dy, 1)


@triton.jit
def _keys(qkv, bias, tile, row, head, start, key_count, bias_stride):
    features = tl.arange(0, 32)
    offset = (start + tile[:, None]) * 768 + head * 32 + features[None, :]
    active = tile < key_count
    k = tl.load(qkv + offset + 256, active[:, None], other=0.0)
    v = tl.load(qkv + offset + 512, active[:, None], other=0.0)
    weights = tl.load(bias + row * bias_stride + tile, active, other=0.0)
    return k, v, weights


@triton.jit
def _probabilities(q, k, dy, v, lse, delta, bias, query_mask, key_mask):
    raw = tl.dot(q, tl.trans(k), input_precision="ieee")
    logits = raw * 0.17677669529663687 + bias[None, :]
    log_probability = tl.where(query_mask[:, None] & key_mask[None, :],
                               logits - lse[:, None], -float("inf"))
    p = libdevice.exp(log_probability)
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    return p, p * (dp - delta[:, None]) * 0.17677669529663687


@triton.jit(do_not_specialize=["width", "capacity", "batch", "bias_stride", "lse_stride"])
def _tiled_adjoint(
    qkv, context, upstream, lse, bias, counts, starts, dqkv,
    width, capacity, batch, bias_stride, lse_stride, TILE: tl.constexpr,
):
    owner, part, branch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row, head = owner // 8, owner % 8
    count = tl.load(counts + row)
    key_count = count + (count < width).to(tl.int32)
    start = tl.load(starts + row)
    first = part * TILE
    local = tl.arange(0, TILE)
    token = first + local
    features = tl.arange(0, 32)
    output = (start + token[:, None]) * 768 + head * 32 + features[None, :]

    if branch == 0:
        if first < key_count:
            grad = tl.full((TILE, 32), 0.0, tl.float32)
            if first < count:
                q, dy, norm, delta = _query(qkv, context, upstream, lse, token,
                                            row, head, start, count, width, lse_stride)
                for j in range(tl.cdiv(key_count, TILE)):
                    keys = j * TILE + local
                    k, v, weights = _keys(qkv, bias, keys, row, head, start, key_count, bias_stride)
                    _, ds = _probabilities(q, k, dy, v, norm, delta, weights, token < count, keys < key_count)
                    grad = tl.dot(ds, k, grad, input_precision="ieee")
            tl.store(dqkv + output, grad, token[:, None] < key_count)

        # At most one slot per neighborhood was reserved beyond the used prefix.
        if part == 0:
            tail = tl.load(starts + batch) + row
            offset = tail * 768 + head * 32 + features
            tl.store(dqkv + offset, 0.0, tail < capacity)
            tl.store(dqkv + offset + 256, 0.0, tail < capacity)
            tl.store(dqkv + offset + 512, 0.0, tail < capacity)
    elif first < key_count:
        k, v, weights = _keys(qkv, bias, token, row, head, start, key_count, bias_stride)
        grad_k = tl.full((TILE, 32), 0.0, tl.float32)
        grad_v = tl.full((TILE, 32), 0.0, tl.float32)
        for j in range(tl.cdiv(count, TILE)):
            queries = j * TILE + local
            q, dy, norm, delta = _query(qkv, context, upstream, lse, queries,
                                        row, head, start, count, width, lse_stride)
            p, ds = _probabilities(q, k, dy, v, norm, delta, weights, queries < count, token < key_count)
            grad_k = tl.dot(tl.trans(ds), q, grad_k, input_precision="ieee")
            grad_v = tl.dot(tl.trans(p), dy, grad_v, input_precision="ieee")
        tl.store(dqkv + output + 256, grad_k, token[:, None] < key_count)
        tl.store(dqkv + output + 512, grad_v, token[:, None] < key_count)


def wide_adjoint(qkv, context, upstream, lse, rows, *, tile=32, warps=4):
    batch = len(rows.counts)
    if not lse.is_contiguous() or lse.shape[:2] != (batch, 8) or not context.is_contiguous():
        raise ValueError("Expected the pinned packed attention's saved output and log normalizers")
    output = torch.empty_like(qkv)
    _tiled_adjoint[(batch * 8, triton.cdiv(rows.width, tile), 2)](
        qkv, context, upstream.contiguous(), lse, rows.bias_table, rows.counts, rows.starts, output,
        rows.width, len(qkv), batch, rows.bias_table.stride(0), lse.shape[-1], tile,
        num_warps=warps, enable_fp_fusion=False,
    )
    return output
