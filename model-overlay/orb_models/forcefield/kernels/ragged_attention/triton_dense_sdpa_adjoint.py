"""FP32 first adjoint for dense NC attention using the native forward's saved state."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _backward(qkv, key_bias, padding, output, upstream, log_normalizer, lengths,
              dqkv, dbias, dpad, WIDTH: tl.constexpr, TILE: tl.constexpr,
              LSE_WIDTH: tl.constexpr, REUSE_STATE: tl.constexpr, GRAD_BIAS: tl.constexpr,
              GRAD_PAD: tl.constexpr):
    row, head = tl.program_id(0) // 8, tl.program_id(0) % 8
    count = tl.load(lengths + row)
    token = tl.arange(0, TILE)
    feature = tl.arange(0, 32)
    real = token < count
    extra = (token == count) & (count < WIDTH)
    key = real | extra
    valid = real[:, None] & key[None, :]

    position = row * WIDTH + token
    index = position[:, None] * 768 + head * 32 + feature[None, :]
    out_index = position[:, None] * 256 + head * 32 + feature[None, :]
    q = tl.load(qkv + index, real[:, None], other=0.0)
    k = tl.load(qkv + index + 256, real[:, None], other=0.0)
    v = tl.load(qkv + index + 512, real[:, None], other=0.0)
    pad_k = tl.load(padding + head * 32 + feature)
    pad_v = tl.load(padding + 256 + head * 32 + feature)
    k = tl.where(extra[:, None], pad_k[None, :], k)
    v = tl.where(extra[:, None], pad_v[None, :], v)
    dy = tl.load(upstream + out_index, real[:, None], other=0.0)

    raw = tl.dot(q, tl.trans(k), input_precision="ieee")
    bias = tl.load(key_bias + position, key, other=0.0)
    repeat = libdevice.log(tl.maximum(WIDTH - count, 1).to(tl.float32))
    logits = raw * 0.17677669529663687 + (bias + tl.where(extra, repeat, 0.0))[None, :]
    masked = tl.where(valid, logits, -float("inf"))
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    if REUSE_STATE:
        lse = tl.load(log_normalizer + (row * 8 + head) * LSE_WIDTH + token, real, other=0.0)
        p = libdevice.exp(masked - lse[:, None])
        y = tl.load(output + out_index, real[:, None], other=0.0)
        correction = tl.sum(dy * y, 1, keep_dims=True)
    else:
        maximum = tl.where(real[:, None], tl.max(masked, 1, keep_dims=True), 0.0)
        numerator = libdevice.exp(masked - maximum)
        denominator = tl.where(real[:, None], tl.sum(numerator, 1, keep_dims=True), 1.0)
        p = tl.div_rn(numerator, denominator)
        correction = tl.sum(dp * p, 1, keep_dims=True)
    ds = p * (dp - correction)
    scaled = ds * 0.17677669529663687
    dq = tl.dot(scaled, k, input_precision="ieee")
    dk = tl.dot(tl.trans(scaled), q, input_precision="ieee")
    dv = tl.dot(tl.trans(p), dy, input_precision="ieee")

    store = token[:, None] < WIDTH
    tl.store(dqkv + index, tl.where(real[:, None], dq, 0.0), store)
    tl.store(dqkv + index + 256, tl.where(real[:, None], dk, 0.0), store)
    tl.store(dqkv + index + 512, tl.where(real[:, None], dv, 0.0), store)
    if GRAD_BIAS:
        tl.store(dbias + (row * 8 + head) * WIDTH + token, tl.where(real, tl.sum(ds, 0), 0.0), token < WIDTH)
    if GRAD_PAD:
        pad_index = (row * 16 + head) * 32 + feature
        tl.store(dpad + pad_index, tl.sum(tl.where(extra[:, None], dk, 0.0), 0))
        tl.store(dpad + pad_index + 256, tl.sum(tl.where(extra[:, None], dv, 0.0), 0))


def native_forward_with_state(qkv, bias):
    batch, width = bias.shape
    q, k, v = qkv.view(batch, width, 3, 8, 32).permute(2, 0, 3, 1, 4).unbind()
    # The efficient kernel requires round-aligned bias row strides.
    if width % 8:
        storage = bias.new_empty((batch, triton.cdiv(width, 8) * 8))
        storage[:, :width] = bias
        bias = storage[:, :width]
    mask = bias[:, None, None, :].expand(batch, 8, width, width)
    output, normalizer, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, v, mask, True, 0.0, False, scale=1.0 / 32**0.5)
    return output.transpose(1, 2), normalizer


def first_vjp(qkv, bias, padding, upstream, lengths, *, state=None, warps=None, needs_bias=True, needs_pad=True):
    batch, width = bias.shape
    tile = triton.next_power_of_2(width)
    if tile not in (32, 64, 128):
        raise ValueError(f"Unsupported NC bucket width {width}")
    if state is None:
        output = normalizer = qkv
        lse_width = 0
    else:
        output, normalizer = state
        output = output.contiguous()
        normalizer = normalizer.contiguous()
        lse_width = normalizer.size(-1)
    dqkv = torch.empty_like(qkv)
    dbias = bias.new_empty((batch, 8, width)) if needs_bias else bias
    dpad = padding.new_empty((batch, 2, 8, 32)) if needs_pad else padding
    _backward[(batch * 8,)](
        qkv, bias, padding, output, upstream.contiguous(), normalizer, lengths, dqkv, dbias, dpad,
        width, tile, lse_width, state is not None, needs_bias, needs_pad,
        num_warps=warps or {32: 4, 64: 8, 128: 16}[tile], enable_fp_fusion=False,
    )
    return dqkv, dbias.sum(1) if needs_bias else None, dpad.sum(0) if needs_pad else None


@triton.jit(do_not_specialize=["WIDTH", "LSE_WIDTH"])
def _wide_query_part(qkv, bias, padding, output, upstream, normalizer, lengths, dqkv, partial_kv, partial_bias,
                     WIDTH, QUERIES: tl.constexpr, KEYS: tl.constexpr,
                     PARTS: tl.constexpr, LSE_WIDTH, GRAD_BIAS: tl.constexpr):
    owner, part = tl.program_id(0), tl.program_id(1)
    row, head = owner // 8, owner % 8
    count = tl.load(lengths + row)
    query = part * QUERIES + tl.arange(0, QUERIES)
    key = tl.arange(0, KEYS)
    feature = tl.arange(0, 32)
    live_query = query < count
    live_key = key < count
    extra = (key == count) & (count < WIDTH)
    used_key = live_key | extra

    q_index = (row * WIDTH + query[:, None]) * 768 + head * 32 + feature[None, :]
    k_index = (row * WIDTH + key[:, None]) * 768 + head * 32 + feature[None, :]
    out_index = (row * WIDTH + query[:, None]) * 256 + head * 32 + feature[None, :]
    q = tl.load(qkv + q_index, live_query[:, None], other=0.0)
    k = tl.load(qkv + k_index + 256, live_key[:, None], other=0.0)
    v = tl.load(qkv + k_index + 512, live_key[:, None], other=0.0)
    pad_k = tl.load(padding + head * 32 + feature)
    pad_v = tl.load(padding + 256 + head * 32 + feature)
    k = tl.where(extra[:, None], pad_k[None, :], k)
    v = tl.where(extra[:, None], pad_v[None, :], v)
    y = tl.load(output + out_index, live_query[:, None], other=0.0)
    dy = tl.load(upstream + out_index, live_query[:, None], other=0.0)
    lse = tl.load(normalizer + owner * LSE_WIDTH + query, live_query, other=0.0)
    weights = tl.load(bias + row * WIDTH + key, used_key, other=0.0)
    repeat = libdevice.log(tl.maximum(WIDTH - count, 1).to(tl.float32))

    score = tl.dot(q, tl.trans(k), input_precision="ieee") * 0.17677669529663687
    logits = score + (weights + tl.where(extra, repeat, 0.0))[None, :]
    normalized = tl.where(live_query[:, None] & used_key[None, :], logits - lse[:, None], -float("inf"))
    p = libdevice.exp(normalized)
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    ds = p * (dp - tl.sum(dy * y, 1, keep_dims=True))
    scaled = ds * 0.17677669529663687
    dq = tl.dot(scaled, k, input_precision="ieee")
    dk = tl.dot(tl.trans(scaled), q, input_precision="ieee")
    dv = tl.dot(tl.trans(p), dy, input_precision="ieee")

    tl.store(dqkv + q_index, tl.where(live_query[:, None], dq, 0.0), query[:, None] < WIDTH)
    scratch = ((owner * PARTS + part) * 2 * WIDTH + key[:, None]) * 32 + feature[None, :]
    tl.store(partial_kv + scratch, dk, used_key[:, None])
    tl.store(partial_kv + scratch + WIDTH * 32, dv, used_key[:, None])
    if GRAD_BIAS:
        tl.store(partial_bias + (owner * PARTS + part) * WIDTH + key, tl.sum(ds, 0), live_key)


@triton.jit(do_not_specialize=["WIDTH"])
def _wide_key_sum(partial_kv, partial_bias, lengths, dqkv, dbias, dpad, WIDTH,
                  PARTS: tl.constexpr, KEYS_PER_CTA: tl.constexpr, GRAD_BIAS: tl.constexpr,
                  GRAD_PAD: tl.constexpr):
    owner, chunk = tl.program_id(0), tl.program_id(1)
    row, head = owner // 8, owner % 8
    key = chunk * KEYS_PER_CTA + tl.arange(0, KEYS_PER_CTA)
    feature = tl.arange(0, 32)
    count = tl.load(lengths + row)
    live = key < count
    dk = tl.full((KEYS_PER_CTA, 32), 0.0, tl.float32)
    dv = tl.full((KEYS_PER_CTA, 32), 0.0, tl.float32)
    db = tl.full((KEYS_PER_CTA,), 0.0, tl.float32)
    for part in tl.static_range(PARTS):
        scratch = ((owner * PARTS + part) * 2 * WIDTH + key[:, None]) * 32 + feature[None, :]
        dk += tl.load(partial_kv + scratch, live[:, None], other=0.0)
        dv += tl.load(partial_kv + scratch + WIDTH * 32, live[:, None], other=0.0)
        if GRAD_BIAS:
            db += tl.load(partial_bias + (owner * PARTS + part) * WIDTH + key, live, other=0.0)
    index = (row * WIDTH + key[:, None]) * 768 + head * 32 + feature[None, :]
    tl.store(dqkv + index + 256, dk, key[:, None] < WIDTH)
    tl.store(dqkv + index + 512, dv, key[:, None] < WIDTH)
    if GRAD_BIAS:
        tl.store(dbias + owner * WIDTH + key, db, key < WIDTH)
    if GRAD_PAD:
        if chunk == 0:
            dk_shared = tl.full((32,), 0.0, tl.float32)
            dv_shared = tl.full((32,), 0.0, tl.float32)
            for part in tl.static_range(PARTS):
                pad_scratch = ((owner * PARTS + part) * 2 * WIDTH + count) * 32 + feature
                dk_shared += tl.load(partial_kv + pad_scratch, count < WIDTH, other=0.0)
                dv_shared += tl.load(partial_kv + pad_scratch + WIDTH * 32, count < WIDTH, other=0.0)
            pad_index = (row * 16 + head) * 32 + feature
            tl.store(dpad + pad_index, dk_shared)
            tl.store(dpad + pad_index + 256, dv_shared)


def wide_first_vjp(qkv, bias, padding, upstream, lengths, *, state, queries=32, warps=8,
                   needs_bias=True, needs_pad=True):
    batch, width = bias.shape
    if not 64 < width <= 128 or queries not in (16, 32):
        raise ValueError(f"Unsupported split NC bucket width {width} or query tile {queries}")
    output, normalizer = (tensor.contiguous() for tensor in state)
    parts = triton.cdiv(width, queries)
    dqkv = torch.empty_like(qkv)
    dbias = bias.new_empty((batch, 8, width)) if needs_bias else bias
    dpad = padding.new_empty((batch, 2, 8, 32)) if needs_pad else padding
    kv = qkv.new_empty((batch * 8, parts, 2, width, 32))
    partial_bias = bias.new_empty((batch * 8, parts, width)) if needs_bias else bias
    _wide_query_part[(batch * 8, parts)](
        qkv, bias, padding, output, upstream.contiguous(), normalizer, lengths, dqkv, kv, partial_bias,
        width, queries, triton.next_power_of_2(width), parts, normalizer.size(-1), needs_bias,
        num_warps=warps, enable_fp_fusion=False,
    )
    _wide_key_sum[(batch * 8, triton.cdiv(width, 16))](
        kv, partial_bias, lengths, dqkv, dbias, dpad, width, parts, 16, needs_bias, needs_pad,
        num_warps=4, enable_fp_fusion=False,
    )
    return dqkv, dbias.sum(1) if needs_bias else None, dpad.sum(0) if needs_pad else None
