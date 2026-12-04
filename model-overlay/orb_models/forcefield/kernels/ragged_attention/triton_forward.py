"""Forward prototype on compact S/D tokens with one virtual padding key."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _compact_head(qkv, padding, bias, row_ids, lengths, offsets, output,
                  WIDTH: tl.constexpr, TILE: tl.constexpr, BROADCAST_BIAS: tl.constexpr,
                  NORM_STYLE: tl.constexpr):
    batch_head = tl.program_id(0)
    batch = tl.load(row_ids + batch_head // 8)
    head = batch_head % 8
    count = tl.load(lengths + batch)
    offset = tl.load(offsets + batch)
    duplicate_count = WIDTH - count
    token = tl.arange(0, TILE)
    feature = tl.arange(0, 32)
    real = token < count
    extra_key = (token == count) & (duplicate_count > 0)
    active_key = real | extra_key
    element = (offset + token[:, None]) * 768 + head * 32 + feature[None, :]
    q = tl.load(qkv + element, real[:, None], other=0.0)
    k = tl.load(qkv + element + 256, real[:, None], other=0.0)
    v = tl.load(qkv + element + 512, real[:, None], other=0.0)
    pad_k = tl.load(padding + 256 + head * 32 + feature)
    pad_v = tl.load(padding + 512 + head * 32 + feature)
    k = tl.where(extra_key[:, None], pad_k[None, :], k)
    v = tl.where(extra_key[:, None], pad_v[None, :], v)
    scaled = tl.dot(q, tl.trans(k), input_precision="ieee") * 0.17677669529663687
    valid = real[:, None] & active_key[None, :]
    if BROADCAST_BIAS:
        bias_values = tl.load(bias + batch * WIDTH + token, active_key, other=0.0)[None, :]
    else:
        bias_index = (batch * WIDTH + token[:, None]) * WIDTH + token[None, :]
        bias_values = tl.load(bias + bias_index, valid, other=0.0)
    repeat_bias = libdevice.log(tl.maximum(duplicate_count, 1).to(tl.float32))
    effective_bias = bias_values + tl.where(extra_key[None, :], repeat_bias, 0.0)
    logits = scaled + effective_bias
    if NORM_STYLE == 3:
        logits = scaled * 1.4426950408889634 + effective_bias * 1.4426950408889634
    masked = tl.where(valid, logits, -float("inf"))
    maximum = tl.where(real[:, None], tl.max(masked, axis=1, keep_dims=True), 0.0)
    if NORM_STYLE == 2:
        exponent = tl.exp2((masked - maximum) * 1.4426950408889634)
    elif NORM_STYLE == 3:
        exponent = tl.exp2(masked - maximum)
    else:
        exponent = libdevice.exp(masked - maximum)
    total = tl.where(real[:, None], tl.sum(exponent, axis=1, keep_dims=True), 1.0)
    if NORM_STYLE == 0:
        probabilities = tl.div_rn(exponent, total)
        projected = tl.dot(probabilities, v, input_precision="ieee")
    else:
        projected = tl.div_rn(tl.dot(exponent, v, input_precision="ieee"), total)
    out_index = (offset + token[:, None]) * 256 + head * 32 + feature[None, :]
    tl.store(output + out_index, projected, real[:, None])


def _tile(length):
    return max(16, triton.next_power_of_2(length))


def prepare_groups(count, width, device):
    """Build a fixture schedule. The GPU implementation consumes these indices."""
    length = count.cpu()
    needed = (length + (length < width)).tolist()
    groups = {}
    for row, size in enumerate(needed):
        groups.setdefault(_tile(size), []).append(row)
    count = length.to(device=device, dtype=torch.int32)
    offsets = count.cumsum(0, dtype=torch.int32) - count
    return count, offsets, tuple((size, torch.tensor(rows, dtype=torch.int32, device=device))
                                  for size, rows in sorted(groups.items()))


def forward(projected, bias, padding_qkv, groups, *, num_warps=4, norm_style=0):
    """Return [live tokens, heads, head size] without restoring padded rows."""
    count, offsets, launches = groups
    output = projected.new_empty((len(projected), 8, 32))
    for tile, rows in launches:
        warps = max(num_warps, 8) if tile >= 128 else num_warps
        _compact_head[(len(rows) * 8,)](
            projected, padding_qkv, bias, rows, count, offsets, output, bias.shape[-1], tile, bias.ndim == 2, norm_style,
            num_warps=warps, enable_fp_fusion=False,
        )
    return output
