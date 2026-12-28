"""FP32 PET gate kernels with native scalar order and FMA fusion disabled."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _sigmoid(logit):
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-logit))


@triton.jit
def e113_ffn_gate_forward(projected, out, total, width: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    start = offset + (offset // width) * width
    valid = offset < total
    value = tl.load(projected + start, valid, other=0)
    gate = tl.load(projected + start + width, valid, other=0)
    tl.store(out + offset, value * _sigmoid(gate), valid)


@triton.jit
def e113_ffn_gate_backward(projected, upstream, grad, total, width: tl.constexpr,
                    upstream_row: tl.constexpr, upstream_col: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // width, offset % width
    start = offset + row * width
    valid = offset < total
    value = tl.load(projected + start, valid, other=0)
    gate = tl.load(projected + start + width, valid, other=0)
    dy = tl.load(upstream + row * upstream_row + col * upstream_col, valid, other=0)
    sigma = _sigmoid(gate)
    tl.store(grad + start, dy * sigma, valid)
    tl.store(grad + start + width, ((dy * value) * (1.0 - sigma)) * sigma, valid)


@triton.jit
def e113_ffn_gate_double_backward(projected, upstream, direction, grad_projected, grad_upstream, total,
                     width: tl.constexpr, upstream_row: tl.constexpr, upstream_col: tl.constexpr,
                     direction_row: tl.constexpr, direction_col: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // width, offset % width
    start = offset + row * width
    direction_offset = row * direction_row + col * direction_col
    valid = offset < total
    value = tl.load(projected + start, valid, other=0)
    gate = tl.load(projected + start + width, valid, other=0)
    dy = tl.load(upstream + row * upstream_row + col * upstream_col, valid, other=0)
    d_value = tl.load(direction + direction_offset, valid, other=0)
    d_gate = tl.load(direction + direction_offset + width * direction_col, valid, other=0)
    sigma = _sigmoid(gate)
    complement = 1.0 - sigma
    d_product = (d_gate * complement) * sigma
    d_sigma = (d_value * dy) + (d_gate * (dy * value)) * (1.0 - 2.0 * sigma)
    tl.store(grad_projected + start, d_product * dy, valid)
    tl.store(grad_projected + start + width, (d_sigma * complement) * sigma, valid)
    tl.store(grad_upstream + offset, d_product * value + d_value * sigma, valid)


def forward(projected, *, block=1024, warps=4):
    rows, columns = projected.shape
    width = columns // 2
    out = projected.new_empty((rows, width))
    e113_ffn_gate_forward[(triton.cdiv(out.numel(), block),)](
        projected, out, out.numel(), width, block, num_warps=warps, enable_fp_fusion=False)
    return out


def first_backward(projected, upstream, *, block=1024, warps=4):
    result = torch.empty_like(projected)
    total = upstream.numel()
    e113_ffn_gate_backward[(triton.cdiv(total, block),)](
        projected, upstream, result, total, upstream.shape[1], *upstream.stride(), block,
        num_warps=warps, enable_fp_fusion=False)
    return result


def second_backward(projected, upstream, direction, *, block=1024, warps=4):
    grad_projected = torch.empty_like(projected)
    grad_upstream = projected.new_empty(upstream.shape)
    total = upstream.numel()
    e113_ffn_gate_double_backward[(triton.cdiv(total, block),)](
        projected, upstream, direction, grad_projected, grad_upstream, total, upstream.shape[1],
        *upstream.stride(), *direction.stride(), block, num_warps=warps, enable_fp_fusion=False)
    return grad_projected, grad_upstream
