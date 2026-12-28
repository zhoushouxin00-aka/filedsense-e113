"""Experimental probability adjoint specialized by tile count."""

import triton
import triton.language as tl

from .rows import _native_sum32


@triton.jit(do_not_specialize=("row_count", "width"))
def probability_adjoint_kernel(
    Grad,
    Probability,
    Direction,
    Out,
    row_count,
    width,
    row_tile: tl.constexpr,
    tile_count: tl.constexpr,
):
    lane = tl.arange(0, 32)
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    row_base = row[:, None] * width
    valid_rows = row[:, None] < row_count
    grad_values = ()
    dir_values = ()
    sum_grad = tl.full((row_tile, 32), 0.0, tl.float32)
    sum_direction = tl.full((row_tile, 32), 0.0, tl.float32)
    # At most four values per lane. The native reduction first updates four
    # +0 initial accumulators independently, then combines them in this order.
    for tile in tl.static_range(tile_count):
        col = lane[None, :] + tile * 32
        valid = valid_rows & (col < width) if tile == tile_count - 1 else valid_rows
        index = row_base + col
        grad = tl.load(Grad + index, valid, 0.0)
        probability = tl.load(Probability + index, valid, 0.0)
        direction = tl.load(Direction + index, valid, 0.0)
        partial_grad = 0.0 + (probability * grad)
        partial_direction = 0.0 + (probability * direction)
        sum_grad = sum_grad + partial_grad
        sum_direction = sum_direction + partial_direction
        grad_values += (grad,)
        dir_values += (direction,)
    for _ in tl.static_range(tile_count, 4):
        sum_grad = sum_grad + 0.0
        sum_direction = sum_direction + 0.0
    sum_grad = _native_sum32(sum_grad, lane, row_tile)
    sum_direction = _native_sum32(sum_direction, lane, row_tile)
    for tile in tl.static_range(tile_count):
        col = lane[None, :] + tile * 32
        valid = valid_rows & (col < width) if tile == tile_count - 1 else valid_rows
        grad = grad_values[tile]
        direction = dir_values[tile]
        value = (grad * direction - sum_grad * direction) - grad * sum_direction
        tl.store(Out + row_base + col, value, valid)


def launch_probability_adjoint(grad, probability, direction, *, rows=4):
    width = probability.shape[-1]
    row_count = probability.numel() // width
    out = probability.new_empty(probability.shape)
    probability_adjoint_kernel[(triton.cdiv(row_count, rows),)](
        grad,
        probability,
        direction,
        out,
        row_count,
        width,
        rows,
        min(triton.cdiv(width, 32), 4),
        num_warps=rows,
        enable_fp_fusion=False,
    )
    return out
