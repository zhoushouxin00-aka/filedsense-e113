"""Fuse the probability output of CUDA softmax double backward."""

import triton
import triton.language as tl


@triton.jit
def _native_sum32(partials, lane, row_tile: tl.constexpr):
    # The pinned CUDA Reduce.cuh reduces the lowest warp from distance 16 to 1.
    # Lane zero has the same dependency tree under shuffle-xor as shuffle-down
    # for this decreasing sequence. Only its value is broadcast to the row.
    rows = tl.arange(0, row_tile)[:, None]
    for i in tl.static_range(4, -1, -1):
        index = (lane[None, :] ^ (1 << i)) + rows * 0
        partials = partials + tl.gather(partials, index, axis=1)
    return tl.gather(partials, tl.full((row_tile, 32), 0, tl.int32), axis=1)


@triton.jit(do_not_specialize=("row_count",))
def probability_adjoint_kernel(
    Grad,
    Probability,
    Direction,
    Out,
    row_count,
    width: tl.constexpr,
    row_tile: tl.constexpr,
):
    lane = tl.arange(0, 32)
    row = tl.program_id(0) * row_tile + tl.arange(0, row_tile)
    row_base = row[:, None] * width
    grad_values = ()
    dir_values = ()
    sum_grad = tl.full((row_tile, 32), 0.0, tl.float32)
    sum_direction = tl.full((row_tile, 32), 0.0, tl.float32)
    # At most four values per lane. The native reduction first updates four
    # +0 initial accumulators independently, then combines them in this order.
    for tile in tl.static_range(4):
        col = lane[None, :] + tile * 32
        valid = (row[:, None] < row_count) & (col < width)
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
    sum_grad = _native_sum32(sum_grad, lane, row_tile)
    sum_direction = _native_sum32(sum_direction, lane, row_tile)
    for tile in tl.static_range(4):
        col = lane[None, :] + tile * 32
        valid = (row[:, None] < row_count) & (col < width)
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
        num_warps=rows,
        enable_fp_fusion=False,
    )
    return out
