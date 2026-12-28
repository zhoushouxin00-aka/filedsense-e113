"""Fused CUDA row kernel for the two native C softmax B2 outputs."""

import triton
import triton.language as tl

from .ops import _cuda_row_layout
from .rows import _native_sum32


@triton.jit(do_not_specialize=("row_count",))
def joint_adjoint_kernel(
    Grad,
    Probability,
    Direction,
    GradOut,
    ProbabilityOut,
    row_count,
    width: tl.constexpr,
    row_tile: tl.constexpr,
):
    lane = tl.arange(0, 32)
    row_axis = tl.arange(0, row_tile)[:, None]
    row = tl.program_id(0) * row_tile + row_axis
    row_base = row * width

    grad_values = ()
    probability_values = ()
    direction_values = ()
    product_values = ()
    sum_grad = tl.full((row_tile, 32), 0.0, tl.float32)
    sum_direction_aten = tl.full((row_tile, 32), 0.0, tl.float32)
    sum_direction_softmax = tl.full((row_tile, 32), 0.0, tl.float32)
    for tile in tl.static_range(triton.cdiv(width, 32)):
        col = lane[None, :] + tile * 32
        valid = (row < row_count) & (col < width)
        index = row_base + col
        grad = tl.load(Grad + index, valid, 0.0)
        probability = tl.load(Probability + index, valid, 0.0)
        direction = tl.load(Direction + index, valid, 0.0)
        product = probability * direction

        # Reduce.cuh starts each of the four per-lane accumulators at +0
        # before combining them. The companion runs PersistentSoftmax.cuh's
        # sequential accumulation over its own 1, 2 or 4 chunks instead.
        sum_grad = sum_grad + (0.0 + (probability * grad))
        sum_direction_aten = sum_direction_aten + (0.0 + product)
        sum_direction_softmax = sum_direction_softmax + product
        grad_values += (grad,)
        probability_values += (probability,)
        direction_values += (direction,)
        product_values += (product,)

    for tile in tl.static_range(triton.cdiv(width, 32), 4):
        sum_grad = sum_grad + 0.0
        sum_direction_aten = sum_direction_aten + 0.0
        if tile < triton.next_power_of_2(width) // 32:
            sum_direction_softmax = sum_direction_softmax + 0.0

    sum_grad = _native_sum32(sum_grad, lane, row_tile)
    sum_direction_aten = _native_sum32(sum_direction_aten, lane, row_tile)
    # The companion consumes each lane's native XOR result. Unlike the ATen
    # scalar row result, it has no lane-zero broadcast.
    for shift in tl.static_range(4, -1, -1):
        index = (lane[None, :] ^ (1 << shift)) + row_axis * 0
        sum_direction_softmax = sum_direction_softmax + tl.gather(
            sum_direction_softmax, index, axis=1
        )

    for tile in tl.static_range(triton.cdiv(width, 32)):
        col = lane[None, :] + tile * 32
        valid = (row < row_count) & (col < width)
        index = row_base + col
        grad = grad_values[tile]
        probability = probability_values[tile]
        direction = direction_values[tile]
        probability_out = (
            grad * direction - sum_grad * direction
        ) - grad * sum_direction_aten
        # The pinned SM120 persistent CUDA kernel uses this rounded FFMA.
        # Keep contraction disabled globally so the probability output does
        # not acquire a fused multiply-subtract.
        grad_out = tl.fma(sum_direction_softmax, -probability, product_values[tile])
        tl.store(GradOut + index, grad_out, valid)
        tl.store(ProbabilityOut + index, probability_out, valid)


def launch_joint(grad, probability, direction, *, rows=4):
    if not _cuda_row_layout(probability, grad, direction):
        raise ValueError("Joint row replay requires pinned contiguous CUDA FP32 inputs")
    if rows not in (4, 8):
        raise ValueError("Choose four or eight warps")
    width = probability.shape[-1]
    row_count = probability.numel() // width
    grad_out = probability.new_empty(probability.shape)
    probability_out = probability.new_empty(probability.shape)
    joint_adjoint_kernel[(triton.cdiv(row_count, rows),)](
        grad,
        probability,
        direction,
        grad_out,
        probability_out,
        row_count,
        width,
        rows,
        num_warps=rows,
        enable_fp_fusion=False,
    )
    return grad_out, probability_out
