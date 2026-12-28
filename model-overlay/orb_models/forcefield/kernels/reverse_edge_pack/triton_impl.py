"""Exact masked copy and one-add kernels for verified native reverse maps."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_edges(edges, reverse, valid, output, rows, width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    row, column = i // width, i % width
    in_bounds = row < rows
    keep = tl.load(valid + row, in_bounds, other=False)
    opposite = tl.load(reverse + row, in_bounds & keep, other=0).to(tl.int32)
    direct = tl.load(edges + i, in_bounds, other=0.0)
    reflected = tl.load(edges + opposite * width + column, in_bounds & keep, other=0.0)
    packed = row * (2 * width) + column
    tl.store(output + packed, direct, in_bounds)
    tl.store(output + packed + width, reflected, in_bounds)


@triton.jit
def _unpack_edges(grad, reverse, valid, output, rows, stride_row, stride_column,
                  width: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    row, column = i // width, i % width
    in_bounds = row < rows
    keep = tl.load(valid + row, in_bounds, other=False)
    opposite = tl.load(reverse + row, in_bounds & keep, other=0)
    direct_offset = row.to(tl.int64) * stride_row + column.to(tl.int64) * stride_column
    reflected_offset = opposite * stride_row + (column + width).to(tl.int64) * stride_column
    direct = tl.load(grad + direct_offset, in_bounds, other=0.0)
    reflected = tl.load(grad + reflected_offset, in_bounds & keep, other=0.0)
    # The reference scatter accumulates into a +0 tensor. Normalize a reflected
    # signed zero before the final addition, retaining nonzero and NaN values.
    reflected = tl.where(reflected == 0.0, 0.0, reflected)
    tl.store(output + i, direct + reflected, in_bounds)


def launch_pack(edges, reverse, valid, *, block=512, num_warps=4):
    rows, width = edges.shape
    result = torch.empty((rows, 2 * width), dtype=edges.dtype, device=edges.device)
    _pack_edges[(triton.cdiv(rows * width, block),)](
        edges, reverse, valid, result, rows, width, block, num_warps=num_warps,
    )
    return result


def launch_unpack(grad_packed, reverse, valid, *, block=512, num_warps=4):
    rows, packed_width = grad_packed.shape
    width = packed_width // 2
    result = torch.empty((rows, width), dtype=grad_packed.dtype, device=grad_packed.device)
    _unpack_edges[(triton.cdiv(rows * width, block),)](
        grad_packed, reverse, valid, result, rows, *grad_packed.stride(), width, block, num_warps=num_warps,
    )
    return result
