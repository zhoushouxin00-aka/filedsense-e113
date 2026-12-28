"""Fuse the reverse neighborhood row mask, reflections, and first residual."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare(Edges, Baseline, Cutoff, Reverse, Valid, Packed, Residual, rows,
             width: tl.constexpr, block: tl.constexpr,
             write_packed: tl.constexpr, write_residual: tl.constexpr, has_baseline: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    row, col = offset // width, offset % width
    in_bounds = row < rows
    active = tl.load(Cutoff + row, in_bounds, other=0.0) > 0.0
    direct = tl.load(Edges + offset, in_bounds & active, other=0.0)
    if write_packed:
        valid = tl.load(Valid + row, in_bounds, other=False)
        opposite = tl.load(Reverse + row, in_bounds & valid, other=0).to(tl.int32)
        opposite_active = tl.load(Cutoff + opposite, in_bounds & valid, other=0.0) > 0.0
        reflected = tl.load(Edges + opposite * width + col, in_bounds & valid & opposite_active, other=0.0)
        dst = row * (2 * width) + col
        tl.store(Packed + dst, direct, in_bounds)
        tl.store(Packed + dst + width, reflected, in_bounds)
    if write_residual:
        if has_baseline:
            direct = tl.load(Baseline + offset, in_bounds, other=0.0) + direct
        tl.store(Residual + offset, direct, in_bounds)


@triton.jit
def _transpose(PackedGrad, ResidualGrad, Cutoff, Reverse, Valid, EdgeGrad, rows,
               packed_row_stride, packed_col_stride, residual_row_stride, residual_col_stride,
               width: tl.constexpr, block: tl.constexpr,
               has_packed: tl.constexpr, has_residual: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    row, col = offset // width, offset % width
    in_bounds = row < rows
    active = tl.load(Cutoff + row, in_bounds, other=0.0) > 0.0
    read = in_bounds & active
    if has_residual:
        residual_idx = row.to(tl.int64) * residual_row_stride + col.to(tl.int64) * residual_col_stride
        residual_grad = tl.load(ResidualGrad + residual_idx, read, other=0.0)
    if has_packed:
        valid = tl.load(Valid + row, read, other=False)
        opposite = tl.load(Reverse + row, read & valid, other=0)
        direct_idx = row.to(tl.int64) * packed_row_stride + col.to(tl.int64) * packed_col_stride
        reflected_idx = opposite * packed_row_stride + (col + width).to(tl.int64) * packed_col_stride
        direct = tl.load(PackedGrad + direct_idx, read, other=0.0)
        reflected = tl.load(PackedGrad + reflected_idx, read & valid, other=0.0)
        # Match the prior pack's scatter into a zero-initialized destination
        # and native autograd's fan-in order: (residual_grad + direct) + reflected.
        reflected = tl.where(reflected == 0.0, 0.0, reflected)
        if has_residual:
            edge_grad = (residual_grad + direct) + reflected
        else:
            edge_grad = direct + reflected
    else:
        edge_grad = residual_grad
    tl.store(EdgeGrad + offset, edge_grad, in_bounds)


def prepare(edges, baseline, cutoff, reverse, valid, *, write_packed=True, write_residual=True,
            block=512, num_warps=4):
    rows, width = edges.shape
    packed = edges.new_empty((rows, 2 * width)) if write_packed else None
    residual = edges.new_empty(edges.shape) if write_residual else None
    _prepare[(triton.cdiv(rows * width, block),)](
        edges, edges if baseline is None else baseline, cutoff, reverse, valid,
        edges if packed is None else packed, edges if residual is None else residual, rows,
        width, block, write_packed, write_residual, baseline is not None, num_warps=num_warps,
    )
    return packed, residual


def transpose(packed, residual, cutoff, reverse, valid, *, block=512, num_warps=4):
    rows, width = residual.shape if packed is None else (packed.shape[0], packed.shape[1] // 2)
    edge_grad = torch.empty((rows, width), dtype=cutoff.dtype, device=cutoff.device)
    packed_strides = (0, 0) if packed is None else packed.stride()
    residual_strides = (0, 0) if residual is None else residual.stride()
    _transpose[(triton.cdiv(rows * width, block),)](
        cutoff if packed is None else packed, cutoff if residual is None else residual,
        cutoff, reverse, valid, edge_grad, rows, *packed_strides, *residual_strides,
        width, block, packed is not None, residual is not None, num_warps=num_warps,
    )
    return edge_grad
