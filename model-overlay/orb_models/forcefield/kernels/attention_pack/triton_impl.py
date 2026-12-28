"""Single-pass gather kernels for bucket packing and its first adjoint."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=("token_count", "width", "center_row_stride", "edge_row_stride"))
def _pack_kernel(centers, edges, slot_to_edge, packed, token_count, width,
                 center_row_stride, center_feature_stride, edge_row_stride, edge_feature_stride,
                 FEATURES: tl.constexpr, BLOCK: tl.constexpr,
                 CENTER_COMPACT: tl.constexpr, EDGE_COMPACT: tl.constexpr):
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = element // FEATURES
    column = element % FEATURES
    valid = slot < token_count
    is_center = slot % width == 0
    edge = tl.load(slot_to_edge + slot, valid & ~is_center, other=-1).to(tl.int32)
    center_row = slot // width
    edge_row = tl.maximum(edge, 0)
    if CENTER_COMPACT:
        center_offset = center_row * FEATURES + column
    else:
        center_offset = center_row * center_row_stride + column * center_feature_stride
    if EDGE_COMPACT:
        edge_offset = edge_row * FEATURES + column
    else:
        edge_offset = edge_row * edge_row_stride + column * edge_feature_stride
    center_value = tl.load(centers + center_offset, valid & is_center, other=0.0)
    edge_value = tl.load(edges + edge_offset, edge >= 0, other=0.0)
    tl.store(packed + element, tl.where(is_center, center_value, edge_value), valid)


@triton.jit(do_not_specialize=("rows", "edge_count", "width", "row_stride", "slot_stride", "feature_stride"))
def _unpack_kernel(packed_grad, edge_to_slot, center_grad, edge_grad,
                   rows, edge_count, width, row_stride, slot_stride, feature_stride,
                   FEATURES: tl.constexpr, BLOCK: tl.constexpr):
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = element // FEATURES
    column = element % FEATURES
    is_center = row < rows
    edge = row - rows
    is_edge = (edge >= 0) & (edge < edge_count)
    edge_slot = tl.load(edge_to_slot + tl.maximum(edge, 0), is_edge, other=-1).to(tl.int32)
    edge_slot_safe = tl.maximum(edge_slot, 0)
    packed_row = tl.where(is_center, row, edge_slot_safe // width)
    packed_offset = tl.where(is_center, 0, edge_slot_safe % width)
    offset = packed_row * row_stride + packed_offset * slot_stride + column * feature_stride
    value = tl.load(packed_grad + offset, is_center | (edge_slot >= 0), other=0.0)
    tl.store(center_grad + element, value, is_center)
    tl.store(edge_grad + tl.maximum(edge, 0) * FEATURES + column, value, is_edge)


def launch_pack(projected_centers, edges, slot_to_edge, width, *, block=512, num_warps=4):
    rows, features = projected_centers.shape
    output = projected_centers.new_empty((rows, width, features))
    _pack_kernel[(triton.cdiv(output.numel(), block),)](
        projected_centers, edges, slot_to_edge, output, rows * width, width,
        *projected_centers.stride(), *edges.stride(), features, block,
        projected_centers.is_contiguous(), edges.is_contiguous(),
        num_warps=num_warps,
    )
    return output


def launch_unpack(grad_packed, edge_to_slot, num_edges, *, block=512, num_warps=4):
    rows, width, features = grad_packed.shape
    center = grad_packed.new_empty((rows, features))
    edge = grad_packed.new_empty((num_edges, features))
    _unpack_kernel[(triton.cdiv(center.numel() + edge.numel(), block),)](
        grad_packed, edge_to_slot, center, edge, rows, num_edges, width,
        *grad_packed.stride(), features, block,
        num_warps=num_warps,
    )
    return center, edge
