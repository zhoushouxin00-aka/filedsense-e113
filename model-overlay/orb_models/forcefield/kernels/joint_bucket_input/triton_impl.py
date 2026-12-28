"""Join the original packed cotangents and residual in one canonical write."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=("rows", "row_stride", "feature_stride"))
def _copy_center_bits(center, output, rows, row_stride, feature_stride,
                      FEATURES: tl.constexpr, BLOCK: tl.constexpr):
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, feature = element // FEATURES, element % FEATURES
    valid = row < rows
    source = center.to(tl.pointer_type(tl.int32)) + row * row_stride + feature * feature_stride
    destination = output.to(tl.pointer_type(tl.int32)) + element
    tl.store(destination, tl.load(source, valid, other=0), valid)


def launch_center_copy(center):
    rows, features = center.shape
    output = center.new_empty((rows, features))
    block = 512
    _copy_center_bits[(triton.cdiv(output.numel(), block),)](
        center, output, rows, *center.stride(), features, block,
        num_warps=4,
    )
    return output


@triton.jit
def _read_part(pointer, token, col, active, block: tl.constexpr, width, s0, s1, s2,
               has_part: tl.constexpr):
    if has_part:
        address = (token // width) * s0 + (token % width) * s1 + col * s2
        return tl.load(pointer + address, active, other=0.0)
    return tl.full((block,), 0.0, tl.float32)


_DYNAMIC = ("edges", "residual_row", "residual_feature",
            "aw", "a0", "a1", "a2", "bw", "b0", "b1", "b2",
            "cw", "c0", "c1", "c2", "dw", "d0", "d1", "d2")


@triton.jit(do_not_specialize=_DYNAMIC)
def _join(bucket, offset, residual, part_a, part_b, part_c, part_d, output, edges,
          residual_row, residual_feature, aw, a0, a1, a2, bw, b0, b1, b2,
          cw, c0, c1, c2, dw, d0, d1, d2,
          FEATURES: tl.constexpr, BLOCK: tl.constexpr, RESIDUAL: tl.constexpr,
          HAS_A: tl.constexpr, HAS_B: tl.constexpr, HAS_C: tl.constexpr, HAS_D: tl.constexpr):
    elem = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    edge, col = elem // FEATURES, elem % FEATURES
    valid = edge < edges
    bid = tl.load(bucket + edge, valid, other=-1)
    token = tl.load(offset + edge, valid, other=0)
    a = _read_part(part_a, token, col, valid & (bid == 0), BLOCK, aw, a0, a1, a2, HAS_A)
    b = _read_part(part_b, token, col, valid & (bid == 1), BLOCK, bw, b0, b1, b2, HAS_B)
    c = _read_part(part_c, token, col, valid & (bid == 2), BLOCK, cw, c0, c1, c2, HAS_C)
    d = _read_part(part_d, token, col, valid & (bid == 3), BLOCK, dw, d0, d1, d2, HAS_D)
    value = tl.where(bid < 2, tl.where(bid == 0, a, b), tl.where(bid == 2, c, d))
    if RESIDUAL:
        value = value + tl.load(residual + edge * residual_row + col * residual_feature, valid, other=0.0)
    if HAS_A + HAS_B + HAS_C + HAS_D > 1:
        # The other active bucket contributed positive zero at this row.
        value = tl.where(value == 0.0, 0.0, value)
    tl.store(output + elem, value, valid)


def launch_join(residual, parts, plan):
    parts = (*parts, *((None,) * (4 - len(parts))))
    template = next(value for value in parts if value is not None)
    features = template.shape[-1]
    out = template.new_empty((plan.num_edges, features))
    residual_strides = residual.stride() if residual is not None else (0, 0)
    indexing = tuple(value for part in parts
                     for value in ((part.shape[1], *part.stride()) if part is not None else (1, 0, 0, 0)))
    _join[(triton.cdiv(out.numel(), 512),)](
        plan.edge_bucket, plan.edge_offset, residual, *parts, out, plan.num_edges,
        *residual_strides, *indexing, features, 512, residual is not None, *(part is not None for part in parts),
        enable_fp_fusion=False, num_warps=4,
    )
    return out
