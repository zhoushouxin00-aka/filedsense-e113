"""FP32 residual and its two adjoints on the exact S/D edge permutation."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=("count", "width", "row_stride", "slot_stride", "feature_stride"))
def _canonical_write(base, dense, scale, edge_ids, positions, result,
                     count, width, row_stride, slot_stride, feature_stride,
                     FEATURES: tl.constexpr, BLOCK: tl.constexpr,
                     WITH_BASE: tl.constexpr, WITH_DENSE: tl.constexpr):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    local_edge, column = flat // FEATURES, flat % FEATURES
    valid = local_edge < count
    edge = tl.load(edge_ids + local_edge, valid, other=0).to(tl.int32)
    canonical = edge * FEATURES + column
    factor = tl.load(scale)
    if WITH_DENSE:
        position = tl.load(positions + local_edge, valid, other=0).to(tl.int32)
        dense_offset = (position // width) * row_stride + (position % width) * slot_stride + column * feature_stride
        value = tl.load(dense + dense_offset, valid, other=0.0)
    else:
        value = tl.full((BLOCK,), 0.0, tl.float32)
    if WITH_BASE:
        residual = tl.load(base + canonical, valid, other=0.0)
        value = residual + factor * value
    else:
        value = value * factor
    tl.store(result + canonical, value, valid)


@triton.jit(do_not_specialize=("slots", "row_stride", "feature_stride"))
def _dense_gradient(upstream, scale, inverse, output, slots, row_stride, feature_stride,
                    FEATURES: tl.constexpr, BLOCK: tl.constexpr):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot, column = flat // FEATURES, flat % FEATURES
    valid = slot < slots
    edge = tl.load(inverse + slot, valid, other=-1)
    occupied = edge >= 0
    value = tl.load(upstream + tl.maximum(edge, 0) * row_stride + column * feature_stride, occupied, other=0.0)
    scaled = value * tl.load(scale)
    # The original IndexSelectBackward sums into a zero-initialized slot.
    scaled = tl.inline_asm_elementwise("add.rn.f32 $0, $1, 0f00000000;", "=f,f", [scaled],
                                       dtype=tl.float32, is_pure=True, pack=1)
    tl.store(output + flat, tl.where(occupied, scaled, 0.0), valid)


def _write(result, base, outputs, scale, plan, *, block=512, num_warps=4):
    features = result.shape[1]
    for dense, (_, width, ids, positions) in zip(outputs, plan.buckets, strict=True):
        if ids.numel() == 0:
            continue
        strides = dense.stride() if dense is not None else (0, 0, 0)
        _canonical_write[(triton.cdiv(ids.numel() * features, block),)](
            result if base is None else base, result if dense is None else dense, scale, ids, positions, result,
            ids.numel(), width, *strides, features, block, base is not None, dense is not None,
            num_warps=num_warps, enable_fp_fusion=False,
        )
    return result


def launch_readout(edges, scale, plan, dense_outputs):
    return _write(edges.new_empty(edges.shape), edges, dense_outputs, scale, plan)


def launch_adjoint(grad, scale, plan, *, block=512, num_warps=4):
    features = grad.shape[1]
    parts = []
    for (rows, width, _, _), inverse in zip(plan.buckets, plan.inverse, strict=True):
        result = grad.new_empty((rows, width, features))
        _dense_gradient[(triton.cdiv(result.numel(), block),)](
            grad, scale, inverse, result, rows * width, *grad.stride(), features, block,
            num_warps=num_warps, enable_fp_fusion=False,
        )
        parts.append(result)
    return tuple(parts)


def launch_adjoint_transpose(directions, scale, plan, features):
    return _write(scale.new_empty((plan.num_edges, features)), None, directions, scale, plan)
