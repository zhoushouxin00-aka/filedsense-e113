"""Strict scalar FP32 batched products for the dense C width-32 graph."""

from functools import cache

import torch
import triton
import triton.language as tl

from .native_prefix_pack import _TORCH_COMMIT
from ..shape_routes import capture_site, record


SCHEDULES = {
    "m16n16-h1-w2": (16, 16, 1, 2),
    "m16n32-h1-w4": (16, 32, 1, 4),
    "m32n32-h1-w4": (32, 32, 1, 4),
    "m16n16-h2-w4": (16, 16, 2, 4),
    "m16n32-h2-w4": (16, 32, 2, 4),
    "m16n16-h4-w4": (16, 16, 4, 4),
}
_WINNER = "m32n32-h1-w4"
TRAINING_VECTOR_SCHEDULE = "4x2-swizzled"
TRAINING_PAIRED_SCHEDULE = "paired-adjoint-4x4"


@triton.jit(do_not_specialize=("heads",))
def _strict_bmm(left, right, result, heads, lb: tl.constexpr, lm: tl.constexpr, lk: tl.constexpr,
                rb: tl.constexpr, rk: tl.constexpr, rn: tl.constexpr,
                TILE_M: tl.constexpr, TILE_N: tl.constexpr, TILE_H: tl.constexpr):
    head = tl.program_id(0) * TILE_H + tl.arange(0, TILE_H)
    tile = tl.program_id(1)
    row = tile // (32 // TILE_N) * TILE_M + tl.arange(0, TILE_M)
    col = tile % (32 // TILE_N) * TILE_N + tl.arange(0, TILE_N)
    contract = tl.arange(0, 32)
    left_offset = head[:, None, None] * lb + row[None, :, None] * lm + contract[None, None, :] * lk
    right_offset = head[:, None, None] * rb + contract[None, :, None] * rk + col[None, None, :] * rn
    active = head[:, None, None] < heads
    lhs = tl.load(left + left_offset, active, other=0.0)
    rhs = tl.load(right + right_offset, active, other=0.0)
    product = tl.dot(lhs, rhs, input_precision="ieee", out_dtype=tl.float32)
    output_offset = (head[:, None, None] * 32 + row[None, :, None]) * 32 + col[None, None, :]
    tl.store(result + output_offset, product, active)


def eligible(left, right):
    return (
        type(left) is torch.Tensor and type(right) is torch.Tensor
        and left.is_cuda and right.device == left.device and left.shape == right.shape
        and left.ndim == 3 and left.shape[1:] == (32, 32) and left.shape[0] > 0
        and left.numel() < 2**31
        and not torch.is_autocast_enabled("cuda") and not torch.backends.cuda.matmul.allow_tf32
        and all(t.dtype == torch.float32 and t.layout == torch.strided
                and not t.is_conj() and not t.is_neg() and not t._is_zerotensor()
                and sum((size - 1) * stride for size, stride in zip(t.shape, t.stride())) < 2**31
                for t in (left, right))
    )


def launch(left, right, *, schedule):
    """Return one contiguous product per head, with the full K=32 contraction in one CTA."""
    tile_m, tile_n, tile_h, warps = SCHEDULES[schedule]
    heads = left.shape[0]
    result = left.new_empty(left.shape)
    _strict_bmm[(triton.cdiv(heads, tile_h), (32 // tile_m) * (32 // tile_n))](
        left, right, result, heads, *left.stride(), *right.stride(), tile_m, tile_n, tile_h,
        num_warps=warps, enable_fp_fusion=False,
    )
    return result


@cache
def _runtime_supported(device):
    return torch.version.git_version == _TORCH_COMMIT and torch.cuda.get_device_capability(device) == (12, 0)


def _run(left, right, order, origin, vector_bmm=None):
    stage = "F" if order == 0 else f"B{order}"
    context = ()
    if vector_bmm is not None:
        result = vector_bmm(left, right)
        if result is not None:
            record("c_w32_bmm", stage, "custom_kernel", TRAINING_VECTOR_SCHEDULE, (left, right), site=origin)
            return result
        context = ("vector_layout_guard",)
    result = launch(left, right, schedule=_WINNER)
    record("c_w32_bmm", stage, "custom_kernel", _WINNER, (left, right), context=context, site=origin)
    return result


def _save_context(ctx, left, right, order, origin, vector_bmm, paired_adjoint):
    ctx.save_for_backward(left, right)
    ctx.set_materialize_grads(False)
    ctx.order = order
    ctx.origin = origin
    ctx.vector_bmm = vector_bmm
    ctx.paired_adjoint = paired_adjoint


class _StrictBmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, order, origin, vector_bmm=None, paired_adjoint=None):
        _save_context(ctx, left, right, order, origin, vector_bmm, paired_adjoint)
        return _run(left, right, order, origin, vector_bmm)

    @staticmethod
    def backward(ctx, upstream):
        arity = len(ctx.needs_input_grad)
        if upstream is None:
            return (None,) * arity
        left, right = ctx.saved_tensors
        need_left, need_right = ctx.needs_input_grad[:2]
        order = ctx.order + 1
        pair = ctx.paired_adjoint
        if pair is not None and need_left and need_right:
            with torch.no_grad():
                both = pair(left, right, upstream)
            if both is not None:
                record("c_w32_bmm", f"B{order}", "custom_kernel", TRAINING_PAIRED_SCHEDULE,
                       (left, right, upstream), site=ctx.origin)
                grad_right, grad_left = both
                if torch.is_grad_enabled():
                    # Reattach the two original edges in native creation order.
                    metadata = order, ctx.origin, ctx.vector_bmm, pair
                    grad_right = _CachedBmm.apply(left.transpose(-2, -1), upstream, *metadata, grad_right)
                    grad_left = _CachedBmm.apply(upstream, right.transpose(-2, -1), *metadata, grad_left)
                return (grad_left, grad_right) + (None,) * (arity - 2)
        # Match BmmBackward's node creation order for connected higher derivatives.
        grad_right = bmm(left.transpose(-2, -1), upstream, order=order, origin=ctx.origin,
                         vector_bmm=ctx.vector_bmm, paired_adjoint=pair) if need_right else None
        grad_left = bmm(upstream, right.transpose(-2, -1), order=order, origin=ctx.origin,
                        vector_bmm=ctx.vector_bmm, paired_adjoint=pair) if need_left else None
        return (grad_left, grad_right) + (None,) * (arity - 2)


class _CachedBmm(_StrictBmm):
    @staticmethod
    def forward(ctx, left, right, order, origin, vector_bmm, paired_adjoint, value):
        _save_context(ctx, left, right, order, origin, vector_bmm, paired_adjoint)
        return value


def bmm(left, right, *, order=0, origin=None, vector_bmm=None, paired_adjoint=None):
    """Use the qualified schedule with the native real-valued BMM adjoint formula."""
    if origin is None:
        origin = capture_site() or ()
    if eligible(left, right) and _runtime_supported(left.device):
        if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
            if paired_adjoint is not None:
                return _StrictBmm.apply(left, right, order, origin, vector_bmm, paired_adjoint)
            if vector_bmm is None:
                return _StrictBmm.apply(left, right, order, origin)
            return _StrictBmm.apply(left, right, order, origin, vector_bmm)
        return _run(left, right, order, origin, vector_bmm)
    stage = "F" if order == 0 else f"B{order}"
    record("c_w32_bmm", stage, "native", "precision_or_layout_guard", (left, right), site=origin)
    return torch.bmm(left, right)


def dense_product(left, right, *, vector_bmm=None, paired_adjoint=None):
    # The native 4D W32 matmul collapses these equal batch and head dimensions.
    flat = bmm(left.flatten(0, 1), right.flatten(0, 1), vector_bmm=vector_bmm, paired_adjoint=paired_adjoint)
    return flat.unflatten(0, left.shape[:2])
