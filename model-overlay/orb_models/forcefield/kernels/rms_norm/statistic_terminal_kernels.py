"""Fuse terminal RMSNorm pointwise passes while retaining ATen reductions."""

import torch
import triton
import triton.language as tl


_BLOCK = 1024


@triton.jit(do_not_specialize=("elements",))
def _reduction_products(
    X, Upstream, Weight, Inv, RowProduct, WeightProduct, elements,
    width: tl.constexpr, block: tl.constexpr, row_needed: tl.constexpr, weight_needed: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    x = tl.load(X + offset, valid, 0.0)
    upstream = tl.load(Upstream + offset, valid, 0.0)
    if row_needed:
        weight = tl.load(Weight + offset % width)
        scaled = upstream * weight
        tl.store(RowProduct + offset, x * scaled, valid)
    if weight_needed:
        inv = tl.load(Inv + offset // width, valid, 0.0)
        normalized = x * inv
        tl.store(WeightProduct + offset, upstream * normalized, valid)


@triton.jit(do_not_specialize=("elements",))
def _input_gradient(
    X, Weight, Inv, InvCubed, Upstream, Cross, StatDirection, Result, elements,
    width: tl.constexpr, block: tl.constexpr, has_direct: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    row = offset // width
    x = tl.load(X + offset, valid, 0.0)
    cubed = tl.load(InvCubed + row, valid, 0.0)
    statistic_direction = tl.load(StatDirection + row, valid, 0.0)
    # Both supported widths are powers of two. ATen division by that
    # scalar has the same FP32 result as multiplying by its reciprocal.
    coefficient = (x * cubed) * (1.0 / width)
    from_statistic = (-coefficient) * statistic_direction
    if has_direct:
        inv = tl.load(Inv + row, valid, 0.0)
        upstream = tl.load(Upstream + offset, valid, 0.0)
        weight = tl.load(Weight + offset % width)
        cross = tl.load(Cross + row, valid, 0.0)
        scaled = upstream * weight
        direct = (inv * scaled) - (coefficient * cross)
        result = direct + from_statistic
    else:
        result = from_statistic
    tl.store(Result + offset, result, valid)


def terminal_vjp(x, weight, inv_rms, upstream, inv_rms_grad, *, needs_x, needs_weight):
    width = x.shape[-1]
    elements = x.numel()
    grid = (triton.cdiv(elements, _BLOCK),)
    row_needed = needs_x and upstream is not None
    weight_needed = needs_weight and upstream is not None
    cross = weight_grad = None
    if row_needed or weight_needed:
        row_products = torch.empty_like(x) if row_needed else x
        weight_products = torch.empty_like(x) if weight_needed else x
        _reduction_products[grid](
            x, upstream, weight, inv_rms, row_products, weight_products, elements,
            width, _BLOCK, row_needed, weight_needed, num_warps=4, enable_fp_fusion=False,
        )
        if row_needed:
            cross = row_products.sum(dim=-1, keepdim=True)
        if weight_needed:
            weight_grad = weight_products.sum(dim=tuple(range(x.ndim - 1)))
    input_grad = None
    if needs_x:
        inv_cubed = inv_rms.pow(3)
        input_grad = torch.empty_like(x)
        _input_gradient[grid](
            x, weight, inv_rms, inv_cubed, x if upstream is None else upstream,
            inv_rms if cross is None else cross, inv_rms_grad, input_grad, elements,
            width, _BLOCK, row_needed, num_warps=4, enable_fp_fusion=False,
        )
    return input_grad, weight_grad
