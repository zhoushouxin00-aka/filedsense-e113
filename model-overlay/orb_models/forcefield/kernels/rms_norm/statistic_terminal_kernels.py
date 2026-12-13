"""Fuse terminal RMSNorm pointwise passes while retaining ATen reductions."""

from pathlib import Path
import torch
import triton
import triton.language as tl


_BLOCK = 1024
_LIB_LOADED = False


def _ensure_exact_rms_lib() -> bool:
    global _LIB_LOADED
    if _LIB_LOADED:
        return True
    lib = Path(__file__).resolve().parents[5] / "other-optimization" / "captures" / "c-rms-input-exact-sm120.so"
    if not lib.is_file():
        return False
    torch.ops.load_library(str(lib))
    _LIB_LOADED = True
    return True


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
    has_up = upstream is not None
    if (
        width in (256, 1024)
        and _ensure_exact_rms_lib()
        and x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and x.data_ptr() % 16 == 0
        and weight.is_cuda and weight.dtype == torch.float32 and weight.is_contiguous() and weight.data_ptr() % 16 == 0
        and (not has_up or (upstream.is_cuda and upstream.dtype == torch.float32 and upstream.is_contiguous() and upstream.data_ptr() % 16 == 0))
        and inv_rms.is_contiguous() and inv_rms_grad.is_contiguous()
    ):
        ig, wg = torch.ops.e113_c_rms_input_exact.terminal_vjp(
            x, weight, inv_rms, x if upstream is None else upstream,
            has_up, inv_rms_grad, bool(needs_x), bool(needs_weight),
        )
        return (ig if needs_x else None, wg if (needs_weight and has_up) else None)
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
