"""Input-only RMSNorm VJP and its exact-order derivative."""

from pathlib import Path
import torch
import triton
import triton.language as tl

from .statistic_terminal_kernels import _BLOCK, _reduction_products, _ensure_exact_rms_lib


def _can_use_cuda_exact(*tensors, width: int) -> bool:
    return (
        width in (256, 1024)
        and _ensure_exact_rms_lib()
        and all(
            t is None or (t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() and t.data_ptr() % 16 == 0)
            for t in tensors
        )
    )


@triton.jit(do_not_specialize=("elements",))
def _first_output(
    X, Weight, Upstream, Inv, InvCubed, Cross, Output, elements, width: tl.constexpr, block: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    row = offset // width
    x = tl.load(X + offset, valid, 0.0)
    weight = tl.load(Weight + offset % width)
    upstream = tl.load(Upstream + offset, valid, 0.0)
    inv = tl.load(Inv + row, valid, 0.0)
    cubed = tl.load(InvCubed + row, valid, 0.0)
    cross = tl.load(Cross + row, valid, 0.0)
    # The direct term and tiny RMS correction are independently rounded in ATen.
    # Keep the epilogue scalar on SM120, where Triton otherwise packs both
    # arithmetic paths into the same floating-point instructions.
    result = tl.inline_asm_elementwise(
        """{
            .reg .f32 direct, correction;
            mul.rn.f32 direct, $1, $2;
            mul.rn.f32 direct, direct, $3;
            mul.rn.f32 correction, $4, $5;
            mul.rn.f32 correction, correction, $7;
            mul.rn.f32 correction, correction, $6;
            sub.rn.f32 $0, direct, correction;
        }""",
        constraints="=f,f,f,f,f,f,f,f",
        args=[upstream, weight, inv, x, cubed, cross, 1.0 / width],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(Output + offset, result, valid)


@triton.jit(do_not_specialize=("elements",))
def _second_row_terms(
    X, Weight, Upstream, Direction, InvCubed, Cross, CrossTerms, DirectInvTerms,
    CubedInvTerms, elements, width: tl.constexpr, block: tl.constexpr, needs_inv: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    row = offset // width
    x = tl.load(X + offset, valid, 0.0)
    direction = tl.load(Direction + offset, valid, 0.0)
    cubed = tl.load(InvCubed + row, valid, 0.0)
    coefficient = (x * cubed) * (1.0 / width)
    tl.store(CrossTerms + offset, (-direction) * coefficient, valid)
    if needs_inv:
        w = tl.load(Weight + offset % width)
        upstream = tl.load(Upstream + offset, valid, 0.0)
        cross = tl.load(Cross + row, valid, 0.0)
        scaled = upstream * w
        pre_coeff_bar = ((-direction) * cross) * (1.0 / width)
        tl.store(DirectInvTerms + offset, direction * scaled, valid)
        tl.store(CubedInvTerms + offset, pre_coeff_bar * x, valid)


@triton.jit(do_not_specialize=("elements",))
def _second_output_terms(
    X, Weight, Upstream, Direction, Inv, InvCubed, Cross, CrossBar,
    GradUpstream, GradX, WeightTerms, elements, width: tl.constexpr, block: tl.constexpr,
    needs_upstream: tl.constexpr, needs_x: tl.constexpr, needs_weight: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    row = offset // width
    cross_bar = tl.load(CrossBar + row, valid, 0.0)
    direction = tl.load(Direction + offset, valid, 0.0)
    if needs_x:
        w = tl.load(Weight + offset % width)
        upstream = tl.load(Upstream + offset, valid, 0.0)
        cross = tl.load(Cross + row, valid, 0.0)
        cubed = tl.load(InvCubed + row, valid, 0.0)
        scaled = upstream * w
        pre_coeff_bar = ((-direction) * cross) * (1.0 / width)
        tl.store(GradX + offset, (cross_bar * scaled) + (pre_coeff_bar * cubed), valid)
    if needs_upstream or needs_weight:
        inv = tl.load(Inv + row, valid, 0.0)
        x = tl.load(X + offset, valid, 0.0)
        scaled_bar = (direction * inv) + (cross_bar * x)
        if needs_upstream:
            w = tl.load(Weight + offset % width)
            tl.store(GradUpstream + offset, scaled_bar * w, valid)
        if needs_weight:
            upstream = tl.load(Upstream + offset, valid, 0.0)
            tl.store(WeightTerms + offset, scaled_bar * upstream, valid)


def input_first(x, weight, upstream, inv):
    width = x.shape[-1]
    if _can_use_cuda_exact(x, weight, upstream, width=width) and inv.is_contiguous():
        return torch.ops.e113_c_rms_input_exact.input_first(x, weight, upstream, inv)
    elements = x.numel()
    grid = (triton.cdiv(elements, _BLOCK),)
    row_products = torch.empty_like(x)
    _reduction_products[grid](
        x, upstream, weight, inv, row_products, x, elements,
        width, _BLOCK, True, False, num_warps=4, enable_fp_fusion=False,
    )
    cross = row_products.sum(dim=-1, keepdim=True)
    inv_cubed = inv.pow(3)
    output = torch.empty_like(x)
    _first_output[grid](
        x, weight, upstream, inv, inv_cubed, cross, output, elements,
        width, _BLOCK, num_warps=4, enable_fp_fusion=False,
    )
    return output, cross, inv_cubed


def input_second(x, weight, upstream, inv, direction, cross, inv_cubed, *, needed):
    needs_x, needs_weight, needs_upstream, needs_inv = needed
    width = x.shape[-1]
    if (
        _can_use_cuda_exact(x, weight, upstream, direction, width=width)
        and inv.is_contiguous()
        and cross.is_contiguous()
        and inv_cubed.is_contiguous()
    ):
        gx, gw, gu, ginv = torch.ops.e113_c_rms_input_exact.input_second(
            x, weight, upstream, inv, direction, cross, inv_cubed,
            bool(needs_x), bool(needs_weight), bool(needs_upstream), bool(needs_inv),
        )
        return (
            gx if needs_x else None,
            gw if needs_weight else None,
            gu if needs_upstream else None,
            ginv if needs_inv else None,
        )
    elements = x.numel()
    grid = (triton.cdiv(elements, _BLOCK),)
    cross_terms = torch.empty_like(x)
    direct_inv_terms = torch.empty_like(x) if needs_inv else x
    cubed_inv_terms = torch.empty_like(x) if needs_inv else x
    _second_row_terms[grid](
        x, weight, upstream, direction, inv_cubed, cross, cross_terms,
        direct_inv_terms, cubed_inv_terms, elements, width, _BLOCK, needs_inv,
        num_warps=4, enable_fp_fusion=False,
    )
    cross_bar = cross_terms.sum(dim=-1, keepdim=True)
    grad_inv = None
    if needs_inv:
        direct_inv_bar = direct_inv_terms.sum(dim=-1, keepdim=True)
        cubed_inv_bar = cubed_inv_terms.sum(dim=-1, keepdim=True)
        grad_inv = direct_inv_bar + cubed_inv_bar * (3.0 * inv.pow(2))
    grad_x = torch.empty_like(x) if needs_x else None
    grad_upstream = torch.empty_like(x) if needs_upstream else None
    weight_terms = torch.empty_like(x) if needs_weight else None
    if needs_upstream or needs_x or needs_weight:
        _second_output_terms[grid](
            x, weight, upstream, direction, inv, inv_cubed, cross, cross_bar,
            x if grad_upstream is None else grad_upstream, x if grad_x is None else grad_x,
            x if weight_terms is None else weight_terms, elements,
            width, _BLOCK, needs_upstream, needs_x, needs_weight,
            num_warps=4, enable_fp_fusion=False,
        )
    grad_weight = None if weight_terms is None else weight_terms.sum(dim=tuple(range(x.ndim - 1)))
    return grad_x, grad_weight, grad_upstream, grad_inv
