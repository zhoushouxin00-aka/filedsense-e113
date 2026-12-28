"""Fused rowwise double VJP for affine FP32 RMSNorm."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_terms(X, W, G, S, Q2, W2, DX, DW, DG, row, col, active,
               width: tl.constexpr, keep_rows: tl.constexpr,
               has_x_direction: tl.constexpr, has_weight_direction: tl.constexpr,
               needs_x: tl.constexpr, needs_weight: tl.constexpr, needs_upstream: tl.constexpr):
    index = row * width + col
    x = tl.load(X + index, active, other=0.0)
    dy = tl.load(G + index, active, other=0.0)
    r = tl.load(S + row, active, other=0.0)
    r2 = r * r
    r3 = r2 * r

    if has_x_direction:
        v = tl.load(Q2 + index, active, other=0.0)
        w = tl.load(W + col)
        scaled = dy * w
        x_r3_over_width = (x * r3) * (1.0 / width)
        cotangent_q = tl.sum((-v) * x_r3_over_width, axis=-1, keep_dims=keep_rows)
        cotangent_scaled = (v * r) + (cotangent_q * x)
        if needs_x:
            q = tl.sum(x * scaled, axis=-1, keep_dims=keep_rows)
            cotangent_x_r3 = ((-v) * q) * (1.0 / width)
            dx = (cotangent_q * scaled) + (cotangent_x_r3 * r3)
            dr = tl.sum(v * scaled, axis=-1, keep_dims=keep_rows)
            dr += (3.0 * r2) * tl.sum(cotangent_x_r3 * x, axis=-1, keep_dims=keep_rows)
        if needs_weight:
            tl.store(DW + index, cotangent_scaled * dy, active)
        if needs_upstream:
            dg = cotangent_scaled * w
    else:
        dx = tl.full(x.shape, 0.0, tl.float32)
        dr = 0.0
        dg = tl.full(x.shape, 0.0, tl.float32)
        x_r3_over_width = (x * r3) * (1.0 / width)

    if has_weight_direction:
        eta = tl.load(W2 + col)
        if needs_x:
            weighted_grad = eta * dy
            dx += weighted_grad * r
            dr += tl.sum(weighted_grad * x, axis=-1, keep_dims=keep_rows)
        if needs_upstream:
            dg += eta * (x * r)

    if needs_x:
        tl.store(DX + index, dx + ((-x_r3_over_width) * dr), active)
    if needs_upstream:
        tl.store(DG + index, dg, active)


@triton.jit
def _double_vjp(X, W, G, S, Q2, W2, DX, DW, DG, n_rows,
                width: tl.constexpr, rows_per_program: tl.constexpr,
                has_x_direction: tl.constexpr, has_weight_direction: tl.constexpr,
                needs_x: tl.constexpr, needs_weight: tl.constexpr, needs_upstream: tl.constexpr):
    col = tl.arange(0, width)
    if rows_per_program == 1:
        row = tl.program_id(0)
        _row_terms(X, W, G, S, Q2, W2, DX, DW, DG, row, col, True, width, False,
                   has_x_direction, has_weight_direction, needs_x, needs_weight, needs_upstream)
    else:
        row = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)
        _row_terms(X, W, G, S, Q2, W2, DX, DW, DG, row[:, None], col[None, :], row[:, None] < n_rows,
                   width, True, has_x_direction, has_weight_direction, needs_x, needs_weight, needs_upstream)


def launch_double_vjp(x, weight, upstream, inv_rms, dx_direction, weight_direction,
                      grad_x, weight_contributions, grad_upstream, *, rows_per_program, num_warps):
    n_rows = x.numel() // x.shape[-1]
    return _double_vjp[(triton.cdiv(n_rows, rows_per_program),)](
        x, weight, upstream, inv_rms, x if dx_direction is None else dx_direction,
        weight if weight_direction is None else weight_direction,
        x if grad_x is None else grad_x, x if weight_contributions is None else weight_contributions,
        upstream if grad_upstream is None else grad_upstream,
        n_rows, x.shape[-1], rows_per_program, dx_direction is not None, weight_direction is not None,
        grad_x is not None, weight_contributions is not None, grad_upstream is not None,
        num_warps=num_warps, enable_fp_fusion=False,
    )


def double_vjp(x, weight, upstream, inv_rms, dx_direction, weight_direction,
               *, needs_x=True, needs_weight=True, needs_upstream=True, rows_per_program=1, num_warps=4):
    grad_x = torch.empty_like(x) if needs_x else None
    grad_upstream = torch.empty_like(upstream) if needs_upstream else None
    has_weight_gradient = needs_weight and dx_direction is not None
    weight_contributions = torch.empty_like(x) if has_weight_gradient else None
    launch_double_vjp(
        x, weight, upstream, inv_rms, dx_direction, weight_direction,
        grad_x, weight_contributions, grad_upstream, rows_per_program=rows_per_program, num_warps=num_warps,
    )
    grad_weight = weight_contributions.sum(dim=tuple(range(x.ndim - 1))) if has_weight_gradient else None
    return grad_x, grad_weight, grad_upstream
