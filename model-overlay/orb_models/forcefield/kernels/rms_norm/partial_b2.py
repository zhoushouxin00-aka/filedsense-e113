"""Isolated width-256 RMSNorm double VJP with two-row weight partials."""

import torch
import triton
import triton.language as tl


@triton.jit
def _paired_rows(X, W, G, S, V, ETA, DX, PARTIAL, DG, rows,
                 HAS_WEIGHT_DIRECTION: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * 2 + tl.arange(0, 2)
    col = tl.arange(0, 256)
    active = row[:, None] < rows
    index = row[:, None] * 256 + col[None, :]
    x = tl.load(X + index, active, other=0.0)
    dy = tl.load(G + index, active, other=0.0)
    v = tl.load(V + index, active, other=0.0)
    w = tl.load(W + col)[None, :]
    r = tl.load(S + row, row < rows, other=0.0)[:, None]
    r2 = r * r
    r3 = r2 * r

    scaled = dy * w
    x_r3_over_width = (x * r3) * (1.0 / 256)
    cotangent_q = tl.sum((-v) * x_r3_over_width, axis=1, keep_dims=True)
    cotangent_scaled = (v * r) + (cotangent_q * x)
    q = tl.sum(x * scaled, axis=1, keep_dims=True)
    cotangent_x_r3 = ((-v) * q) * (1.0 / 256)
    dx = (cotangent_q * scaled) + (cotangent_x_r3 * r3)
    dr = tl.sum(v * scaled, axis=1, keep_dims=True)
    dr += (3.0 * r2) * tl.sum(cotangent_x_r3 * x, axis=1, keep_dims=True)
    dg = cotangent_scaled * w

    if HAS_WEIGHT_DIRECTION:
        eta = tl.load(ETA + col)[None, :]
        weighted_grad = eta * dy
        dx += weighted_grad * r
        dr += tl.sum(weighted_grad * x, axis=1, keep_dims=True)
        dg += eta * (x * r)

    tl.store(DX + index, dx + ((-x_r3_over_width) * dr), active)
    tl.store(DG + index, dg, active)
    weight_partial = tl.sum(cotangent_scaled * dy, axis=0)
    tl.store(PARTIAL + tile * 256 + col, weight_partial)


def launch(x, weight, upstream, inv_rms, dx_direction, weight_direction,
           grad_x, weight_partials, grad_upstream, *, num_warps):
    rows = x.numel() // 256
    _paired_rows[(triton.cdiv(rows, 2),)](
        x, weight, upstream, inv_rms, dx_direction,
        x if weight_direction is None else weight_direction,
        grad_x, weight_partials, grad_upstream, rows, weight_direction is not None,
        num_warps=num_warps, enable_fp_fusion=False,
    )


def double_vjp(x, weight, upstream, inv_rms, dx_direction, weight_direction, *, num_warps=None):
    """Return dX, dWeight and dUpstream for a contiguous width-256 replay."""
    if (x.ndim not in (2, 3) or x.shape[-1] != 256 or x.numel() == 0
            or upstream.shape != x.shape or dx_direction is None or dx_direction.shape != x.shape
            or weight.shape != (256,)
            or inv_rms.numel() != x.numel() // 256
            or weight_direction is not None and weight_direction.shape != weight.shape):
        raise ValueError("Expected width-256 RMSNorm B2 operands")
    tensors = (x, weight, upstream, inv_rms, dx_direction)
    if weight_direction is not None:
        tensors += (weight_direction,)
    if not all(t.device == x.device and t.dtype == torch.float32 and t.is_contiguous() for t in tensors):
        raise ValueError("Expected contiguous FP32 operands on one device")
    if num_warps is None:
        num_warps = 1 if x.ndim == 3 else 2
    grad_x = torch.empty_like(x)
    grad_upstream = torch.empty_like(upstream)
    partials = torch.empty((triton.cdiv(x.numel() // 256, 2), 256), device=x.device, dtype=x.dtype)
    launch(x, weight, upstream, inv_rms, dx_direction, weight_direction,
           grad_x, partials, grad_upstream, num_warps=num_warps)
    return grad_x, partials.sum(dim=0), grad_upstream
