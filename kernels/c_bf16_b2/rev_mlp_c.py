"""C-phase (double-backward) BF16-B2 Reverse-Edge R MLP+residual block (512 -> SiLU -> 512 -> 256 + res).

In C phase, ReverseFusion.forward runs:
  1. packed, residual = prepare_reverse(edges, baseline, cutoff, reverse, valid, verified=...)
  2. normalized = exact_norm(self.norm, packed)          # [E, 512] FP32 (e113_reverse_norm_terminal_affine)
  3. return c_reverse_mlp_residual(self, normalized, residual)

This module provides a drop-in twice-differentiable replacement for step 3 (which holds 100% of R\x27s
GEMM FLOPs and ~85%+ of R\x27s B2 time):
  * Forward & B1 (forces = -dE/dx): exact TF32/FP32 GEMMs + exact FP32 SiLU + exact FP32 bias+residual,
    unchanged vs native-tf32-but-other within TF32 rounding.
  * B2 (loss.backward through B1 + Fwd): 100% BF16-resident activations/gradients and 8 BF16
    tensor-core cuBLASLt GEMMs (FP32 accumulate, FP32 SiLU B2 & bias sums & parameter gradients).
  * Memory: saves only BF16 copies for B2 (x_bf16, p_bf16, h_bf16, dy_bf16, dh_bf16, dp_bf16);
    p_f32 is released immediately after B1 completes (when release_p_f32=True), cutting saved
    MLP activation VRAM by ~50%.
  * Autograd plumbing: _RevMlpCFwdNode returns (y, p_tok); _RevMlpCB1Node takes (dy, w1, w2, p_tok)
    and returns (dx, dres_view) so u_res fuses directly into d_dy = u_h @ W2^T + u_res (cuBLASLt beta=1)
    and d_p_b1 routes natively into _RevMlpCFwdNode.backward(dy_b2, d_p_b1) -> exactly 8 B2 GEMMs.
"""
from __future__ import annotations

from collections import Counter
import torch
import torch.nn.functional as F

from .edge_ffn_c import (
    _cublas_tf32_mode,
    _ensure_contig_aligned16,
    _load_real_c_libs,
    load_c_bf16_b2_library,
)

REV_OP_COUNTS: Counter = Counter()


def get_c_rev_bf16_b2_stats() -> dict[str, int]:
    return {
        "c_rev_bf16_b2_fwd": int(REV_OP_COUNTS["c_rev_bf16_b2_fwd"]),
        "c_rev_bf16_b2_b1": int(REV_OP_COUNTS["c_rev_bf16_b2_b1"]),
        "c_rev_bf16_b2_b2_from_b1": int(REV_OP_COUNTS["c_rev_bf16_b2_b2_from_b1"]),
        "c_rev_bf16_b2_b2_from_fwd": int(REV_OP_COUNTS["c_rev_bf16_b2_b2_from_fwd"]),
    }


def reset_c_rev_bf16_b2_stats() -> None:
    REV_OP_COUNTS.clear()


# -----------------------------------------------------------------------------
# Pure-PyTorch / FP64 reference math for exact 2-node B1/B2 plumbing tests
# -----------------------------------------------------------------------------
def _silu_fwd_py(p: torch.Tensor) -> torch.Tensor:
    return p * torch.sigmoid(p)


def _silu_b1_py(p: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(p)
    return dh * s * (1.0 + p * (1.0 - s))


def _silu_b2_py(p: torch.Tensor, dh: torch.Tensor, u_p: torch.Tensor):
    s = torch.sigmoid(p)
    c = 1.0 - s
    u_h = u_p * s * (1.0 + p * c)
    d_p_b1 = u_p * dh * s * c * (2.0 + p * (1.0 - 2.0 * s))
    return u_h, d_p_b1


# -----------------------------------------------------------------------------
# Twice-differentiable Reverse-Edge R MLP: TF32/FP32 Fwd+B1, BF16-resident B2
# -----------------------------------------------------------------------------
class _RevMlpCB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        p_tok: torch.Tensor,
        p_f32_box: list,
        release_p_f32: bool,
        tf32_fwd_b1: bool,
        use_cuda_bf16: bool,
    ):
        ctx.set_materialize_grads(False)
        ctx.use_cuda_bf16 = use_cuda_bf16

        if use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            dy_c = _ensure_contig_aligned16(dy)
            p_f32 = p_f32_box[0]
            if p_f32 is None:
                p_f32 = p_tok.float()
            with _cublas_tf32_mode(tf32_fwd_b1):
                dh_f32 = torch.mm(dy_c, w2)
                dp_f32, dp_bf16, dh_bf16, dy_bf16 = ops.silu_b1_f32_save_bf16_and_dy(p_f32, dh_f32, dy_c)
                if release_p_f32:
                    p_f32_box[0] = None
                dx_f32 = torch.mm(dp_f32, w1)
            del dp_f32, dh_f32
            ctx.save_for_backward(w1, w2, dy_bf16, dh_bf16, dp_bf16, p_tok)
            REV_OP_COUNTS["c_rev_bf16_b2_b1"] += 1
            return dx_f32, dy_c.view_as(dy_c)

        # Exact PyTorch / FP64 reference path (identical autograd plumbing)
        p_exact = p_f32_box[0] if p_f32_box[0] is not None else p_tok
        dh = torch.mm(dy, w2)
        dp = _silu_b1_py(p_exact, dh)
        dx = torch.mm(dp, w1)
        ctx.save_for_backward(w1, w2, dy, dh, dp, p_tok)
        return dx, dy.view_as(dy)

    @staticmethod
    def backward(ctx, u_x: torch.Tensor, u_res: torch.Tensor):
        if u_x is None and u_res is None:
            return (None,) * 8
        needs_dy, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:4]

        if u_x is None:
            return (u_res if needs_dy else None, None, None, None, None, None, None, None)

        if ctx.use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            w1, w2, dy_bf16, dh_bf16, dp_bf16, p_bf16 = ctx.saved_tensors
            u_x_c = _ensure_contig_aligned16(u_x)
            u_x_bf16 = ops.cast_f32_to_bf16_vec4(u_x_c)

            w1_bf16 = w1.to(torch.bfloat16).contiguous()
            u_p_bf16 = ops.bf16_gemm_bf16(u_x_bf16, w1_bf16, False, True)
            dW1_b1 = ops.bf16_gemm_f32(dp_bf16, u_x_bf16, True, False) if needs_w1 else None

            u_h_bf16, d_p_b1_bf16 = ops.silu_b2_bf16_io(p_bf16, dh_bf16, u_p_bf16)

            w2_bf16 = w2.to(torch.bfloat16).contiguous()
            if needs_dy:
                if u_res is not None:
                    u_res_c = _ensure_contig_aligned16(u_res)
                    d_dy = ops.bf16_gemm_add_f32(u_h_bf16, w2_bf16, u_res_c, False, True)
                else:
                    d_dy = ops.bf16_gemm_f32(u_h_bf16, w2_bf16, False, True)
            else:
                d_dy = None
            dW2_b1 = ops.bf16_gemm_f32(dy_bf16, u_h_bf16, True, False) if needs_w2 else None

            REV_OP_COUNTS["c_rev_bf16_b2_b2_from_b1"] += 1
            return (
                d_dy,
                dW1_b1,
                dW2_b1,
                d_p_b1_bf16 if needs_p else None,
                None, None, None, None,
            )

        # Exact PyTorch / FP64 path
        w1, w2, dy, dh, dp, p_tok = ctx.saved_tensors
        u_p = torch.mm(u_x, w1.t())
        dW1_b1 = torch.mm(dp.t(), u_x) if needs_w1 else None
        u_h, d_p_b1 = _silu_b2_py(p_tok, dh, u_p)
        if needs_dy:
            d_dy = torch.mm(u_h, w2.t())
            if u_res is not None:
                d_dy = d_dy + u_res
        else:
            d_dy = None
        dW2_b1 = torch.mm(dy.t(), u_h) if needs_w2 else None
        return (
            d_dy,
            dW1_b1,
            dW2_b1,
            d_p_b1 if needs_p else None,
            None, None, None, None,
        )


class _RevMlpCFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        res: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        release_p_f32: bool,
        tf32_fwd_b1: bool,
    ):
        ctx.set_materialize_grads(False)
        use_cuda_bf16 = (
            x.is_cuda
            and x.dtype == torch.float32
            and x.ndim == 2
            and x.shape[0] > 0
            and x.shape[1] == 512
            and res.ndim == 2
            and res.shape == (x.shape[0], 256)
            and w1.shape == (512, 512)
            and w2.shape == (256, 512)
        )
        ctx.use_cuda_bf16 = use_cuda_bf16
        ctx.release_p_f32 = release_p_f32
        ctx.tf32_fwd_b1 = tf32_fwd_b1

        if use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            x_c = _ensure_contig_aligned16(x)
            res_c = _ensure_contig_aligned16(res)
            w1_c = _ensure_contig_aligned16(w1)
            b1_c = _ensure_contig_aligned16(b1)
            w2_c = _ensure_contig_aligned16(w2)
            b2_c = _ensure_contig_aligned16(b2)

            with _cublas_tf32_mode(tf32_fwd_b1):
                p_f32 = torch.addmm(b1_c, x_c, w1_c.t())
                h_f32, h_bf16, p_bf16, x_bf16 = ops.silu_fwd_f32_and_bf16_with_x(p_f32, x_c)
                y = torch.mm(h_f32, w2_c.t())
                del h_f32
            ops.add_bias_residual_w256_inplace(y, b2_c, res_c)

            ctx._p_f32_box = [p_f32]
            ctx.save_for_backward(w1_c, w2_c, x_bf16, h_bf16, p_bf16)
            REV_OP_COUNTS["c_rev_bf16_b2_fwd"] += 1
            return y, p_bf16

        # Exact PyTorch / FP64 path
        p = F.linear(x, w1, b1)
        h = _silu_fwd_py(p)
        y = res + F.linear(h, w2, b2)
        p_tok = p.view_as(p)
        ctx._p_f32_box = [p]
        ctx.save_for_backward(w1, w2, x, h, p_tok)
        return y, p_tok

    @staticmethod
    def backward(ctx, dy: torch.Tensor, d_p_b1: torch.Tensor):
        if dy is None and d_p_b1 is None:
            return (None,) * 8
        w1, w2, x_s, h_s, p_tok = ctx.saved_tensors
        needs_x, needs_res, needs_w1, needs_b1, needs_w2, needs_b2 = ctx.needs_input_grad[:6]

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * 8
            dx, dres = _RevMlpCB1Node.apply(
                dy, w1, w2, p_tok,
                ctx._p_f32_box, ctx.release_p_f32, ctx.tf32_fwd_b1, ctx.use_cuda_bf16,
            )
            return (
                dx if needs_x else None,
                dres if needs_res else None,
                None, None, None, None, None, None,
            )

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            x_bf16, h_bf16, p_bf16 = x_s, h_s, p_tok

            if dy is not None:
                dy_c = _ensure_contig_aligned16(dy)
                dy_bf16, db2 = ops.cast_dy_colsum_db2(dy_c)
                w2_bf16 = w2.to(torch.bfloat16).contiguous()
                dh_bf16 = ops.bf16_gemm_bf16(dy_bf16, w2_bf16, False, False)
                dW2_fwd = ops.bf16_gemm_f32(dy_bf16, h_bf16, True, False) if needs_w2 else None
                prior_c = d_p_b1.contiguous() if d_p_b1 is not None else None
                dp_total_bf16, db1 = ops.silu_bwd_accum_bf16_db1(p_bf16, dh_bf16, prior_c)
            else:
                dy_c = None
                dW2_fwd = None
                db2 = None
                dp_total_bf16 = d_p_b1.contiguous()
                db1 = ops.col_sum_bf16_w512(dp_total_bf16) if needs_b1 else None

            w1_bf16 = w1.to(torch.bfloat16).contiguous()
            dx_fwd = ops.bf16_gemm_f32(dp_total_bf16, w1_bf16, False, False) if needs_x else None
            dW1_fwd = ops.bf16_gemm_f32(dp_total_bf16, x_bf16, True, False) if needs_w1 else None

            REV_OP_COUNTS["c_rev_bf16_b2_b2_from_fwd"] += 1
            return (
                dx_fwd,
                dy_c if needs_res else None,
                dW1_fwd,
                db1 if needs_b1 else None,
                dW2_fwd,
                db2 if needs_b2 else None,
                None, None,
            )

        # Exact PyTorch / FP64 path
        x, h = x_s, h_s
        if dy is not None:
            dh = torch.mm(dy, w2)
            dW2_fwd = torch.mm(dy.t(), h) if needs_w2 else None
            db2 = dy.sum(dim=0) if needs_b2 else None
            dp_total = _silu_b1_py(p_tok, dh)
            if d_p_b1 is not None:
                dp_total = dp_total + d_p_b1
        else:
            dW2_fwd = None
            db2 = None
            dp_total = d_p_b1

        db1 = dp_total.sum(dim=0) if needs_b1 else None
        dx_fwd = torch.mm(dp_total, w1) if needs_x else None
        dW1_fwd = torch.mm(dp_total.t(), x) if needs_w1 else None
        return (
            dx_fwd,
            dy if needs_res else None,
            dW1_fwd,
            db1 if needs_b1 else None,
            dW2_fwd,
            db2 if needs_b2 else None,
            None, None,
        )


def rev_mlp_c_bf16_b2(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    release_p_f32: bool = True,
    tf32_fwd_b1: bool = True,
) -> torch.Tensor:
    """Twice-differentiable C-phase Reverse-Edge R MLP+residual: TF32/FP32 Fwd+B1, BF16-resident B2."""
    if normalized.is_cuda and normalized.dtype == torch.float32:
        load_c_bf16_b2_library()
    y, _ = _RevMlpCFwdNode.apply(normalized, residual, w1, b1, w2, b2, release_p_f32, tf32_fwd_b1)
    return y


# -----------------------------------------------------------------------------
# Real C-phase baseline ops (exact c_fast_blocks.c_reverse_mlp_residual path)
# -----------------------------------------------------------------------------
def _rev_mlp_c_real_ops(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    p = F.linear(normalized, w1, b1)
    h = F.silu(p)
    return residual + F.linear(h, w2, b2)


def rev_mlp_c_fp32_actual(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    """Real C fused R-MLP ops under strict FP32 (caller keeps TF32 off across Fwd/B1/B2)."""
    return _rev_mlp_c_real_ops(normalized, residual, w1, b1, w2, b2)


def rev_mlp_c_tf32_actual(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    """Real C fused R-MLP ops under native TF32 (caller keeps TF32 on across Fwd/B1/B2)."""
    return _rev_mlp_c_real_ops(normalized, residual, w1, b1, w2, b2)


# -----------------------------------------------------------------------------
# Pure-PyTorch FP64 reference (native autograd double-backward)
# -----------------------------------------------------------------------------
def rev_mlp_c_fp64_ref(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    return residual + F.linear(F.silu(F.linear(normalized, w1, b1)), w2, b2)
