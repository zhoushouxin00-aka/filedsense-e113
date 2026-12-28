"""C-phase (double-backward) Precise B2 Reverse-Edge R MLP+residual block (512 -> SiLU -> 512 -> 256 + res) — Stage-1 Optimized.

Drop-in replacement for kernels/c_b2_precise/rev_mlp_precise.py with identical API and precision contract.
"""
from __future__ import annotations

from collections import Counter
import torch
import torch.nn.functional as F

from kernels.c_bf16_b2.edge_ffn_c import _cublas_tf32_mode, _ensure_contig_aligned16
from kernels.c_bf16_b2.rev_mlp_c import _silu_b1_py, _silu_b2_py, _silu_fwd_py
from .edge_ffn_precise import load_c_b2_precise_library

REV_PRECISE_OP_COUNTS: Counter = Counter()


def get_c_rev_b2_precise_stats() -> dict[str, int]:
    return {
        "c_rev_b2_precise_fwd": int(REV_PRECISE_OP_COUNTS["fwd"]),
        "c_rev_b2_precise_b1": int(REV_PRECISE_OP_COUNTS["b1"]),
        "c_rev_b2_precise_b2_from_b1": int(REV_PRECISE_OP_COUNTS["b2_b1"]),
        "c_rev_b2_precise_b2_from_fwd": int(REV_PRECISE_OP_COUNTS["b2_fwd"]),
    }


def reset_c_rev_b2_precise_stats() -> None:
    REV_PRECISE_OP_COUNTS.clear()


class _RevMlpCPreciseB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        p_f32: torch.Tensor,
        tf32_fwd_b1: bool,
        use_cuda_precise: bool,
        dgrad_tf32: bool = False,
    ):
        ctx.set_materialize_grads(False)
        ctx.use_cuda_precise = use_cuda_precise
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.dgrad_tf32 = bool(dgrad_tf32)

        if use_cuda_precise:
            ops = torch.ops.c_b2_precise
            dy_c = _ensure_contig_aligned16(dy)
            with _cublas_tf32_mode(tf32_fwd_b1):
                dh_f32 = torch.mm(dy_c, w2)
                dp_f32, dp_bf16, dy_bf16 = ops.silu_b1_f32_save_dp_dy_bf16(p_f32, dh_f32, dy_c)
                dx_f32 = torch.mm(dp_f32, w1)
            del dp_f32
            ctx.save_for_backward(w1, w2, dy_bf16, dh_f32, dp_bf16, p_f32)
            REV_PRECISE_OP_COUNTS["b1"] += 1
            return dx_f32, dy_c.view_as(dy_c)

        dh = torch.mm(dy, w2)
        dp = _silu_b1_py(p_f32, dh)
        dx = torch.mm(dp, w1)
        ctx.save_for_backward(w1, w2, dy, dh, dp, p_f32)
        return dx, dy.view_as(dy)

    @staticmethod
    def backward(ctx, u_x: torch.Tensor, u_res: torch.Tensor):
        if u_x is None and u_res is None:
            return (None,) * 7
        needs_dy, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:4]

        if u_x is None:
            return (u_res if needs_dy else None, None, None, None, None, None, None)

        if ctx.use_cuda_precise:
            ops = torch.ops.c_b2_precise
            w1, w2, dy_bf16, dh_f32, dp_bf16, p_f32 = ctx.saved_tensors
            u_x_c = _ensure_contig_aligned16(u_x)

            # 1. w_in B1-backward: dgrad (u_p_f32) + BF16 plain wgrad (dW1_b1)
            if ctx.dgrad_tf32:
                with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                    u_p_f32 = torch.mm(u_x_c, w1.t())
            else:
                u_p_f32 = ops.gemm_3xtf32_f32(u_x_c, w1, True)
            if needs_w1:
                u_x_bf16 = ops.cast_f32_to_bf16_vec4(u_x_c)
                dW1_b1 = ops.bf16_wgrad_f32(dp_bf16, u_x_bf16, True, False)
                del u_x_bf16
            else:
                dW1_b1 = None

            # 2. Exact FP32 SiLU B2 -> u_h_f32 + u_h_bf16 (L2-hot), d_p_b1_f32 (streaming)
            u_h_f32, u_h_bf16, d_p_b1_f32 = ops.silu_b2_f32_dual(p_f32, dh_f32, u_p_f32)
            del u_p_f32

            # 3. w_out B1-backward: d_dy (+ optional u_res), BF16 plain wgrad
            if needs_dy:
                if ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        if u_res is not None:
                            d_dy = torch.addmm(_ensure_contig_aligned16(u_res), u_h_f32, w2.t())
                        else:
                            d_dy = torch.mm(u_h_f32, w2.t())
                else:
                    if u_res is not None:
                        d_dy = ops.gemm_3xtf32_add_f32(u_h_f32, w2, _ensure_contig_aligned16(u_res), True)
                    else:
                        d_dy = ops.gemm_3xtf32_f32(u_h_f32, w2, True)
            else:
                d_dy = None
            del u_h_f32
            dW2_b1 = ops.bf16_wgrad_f32(dy_bf16, u_h_bf16, True, False) if needs_w2 else None
            del u_h_bf16

            REV_PRECISE_OP_COUNTS["b2_b1"] += 1
            return (
                d_dy,
                dW1_b1,
                dW2_b1,
                d_p_b1_f32 if needs_p else None,
                None, None, None,
            )

        w1, w2, dy, dh, dp, p_f32 = ctx.saved_tensors
        u_p = torch.mm(u_x, w1.t())
        dW1_b1 = torch.mm(dp.t(), u_x) if needs_w1 else None
        u_h, d_p_b1 = _silu_b2_py(p_f32, dh, u_p)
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
            None, None, None,
        )


class _RevMlpCPreciseFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        res: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        tf32_fwd_b1: bool,
        dgrad_tf32: bool = False,
    ):
        ctx.set_materialize_grads(False)
        use_cuda_precise = (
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
        ctx.use_cuda_precise = use_cuda_precise
        ctx.tf32_fwd_b1 = tf32_fwd_b1
        ctx.dgrad_tf32 = bool(dgrad_tf32)

        if use_cuda_precise:
            ops = torch.ops.c_b2_precise
            x_c = _ensure_contig_aligned16(x)
            res_c = _ensure_contig_aligned16(res)
            w1_c = _ensure_contig_aligned16(w1)
            b1_c = _ensure_contig_aligned16(b1)
            w2_c = _ensure_contig_aligned16(w2)
            b2_c = _ensure_contig_aligned16(b2)

            with _cublas_tf32_mode(tf32_fwd_b1):
                p_f32 = torch.addmm(b1_c, x_c, w1_c.t())
                h_f32, h_bf16, x_bf16 = ops.silu_fwd_f32_and_hx_bf16(p_f32, x_c)
                y = torch.mm(h_f32, w2_c.t())
                del h_f32
            ops.add_bias_residual_w256_inplace(y, b2_c, res_c)

            ctx.save_for_backward(w1_c, w2_c, x_bf16, h_bf16, p_f32)
            REV_PRECISE_OP_COUNTS["fwd"] += 1
            return y, p_f32

        p = F.linear(x, w1, b1)
        h = _silu_fwd_py(p)
        y = res + F.linear(h, w2, b2)
        p_tok = p.view_as(p)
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
            dx, dres = _RevMlpCPreciseB1Node.apply(
                dy, w1, w2, p_tok, ctx.tf32_fwd_b1, ctx.use_cuda_precise, ctx.dgrad_tf32,
            )
            return (
                dx if needs_x else None,
                dres if needs_res else None,
                None, None, None, None, None, None,
            )

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_precise:
            ops = torch.ops.c_b2_precise
            x_bf16, h_bf16, p_f32 = x_s, h_s, p_tok

            if dy is not None:
                dy_c = _ensure_contig_aligned16(dy)
                dy_bf16, db2 = ops.cast_dy_colsum_db2(dy_c)
                if ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        dh_b2_f32 = torch.mm(dy_c, w2)
                else:
                    dh_b2_f32 = ops.gemm_3xtf32_f32(dy_c, w2, False)
                dW2_fwd = ops.bf16_wgrad_f32(dy_bf16, h_bf16, True, False) if needs_w2 else None
                del dy_bf16
                prior_c = _ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None
                dp_total_f32, dp_total_bf16, db1 = ops.silu_bwd_accum_f32_dual_db1(p_f32, dh_b2_f32, prior_c)
                del dh_b2_f32
            else:
                dy_c = None
                dW2_fwd = None
                db2 = None
                dp_total_f32 = _ensure_contig_aligned16(d_p_b1)
                dp_total_bf16, db1 = ops.col_sum_f32_cast_bf16_w512(dp_total_f32)

            if needs_x:
                if ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        dx_fwd = torch.mm(dp_total_f32, w1)
                else:
                    dx_fwd = ops.gemm_3xtf32_f32(dp_total_f32, w1, False)
            else:
                dx_fwd = None
            del dp_total_f32
            dW1_fwd = ops.bf16_wgrad_f32(dp_total_bf16, x_bf16, True, False) if needs_w1 else None
            del dp_total_bf16

            REV_PRECISE_OP_COUNTS["b2_fwd"] += 1
            return (
                dx_fwd,
                dy_c if needs_res else None,
                dW1_fwd,
                db1 if needs_b1 else None,
                dW2_fwd,
                db2 if needs_b2 else None,
                None, None,
            )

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


def rev_mlp_c_b2_precise(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    tf32_fwd_b1: bool = True,
    dgrad_tf32: bool = False,
) -> torch.Tensor:
    """Twice-differentiable C-phase Reverse-Edge R MLP+residual."""
    if normalized.is_cuda and normalized.dtype == torch.float32:
        load_c_b2_precise_library()
    y, _ = _RevMlpCPreciseFwdNode.apply(normalized, residual, w1, b1, w2, b2, tf32_fwd_b1, dgrad_tf32)
    return y


def rev_mlp_c_b2_tf32dg_bf16wg(
    normalized: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    tf32_fwd_b1: bool = True,
) -> torch.Tensor:
    return rev_mlp_c_b2_precise(
        normalized, residual, w1, b1, w2, b2, tf32_fwd_b1=tf32_fwd_b1, dgrad_tf32=True
    )
