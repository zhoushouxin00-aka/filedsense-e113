"""C-phase (double-backward) BF16-B2 edge-FFN block (D=256, H=512, P=1024).

Design:
  * Forward & B1 (forces = -dE/dx): exact TF32/FP32 GEMMs + exact FP32 elementwise math
    (RMSNorm, SwiGLU gate, bias+residual), unchanged vs native-tf32-but-other within TF32 rounding.
  * B2 (loss.backward through B1 + Fwd): 100% BF16-resident activations/gradients and 8 BF16
    tensor-core cuBLASLt GEMMs (FP32 accumulate, FP32 elementwise math & parameter gradients).
  * Memory: saves only BF16 copies for B2 wherever B2 is the sole consumer
    (x_hat_bf16, h_bf16, p_bf16, dy_bf16, dh_bf16, dp_bf16, dx_hat_bf16); p_f32 is released
    immediately after B1 completes (when release_p_f32=True).
  * Autograd plumbing: FwdNode returns (y, p_tok) where p_tok is p_bf16 (BF16 on CUDA FP32, or
    FP64 on FP64 gradcheck); B1Node takes p_tok as input and routes d_p_from_b1 back to
    FwdNode.backward(dy_b2, d_p_from_b1) so w_in B2 executes ONCE on the combined dp_total
    (exactly 8 B2 GEMMs total, working identically for joint E+F, pure force, or pure energy loss).
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

RMS_EPS = float(torch.finfo(torch.float32).eps)  # 1.1920928955078125e-07 (stock nn.RMSNorm eps=None)

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
_SO_PATH = _HERE / "lib_c_bf16_b2.so"
_LIB_LOADED = False
_REAL_C_LIBS_LOADED = False

OP_COUNTS: Counter = Counter()


def get_c_bf16_b2_stats() -> dict[str, int]:
    return {
        "c_bf16_b2_fwd": int(OP_COUNTS["c_bf16_b2_fwd"]),
        "c_bf16_b2_b1": int(OP_COUNTS["c_bf16_b2_b1"]),
        "c_bf16_b2_b2_from_b1": int(OP_COUNTS["c_bf16_b2_b2_from_b1"]),
        "c_bf16_b2_b2_from_fwd": int(OP_COUNTS["c_bf16_b2_b2_from_fwd"]),
    }


def reset_c_bf16_b2_stats() -> None:
    OP_COUNTS.clear()


def load_c_bf16_b2_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_bf16_b2, "rms_norm_fwd_f32_and_bf16"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def _load_real_c_libs() -> None:
    """No-op compatibility stub (standalone eager fallback requires no external capture libs)."""
    global _REAL_C_LIBS_LOADED
    _REAL_C_LIBS_LOADED = True


@contextmanager
def _cublas_tf32_mode(enabled: bool):
    """Toggle cuBLAS TF32 directly via torch._C (works even under strict reporting views)."""
    prev = torch._C._get_cublas_allow_tf32()
    if prev != enabled:
        torch._C._set_cublas_allow_tf32(enabled)
    try:
        yield
    finally:
        if prev != enabled:
            torch._C._set_cublas_allow_tf32(prev)


def _ensure_contig_aligned16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if t.is_cuda and (t.data_ptr() & 15) != 0:
        t = t.clone()
    return t


# -----------------------------------------------------------------------------
# Pure-PyTorch / FP64 reference math for the exact same 2-node B1/B2 plumbing
# (enables CPU/GPU FP64 gradcheck & gradgradcheck of every equation and sign)
# -----------------------------------------------------------------------------
def _rms_fwd_py(x: torch.Tensor, gamma: torch.Tensor, eps: float):
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1) + eps)
    x_hat = x * rstd.unsqueeze(-1) * gamma
    return x_hat, rstd


def _rms_b1_py(x: torch.Tensor, gamma: torch.Tensor, rstd: torch.Tensor, dx_hat: torch.Tensor, dy: torch.Tensor | None):
    D = x.shape[-1]
    s = dx_hat * gamma
    cross = (s * x).sum(dim=-1) / D
    r = rstd.unsqueeze(-1)
    dx = r * s - (r.pow(3) * cross.unsqueeze(-1)) * x
    if dy is not None:
        dx = dx + dy
    return dx, cross


def _rms_b2_py(x: torch.Tensor, gamma: torch.Tensor, rstd: torch.Tensor, cross: torch.Tensor, dx_hat: torch.Tensor, u_x: torch.Tensor):
    D = x.shape[-1]
    s = dx_hat * gamma
    A = (u_x * x).sum(dim=-1, keepdim=True) / D
    B = cross.unsqueeze(-1)
    C = (u_x * s).sum(dim=-1, keepdim=True)
    r = rstd.unsqueeze(-1)
    r2 = r * r
    r3 = r2 * r
    r5 = r3 * r2
    scaled_bar = r * u_x - (r3 * A) * x
    u_xhat = gamma * scaled_bar
    dgamma = (dx_hat * scaled_bar).sum(dim=0)
    dx_rms2 = -r3 * (B * u_x + A * s) + (3.0 * r5 * A * B - r3 * C / D) * x
    return u_xhat, dx_rms2, dgamma


def _gate_fwd_py(p: torch.Tensor):
    v, g = p.chunk(2, dim=-1)
    return v * torch.sigmoid(g)


def _gate_b1_py(p: torch.Tensor, dh: torch.Tensor):
    v, g = p.chunk(2, dim=-1)
    s = torch.sigmoid(g)
    dv = dh * s
    dg = dh * v * (1.0 - s) * s
    return torch.cat((dv, dg), dim=-1)


def _gate_b2_py(p: torch.Tensor, dh: torch.Tensor, u_p: torch.Tensor):
    v, g = p.chunk(2, dim=-1)
    uv, ug = u_p.chunk(2, dim=-1)
    s = torch.sigmoid(g)
    comp = 1.0 - s
    sc = s * comp
    u_h = s * (uv + ug * v * comp)
    d_pv = (ug * sc) * dh
    d_pg = sc * (uv * dh + ug * dh * v * (1.0 - 2.0 * s))
    return u_h, torch.cat((d_pv, d_pg), dim=-1)


# -----------------------------------------------------------------------------
# Twice-differentiable Edge FFN: TF32/FP32 Fwd+B1, BF16-resident B2
# -----------------------------------------------------------------------------
class _EdgeFFNCB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,
        x: torch.Tensor,
        gamma: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        p_tok: torch.Tensor,
        p_f32_box: list,
        rstd: torch.Tensor,
        release_p_f32: bool,
        tf32_fwd_b1: bool,
        use_cuda_bf16: bool,
    ) -> torch.Tensor:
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
                dp_f32, dp_bf16, dh_bf16 = ops.gate_b1_f32_save_bf16(p_f32, dh_f32)
                if release_p_f32:
                    p_f32_box[0] = None
                dx_hat_f32 = torch.mm(dp_f32, w1)
            del dp_f32, dh_f32
            dx_f32, cross_f32, dx_hat_bf16, dy_bf16 = ops.rms_res_b1_f32_save_bf16(
                x, gamma, rstd, dx_hat_f32, dy_c
            )
            del dx_hat_f32
            ctx.save_for_backward(
                x, gamma, w1, w2, rstd, cross_f32,
                dy_bf16, dh_bf16, dp_bf16, dx_hat_bf16, p_tok,
            )
            OP_COUNTS["c_bf16_b2_b1"] += 1
            return dx_f32

        # Exact PyTorch / FP64 reference path (same autograd plumbing)
        p_exact = p_f32_box[0] if p_f32_box[0] is not None else p_tok
        dh = torch.mm(dy, w2)
        dp = _gate_b1_py(p_exact, dh)
        dx_hat = torch.mm(dp, w1)
        dx, cross = _rms_b1_py(x, gamma, rstd, dx_hat, dy)
        ctx.save_for_backward(x, gamma, w1, w2, rstd, cross, dy, dh, dp, dx_hat, p_tok)
        return dx

    @staticmethod
    def backward(ctx, u_x: torch.Tensor):
        if u_x is None:
            return (None,) * 11
        needs_dy, needs_x, needs_gamma, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:6]

        if ctx.use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            (
                x, gamma, w1, w2, rstd, cross_f32,
                dy_bf16, dh_bf16, dp_bf16, dx_hat_bf16, p_bf16,
            ) = ctx.saved_tensors
            u_x_c = _ensure_contig_aligned16(u_x)

            # 1. RMSNorm B2 (FP32 math -> BF16 u_xhat, FP32 d_x_rms2 & d_gamma_rms2)
            u_xhat_bf16, d_x_rms2, d_gamma_rms2 = ops.rms_b2_f32_to_bf16(
                x, gamma, rstd, cross_f32, dx_hat_bf16, u_x_c
            )

            # 2. w_in B1-backward (BF16 GEMMs, FP32 accum)
            w1_bf16 = w1.to(torch.bfloat16).contiguous()
            u_p_bf16 = ops.bf16_gemm_bf16(u_xhat_bf16, w1_bf16, False, True)
            dW1_b1 = ops.bf16_gemm_f32(dp_bf16, u_xhat_bf16, True, False) if needs_w1 else None

            # 3. SwiGLU gate B2 (BF16 I/O, FP32 math -> BF16 u_h & d_p_b1_bf16)
            u_h_bf16, d_p_b1_bf16 = ops.gate_b2_bf16_io(p_bf16, dh_bf16, u_p_bf16)

            # 4. w_out B1-backward (BF16 GEMMs, FP32 accum + fused skip u_x add)
            w2_bf16 = w2.to(torch.bfloat16).contiguous()
            d_dy = ops.bf16_gemm_add_f32(u_h_bf16, w2_bf16, u_x_c, False, True) if needs_dy else None
            dW2_b1 = ops.bf16_gemm_f32(dy_bf16, u_h_bf16, True, False) if needs_w2 else None

            OP_COUNTS["c_bf16_b2_b2_from_b1"] += 1
            return (
                d_dy,
                d_x_rms2 if needs_x else None,
                d_gamma_rms2 if needs_gamma else None,
                dW1_b1,
                dW2_b1,
                d_p_b1_bf16 if needs_p else None,
                None, None, None, None, None,
            )

        # Exact PyTorch / FP64 path
        x, gamma, w1, w2, rstd, cross, dy, dh, dp, dx_hat, p_tok = ctx.saved_tensors
        u_xhat, d_x_rms2, d_gamma_rms2 = _rms_b2_py(x, gamma, rstd, cross, dx_hat, u_x)
        u_p = torch.mm(u_xhat, w1.t())
        dW1_b1 = torch.mm(dp.t(), u_xhat) if needs_w1 else None
        u_h, d_p_b1 = _gate_b2_py(p_tok, dh, u_p)
        d_dy = (torch.mm(u_h, w2.t()) + u_x) if needs_dy else None
        dW2_b1 = torch.mm(dy.t(), u_h) if needs_w2 else None
        return (
            d_dy,
            d_x_rms2 if needs_x else None,
            d_gamma_rms2 if needs_gamma else None,
            dW1_b1,
            dW2_b1,
            d_p_b1 if needs_p else None,
            None, None, None, None, None,
        )


class _EdgeFFNCFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gamma: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        eps: float,
        release_p_f32: bool,
        tf32_fwd_b1: bool,
    ):
        ctx.set_materialize_grads(False)
        use_cuda_bf16 = (
            x.is_cuda
            and x.dtype == torch.float32
            and x.ndim == 2
            and x.shape[1] == 256
            and w1.shape == (1024, 256)
            and w2.shape == (256, 512)
        )
        ctx.use_cuda_bf16 = use_cuda_bf16
        ctx.release_p_f32 = release_p_f32
        ctx.tf32_fwd_b1 = tf32_fwd_b1
        ctx.eps = eps

        if use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            x_c = _ensure_contig_aligned16(x)
            gamma_c = _ensure_contig_aligned16(gamma)
            w1_c = _ensure_contig_aligned16(w1)
            b1_c = _ensure_contig_aligned16(b1)
            w2_c = _ensure_contig_aligned16(w2)
            b2_c = _ensure_contig_aligned16(b2)

            x_hat_f32, x_hat_bf16, rstd = ops.rms_norm_fwd_f32_and_bf16(x_c, gamma_c, eps)
            with _cublas_tf32_mode(tf32_fwd_b1):
                p_f32 = torch.addmm(b1_c, x_hat_f32, w1_c.t())
                del x_hat_f32
                h_f32, h_bf16, p_bf16 = ops.gate_fwd_f32_and_bf16(p_f32)
                y = torch.mm(h_f32, w2_c.t())
                del h_f32
            ops.add_bias_residual_w256_inplace(y, b2_c, x_c)

            ctx._p_f32_box = [p_f32]
            ctx.save_for_backward(x_c, gamma_c, w1_c, w2_c, rstd, x_hat_bf16, h_bf16, p_bf16)
            OP_COUNTS["c_bf16_b2_fwd"] += 1
            return y, p_bf16

        # Exact PyTorch / FP64 path
        x_hat, rstd = _rms_fwd_py(x, gamma, eps)
        p = F.linear(x_hat, w1, b1)
        h = _gate_fwd_py(p)
        y = x + F.linear(h, w2, b2)
        p_tok = p.view_as(p)
        ctx._p_f32_box = [p]
        ctx.save_for_backward(x, gamma, w1, w2, rstd, x_hat, h, p_tok)
        return y, p_tok

    @staticmethod
    def backward(ctx, dy: torch.Tensor, d_p_b1: torch.Tensor):
        if dy is None and d_p_b1 is None:
            return (None,) * 9
        x, gamma, w1, w2, rstd, x_hat_s, h_s, p_tok = ctx.saved_tensors
        needs_x, needs_gamma, needs_w1, needs_b1, needs_w2, needs_b2 = ctx.needs_input_grad[:6]

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * 9
            dx = _EdgeFFNCB1Node.apply(
                dy, x, gamma, w1, w2, p_tok,
                ctx._p_f32_box, rstd, ctx.release_p_f32, ctx.tf32_fwd_b1, ctx.use_cuda_bf16,
            )
            # In C phase, B1 differentiates energy w.r.t. positions/displacement/cell (x path),
            # never w.r.t. model parameters; returning None for param grads matches CLinear* / PolicyLinear.
            return (dx if needs_x else None, None, None, None, None, None, None, None, None)

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_bf16:
            ops = torch.ops.c_bf16_b2
            x_hat_bf16, h_bf16, p_bf16 = x_hat_s, h_s, p_tok

            if dy is not None:
                dy_c = _ensure_contig_aligned16(dy)
                dy_bf16, db2 = ops.cast_dy_colsum_db2(dy_c)
                w2_bf16 = w2.to(torch.bfloat16).contiguous()
                dh_bf16 = ops.bf16_gemm_bf16(dy_bf16, w2_bf16, False, False)
                dW2_fwd = ops.bf16_gemm_f32(dy_bf16, h_bf16, True, False) if needs_w2 else None
                prior_c = d_p_b1.contiguous() if d_p_b1 is not None else None
                dp_total_bf16, db1 = ops.gate_bwd_accum_bf16_db1(p_bf16, dh_bf16, prior_c)
            else:
                dy_c = None
                dW2_fwd = None
                db2 = None
                dp_total_bf16 = d_p_b1.contiguous()
                db1 = ops.col_sum_bf16_w1024(dp_total_bf16) if needs_b1 else None

            w1_bf16 = w1.to(torch.bfloat16).contiguous()
            dx_hat_b2 = ops.bf16_gemm_f32(dp_total_bf16, w1_bf16, False, False) if (needs_x or needs_gamma) else None
            dW1_fwd = ops.bf16_gemm_f32(dp_total_bf16, x_hat_bf16, True, False) if needs_w1 else None
            if needs_x or needs_gamma:
                dx_fwd, dgamma_fwd = ops.rms_res_bwd_f32(dx_hat_b2, x, gamma, rstd, dy_c)
            else:
                dx_fwd = dgamma_fwd = None

            OP_COUNTS["c_bf16_b2_b2_from_fwd"] += 1
            return (
                dx_fwd if needs_x else None,
                dgamma_fwd if needs_gamma else None,
                dW1_fwd,
                db1 if needs_b1 else None,
                dW2_fwd,
                db2 if needs_b2 else None,
                None, None, None,
            )

        # Exact PyTorch / FP64 path
        x_hat, h = x_hat_s, h_s
        if dy is not None:
            dh = torch.mm(dy, w2)
            dW2_fwd = torch.mm(dy.t(), h) if needs_w2 else None
            db2 = dy.sum(dim=0) if needs_b2 else None
            dp_total = _gate_b1_py(p_tok, dh)
            if d_p_b1 is not None:
                dp_total = dp_total + d_p_b1
        else:
            dW2_fwd = None
            db2 = None
            dp_total = d_p_b1

        db1 = dp_total.sum(dim=0) if needs_b1 else None
        dx_hat = torch.mm(dp_total, w1) if (needs_x or needs_gamma) else None
        dW1_fwd = torch.mm(dp_total.t(), x_hat) if needs_w1 else None
        if needs_x or needs_gamma:
            dx_fwd, _ = _rms_b1_py(x, gamma, rstd, dx_hat, dy)
            dgamma_fwd = (dx_hat * x * rstd.unsqueeze(-1)).sum(dim=0)
        else:
            dx_fwd = dgamma_fwd = None
        return (
            dx_fwd if needs_x else None,
            dgamma_fwd if needs_gamma else None,
            dW1_fwd,
            db1 if needs_b1 else None,
            dW2_fwd,
            db2 if needs_b2 else None,
            None, None, None,
        )


def edge_ffn_c_bf16_b2(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    release_p_f32: bool = True,
    tf32_fwd_b1: bool = True,
) -> torch.Tensor:
    """Twice-differentiable C-phase edge FFN: TF32/FP32 Fwd+B1, BF16-resident B2."""
    if x.is_cuda and x.dtype == torch.float32:
        load_c_bf16_b2_library()
    y, _ = _EdgeFFNCFwdNode.apply(x, gamma, w1, b1, w2, b2, eps, release_p_f32, tf32_fwd_b1)
    return y


# -----------------------------------------------------------------------------
# Real C-phase baseline ops (exact c_fast_blocks._c_ffn_branch_residual path)
# -----------------------------------------------------------------------------
def _edge_ffn_c_real_ops(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    normed = x * inv_rms * gamma
    pre = F.linear(normed, w1, b1)
    v, g = pre.chunk(2, dim=-1)
    gated = v * torch.sigmoid(g)
    return x + F.linear(gated, w2, b2)


def edge_ffn_c_fp32_actual(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    """Real C fused ops under strict FP32 (note: caller must keep TF32 off during B1/B2 too)."""
    return _edge_ffn_c_real_ops(x, gamma, w1, b1, w2, b2, eps)


def edge_ffn_c_tf32_actual(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    """Real C fused ops under native TF32 (caller keeps cublas_allow_tf32=True across Fwd/B1/B2)."""
    return _edge_ffn_c_real_ops(x, gamma, w1, b1, w2, b2, eps)


# -----------------------------------------------------------------------------
# Pure-PyTorch FP64 reference (native autograd double-backward)
# -----------------------------------------------------------------------------
def edge_ffn_c_fp64_ref(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_hat = x * inv * gamma
    p = F.linear(x_hat, w1, b1)
    v, g = p.chunk(2, dim=-1)
    h = v * torch.sigmoid(g)
    return x + F.linear(h, w2, b2)
