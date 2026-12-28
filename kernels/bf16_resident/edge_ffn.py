"""NC edge-FFN block implementations for variants (a), (b), (c), (d), plus FP64 ref.

NC edge-FFN math (local_recipe_processor.py PointwiseFFN + _pet_transformer.py FeedForward):
  x_hat = RMSNorm(x, gamma, eps=finfo(fp32).eps)       [E, 256] -> [E, 256]
  v, g  = (x_hat @ W1^T + b1).chunk(2, dim=-1)         [E, 256] -> [E, 1024] -> 2 x [E, 512]
  h     = v * sigmoid(g)                               [E, 512]
  y     = x + (h @ W2^T + b2)                          [E, 512] -> [E, 256]   (edge_scale = 1.0 in NC)

Variants:
  (a) fp32_actual     : Real existing NC strict-FP32 CUDA/Triton kernels + FP32 SIMT cuBLAS
  (b) tf32_cublas     : Same real fused FP32 elementwise kernels + TF32 Tensor Core cuBLAS
  (c) bf16_resident   : New CUDA elementwise kernels + cuBLASLt BF16 (BF16 activations & GEMM-only grads,
                        FP32 residual stream, FP32 elementwise math, fused w_out bias+residual epilogue)
  (d) bf16_fused_gate : Same as (c) + fused Triton w_in+bias+gate (fwd writes h_bf16 only; bwd recomputes
                        v,g in BF16 tensor cores -> writes dp_bf16 + db1; eliminates p_bf16 completely)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

from .triton_fused_gate import fused_win_gate_bwd, fused_win_gate_fwd
from .triton_wout_res import fused_wout_bias_res_fwd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

RMS_EPS = float(torch.finfo(torch.float32).eps)  # 1.1920928955078125e-7, matches nn.RMSNorm(256, eps=None)
VARIANTS = ("fp32_actual", "tf32_cublas", "bf16_resident", "bf16_fused_gate")

# Analytic per-row DRAM bytes moved (excluding tiny weight/bias/gamma transfers ~1.5 MB).
BYTES_PER_ROW = {
    "fp32_actual": {
        # fwd: rms(2052) + w_in(5120) + gate(6144) + w_out(3072) + res(3072) = 19460
        "fwd": 19460,
        # bwd: w_out_dx(3072) + w_out_dw(3072) + db2(1024) + gate_bwd(10240) + w_in_dx(5120) + w_in_dw(5120) + rms_res(4100) = 31748
        "bwd": 31748,
        "total": 51208,
    },
    "tf32_cublas": {
        "fwd": 19460,
        "bwd": 31748,
        "total": 51208,
    },
    "bf16_resident": {
        # fwd: rms_bf16(1540) + w_in_bf16(2560) + gate_bf16(3072) + w_out_fused_res(3072) = 10244
        "fwd": 10244,
        # bwd: cast_db2(1536) + w_out_dx(1536) + w_out_dw(1536) + gate_bwd_db1(5120) + w_in_dx(3072) + w_in_dw(2560) + rms_res(4100) = 19460
        "bwd": 19460,
        "total": 29704,
    },
    "bf16_fused_gate": {
        # fwd: rms_bf16(1540) + fused_win_gate(1536) + w_out_fused_res(3072) = 6148
        "fwd": 6148,
        # bwd: cast_db2(1536) + w_out_dx(1536) + w_out_dw(1536) + fused_recomp_gate_bwd(3584) + w_in_dx(3072) + w_in_dw(2560) + rms_res(4100) = 17924
        "bwd": 17924,
        "total": 24072,
    },
}

# Saved activations per block (bytes per row):
# fp32/tf32: x(1024) + rstd(4) + x_hat(1024) + p(4096) + h(2048) = 8196
# bf16_resident: x(1024) + rstd(4) + x_hat_bf16(512) + p_bf16(2048) + h_bf16(1024) = 4612
# bf16_fused_gate: x(1024) + rstd(4) + x_hat_bf16(512) + h_bf16(1024) = 2564
SAVED_BYTES_PER_ROW = {
    "fp32_actual": 8196,
    "tf32_cublas": 8196,
    "bf16_resident": 4612,
    "bf16_fused_gate": 2564,
}


def estimate_bytes(variant: str, rows: int) -> dict[str, int]:
    """Return analytic DRAM bytes (fwd, bwd, total, saved_activations) including weight traffic."""
    bpr = BYTES_PER_ROW[variant]
    # Weight/bias bytes: W1 (1024x256), W2 (256x512). Tiny (~1.5 MB fp32, ~0.75 MB bf16), included for completeness.
    is_bf16 = variant.startswith("bf16")
    w_elem = 2 if is_bf16 else 4
    w1_bytes = 1024 * 256 * w_elem
    w2_bytes = 256 * 512 * w_elem
    # In bf16 variants forward also casts W1/W2 from fp32 -> bf16: read fp32 (1.5 MB) + write bf16 (0.75 MB)
    cast_w_bytes = (1024 * 256 + 256 * 512) * 6 if is_bf16 else 0
    fwd_w = w1_bytes + w2_bytes + cast_w_bytes
    bwd_w = (w1_bytes + w2_bytes) * 2 + (1024 * 256 + 256 * 512) * 4  # read W for dgrad + write dW fp32
    if variant == "bf16_fused_gate":
        bwd_w += w1_bytes  # recompute reads W1_bf16 once more (0.5 MB)
    fwd = rows * bpr["fwd"] + fwd_w
    bwd = rows * bpr["bwd"] + bwd_w
    return {
        "fwd": fwd,
        "bwd": bwd,
        "total": fwd + bwd,
        "saved_activations": rows * SAVED_BYTES_PER_ROW[variant],
    }


_BF16_LIB_LOADED = False
_LIBS_LOADED = False
_RESIDUAL_LAUNCH = None
_SCALE_ONES: dict[int, torch.Tensor] = {}
OP_COUNTS: dict[str, int] = {
    "bf16_fused_gate_fwd": 0,
    "bf16_fused_gate_bwd": 0,
    "wout_triton": 0,
}


def load_bf16_resident_library() -> None:
    """Load ONLY libbf16_resident.so (idempotent; safe when NC training runtime already loaded its own .so libs)."""
    global _BF16_LIB_LOADED
    if _BF16_LIB_LOADED:
        return
    if not (hasattr(torch.ops, "bf16_resident") and hasattr(torch.ops.bf16_resident, "rms_norm_f32_to_bf16")):
        our_so = HERE / "libbf16_resident.so"
        if not our_so.is_file():
            raise FileNotFoundError(f"Missing {our_so}. Run build.py first.")
        torch.ops.load_library(str(our_so))
    _BF16_LIB_LOADED = True


def get_bf16_fused_gate_stats() -> dict[str, int]:
    """Return fwd/bwd op counts and w_out bias+residual epilogue counts."""
    wf = wfb = 0
    if _BF16_LIB_LOADED and hasattr(torch.ops, "bf16_resident"):
        wf, wfb = (int(v) for v in torch.ops.bf16_resident.w_out_epilogue_stats())
    wt = OP_COUNTS["wout_triton"]
    return {
        "fwd": OP_COUNTS["bf16_fused_gate_fwd"],
        "bwd": OP_COUNTS["bf16_fused_gate_bwd"],
        "wout_fused": wt + wf,
        "wout_triton": wt,
        "wout_cublaslt": wf,
        "wout_fallback": wfb,
    }


def _get_scale_one(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    t = _SCALE_ONES.get(idx)
    if t is None:
        t = torch.tensor(1.0, dtype=torch.float32, device=device)
        _SCALE_ONES[idx] = t
    return t


def set_matmul_mode(allow_tf32: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


# -----------------------------------------------------------------------------
# Real existing NC FP32 / TF32 autograd building blocks
# -----------------------------------------------------------------------------
class _NormAndSkipReal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, eps: float):
        normalized, inv = torch.ops.aten._fused_rms_norm.default(x, [256], gamma, eps)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, gamma, inv)
        ctx.eps = eps
        return normalized, x.view_as(x)

    @staticmethod
    def backward(ctx, upstream: torch.Tensor, residual: torch.Tensor):
        x, gamma, inv = ctx.saved_tensors
        if x.shape[0] >= 256:
            dx, dgamma = torch.ops.e113_ffn_rms_residual.first(
                upstream.contiguous(), x, gamma, inv, residual.contiguous(), 8, True
            )
        else:
            dx_n, dgamma = torch.ops.aten._fused_rms_norm_backward.default(
                upstream.contiguous(), x, [256], inv, gamma, [True, True]
            )
            dx = residual + dx_n
        return dx, dgamma, None


class _FastBiasLinearReal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        ctx.set_materialize_grads(False)
        out = torch.addmm(bias, x, weight.t())
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        g = grad_out.contiguous()
        grad_x = torch.mm(g, weight)
        grad_w = torch.mm(g.t(), x)
        grad_b = torch.ops.e113_nc_rms_norm_b1.col_sum_fp32(g)
        return grad_x, grad_w, grad_b


class _ResidualScaleAddReal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, skip: torch.Tensor, delta: torch.Tensor, scale: torch.Tensor):
        return _RESIDUAL_LAUNCH(skip, delta, scale, (256, 4))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, grad_out, None


def _edge_ffn_real_fp32_or_tf32(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    allow_tf32: bool,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    set_matmul_mode(allow_tf32)
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    normalized = x * inv_rms * gamma
    p = F.linear(normalized, w1, b1)
    v, g = p.chunk(2, dim=-1)
    h = v * torch.sigmoid(g)
    return x + F.linear(h, w2, b2)


def edge_ffn_fp32_actual(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    return _edge_ffn_real_fp32_or_tf32(x, gamma, w1, b1, w2, b2, allow_tf32=False, eps=eps)


def edge_ffn_tf32_cublas(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    return _edge_ffn_real_fp32_or_tf32(x, gamma, w1, b1, w2, b2, allow_tf32=True, eps=eps)


# -----------------------------------------------------------------------------
# Variant (c): BF16-resident activations + cuBLASLt BF16 + custom CUDA kernels
# -----------------------------------------------------------------------------
class _BF16ResidentEdgeFFN(torch.autograd.Function):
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
    ) -> torch.Tensor:
        ops = torch.ops.bf16_resident
        w1_bf16 = w1.to(torch.bfloat16)
        w2_bf16 = w2.to(torch.bfloat16)

        x_hat_bf16, rstd = ops.rms_norm_f32_to_bf16(x, gamma, eps)
        p_bf16 = ops.bf16_gemm_bf16(x_hat_bf16, w1_bf16, False, True)
        h_bf16 = ops.gate_bf16_bias_fwd(p_bf16, b1)
        y = fused_wout_bias_res_fwd(h_bf16, w2_bf16, b2, x)

        ctx.save_for_backward(x, gamma, rstd, x_hat_bf16, p_bf16, h_bf16, w1_bf16, b1, w2_bf16)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        ops = torch.ops.bf16_resident
        x, gamma, rstd, x_hat_bf16, p_bf16, h_bf16, w1_bf16, b1, w2_bf16 = ctx.saved_tensors
        dy_c = dy.contiguous()

        dy_bf16, db2 = ops.cast_dy_colsum_db2(dy_c)
        dh_bf16 = ops.bf16_gemm_bf16(dy_bf16, w2_bf16, False, False)
        dw2 = ops.bf16_gemm_f32(dy_bf16, h_bf16, True, False)
        dp_bf16, db1 = ops.gate_bwd_bf16_db1(p_bf16, b1, dh_bf16)
        dx_hat = ops.bf16_gemm_f32(dp_bf16, w1_bf16, False, False)
        dw1 = ops.bf16_gemm_f32(dp_bf16, x_hat_bf16, True, False)
        dx, dgamma = ops.rms_norm_residual_bwd_f32(dx_hat, x, gamma, rstd, dy_c)

        return dx, dgamma, dw1, db1, dw2, db2, None


def edge_ffn_bf16_resident(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    load_bf16_resident_library()
    return _BF16ResidentEdgeFFN.apply(x, gamma, w1, b1, w2, b2, eps)


# -----------------------------------------------------------------------------
# Variant (d): BF16-resident + Fused Triton w_in+bias+gate (fwd & recompute bwd)
# -----------------------------------------------------------------------------
def _ensure_contig_aligned16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if (t.data_ptr() & 15) != 0:
        t = t.clone()
    return t


class _BF16FusedGateEdgeFFN(torch.autograd.Function):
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
    ) -> torch.Tensor:
        ops = torch.ops.bf16_resident
        x = _ensure_contig_aligned16(x)
        gamma = _ensure_contig_aligned16(gamma)
        b1 = _ensure_contig_aligned16(b1)
        b2 = _ensure_contig_aligned16(b2)
        w1_bf16 = w1.to(torch.bfloat16).contiguous()
        w2_bf16 = w2.to(torch.bfloat16).contiguous()

        x_hat_bf16, rstd = ops.rms_norm_f32_to_bf16(x, gamma, eps)
        h_bf16 = fused_win_gate_fwd(x_hat_bf16, w1_bf16, b1)
        y = fused_wout_bias_res_fwd(h_bf16, w2_bf16, b2, x)
        OP_COUNTS["wout_triton"] += 1

        # Notice: p_bf16 is NOT saved! Saved memory drops from 4612 B/row -> 2564 B/row.
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, gamma, rstd, x_hat_bf16, h_bf16, w1_bf16, b1, w2_bf16)
        OP_COUNTS["bf16_fused_gate_fwd"] += 1
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "bf16_fused_gate edge FFN is first-order NC only (create_graph=True / double backward is unsupported)"
            )
        if dy is None:
            return (None,) * 7
        ops = torch.ops.bf16_resident
        x, gamma, rstd, x_hat_bf16, h_bf16, w1_bf16, b1, w2_bf16 = ctx.saved_tensors
        dy_c = _ensure_contig_aligned16(dy)
        needs_x, needs_gamma, needs_w1, needs_b1, needs_w2, needs_b2, _ = ctx.needs_input_grad

        dy_bf16, db2 = ops.cast_dy_colsum_db2(dy_c)
        dh_bf16 = ops.bf16_gemm_bf16(dy_bf16, w2_bf16, False, False)
        dw2 = ops.bf16_gemm_f32(dy_bf16, h_bf16, True, False) if needs_w2 else None
        dp_bf16, db1 = fused_win_gate_bwd(x_hat_bf16, w1_bf16, b1, dh_bf16)
        dx_hat = ops.bf16_gemm_f32(dp_bf16, w1_bf16, False, False) if (needs_x or needs_gamma) else None
        dw1 = ops.bf16_gemm_f32(dp_bf16, x_hat_bf16, True, False) if needs_w1 else None
        if needs_x or needs_gamma:
            dx, dgamma = ops.rms_norm_residual_bwd_f32(dx_hat, x, gamma, rstd, dy_c)
        else:
            dx = dgamma = None

        OP_COUNTS["bf16_fused_gate_bwd"] += 1
        return (
            dx if needs_x else None,
            dgamma if needs_gamma else None,
            dw1,
            db1 if needs_b1 else None,
            dw2,
            db2 if needs_b2 else None,
            None,
        )


def edge_ffn_bf16_fused_gate(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    load_bf16_resident_library()
    return _BF16FusedGateEdgeFFN.apply(x, gamma, w1, b1, w2, b2, eps)


# -----------------------------------------------------------------------------
# FP64 reference implementation
# -----------------------------------------------------------------------------
def edge_ffn_fp64_ref(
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
    delta = F.linear(h, w2, b2)
    return x + delta


def run_variant(
    variant: str,
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
) -> torch.Tensor:
    if variant == "fp32_actual":
        return edge_ffn_fp32_actual(x, gamma, w1, b1, w2, b2, eps)
    if variant == "tf32_cublas":
        return edge_ffn_tf32_cublas(x, gamma, w1, b1, w2, b2, eps)
    if variant == "bf16_resident":
        return edge_ffn_bf16_resident(x, gamma, w1, b1, w2, b2, eps)
    if variant == "bf16_fused_gate":
        return edge_ffn_bf16_fused_gate(x, gamma, w1, b1, w2, b2, eps)
    raise ValueError(f"Unknown variant: {variant}")
