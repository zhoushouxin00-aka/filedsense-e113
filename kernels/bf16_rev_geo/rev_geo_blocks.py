"""NC Reverse-Edge (R) and Geometry Re-injection (G) block variants + FP64 refs + byte models.

Reverse-Edge R variants (D=256, packed=512, MLP 512->512->256, LayerNorm eps=1e-5, 15 layers/step):
  (a) r_fp32_actual     Real NC fused .so ops (e113_reverse_pair_raw, e113_reverse_silu_bias_owned,
                        e113_nc_rms_norm_b1.col_sum_fp32), allow_tf32=False
  (b) r_tf32_actual     Exact same real NC fused ops, allow_tf32=True
  (c) r_bf16_resident   BF16-resident activations/grads, NVRTC sm_120 CUDA + cached cuBLASLt BF16
  (d) r_bf16_fused      BF16-resident + Triton fused mlp0+silu (recompute p0 in bwd) +
                        Triton fused mlp2+bias+baseline+masked_edges (eliminates residual & update)

Geometry G variants (15 blocks grouped, width=256, stacked=3840, MLP 512->256->256):
  (a) g_fp32_actual         Real NC fused grouped ops (e113_geometry_group, col_sum_fp32), allow_tf32=False
  (b) g_tf32_actual         Exact same real NC fused grouped ops, allow_tf32=True
  (c) g_bf16_resident       Full BF16-resident grouped G, NVRTC sm_120 CUDA + cached cuBLASLt BF16
  (d) g_bf16_fused          Triton fused msg+p_init+b0+silu & mlp1+b1 + zero-dup strided dp_init_all +
                            Triton split-K msg wgrad (all BF16 GEMMs)
  (e) g_bf16_fused_fp32init Same fused BF16-resident message/hidden/mlp1 path, keeping the geometry input
                            path (initial -> p_init_all fwd, dp_init_all -> d_initial/dW_init/d_msg/dW_msg bwd)
                            in FP32/TF32 so raw geometry features are never rounded to BF16.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from .triton_fused import (
    triton_geo_mlp1_bias_fwd,
    triton_geo_msg_add_silu_fwd,
    triton_geo_msg_wgrad_splitk,
    triton_rev_mlp0_silu_bwd,
    triton_rev_mlp0_silu_fwd,
    triton_rev_mlp2_bias_res_fwd,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent

LN_EPS = 1e-5
GEO_BLOCKS = 15
GEO_WIDTH = 256
GEO_STACKED = GEO_BLOCKS * GEO_WIDTH  # 3840

R_VARIANTS = ("r_fp32_actual", "r_tf32_actual", "r_bf16_resident", "r_bf16_fused")
G_VARIANTS = (
    "g_fp32_actual",
    "g_tf32_actual",
    "g_bf16_resident",
    "g_bf16_fused",
    "g_bf16_fused_fp32init",
)


@lru_cache(maxsize=1)
def load_bf16_rev_geo_library() -> None:
    """Load only our libbf16_rev_geo.so (used by mixprec integration & CPU tests)."""
    resolved = (HERE / "libbf16_rev_geo.so").resolve(strict=True)
    torch.ops.load_library(str(resolved))


@contextmanager
def tf32_mode(enabled: bool):
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.set_float32_matmul_precision(prev_prec)


def variant_tf32_context(variant: str):
    """Context manager enforcing the intended TF32 mode across BOTH forward and backward.

    Crucial for r_fp32_actual / r_tf32_actual because e113_reverse_silu_bias_owned.linear_silu
    uses PyTorch native AddmmBackward0, which reads the live global allow_tf32 flag at
    backward execution time (after forward returns).
    """
    if variant in ("r_fp32_actual", "g_fp32_actual"):
        return tf32_mode(False)
    if variant in ("r_tf32_actual", "g_tf32_actual", "g_bf16_fused_fp32init"):
        return tf32_mode(True)
    return nullcontext()


def _ensure_contig_aligned16(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if t.numel() > 0 and (t.data_ptr() % 16) != 0:
        t = t.clone()
    return t


_REV_BF16_STATS = {"fwd": 0, "bwd": 0}


def get_bf16_rev_stats() -> dict[str, int]:
    return dict(_REV_BF16_STATS)


def reset_bf16_rev_stats() -> None:
    _REV_BF16_STATS["fwd"] = 0
    _REV_BF16_STATS["bwd"] = 0


_GEO_BF16_STATS = {
    "fused_plans": 0,
    "fused_fwd": 0,
    "fused_bwd": 0,
    "fp32init_plans": 0,
    "fp32init_fwd": 0,
    "fp32init_bwd": 0,
}


def get_bf16_geo_stats() -> dict[str, int]:
    return dict(_GEO_BF16_STATS)


def reset_bf16_geo_stats() -> None:
    for k in _GEO_BF16_STATS:
        _GEO_BF16_STATS[k] = 0


# =============================================================================
# Shared real NC _FastBiasLinearFunction (torch.addmm + col_sum_fp32)
# =============================================================================
class _FastBiasLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, use_tf32: bool):
        ctx.set_materialize_grads(False)
        with tf32_mode(use_tf32):
            out = torch.addmm(bias, x, weight.t())
        ctx.save_for_backward(x, weight)
        ctx.use_tf32 = use_tf32
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None, None
        if torch.is_grad_enabled():
            raise RuntimeError("_FastBiasLinearFn is first-order NC only")
        x, weight = ctx.saved_tensors
        g = grad_out.contiguous()
        with tf32_mode(ctx.use_tf32):
            grad_x = torch.mm(g, weight) if ctx.needs_input_grad[0] else None
            grad_w = torch.mm(g.t(), x) if ctx.needs_input_grad[1] else None
        grad_b = torch.ops.e113_nc_rms_norm_b1.col_sum_fp32(g) if ctx.needs_input_grad[2] else None
        return grad_x, grad_w, grad_b, None


# =============================================================================
# BLOCK R: Reverse-Edge Fusion
# =============================================================================

def r_fp64_ref(
    edges: torch.Tensor,
    baseline: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    cutoff: torch.Tensor,
    reverse: torch.Tensor,
    valid: torch.Tensor,
    eps: float = LN_EPS,
) -> torch.Tensor:
    masked = torch.where((cutoff > 0)[:, None], edges, torch.zeros_like(edges))
    safe_rev = torch.where(valid, reverse, torch.zeros_like(reverse))
    opposite = torch.where(valid[:, None], masked.index_select(0, safe_rev), torch.zeros_like(masked))
    packed = torch.cat((masked, opposite), dim=-1)
    normed = F.layer_norm(packed, (512,), ln_w, ln_b, eps)
    h = F.silu(F.linear(normed, w0, b0))
    upd = F.linear(h, w2, b2)
    return (baseline + masked) + upd


class _RealRevPairRawFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, baseline, ln_w, ln_b, cutoff, reverse, valid, eps: float):
        ctx.set_materialize_grads(False)
        residual, normed, mean, inv = torch.ops.e113_reverse_pair_raw.forward(
            edges, baseline, ln_w, ln_b, cutoff, reverse, valid, None, eps
        )
        ctx.save_for_backward(edges, ln_w, mean, inv, cutoff, reverse, valid)
        return normed, residual

    @staticmethod
    def backward(ctx, grad_normed, grad_residual):
        if torch.is_grad_enabled():
            raise RuntimeError("_RealRevPairRawFn is first-order NC only")
        edges, ln_w, mean, inv, cutoff, reverse, valid = ctx.saved_tensors
        g_norm = grad_normed.contiguous()
        g_res = grad_residual.contiguous()
        d_edges, d_ln_w, d_ln_b = torch.ops.e113_reverse_pair_raw.paired_backward(
            edges, g_norm, ln_w, mean, inv, g_res, cutoff, reverse, valid, None, True
        )
        return d_edges, g_res, d_ln_w, d_ln_b, None, None, None, None


def r_actual_forward(
    edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, *, eps: float = LN_EPS,
    use_tf32: bool = False,
) -> torch.Tensor:
    with tf32_mode(use_tf32):
        masked = torch.where((cutoff > 0)[:, None], edges, torch.zeros_like(edges))
        safe_rev = torch.where(valid, reverse, torch.zeros_like(reverse))
        opposite = torch.where(valid[:, None], masked.index_select(0, safe_rev), torch.zeros_like(masked))
        paired = torch.cat((masked, opposite), dim=-1)
        normed = F.layer_norm(paired, (paired.shape[-1],), ln_w, ln_b, eps)
        h = F.silu(F.linear(normed, w0, b0))
        upd = F.linear(h, w2, b2)
        return (baseline + masked) + upd


class _RevBF16ResidentFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, eps: float):
        ctx.set_materialize_grads(False)
        ops = torch.ops.bf16_rev_geo
        w0_b = ops.cast_f32_to_bf16(w0)
        w2_b = ops.cast_f32_to_bf16(w2)
        residual, normed_b, mean, inv = ops.paired_rev_fwd_f32_to_bf16(
            edges, baseline, ln_w, ln_b, cutoff, reverse, valid, eps
        )
        p0_b = ops.bf16_gemm_bf16(normed_b, w0_b, False, True)
        h_b = ops.silu_bias_fwd_bf16_w512(p0_b, b0)
        upd_f32 = ops.bf16_gemm_f32(h_b, w2_b, False, True)
        out = ops.add_bias_residual_w256_f32(upd_f32, residual, b2)
        ctx.save_for_backward(edges, ln_w, mean, inv, cutoff, reverse, valid, normed_b, p0_b, h_b, w0_b, b0, w2_b)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 12
        if torch.is_grad_enabled():
            raise RuntimeError("_RevBF16ResidentFn is first-order NC only")
        edges, ln_w, mean, inv, cutoff, reverse, valid, normed_b, p0_b, h_b, w0_b, b0, w2_b = ctx.saved_tensors
        ops = torch.ops.bf16_rev_geo
        dy = grad_out.contiguous()
        dy_b, db2 = ops.cast_dy_colsum_w256(dy)
        dh_b = ops.bf16_gemm_bf16(dy_b, w2_b, False, False)
        dw2 = ops.bf16_gemm_f32(dy_b, h_b, True, False)
        dp0_b, db0 = ops.silu_bwd_bf16_db0_w512(dh_b, p0_b, b0)
        d_normed_b = ops.bf16_gemm_bf16(dp0_b, w0_b, False, False)
        dw0 = ops.bf16_gemm_f32(dp0_b, normed_b, True, False)
        d_edges, d_ln_w, d_ln_b = ops.paired_rev_bwd_bf16_to_f32(
            edges, d_normed_b, ln_w, mean, inv, dy, cutoff, reverse, valid
        )
        return d_edges, dy, d_ln_w, d_ln_b, dw0, db0, dw2, db2, None, None, None, None


class _RevBF16FusedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, eps: float):
        ctx.set_materialize_grads(False)
        edges = _ensure_contig_aligned16(edges)
        baseline = _ensure_contig_aligned16(baseline)
        ln_w = _ensure_contig_aligned16(ln_w)
        ln_b = _ensure_contig_aligned16(ln_b)
        w0 = _ensure_contig_aligned16(w0)
        b0 = _ensure_contig_aligned16(b0)
        w2 = _ensure_contig_aligned16(w2)
        b2 = _ensure_contig_aligned16(b2)
        cutoff = cutoff.contiguous()
        reverse = reverse.contiguous()
        valid = valid.contiguous()
        ops = torch.ops.bf16_rev_geo
        with torch.cuda.device(edges.device):
            w0_b = ops.cast_f32_to_bf16(w0)
            w2_b = ops.cast_f32_to_bf16(w2)
            _, normed_b, mean, inv = ops.paired_rev_fwd_f32_to_bf16(
                edges, None, ln_w, ln_b, cutoff, reverse, valid, eps
            )
            h_b = triton_rev_mlp0_silu_fwd(normed_b, w0_b, b0)
            out = triton_rev_mlp2_bias_res_fwd(h_b, w2_b, b2, baseline, edges, cutoff)
        ctx.save_for_backward(edges, ln_w, mean, inv, cutoff, reverse, valid, normed_b, h_b, w0_b, b0, w2_b)
        _REV_BF16_STATS["fwd"] += 1
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 12
        if torch.is_grad_enabled():
            raise RuntimeError("_RevBF16FusedFn is first-order NC only (create_graph=True / double backward unsupported)")
        edges, ln_w, mean, inv, cutoff, reverse, valid, normed_b, h_b, w0_b, b0, w2_b = ctx.saved_tensors
        (
            needs_edges, needs_base, needs_ln_w, needs_ln_b,
            needs_w0, needs_b0, needs_w2, needs_b2, _, _, _, _,
        ) = ctx.needs_input_grad
        ops = torch.ops.bf16_rev_geo
        dy = _ensure_contig_aligned16(grad_out)
        with torch.cuda.device(dy.device):
            dy_b, db2 = ops.cast_dy_colsum_w256(dy)
            dw2 = ops.bf16_gemm_f32(dy_b, h_b, True, False) if needs_w2 else None
            need_mlp0 = needs_edges or needs_ln_w or needs_ln_b or needs_w0 or needs_b0
            if need_mlp0:
                dh_b = ops.bf16_gemm_bf16(dy_b, w2_b, False, False)
                dp0_b, db0 = triton_rev_mlp0_silu_bwd(normed_b, w0_b, b0, dh_b)
                dw0 = ops.bf16_gemm_f32(dp0_b, normed_b, True, False) if needs_w0 else None
            else:
                dp0_b = None
                db0 = None
                dw0 = None
            if needs_edges or needs_ln_w or needs_ln_b:
                d_normed_b = ops.bf16_gemm_bf16(dp0_b, w0_b, False, False)
                d_edges, d_ln_w, d_ln_b = ops.paired_rev_bwd_bf16_to_f32(
                    edges, d_normed_b, ln_w, mean, inv, dy, cutoff, reverse, valid
                )
            else:
                d_edges = d_ln_w = d_ln_b = None
        _REV_BF16_STATS["bwd"] += 1
        return (
            d_edges if needs_edges else None,
            dy if needs_base else None,
            d_ln_w if needs_ln_w else None,
            d_ln_b if needs_ln_b else None,
            dw0,
            db0 if needs_b0 else None,
            dw2,
            db2 if needs_b2 else None,
            None, None, None, None,
        )


def rev_bf16_fused(
    edges: torch.Tensor,
    baseline: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    cutoff: torch.Tensor,
    reverse: torch.Tensor,
    valid: torch.Tensor,
    eps: float = LN_EPS,
) -> torch.Tensor:
    """Production NC Reverse-Edge (R) BF16 fused op (FP32 params & residual, BF16 internal MLP)."""
    load_bf16_rev_geo_library()
    return _RevBF16FusedFn.apply(
        edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, float(eps)
    )


def run_rev_variant(
    variant: str,
    edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid,
    eps: float = LN_EPS,
) -> torch.Tensor:
    if variant == "r_fp32_actual":
        return r_actual_forward(
            edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, eps=eps, use_tf32=False
        )
    elif variant == "r_tf32_actual":
        return r_actual_forward(
            edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, eps=eps, use_tf32=True
        )
    load_bf16_rev_geo_library()
    if variant == "r_bf16_resident":
        return _RevBF16ResidentFn.apply(edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, eps)
    elif variant == "r_bf16_fused":
        return _RevBF16FusedFn.apply(edges, baseline, ln_w, ln_b, w0, b0, w2, b2, cutoff, reverse, valid, eps)
    raise ValueError(f"Unknown R variant: {variant}")


# =============================================================================
# BLOCK G: Geometry Re-injection (15-block grouped module)
# =============================================================================

def g_fp64_ref(
    initial: torch.Tensor,
    messages_list: list[torch.Tensor],
    w0_list: list[torch.Tensor],
    b0_list: list[torch.Tensor],
    w1_list: list[torch.Tensor],
    b1_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    outs = []
    for k in range(GEO_BLOCKS):
        cat_in = torch.cat((initial, messages_list[k]), dim=-1)
        h = F.silu(F.linear(cat_in, w0_list[k], b0_list[k]))
        outs.append(F.linear(h, w1_list[k], b1_list[k]))
    return outs


_GEO_STATIC_BUFS: dict[tuple[str, torch.device, torch.dtype], torch.Tensor] = {}


def _get_geo_stacked_buf(name: str, rows: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (name, device, dtype)
    buf = _GEO_STATIC_BUFS.get(key)
    if buf is None or buf.shape[0] < rows:
        cap = max(131072, ((rows + 16383) // 16384) * 16384) if rows > 4096 else rows
        _GEO_STATIC_BUFS.pop(key, None)
        buf = torch.empty((cap, GEO_STACKED), device=device, dtype=dtype)
        _GEO_STATIC_BUFS[key] = buf
    return buf[:rows]


def _get_geo_dw_buf(device: torch.device) -> torch.Tensor:
    key = ("dw_full", device, torch.float32)
    buf = _GEO_STATIC_BUFS.get(key)
    if buf is None:
        buf = torch.empty((GEO_BLOCKS, GEO_WIDTH, 2 * GEO_WIDTH), device=device, dtype=torch.float32)
        _GEO_STATIC_BUFS[key] = buf
    return buf


def clear_geo_static_buffers() -> None:
    _GEO_STATIC_BUFS.clear()


@dataclass
class _GeoState:
    rows: int
    device: torch.device
    p_init_all: torch.Tensor | None = None
    dp_init_all: torch.Tensor | None = None
    dw_full: torch.Tensor | None = None
    seen_blocks: list[bool] = field(default_factory=lambda: [False] * GEO_BLOCKS)

    def ensure_bwd(self, dp_dtype: torch.dtype) -> None:
        if self.dp_init_all is None:
            self.dp_init_all = _get_geo_stacked_buf("dp_init_all", self.rows, self.device, dp_dtype)
            self.dw_full = _get_geo_dw_buf(self.device)


# --- G (a)/(b): Faithful current NC grouped path (FP32 / TF32) ---
class _GeoActualInitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _GeoState, use_tf32: bool, initial: torch.Tensor, *weights_and_biases: torch.Tensor):
        ctx.set_materialize_grads(False)
        weights = weights_and_biases[:GEO_BLOCKS]
        biases = weights_and_biases[GEO_BLOCKS:]
        with tf32_mode(use_tf32):
            w_init_stacked = torch.cat([w[:, :GEO_WIDTH] for w in weights], dim=0).contiguous()
            b_stacked = torch.cat(biases, dim=0).contiguous()
            p_out = _get_geo_stacked_buf("p_init_all", initial.shape[0], initial.device, torch.float32)
            torch.addmm(b_stacked, initial, w_init_stacked.t(), out=p_out)
        state.p_init_all = p_out
        ctx.save_for_backward(initial, w_init_stacked)
        ctx.state = state
        ctx.use_tf32 = use_tf32
        return initial.new_zeros((1,))

    @staticmethod
    def backward(ctx, grad_anchor):
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoActualInitFn is first-order NC only")
        initial, w_init_stacked = ctx.saved_tensors
        state: _GeoState = ctx.state
        dp_init_all = state.dp_init_all
        dw_full = state.dw_full
        state.p_init_all = None
        state.dp_init_all = None
        state.dw_full = None
        if dp_init_all is None or dw_full is None or not all(state.seen_blocks):
            raise RuntimeError("Incomplete grouped geometry backward")
        with tf32_mode(ctx.use_tf32):
            grad_initial = torch.mm(dp_init_all, w_init_stacked) if ctx.needs_input_grad[2] else None
            dw_init_all = torch.mm(dp_init_all.t(), initial)
        dw_full[:, :, :GEO_WIDTH].copy_(dw_init_all.view(GEO_BLOCKS, GEO_WIDTH, GEO_WIDTH))
        weight_grads = tuple(
            dw_full[i].clone() if ctx.needs_input_grad[3 + i] else None for i in range(GEO_BLOCKS)
        )
        return None, None, grad_initial, *weight_grads, *((None,) * GEO_BLOCKS)


class _GeoActualBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, messages, weight, bias, state: _GeoState, block_idx: int, use_tf32: bool):
        ctx.set_materialize_grads(False)
        with tf32_mode(use_tf32):
            w_msg = weight[:, GEO_WIDTH:]
            p_msg = torch.mm(messages, w_msg.t())
        hidden, preact = torch.ops.e113_geometry_group.add_silu_forward(state.p_init_all, block_idx, p_msg)
        if block_idx == GEO_BLOCKS - 1:
            state.p_init_all = None
        ctx.save_for_backward(messages, weight, preact)
        ctx.state = state
        ctx.block_idx = block_idx
        ctx.use_tf32 = use_tf32
        return hidden

    @staticmethod
    def backward(ctx, grad_hidden):
        if grad_hidden is None:
            return (None,) * 7
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoActualBlockFn is first-order NC only")
        messages, weight, preact = ctx.saved_tensors
        state: _GeoState = ctx.state
        block_idx: int = ctx.block_idx
        state.ensure_bwd(torch.float32)
        dp_msg, dbias = torch.ops.e113_geometry_group.silu_backward_scatter_dbias(
            grad_hidden, preact, state.dp_init_all, block_idx
        )
        with tf32_mode(ctx.use_tf32):
            grad_messages = torch.mm(dp_msg, weight[:, GEO_WIDTH:]) if ctx.needs_input_grad[1] else None
            torch.mm(dp_msg.t(), messages, out=state.dw_full[block_idx, :, GEO_WIDTH:])
        state.seen_blocks[block_idx] = True
        grad_anchor = preact.new_zeros((1,))
        return grad_anchor, grad_messages, None, dbias if ctx.needs_input_grad[3] else None, None, None, None


class _FastBiasLinearTF32AwareFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, use_tf32: bool):
        ctx.set_materialize_grads(False)
        with tf32_mode(use_tf32):
            out = torch.addmm(bias, x, weight.t())
        ctx.save_for_backward(x, weight)
        ctx.use_tf32 = use_tf32
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None, None
        if torch.is_grad_enabled():
            raise RuntimeError("_FastBiasLinearTF32AwareFn is first-order NC only")
        x, weight = ctx.saved_tensors
        g = grad_out.contiguous()
        with tf32_mode(ctx.use_tf32):
            grad_x = torch.mm(g, weight) if ctx.needs_input_grad[0] else None
            grad_w = torch.mm(g.t(), x) if ctx.needs_input_grad[1] else None
        grad_b = torch.ops.e113_nc_rms_norm_b1.col_sum_fp32(g) if ctx.needs_input_grad[2] else None
        return grad_x, grad_w, grad_b, None


# --- G (c): Full BF16-resident grouped G (pure CUDA + cuBLASLt) ---
class _GeoBF16ResInitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _GeoState, initial: torch.Tensor, *weights_and_biases: torch.Tensor):
        ctx.set_materialize_grads(False)
        ops = torch.ops.bf16_rev_geo
        weights = weights_and_biases[:GEO_BLOCKS]
        w_init_f32 = torch.cat([w[:, :GEO_WIDTH] for w in weights], dim=0).contiguous()
        w_init_b = ops.cast_f32_to_bf16(w_init_f32)
        initial_b = ops.cast_f32_to_bf16(initial)
        p_out = ops.bf16_gemm_bf16(initial_b, w_init_b, False, True)
        state.p_init_all = p_out
        ctx.save_for_backward(initial_b, w_init_b)
        ctx.state = state
        return initial.new_zeros((1,))

    @staticmethod
    def backward(ctx, grad_anchor):
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoBF16ResInitFn is first-order NC only")
        initial_b, w_init_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        ops = torch.ops.bf16_rev_geo
        dp_init_all = state.dp_init_all
        dw_full = state.dw_full
        state.p_init_all = None
        state.dp_init_all = None
        state.dw_full = None
        if dp_init_all is None or dw_full is None or not all(state.seen_blocks):
            raise RuntimeError("Incomplete BF16 grouped geometry backward")
        grad_initial = ops.bf16_gemm_f32(dp_init_all, w_init_b, False, False) if ctx.needs_input_grad[1] else None
        dw_init_all = ops.bf16_gemm_f32(dp_init_all, initial_b, True, False)
        dw_full[:, :, :GEO_WIDTH].copy_(dw_init_all.view(GEO_BLOCKS, GEO_WIDTH, GEO_WIDTH))
        weight_grads = tuple(
            dw_full[i].clone() if ctx.needs_input_grad[2 + i] else None for i in range(GEO_BLOCKS)
        )
        return None, grad_initial, *weight_grads, *((None,) * GEO_BLOCKS)


class _GeoBF16ResBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, messages, w0, b0, w1, b1, state: _GeoState, block_idx: int):
        ctx.set_materialize_grads(False)
        ops = torch.ops.bf16_rev_geo
        w_msg_b = ops.cast_f32_to_bf16(w0[:, GEO_WIDTH:].contiguous())
        w1_b = ops.cast_f32_to_bf16(w1)
        msg_b = ops.cast_f32_to_bf16(messages)
        p_msg_b = ops.bf16_gemm_bf16(msg_b, w_msg_b, False, True)
        hidden_b, preact_b = ops.geo_add_silu_bias_fwd_bf16(state.p_init_all, block_idx, p_msg_b, b0)
        if block_idx == GEO_BLOCKS - 1:
            state.p_init_all = None
        out = ops.bf16_gemm_bias_f32(hidden_b, w1_b, b1)
        ctx.save_for_backward(msg_b, w_msg_b, w1_b, hidden_b, preact_b)
        ctx.state = state
        ctx.block_idx = block_idx
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 8
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoBF16ResBlockFn is first-order NC only")
        msg_b, w_msg_b, w1_b, hidden_b, preact_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        block_idx: int = ctx.block_idx
        ops = torch.ops.bf16_rev_geo
        state.ensure_bwd(torch.bfloat16)
        dy = grad_out.contiguous()
        dy_b, db1 = ops.cast_dy_colsum_w256(dy)
        dh_b = ops.bf16_gemm_bf16(dy_b, w1_b, False, False)
        dw1 = ops.bf16_gemm_f32(dy_b, hidden_b, True, False)
        dp_msg_b, db0 = ops.geo_silu_bwd_scatter_db0_bf16(dh_b, preact_b, state.dp_init_all, block_idx, True)
        d_msg = ops.bf16_gemm_f32(dp_msg_b, w_msg_b, False, False) if ctx.needs_input_grad[1] else None
        dw_msg = ops.bf16_gemm_f32(dp_msg_b, msg_b, True, False)
        state.dw_full[block_idx, :, GEO_WIDTH:].copy_(dw_msg)
        state.seen_blocks[block_idx] = True
        grad_anchor = dy.new_zeros((1,))
        return grad_anchor, d_msg, None, db0, dw1, db1, None, None


# --- G (d): Triton Fused BF16-resident grouped G (zero dp_msg dup, zero msg_b) ---
class _GeoBF16FusedBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, messages, w0, b0, w1, b1, state: _GeoState, block_idx: int):
        ctx.set_materialize_grads(False)
        ops = torch.ops.bf16_rev_geo
        w_msg_b = ops.cast_f32_to_bf16(w0[:, GEO_WIDTH:].contiguous())
        w1_b = ops.cast_f32_to_bf16(w1)
        hidden_b, preact_b = triton_geo_msg_add_silu_fwd(messages, w_msg_b, state.p_init_all, block_idx, b0)
        if block_idx == GEO_BLOCKS - 1:
            state.p_init_all = None
        out = triton_geo_mlp1_bias_fwd(hidden_b, w1_b, b1)
        ctx.save_for_backward(messages, w_msg_b, w1_b, hidden_b, preact_b)
        ctx.state = state
        ctx.block_idx = block_idx
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 8
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoBF16FusedBlockFn is first-order NC only")
        messages, w_msg_b, w1_b, hidden_b, preact_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        block_idx: int = ctx.block_idx
        ops = torch.ops.bf16_rev_geo
        state.ensure_bwd(torch.bfloat16)
        dy = grad_out.contiguous()
        dy_b, db1 = ops.cast_dy_colsum_w256(dy)
        dh_b = ops.bf16_gemm_bf16(dy_b, w1_b, False, False)
        dw1 = ops.bf16_gemm_f32(dy_b, hidden_b, True, False)
        _, db0 = ops.geo_silu_bwd_scatter_db0_bf16(dh_b, preact_b, state.dp_init_all, block_idx, False)
        dp_k_strided = state.dp_init_all[:, block_idx * GEO_WIDTH : (block_idx + 1) * GEO_WIDTH]
        d_msg = ops.bf16_gemm_f32(dp_k_strided, w_msg_b, False, False) if ctx.needs_input_grad[1] else None
        dw_msg = triton_geo_msg_wgrad_splitk(state.dp_init_all, block_idx, messages)
        state.dw_full[block_idx, :, GEO_WIDTH:].copy_(dw_msg)
        state.seen_blocks[block_idx] = True
        grad_anchor = dy.new_zeros((1,))
        return grad_anchor, d_msg, None, db0, dw1, db1, None, None


# --- G (e): Triton Fused BF16-resident with FP32/TF32 geometry input path ---
class _GeoBF16FusedFP32InitBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, messages, w0, b0, w1, b1, state: _GeoState, block_idx: int):
        ctx.set_materialize_grads(False)
        ops = torch.ops.bf16_rev_geo
        w_msg_b = ops.cast_f32_to_bf16(w0[:, GEO_WIDTH:].contiguous())
        w1_b = ops.cast_f32_to_bf16(w1)
        # p_init_all is FP32 (with b0 already baked in via addmm)
        hidden_b, preact_b = triton_geo_msg_add_silu_fwd(messages, w_msg_b, state.p_init_all, block_idx, None)
        if block_idx == GEO_BLOCKS - 1:
            state.p_init_all = None
        out = triton_geo_mlp1_bias_fwd(hidden_b, w1_b, b1)
        ctx.save_for_backward(messages, w0, w1_b, hidden_b, preact_b)
        ctx.state = state
        ctx.block_idx = block_idx
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 8
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoBF16FusedFP32InitBlockFn is first-order NC only")
        messages, w0, w1_b, hidden_b, preact_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        block_idx: int = ctx.block_idx
        ops = torch.ops.bf16_rev_geo
        state.ensure_bwd(torch.float32)
        dy = grad_out.contiguous()
        dy_b, db1 = ops.cast_dy_colsum_w256(dy)
        dh_b = ops.bf16_gemm_bf16(dy_b, w1_b, False, False)
        dw1 = ops.bf16_gemm_f32(dy_b, hidden_b, True, False)
        db0 = ops.geo_silu_bwd_scatter_f32_db0(dh_b, preact_b, state.dp_init_all, block_idx)
        dp_k_f32 = state.dp_init_all[:, block_idx * GEO_WIDTH : (block_idx + 1) * GEO_WIDTH]
        with tf32_mode(True):
            d_msg = torch.mm(dp_k_f32, w0[:, GEO_WIDTH:]) if ctx.needs_input_grad[1] else None
            torch.mm(dp_k_f32.t(), messages, out=state.dw_full[block_idx, :, GEO_WIDTH:])
        state.seen_blocks[block_idx] = True
        grad_anchor = dy.new_zeros((1,))
        return grad_anchor, d_msg, None, db0, dw1, db1, None, None


# --- Production NC Geometry (G) BF16 Fused & FP32-Init Autograd Ops ---
@dataclass(frozen=True)
class BF16GeoPlan:
    impl: str  # "bf16_fused" | "bf16_fused_fp32init"
    anchor: torch.Tensor
    state: _GeoState


class _GeoProdBF16FusedInitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state: _GeoState, initial: torch.Tensor, *weights_and_biases: torch.Tensor):
        ctx.set_materialize_grads(False)
        initial = _ensure_contig_aligned16(initial)
        weights = weights_and_biases[:GEO_BLOCKS]
        ops = torch.ops.bf16_rev_geo
        with torch.cuda.device(initial.device):
            w_init_f32 = _ensure_contig_aligned16(
                torch.cat([w[:, :GEO_WIDTH] for w in weights], dim=0).contiguous()
            )
            w_init_b = ops.cast_f32_to_bf16(w_init_f32)
            initial_b = ops.cast_f32_to_bf16(initial)
            p_out = ops.bf16_gemm_bf16(initial_b, w_init_b, False, True)
        state.p_init_all = p_out
        ctx.save_for_backward(initial_b, w_init_b)
        ctx.state = state
        _GEO_BF16_STATS["fused_plans"] += 1
        return initial.new_zeros((1,))

    @staticmethod
    def backward(ctx, grad_anchor):
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoProdBF16FusedInitFn is first-order NC only (create_graph=True unsupported)")
        initial_b, w_init_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        dp_init_all = state.dp_init_all
        dw_full = state.dw_full
        state.p_init_all = None
        state.dp_init_all = None
        state.dw_full = None
        if dp_init_all is None or dw_full is None or not all(state.seen_blocks):
            raise RuntimeError("Incomplete BF16 grouped geometry backward")
        ops = torch.ops.bf16_rev_geo
        need_any_w = any(ctx.needs_input_grad[2 + i] for i in range(GEO_BLOCKS))
        with torch.cuda.device(dp_init_all.device):
            grad_initial = ops.bf16_gemm_f32(dp_init_all, w_init_b, False, False) if ctx.needs_input_grad[1] else None
            if need_any_w:
                dw_init_all = ops.bf16_gemm_f32(dp_init_all, initial_b, True, False)
                dw_full[:, :, :GEO_WIDTH].copy_(dw_init_all.view(GEO_BLOCKS, GEO_WIDTH, GEO_WIDTH))
        weight_grads = tuple(
            dw_full[i].clone() if ctx.needs_input_grad[2 + i] else None for i in range(GEO_BLOCKS)
        )
        return None, grad_initial, *weight_grads, *((None,) * GEO_BLOCKS)


class _GeoProdBF16FusedBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, messages, w0, b0, w1, b1, state: _GeoState, block_idx: int):
        ctx.set_materialize_grads(False)
        messages = _ensure_contig_aligned16(messages)
        b0 = _ensure_contig_aligned16(b0)
        w1 = _ensure_contig_aligned16(w1)
        b1 = _ensure_contig_aligned16(b1)
        ops = torch.ops.bf16_rev_geo
        with torch.cuda.device(messages.device):
            w_msg_f32 = _ensure_contig_aligned16(w0[:, GEO_WIDTH:].contiguous())
            w_msg_b = ops.cast_f32_to_bf16(w_msg_f32)
            w1_b = ops.cast_f32_to_bf16(w1)
            hidden_b, preact_b = triton_geo_msg_add_silu_fwd(messages, w_msg_b, state.p_init_all, block_idx, b0)
            if block_idx == GEO_BLOCKS - 1:
                state.p_init_all = None
            out = triton_geo_mlp1_bias_fwd(hidden_b, w1_b, b1)
        ctx.save_for_backward(messages, w_msg_b, w1_b, hidden_b, preact_b)
        ctx.state = state
        ctx.block_idx = block_idx
        _GEO_BF16_STATS["fused_fwd"] += 1
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 8
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoProdBF16FusedBlockFn is first-order NC only (create_graph=True unsupported)")
        messages, w_msg_b, w1_b, hidden_b, preact_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        block_idx: int = ctx.block_idx
        ops = torch.ops.bf16_rev_geo
        dy = _ensure_contig_aligned16(grad_out)
        with torch.cuda.device(dy.device):
            state.ensure_bwd(torch.bfloat16)
            dy_b, db1 = ops.cast_dy_colsum_w256(dy)
            dh_b = ops.bf16_gemm_bf16(dy_b, w1_b, False, False)
            dw1 = ops.bf16_gemm_f32(dy_b, hidden_b, True, False) if ctx.needs_input_grad[4] else None
            _, db0 = ops.geo_silu_bwd_scatter_db0_bf16(dh_b, preact_b, state.dp_init_all, block_idx, False)
            dp_k_strided = state.dp_init_all[:, block_idx * GEO_WIDTH : (block_idx + 1) * GEO_WIDTH]
            d_msg = ops.bf16_gemm_f32(dp_k_strided, w_msg_b, False, False) if ctx.needs_input_grad[1] else None
            dw_msg = triton_geo_msg_wgrad_splitk(state.dp_init_all, block_idx, messages)
            state.dw_full[block_idx, :, GEO_WIDTH:].copy_(dw_msg)
        state.seen_blocks[block_idx] = True
        _GEO_BF16_STATS["fused_bwd"] += 1
        grad_anchor = dy.new_zeros((1,))
        return (
            grad_anchor,
            d_msg,
            None,
            db0 if ctx.needs_input_grad[3] else None,
            dw1,
            db1 if ctx.needs_input_grad[5] else None,
            None,
            None,
        )


class _GeoProdFP32InitInitFn(torch.autograd.Function):
    """Production FP32/TF32 geometry-input init precompute.
    Never modifies global TF32 flags — inherits live cuBLAS TF32 state (matching geometry_group/ops.py)."""

    @staticmethod
    def forward(ctx, state: _GeoState, initial: torch.Tensor, *weights_and_biases: torch.Tensor):
        ctx.set_materialize_grads(False)
        initial = _ensure_contig_aligned16(initial)
        weights = weights_and_biases[:GEO_BLOCKS]
        biases = weights_and_biases[GEO_BLOCKS:]
        with torch.cuda.device(initial.device):
            w_init_stacked = torch.cat([w[:, :GEO_WIDTH] for w in weights], dim=0).contiguous()
            b_stacked = torch.cat(biases, dim=0).contiguous()
            p_out = _get_geo_stacked_buf("p_init_all", initial.shape[0], initial.device, torch.float32)
            torch.addmm(b_stacked, initial, w_init_stacked.t(), out=p_out)
        state.p_init_all = p_out
        ctx.save_for_backward(initial, w_init_stacked)
        ctx.state = state
        _GEO_BF16_STATS["fp32init_plans"] += 1
        return initial.new_zeros((1,))

    @staticmethod
    def backward(ctx, grad_anchor):
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoProdFP32InitInitFn is first-order NC only (create_graph=True unsupported)")
        initial, w_init_stacked = ctx.saved_tensors
        state: _GeoState = ctx.state
        dp_init_all = state.dp_init_all
        dw_full = state.dw_full
        state.p_init_all = None
        state.dp_init_all = None
        state.dw_full = None
        if dp_init_all is None or dw_full is None or not all(state.seen_blocks):
            raise RuntimeError("Incomplete BF16-FP32Init grouped geometry backward")
        need_any_w = any(ctx.needs_input_grad[2 + i] for i in range(GEO_BLOCKS))
        with torch.cuda.device(dp_init_all.device):
            grad_initial = torch.mm(dp_init_all, w_init_stacked) if ctx.needs_input_grad[1] else None
            if need_any_w:
                dw_init_all = torch.mm(dp_init_all.t(), initial)
                dw_full[:, :, :GEO_WIDTH].copy_(dw_init_all.view(GEO_BLOCKS, GEO_WIDTH, GEO_WIDTH))
        weight_grads = tuple(
            dw_full[i].clone() if ctx.needs_input_grad[2 + i] else None for i in range(GEO_BLOCKS)
        )
        return None, grad_initial, *weight_grads, *((None,) * GEO_BLOCKS)


class _GeoProdFP32InitBlockFn(torch.autograd.Function):
    """Production BF16-fused geometry block with FP32/TF32 geometry-input & message-grad path.
    Never modifies global TF32 flags — inherits live cuBLAS TF32 state."""

    @staticmethod
    def forward(ctx, anchor, messages, w0, b0, w1, b1, state: _GeoState, block_idx: int):
        ctx.set_materialize_grads(False)
        messages = _ensure_contig_aligned16(messages)
        w1 = _ensure_contig_aligned16(w1)
        b1 = _ensure_contig_aligned16(b1)
        ops = torch.ops.bf16_rev_geo
        with torch.cuda.device(messages.device):
            w_msg_f32 = _ensure_contig_aligned16(w0[:, GEO_WIDTH:].contiguous())
            w_msg_b = ops.cast_f32_to_bf16(w_msg_f32)
            w1_b = ops.cast_f32_to_bf16(w1)
            # p_init_all is FP32 with b0 already folded in via addmm.
            hidden_b, preact_b = triton_geo_msg_add_silu_fwd(messages, w_msg_b, state.p_init_all, block_idx, None)
            if block_idx == GEO_BLOCKS - 1:
                state.p_init_all = None
            out = triton_geo_mlp1_bias_fwd(hidden_b, w1_b, b1)
        ctx.save_for_backward(messages, w0, w1_b, hidden_b, preact_b)
        ctx.state = state
        ctx.block_idx = block_idx
        _GEO_BF16_STATS["fp32init_fwd"] += 1
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 8
        if torch.is_grad_enabled():
            raise RuntimeError("_GeoProdFP32InitBlockFn is first-order NC only (create_graph=True unsupported)")
        messages, w0, w1_b, hidden_b, preact_b = ctx.saved_tensors
        state: _GeoState = ctx.state
        block_idx: int = ctx.block_idx
        ops = torch.ops.bf16_rev_geo
        dy = _ensure_contig_aligned16(grad_out)
        with torch.cuda.device(dy.device):
            state.ensure_bwd(torch.float32)
            dy_b, db1 = ops.cast_dy_colsum_w256(dy)
            dh_b = ops.bf16_gemm_bf16(dy_b, w1_b, False, False)
            dw1 = ops.bf16_gemm_f32(dy_b, hidden_b, True, False) if ctx.needs_input_grad[4] else None
            db0 = ops.geo_silu_bwd_scatter_f32_db0(dh_b, preact_b, state.dp_init_all, block_idx)
            dp_k_f32 = state.dp_init_all[:, block_idx * GEO_WIDTH : (block_idx + 1) * GEO_WIDTH]
            d_msg = torch.mm(dp_k_f32, w0[:, GEO_WIDTH:]) if ctx.needs_input_grad[1] else None
            torch.mm(dp_k_f32.t(), messages, out=state.dw_full[block_idx, :, GEO_WIDTH:])
        state.seen_blocks[block_idx] = True
        _GEO_BF16_STATS["fp32init_bwd"] += 1
        grad_anchor = dy.new_zeros((1,))
        return (
            grad_anchor,
            d_msg,
            None,
            db0 if ctx.needs_input_grad[3] else None,
            dw1,
            db1 if ctx.needs_input_grad[5] else None,
            None,
            None,
        )


def prepare_geo_bf16(
    impl: str,
    initial: torch.Tensor,
    w0_list: list[torch.Tensor],
    b0_list: list[torch.Tensor],
) -> BF16GeoPlan:
    """Prepare grouped 15-block NC Geometry plan for production geo_impl."""
    load_bf16_rev_geo_library()
    if len(w0_list) != GEO_BLOCKS or len(b0_list) != GEO_BLOCKS:
        raise ValueError(f"Expected {GEO_BLOCKS} geometry blocks, got {len(w0_list)}/{len(b0_list)}")
    state = _GeoState(rows=initial.shape[0], device=initial.device)
    if impl == "bf16_fused":
        anchor = _GeoProdBF16FusedInitFn.apply(state, initial, *w0_list, *b0_list)
    elif impl == "bf16_fused_fp32init":
        anchor = _GeoProdFP32InitInitFn.apply(state, initial, *w0_list, *b0_list)
    else:
        raise ValueError(f"Unknown geo_impl: {impl!r}")
    return BF16GeoPlan(impl=impl, anchor=anchor, state=state)


def run_geo_bf16_block(
    plan: BF16GeoPlan,
    block_idx: int,
    messages: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> torch.Tensor:
    """Execute one block (0..14) of a prepared BF16GeoPlan."""
    if plan.impl == "bf16_fused":
        return _GeoProdBF16FusedBlockFn.apply(
            plan.anchor, messages, w0, b0, w1, b1, plan.state, block_idx
        )
    if plan.impl == "bf16_fused_fp32init":
        return _GeoProdFP32InitBlockFn.apply(
            plan.anchor, messages, w0, b0, w1, b1, plan.state, block_idx
        )
    raise ValueError(f"Unknown geo_impl in plan: {plan.impl!r}")


def geo_bf16_fused(
    initial: torch.Tensor,
    messages_list: list[torch.Tensor],
    w0_list: list[torch.Tensor],
    b0_list: list[torch.Tensor],
    w1_list: list[torch.Tensor],
    b1_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Production NC Geometry (G) BF16 fused 15-block grouped op."""
    plan = prepare_geo_bf16("bf16_fused", initial, w0_list, b0_list)
    return [
        run_geo_bf16_block(plan, k, messages_list[k], w0_list[k], b0_list[k], w1_list[k], b1_list[k])
        for k in range(GEO_BLOCKS)
    ]


def geo_bf16_fused_fp32init(
    initial: torch.Tensor,
    messages_list: list[torch.Tensor],
    w0_list: list[torch.Tensor],
    b0_list: list[torch.Tensor],
    w1_list: list[torch.Tensor],
    b1_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Production NC Geometry (G) BF16 fused with FP32/TF32 geometry-input path."""
    plan = prepare_geo_bf16("bf16_fused_fp32init", initial, w0_list, b0_list)
    return [
        run_geo_bf16_block(plan, k, messages_list[k], w0_list[k], b0_list[k], w1_list[k], b1_list[k])
        for k in range(GEO_BLOCKS)
    ]


def run_geo_variant(
    variant: str,
    initial: torch.Tensor,
    messages_list: list[torch.Tensor],
    w0_list: list[torch.Tensor],
    b0_list: list[torch.Tensor],
    w1_list: list[torch.Tensor],
    b1_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    load_bf16_rev_geo_library()
    assert len(messages_list) == GEO_BLOCKS
    state = _GeoState(rows=initial.shape[0], device=initial.device)
    outs = []
    if variant in ("g_fp32_actual", "g_tf32_actual"):
        use_tf32 = variant == "g_tf32_actual"
        anchor = _GeoActualInitFn.apply(state, use_tf32, initial, *w0_list, *b0_list)
        for k in range(GEO_BLOCKS):
            h = _GeoActualBlockFn.apply(anchor, messages_list[k], w0_list[k], b0_list[k], state, k, use_tf32)
            outs.append(_FastBiasLinearTF32AwareFn.apply(h, w1_list[k], b1_list[k], use_tf32))
        return outs
    elif variant == "g_bf16_resident":
        anchor = _GeoBF16ResInitFn.apply(state, initial, *w0_list, *b0_list)
        for k in range(GEO_BLOCKS):
            outs.append(_GeoBF16ResBlockFn.apply(
                anchor, messages_list[k], w0_list[k], b0_list[k], w1_list[k], b1_list[k], state, k
            ))
        return outs
    elif variant == "g_bf16_fused":
        anchor = _GeoBF16ResInitFn.apply(state, initial, *w0_list, *b0_list)
        for k in range(GEO_BLOCKS):
            outs.append(_GeoBF16FusedBlockFn.apply(
                anchor, messages_list[k], w0_list[k], b0_list[k], w1_list[k], b1_list[k], state, k
            ))
        return outs
    elif variant == "g_bf16_fused_fp32init":
        anchor = _GeoActualInitFn.apply(state, True, initial, *w0_list, *b0_list)
        for k in range(GEO_BLOCKS):
            outs.append(_GeoBF16FusedFP32InitBlockFn.apply(
                anchor, messages_list[k], w0_list[k], b0_list[k], w1_list[k], b1_list[k], state, k
            ))
        return outs
    raise ValueError(f"Unknown G variant: {variant}")


# =============================================================================
# Realistic Synthetic Input Generators
# =============================================================================

def make_rev_topology(E: int, device: torch.device, seed: int = 1234):
    """Build realistic reverse-edge involution matching OMat24 graphs:
    ~96% distinct valid pairs (rev[rev[i]] == i), ~1% self-paired, ~3% invalid, ~5% cutoff == 0.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(E, generator=gen)
    if E <= 0:
        return (
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.bool, device=device),
        )
    if E == 1:
        return (
            torch.ones(1, dtype=torch.float32, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.ones(1, dtype=torch.bool, device=device),
        )
    if E < 4:
        n_invalid = 0
        n_self = E % 2
        n_pairs = (E - n_self) // 2
    else:
        n_invalid = max(1, int(E * 0.03))
        n_self = max(1, int(E * 0.01))
        n_rem = E - n_invalid - n_self
        if n_rem % 2 == 1:
            n_self += 1
            n_rem -= 1
        n_pairs = n_rem // 2

    reverse = torch.zeros(E, dtype=torch.int64)
    valid = torch.zeros(E, dtype=torch.bool)

    idx_a = perm[:n_pairs]
    idx_b = perm[n_pairs : 2 * n_pairs]
    reverse[idx_a] = idx_b
    reverse[idx_b] = idx_a
    valid[idx_a] = True
    valid[idx_b] = True

    idx_self = perm[2 * n_pairs : 2 * n_pairs + n_self]
    reverse[idx_self] = idx_self
    valid[idx_self] = True

    # Cutoff: ~95% positive in (0, 1], ~5% zero
    cutoff = torch.rand(E, generator=gen, dtype=torch.float32)
    cutoff = torch.where(cutoff < 0.05, torch.zeros_like(cutoff), cutoff)

    return cutoff.to(device), reverse.to(device), valid.to(device)


def make_rev_inputs(E: int, device: torch.device, seed: int = 42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    edges = (torch.randn((E, 256), generator=gen, dtype=torch.float32) * 0.8).to(device)
    baseline = (torch.randn((E, 256), generator=gen, dtype=torch.float32) * 0.8).to(device)
    ln_w = (1.0 + 0.1 * torch.randn((512,), generator=gen, dtype=torch.float32)).to(device)
    ln_b = (0.05 * torch.randn((512,), generator=gen, dtype=torch.float32)).to(device)
    w0 = (torch.randn((512, 512), generator=gen, dtype=torch.float32) * (1.0 / 512**0.5)).to(device)
    b0 = (0.05 * torch.randn((512,), generator=gen, dtype=torch.float32)).to(device)
    w2 = (torch.randn((256, 512), generator=gen, dtype=torch.float32) * (1.0 / 512**0.5)).to(device)
    b2 = (0.05 * torch.randn((256,), generator=gen, dtype=torch.float32)).to(device)
    dy = (torch.randn((E, 256), generator=gen, dtype=torch.float32) * 0.5).to(device)
    cutoff, reverse, valid = make_rev_topology(E, device, seed=seed + 100)
    return {
        "edges": edges, "baseline": baseline,
        "ln_w": ln_w, "ln_b": ln_b,
        "w0": w0, "b0": b0, "w2": w2, "b2": b2,
        "cutoff": cutoff, "reverse": reverse, "valid": valid,
        "dy": dy,
    }


def make_geo_inputs(E: int, device: torch.device, seed: int = 77):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    initial = (torch.randn((E, 256), generator=gen, dtype=torch.float32) * 0.9).to(device)
    messages_list = []
    w0_list, b0_list, w1_list, b1_list, dy_list = [], [], [], [], []
    scale0 = 1.0 / (512**0.5)
    scale1 = 1.0 / (256**0.5)
    for _ in range(GEO_BLOCKS):
        messages_list.append((torch.randn((E, 256), generator=gen, dtype=torch.float32) * 0.8).to(device))
        w0_list.append((torch.randn((256, 512), generator=gen, dtype=torch.float32) * scale0).to(device))
        b0_list.append((0.05 * torch.randn((256,), generator=gen, dtype=torch.float32)).to(device))
        w1_list.append((torch.randn((256, 256), generator=gen, dtype=torch.float32) * scale1).to(device))
        b1_list.append((0.05 * torch.randn((256,), generator=gen, dtype=torch.float32)).to(device))
        dy_list.append((torch.randn((E, 256), generator=gen, dtype=torch.float32) * 0.5).to(device))
    return {
        "initial": initial,
        "messages": messages_list,
        "w0": w0_list, "b0": b0_list,
        "w1": w1_list, "b1": b1_list,
        "dy": dy_list,
    }


# =============================================================================
# Analytical DRAM Byte & Saved-Activation Models
# =============================================================================

def estimate_r_bytes(variant: str, E: int) -> dict[str, int]:
    """Exact per-layer DRAM traffic (bytes) and saved activation bytes for R at row count E."""
    if variant in ("r_fp32_actual", "r_tf32_actual"):
        # Fwd: paired_rev(5128) + mlp0(4096) + silu(4096) + mlp2(3072) + res_add(3072) = 19464 B/row
        fwd = E * 19464
        # Bwd: mlp2_dx(3072)+dw(3072)+db(1024) + silu_bwd(6144) + mlp0_dx(4096)+dw(4096) + rev_bwd(5128) = 26632 B/row
        bwd = E * 26632
        # Saved: edges(1024)+normed(2048)+p0(2048)+h(2048)+stats(8) = 7176 B/row
        saved = E * 7176
    elif variant == "r_bf16_resident":
        # Fwd: paired_rev(4104) + mlp0_bf16(2048) + silu_b(2048) + mlp2_f32(2048) + add_b_res(3072) = 13320 B/row
        fwd = E * 13320
        # Bwd: cast_db2(1536) + mlp2_dx(1536)+dw(1536) + silu_bwd(3072) + mlp0_dx(2048)+dw(2048) + rev_bwd(4104) = 15880 B/row
        bwd = E * 15880
        # Saved: edges(1024)+normed_b(1024)+p0_b(1024)+h_b(1024)+stats(8) = 4104 B/row
        saved = E * 4104
    elif variant == "r_bf16_fused":
        # Fwd: paired_rev_nores(2056) + triton_mlp0_silu(2048) + triton_mlp2_res(4100) = 8204 B/row
        fwd = E * 8204
        # Bwd: cast_db2(1536) + mlp2_dx(1536)+dw(1536) + triton_mlp0_silu_bwd(3072) + mlp0_dx(2048)+dw(2048) + rev_bwd(4104) = 15880 B/row
        bwd = E * 15880
        # Saved: edges(1024)+normed_b(1024)+h_b(1024)+stats(8) = 3080 B/row
        saved = E * 3080
    else:
        raise ValueError(variant)
    return {"fwd": fwd, "bwd": bwd, "total": fwd + bwd, "saved": saved}


def estimate_g_bytes(variant: str, E: int) -> dict[str, int]:
    """Exact 15-block grouped DRAM traffic (bytes) and saved activation bytes for G at row count E."""
    B = GEO_BLOCKS
    if variant in ("g_fp32_actual", "g_tf32_actual"):
        # Init fwd: initial(1024) + p_init_all(B*1024)
        # Per block fwd: p_msg(2048) + add_silu(4096) + mlp1(2048) = 8192
        fwd = E * (1024 + B * (1024 + 8192))
        # Per block bwd: mlp1_dx(2048)+dw(2048)+db(1024) + silu_scatter(4096) + msg_dx(2048)+dw(2048) = 13312
        # Init bwd: d_init(B*1024+1024) + dW_init(B*1024+1024)
        bwd = E * (B * 13312 + 2 * (B * 1024 + 1024))
        # Saved across 15 blocks: initial(1024) + 15*(msg(1024)+preact(1024)+hidden(1024))
        saved = E * (1024 + B * 3072)
    elif variant == "g_bf16_resident":
        # Init fwd: cast_init(1536) + p_init_b(512 + B*512)
        # Per block fwd: cast_msg(1536) + p_msg_b(1024) + add_silu_b(2048) + mlp1_f32(1536) = 6144
        fwd = E * (1536 + 512 + B * (512 + 6144))
        # Per block bwd: cast_dy_db1(1536) + mlp1_dx(1024)+dw(1024) + silu_scatter(2048) + msg_dx(1536)+dw(1024) = 8192
        # Init bwd: d_init(B*512+1024) + dW_init(B*512+512)
        bwd = E * (B * 8192 + B * 1024 + 1536)
        # Saved: initial_b(512) + 15*(msg_b(512)+preact_b(512)+hidden_b(512))
        saved = E * (512 + B * 1536)
    elif variant == "g_bf16_fused":
        # Init fwd: cast_init(1536) + p_init_b(512 + B*512)
        # Per block fwd: triton_msg_add_silu(1024+512+512+512=2560) + triton_mlp1(1536) = 4096
        fwd = E * (1536 + 512 + B * (512 + 4096))
        # Per block bwd: cast_dy_db1(1536) + mlp1_dx(1024)+dw(1024) + silu_scatter_only(1536) + msg_dx(1536) + msg_dw(1536) = 8192
        # Init bwd: B*1024 + 1536
        bwd = E * (B * 8192 + B * 1024 + 1536)
        # Saved: initial_b(512) + 15*(messages_f32(1024)+preact_b(512)+hidden_b(512))
        saved = E * (512 + B * 2048)
    elif variant == "g_bf16_fused_fp32init":
        # Init fwd: initial(1024) + p_init_f32(B*1024)
        # Per block fwd: triton_msg_add_silu_f32init(1024+1024+512+512=3072) + triton_mlp1(1536) = 4608
        fwd = E * (1024 + B * (1024 + 4608))
        # Per block bwd: cast_dy_db1(1536) + mlp1_dx(1024)+dw(1024) + silu_scatter_f32(2048) + msg_dx_f32(2048) + msg_dw_f32(2048) = 9728
        # Init bwd: 2*(B*1024 + 1024)
        bwd = E * (B * 9728 + 2 * (B * 1024 + 1024))
        # Saved: initial(1024) + 15*(messages_f32(1024)+preact_b(512)+hidden_b(512))
        saved = E * (1024 + B * 2048)
    else:
        raise ValueError(variant)
    return {"fwd": fwd, "bwd": bwd, "total": fwd + bwd, "saved": saved}
