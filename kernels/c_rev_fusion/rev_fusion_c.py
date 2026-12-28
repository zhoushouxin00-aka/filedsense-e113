"""Stage-3 Fusion #1: Twice-differentiable Fused Reverse-Edge LayerNorm(512) + MLP + Residual.

Production C-phase kernel (c_rev_impl = "b2_fused_ln_tf32dg_bf16wg"):
  * Hooks ReverseFusion.forward after prepare_reverse(...) -> (packed, residual), fusing
    self.norm(packed) (LayerNorm width=512) with residual + self.mlp(normalized) (512 -> SiLU -> 512 -> 256).
  * 100% FP32 exact math on LayerNorm Fwd/B1/B2/BwdAccum, SiLU Fwd/B1/B2/BwdAccum, and all dgrad GEMMs
    (1xTF32/FP32 when dgrad_tf32=True, 3xTF32 when dgrad_tf32=False); BF16 Tensor-Core cuBLASLt is used
    ONLY for the 4 leaf plain-wgrad GEMMs (dW1_b1, dW2_b1, dW2_fwd, dW1_fwd).
  * Exact PyTorch FP64/FP32 reference fallback for CPU / non-FP32 torch.autograd.gradgradcheck.
"""
from __future__ import annotations

import os

from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F

from kernels.c_sm120_gemm_wgrad_fp8 import (
    is_sm120_mxfp8_wgrad_fused as _sm120_mx_fused,
    load_sm120_wgrad_fp8_library as _load_mx_lib,
)
from kernels.c_sm120_gemm_wgrad import (
    finish_fwd_wgrad as _sm120_finish_wgrad,
    is_sm120_wgrad_enabled as _sm120_wgrad_on,
    pop_b1_act as _pop_b1_act,
    stash_b1_act as _stash_b1_act,
    stash_b1_wgrad as _sm120_stash_wgrad,
)
from kernels.c_sm120_sm_sched import (
    is_defer_b1_stash_enabled as _sm_sched_defer_b1,
    is_sm_sched_enabled_for as _sm_sched_on,
    join_async_wgrad as _sm_sched_join,
    join_stash_entry as _sm_sched_join_stash,
    launch_async_finish_wgrad as _sm_sched_finish_wgrad,
    launch_async_stash_wgrad as _sm_sched_stash_wgrad,
)
from kernels.c_b2_precise.edge_ffn_precise import (
    _cublas_tf32_mode,
    _ensure_contig_aligned16,
    load_c_b2_precise_library,
)
from kernels.c_sm120_gemm_swiglu import (
    get_c_sm120_act_quant_modes as _sm120_aq_modes,
    get_f16_weight as _get_w_f16,
    SM120_SWIGLU_COUNTS as _SM120_AQ_COUNTS,
)
from kernels.c_sm120_gemm_silu import (
    is_c_sm120_silu_enabled,
    is_c_sm120_sfp16_rev_edge_enabled,
    record_hit as _sm120_hit,
)
from kernels.c_sm120_gemm_recompute import (
    SM120_RECOMPUTE_COUNTS as _REC_CNT,
    get_bf16_weight_nn as _rec_get_w_nn,
    get_sm120_recompute_mode as _rec_mode,
)
from kernels.c_rmsnorm_proj import get_bf16_weight_t as _rec_get_wt

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_rev_fusion.so"
_LIB_LOADED = False

REV_FUSION_OP_COUNTS: Counter = Counter()


def get_c_rev_fusion_stats() -> dict[str, int]:
    return {
        "c_rev_fusion_fwd": int(REV_FUSION_OP_COUNTS["fwd"]),
        "c_rev_fusion_b1": int(REV_FUSION_OP_COUNTS["b1"]),
        "c_rev_fusion_b2_from_b1": int(REV_FUSION_OP_COUNTS["b2_b1"]),
        "c_rev_fusion_b2_from_fwd": int(REV_FUSION_OP_COUNTS["b2_fwd"]),
    }


def reset_c_rev_fusion_stats() -> None:
    REV_FUSION_OP_COUNTS.clear()


def format_c_rev_fusion_stats(rank: str = "0", fallback: int = 0) -> str:
    st = get_c_rev_fusion_stats()
    return (
        f"E113_C_REV_FUSION rank={rank} "
        f"fwd={st['c_rev_fusion_fwd']} b1={st['c_rev_fusion_b1']} "
        f"b2_b1={st['c_rev_fusion_b2_from_b1']} b2_fwd={st['c_rev_fusion_b2_from_fwd']} "
        f"fallback={int(fallback)}"
    )


def load_c_rev_fusion_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    load_c_b2_precise_library()
    if not hasattr(torch.ops.c_rev_fusion, "ln_fwd_w512_f32_and_bf16"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def _ln_fwd_py(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float):
    mean = x.mean(dim=-1)
    centered = x - mean.unsqueeze(-1)
    var = (centered * centered).mean(dim=-1)
    rstd = torch.rsqrt(var + eps)
    y = centered * rstd.unsqueeze(-1) * gamma + beta
    return y, mean, rstd


def _ln_b1_py(x: torch.Tensor, dy: torch.Tensor, gamma: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor):
    W = x.shape[-1]
    c = x - mean.unsqueeze(-1)
    w = dy * gamma
    sw = w.sum(dim=-1, keepdim=True)
    scw = (c * w).sum(dim=-1, keepdim=True)
    r = rstd.unsqueeze(-1)
    return r * (w - sw / W - (r * r / W) * c * scw)


def _ln_b2_py(
    x: torch.Tensor,
    dy: torch.Tensor,
    gamma: torch.Tensor,
    u: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
):
    W = x.shape[-1]
    c = x - mean.unsqueeze(-1)
    w = dy * gamma
    sw = w.sum(dim=-1, keepdim=True)
    scw = (c * w).sum(dim=-1, keepdim=True)
    su = u.sum(dim=-1, keepdim=True)
    scu = (c * u).sum(dim=-1, keepdim=True)
    suw = (u * w).sum(dim=-1, keepdim=True)
    r = rstd.unsqueeze(-1)
    r2 = r * r
    r3 = r2 * r

    corr = (su * sw / W - suw) + (3.0 / W) * r2 * scw * scu
    dx = (r3 / W) * (c * corr + scu * (sw / W - w) + scw * (su / W - u))
    proj = (r / W) * (u * W - su - c * r2 * scu)
    u_y = gamma * proj
    d_gamma = (dy * proj).sum(dim=0)
    return dx, u_y, d_gamma


def _silu_fwd_py(p: torch.Tensor) -> torch.Tensor:
    return p * torch.sigmoid(p)


def _silu_b1_py(p: torch.Tensor, dh: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(p)
    return dh * s * (1.0 + p * (1.0 - s))


def _silu_b2_py(p: torch.Tensor, dh: torch.Tensor, u_p: torch.Tensor):
    s = torch.sigmoid(p)
    c = 1.0 - s
    u_h = u_p * s * (1.0 + p * c)
    d_p = u_p * dh * s * c * (2.0 + p * (1.0 - 2.0 * s))
    return u_h, d_p


class _RevFusionCB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,         # 0 [E, 256]
        packed_tok: torch.Tensor, # 1 [E, 512] token (carries d_packed_b1 to FwdNode)
        ln_w_tok: torch.Tensor,   # 2 [512]    token (carries d_ln_w_b1 to FwdNode)
        w1: torch.Tensor,         # 3 [512, 512]
        w2: torch.Tensor,         # 4 [256, 512]
        p_tok: torch.Tensor,      # 5 [E, 512] token (carries d_p_b1 to FwdNode)
        mean: torch.Tensor,       # 6 [E]
        rstd: torch.Tensor,       # 7 [E]
        tf32_fwd_b1: bool,
        use_cuda_fused: bool,
        dgrad_tf32: bool,
        wgrad_stash: dict | None = None,
        p_data: torch.Tensor | None = None,
        p_scale: torch.Tensor | None = None,
        act_stash: dict | None = None,
        aq_modes: tuple[int, int, int] = (0, 0, 0),
        use_sm120_silu: bool = False,
    ):
        ctx.set_materialize_grads(False)
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.use_cuda_fused = bool(use_cuda_fused)
        ctx.dgrad_tf32 = bool(dgrad_tf32)
        ctx.wgrad_stash = wgrad_stash
        ctx.act_stash = act_stash
        ctx.aq_modes = aq_modes
        ctx.use_sm120_silu = bool(use_sm120_silu) or bool(aq_modes[0] != 0)
        D_e = int(w2.shape[0])
        W = int(w1.shape[0])
        ctx.D_e = D_e
        ctx.W = W

        if use_cuda_fused:
            ops_p = torch.ops.c_b2_precise
            ops_ln = torch.ops.c_rev_fusion
            dy_c = _ensure_contig_aligned16(dy)
            dh_scale = None
            p_store = p_tok
            ctx._rev_dh_rec = False
            dp_fp8 = dp_sf = dy_fp8 = dy_sf = None
            _is_w256 = (D_e == 256 and W == 512)
            _silu_w1_ok = bool(ctx.tf32_fwd_b1 and ctx.dgrad_tf32 and (W % 128 == 0) and (ctx.use_sm120_silu or is_c_sm120_silu_enabled()))
            _wgrad_sm120_ok = bool((D_e % 64 == 0) and _sm120_wgrad_on())
            ctx._silu_w1_ok = _silu_w1_ok
            ctx._wgrad_sm120_ok = _wgrad_sm120_ok
            ctx._mx_fused = bool(_is_w256 and _silu_w1_ok and aq_modes == (2, 2, 2) and p_data is not None and p_scale is not None and _wgrad_sm120_ok and _sm120_mx_fused())
            if _silu_w1_ok:
                ops_s = torch.ops.c_sm120_gemm_silu
                if aq_modes[0] == 2 and aq_modes[1] == 2 and p_data is not None and p_scale is not None:
                    p_store = p_data
                    if ctx._mx_fused:
                        _load_mx_lib()
                        dh_f32, dh_scale, dp_f16, dp_scale, dp_fp8, dp_sf, dy_fp8, dy_sf = ops_s.nn_silu_b1_save_q_dp16_mxfp8(
                            dy_c, w2, p_data, p_scale
                        )
                        dp_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                        dy_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                    else:
                        dh_f32, dh_scale, dp_f16, dp_scale, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save_q_dp16(
                            dy_c, w2, p_data, p_scale
                        )
                    dx_norm_f32 = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm(
                        dp_f16, dp_scale, _get_w_f16(w1), -1
                    )
                    del dp_f16, dp_scale
                    _SM120_AQ_COUNTS["act_quant_hits"] += 2
                else:
                    if aq_modes[0] != 0:
                        p_store = p_data
                        dh_f32, dh_scale, dp_f32, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save_q(
                            dy_c, w2, p_data, p_scale, aq_modes[0], aq_modes[1]
                        )
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif _is_w256 and _rec_mode() == "bf16_dh":
                        dp_f32, dp_bf16, dy_bf16 = torch.ops.c_sm120_gemm_recompute.rev_b1_nodh(dy_c, w2, p_tok)
                        dh_f32 = torch.empty(0, device=dy_c.device, dtype=torch.float32)
                        ctx._rev_dh_rec = True
                        _REC_CNT["rev_b1_rec"] += 1
                    else:
                        dh_f32, dp_f32, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save(dy_c, w2, p_tok)
                    if dp_f32.shape[0] <= 32768:
                        dx_norm_f32 = ops_s.nn_gemm_f32(dp_f32, w1)
                    else:
                        with _cublas_tf32_mode(True):
                            dx_norm_f32 = _ensure_contig_aligned16(torch.mm(dp_f32, w1))
                    del dp_f32
                _sm120_hit("rev_b1")
            else:
                with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                    dh_f32 = _ensure_contig_aligned16(torch.mm(dy_c, w2))
                    if _is_w256:
                        dp_f32, dp_bf16, dy_bf16 = ops_p.silu_b1_f32_save_dp_dy_bf16(p_tok, dh_f32, dy_c)
                    else:
                        dp_f32, dp_bf16, dy_bf16 = ops_ln.rev_silu_b1_generic(p_tok, dh_f32, dy_c)
                    dx_norm_f32 = _ensure_contig_aligned16(torch.mm(dp_f32, w1))
                    del dp_f32
            if _is_w256:
                d_packed_f32 = ops_ln.ln_b1_w512_f32(packed_tok, dx_norm_f32, ln_w_tok, mean, rstd)
            else:
                d_packed_f32 = ops_ln.ln_b1_generic_f32(packed_tok, dx_norm_f32, ln_w_tok, mean, rstd)
            ctx._p_scale = p_scale
            ctx._dh_scale = dh_scale
            ctx.save_for_backward(
                packed_tok, ln_w_tok, w1, w2, mean, rstd,
                dx_norm_f32, dy_bf16, dh_f32, dp_bf16, p_store,
                dp_fp8, dp_sf, dy_fp8, dy_sf,
            )
            REV_FUSION_OP_COUNTS["b1"] += 1
            return d_packed_f32, dy_c.view_as(dy_c)

        dh = torch.mm(dy, w2)
        dp = _silu_b1_py(p_tok, dh)
        dx_norm = torch.mm(dp, w1)
        d_packed = _ln_b1_py(packed_tok, dx_norm, ln_w_tok, mean, rstd)
        ctx.save_for_backward(packed_tok, ln_w_tok, w1, w2, mean, rstd, dx_norm, dy, dh, dp, p_tok)
        return d_packed, dy.view_as(dy)

    @staticmethod
    def backward(ctx, u_packed: torch.Tensor, u_res: torch.Tensor):
        if u_packed is None and u_res is None:
            return (None,) * 17
        needs_dy, needs_packed, needs_ln_w, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:6]
        if u_packed is None:
            return (u_res if needs_dy else None,) + (None,) * 16

        if ctx.use_cuda_fused:
            ops_p = torch.ops.c_b2_precise
            ops_ln = torch.ops.c_rev_fusion
            (
                packed, ln_w, w1, w2, mean, rstd,
                dx_norm_f32, dy_bf16, dh_f32, dp_bf16, p_f32,
                dp_fp8, dp_sf, dy_fp8, dy_sf,
            ) = ctx.saved_tensors
            u_c = _ensure_contig_aligned16(u_packed)

            _is_w256 = (ctx.D_e == 256 and ctx.W == 512)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            _rev_sched = _wgrad_sm120 and _sm_sched_on("rev")
            _defer_b1 = _sm_sched_defer_b1()
            _st_b1 = ctx.wgrad_stash if needs_p else None
            _h_w1_b1 = None
            _h_w2_b1 = None
            mx_on = getattr(ctx, "_mx_fused", False)

            # 1. Fused LayerNorm B2 -> d_packed_b1, u_x_f32, u_x_(bf16|mxfp8), d_ln_w_b1
            if mx_on:
                d_packed_b1, u_x_f32, u_x_fp8, u_x_sf, d_ln_w_b1 = torch.ops.c_sm120_gemm_wgrad_fp8.ln_b2_w512_mxfp8(
                    packed, dx_norm_f32, ln_w, u_c, mean, rstd
                )
                u_x_bf16 = (u_x_fp8, u_x_sf)
            elif _is_w256:
                d_packed_b1, u_x_f32, u_x_bf16, d_ln_w_b1 = ops_ln.ln_b2_w512_f32_dual(
                    packed, dx_norm_f32, ln_w, u_c, mean, rstd
                )
            else:
                d_packed_b1, u_x_f32, u_x_bf16, d_ln_w_b1 = ops_ln.ln_b2_generic_f32_dual(
                    packed, dx_norm_f32, ln_w, u_c, mean, rstd
                )

            _h_w1_b1 = None
            _h_w2_b1 = None
            try:
                dp_w = (dp_fp8, dp_sf) if mx_on else dp_bf16
                # Launch dW1_b1 async BEFORE SiLU B2 + w2 B1-backward so it overlaps BOTH!
                if needs_w1 and _rev_sched:
                    dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                        _st_b1, "w1", dp_w, u_x_bf16, site="rev", defer_if_stashed=_defer_b1, param=w1)
                    _w1_b1_done = True
                else:
                    _w1_b1_done = False

                use_sm120 = getattr(ctx, "_silu_w1_ok", False)
                # 2+3. Fused w1 B1-backward + Exact FP32 SiLU B2 (eliminates ephemeral u_p_f32!)
                d_p_b1_scale = None
                if use_sm120 and getattr(ctx, "_rev_dh_rec", False):
                    del u_x_f32
                    u_h_f32, u_h_bf16, d_p_b1_f32 = torch.ops.c_sm120_gemm_recompute.rev_b2_b1_dh_bf16(
                        u_x_bf16, _rec_get_wt(w1), dy_bf16, _rec_get_w_nn(w2), p_f32
                    )
                    _REC_CNT["rev_b2b1_dual"] += 1
                elif use_sm120:
                    ops_s = torch.ops.c_sm120_gemm_silu
                    if mx_on:
                        u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f32, d_p_b1_scale, _, _ = ops_s.tn_silu_b2_dual_q_mxfp8(
                            u_x_f32, w1, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                            None, False, ctx.aq_modes[2]
                        )
                        u_h_bf16 = (u_h_fp8, u_h_sf)
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif ctx.aq_modes[0] != 0:
                        u_h_f32, u_h_bf16, d_p_b1_f32, d_p_b1_scale, _ = ops_s.tn_silu_b2_dual_q(
                            u_x_f32, w1, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                            None, False, ctx.aq_modes[0], ctx.aq_modes[1], ctx.aq_modes[2]
                        )
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    else:
                        u_h_f32, u_h_bf16, d_p_b1_f32, _ = ops_s.tn_silu_b2_dual(
                            u_x_f32, w1, p_f32, dh_f32, None, False
                        )
                    del u_x_f32
                    _sm120_hit("rev_b2_b1")
                else:
                    if ctx.dgrad_tf32:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            u_p_f32 = _ensure_contig_aligned16(torch.mm(u_x_f32, w1.t()))
                    else:
                        u_p_f32 = ops_p.gemm_3xtf32_f32(u_x_f32, w1, True)
                    del u_x_f32
                    if _is_w256:
                        u_h_f32, u_h_bf16, d_p_b1_f32 = ops_p.silu_b2_f32_dual(p_f32, dh_f32, u_p_f32)
                    else:
                        u_h_f32, u_h_bf16, d_p_b1_f32 = ops_ln.rev_silu_b2_generic(p_f32, dh_f32, u_p_f32)
                    del u_p_f32
                if not _w1_b1_done:
                    if needs_w1:
                        dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dp_w, u_x_bf16, param=w1) if (_st_b1 is not None or mx_on or _wgrad_sm120) else ops_p.bf16_wgrad_f32(dp_bf16, u_x_bf16, True, False)
                    else:
                        dW1_b1 = None
                del u_x_bf16, dp_w

                dy_w = (dy_fp8, dy_sf) if mx_on else dy_bf16
                # 4. w2 B1-backward: launch dW2_b1 async BEFORE d_dy = u_h @ w2^T + u_res!
                if needs_w2 and _rev_sched and (needs_dy or (_defer_b1 and _st_b1 is not None)):
                    dW2_b1, _h_w2_b1 = _sm_sched_stash_wgrad(
                        _st_b1, "w2", dy_w, u_h_bf16, site="rev", defer_if_stashed=_defer_b1, param=w2)
                    del u_h_bf16, dy_w
                    _w2_b1_done = True
                else:
                    _w2_b1_done = False

                if needs_dy:
                    if use_sm120 and (ctx.D_e % 256 == 0) and u_res is not None:
                        d_dy = torch.ops.c_sm120_gemm_silu.tn_bias_residual(
                            u_h_f32, w2, None, _ensure_contig_aligned16(u_res)
                        )
                    elif ctx.dgrad_tf32:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            if u_res is not None:
                                d_dy = torch.addmm(_ensure_contig_aligned16(u_res), u_h_f32, w2.t())
                            else:
                                d_dy = torch.mm(u_h_f32, w2.t())
                    else:
                        if u_res is not None:
                            d_dy = ops_p.gemm_3xtf32_add_f32(u_h_f32, w2, _ensure_contig_aligned16(u_res), True)
                        else:
                            d_dy = ops_p.gemm_3xtf32_f32(u_h_f32, w2, True)
                else:
                    d_dy = None
                del u_h_f32
                if not _w2_b1_done:
                    if needs_w2:
                        dW2_b1 = _sm120_stash_wgrad(_st_b1, "w2", dy_w, u_h_bf16, param=w2) if (_st_b1 is not None or mx_on or _wgrad_sm120) else ops_p.bf16_wgrad_f32(dy_bf16, u_h_bf16, True, False)
                    else:
                        dW2_b1 = None
                    del u_h_bf16, dy_w
            finally:
                _err_j = None
                if _h_w1_b1 is not None:
                    try:
                        _sm_sched_join_stash(_st_b1, "w1", _h_w1_b1)
                    except BaseException as exc:
                        _err_j = exc
                if _h_w2_b1 is not None:
                    try:
                        _sm_sched_join_stash(_st_b1, "w2", _h_w2_b1)
                    except BaseException as exc:
                        if _err_j is None:
                            _err_j = exc
                if _err_j is not None:
                    raise _err_j
            REV_FUSION_OP_COUNTS["b2_b1"] += 1
            if ctx.aq_modes[0] != 0:
                if needs_p and ctx.act_stash is not None:
                    _stash_b1_act(ctx.act_stash, "d_p_b1", id(ctx), d_p_b1_f32, d_p_b1_scale)
                    p_grad_ret = u_c.new_zeros(1)
                else:
                    p_grad_ret = None
            else:
                p_grad_ret = d_p_b1_f32 if needs_p else None
            return (
                d_dy,
                d_packed_b1 if needs_packed else None,
                d_ln_w_b1 if needs_ln_w else None,
                dW1_b1,
                dW2_b1,
                p_grad_ret,
                None, None, None, None, None, None, None, None, None, None, None,
            )

        packed, ln_w, w1, w2, mean, rstd, dx_norm, dy, dh, dp, p_f32 = ctx.saved_tensors
        d_packed_b1, u_x, d_ln_w_b1 = _ln_b2_py(packed, dx_norm, ln_w, u_packed, mean, rstd)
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
            d_packed_b1 if needs_packed else None,
            d_ln_w_b1 if needs_ln_w else None,
            dW1_b1,
            dW2_b1,
            d_p_b1 if needs_p else None,
            None, None, None, None, None, None, None, None, None, None, None,
        )


class _RevFusionCFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        packed: torch.Tensor,    # 0 [E, 512]
        residual: torch.Tensor,  # 1 [E, 256]
        ln_w: torch.Tensor,      # 2 [512]
        ln_b: torch.Tensor,      # 3 [512]
        w1: torch.Tensor,        # 4 [512, 512]
        b1: torch.Tensor,        # 5 [512]
        w2: torch.Tensor,        # 6 [256, 512]
        b2: torch.Tensor,        # 7 [256]
        eps: float,
        tf32_fwd_b1: bool,
        dgrad_tf32: bool,
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        ctx._act_stash = {}
        D_e = int(residual.shape[1]) if residual.ndim == 2 else 0
        W = int(packed.shape[1]) if packed.ndim == 2 else 0
        ctx.D_e = D_e
        ctx.W = W
        use_cuda_fused = (
            packed.is_cuda
            and packed.dtype == torch.float32
            and residual.is_cuda
            and residual.dtype == torch.float32
            and packed.ndim == 2
            and D_e >= 64
            and (D_e % 16 == 0)
            and W == 2 * D_e
            and residual.ndim == 2
            and residual.shape == (packed.shape[0], D_e)
            and w1.shape == (W, W)
            and w2.shape == (D_e, W)
        )
        ctx.use_cuda_fused = use_cuda_fused
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.dgrad_tf32 = bool(dgrad_tf32)

        if use_cuda_fused:
            ops_p = torch.ops.c_b2_precise
            ops_ln = torch.ops.c_rev_fusion
            pk_c = _ensure_contig_aligned16(packed)
            res_c = _ensure_contig_aligned16(residual)
            ln_w_c = _ensure_contig_aligned16(ln_w)
            ln_b_c = _ensure_contig_aligned16(ln_b)
            w1_c = _ensure_contig_aligned16(w1)
            b1_c = _ensure_contig_aligned16(b1)
            w2_c = _ensure_contig_aligned16(w2)
            b2_c = _ensure_contig_aligned16(b2)

            _is_w256 = (D_e == 256 and W == 512)
            _wgrad_sm120_ok = bool((D_e % 64 == 0) and _sm120_wgrad_on())
            ctx._wgrad_sm120_ok = _wgrad_sm120_ok
            ctx.use_sm120_silu = bool(ctx.tf32_fwd_b1 and ctx.dgrad_tf32 and (W % 128 == 0) and is_c_sm120_silu_enabled())
            aq_modes = _sm120_aq_modes() if ctx.use_sm120_silu else (0, 0, 0)
            ctx.aq_modes = aq_modes
            x_norm_fp8 = x_norm_sf = h_fp8 = h_sf = None
            ctx._mx_fused = bool(_is_w256 and aq_modes == (2, 2, 2) and _wgrad_sm120_ok and _sm120_mx_fused())
            if ctx._mx_fused:
                _load_mx_lib()
                x_norm_f32, x_norm_fp8, x_norm_sf, mean, rstd = torch.ops.c_sm120_gemm_wgrad_fp8.ln_fwd_w512_mxfp8(
                    pk_c, ln_w_c, ln_b_c, float(eps)
                )
                x_norm_bf16 = pk_c.new_empty(1, dtype=torch.bfloat16)
            elif _is_w256:
                x_norm_f32, x_norm_bf16, mean, rstd = ops_ln.ln_fwd_w512_f32_and_bf16(
                    pk_c, ln_w_c, ln_b_c, float(eps)
                )
            else:
                x_norm_f32, x_norm_bf16, mean, rstd = ops_ln.ln_fwd_generic_f32_and_bf16(
                    pk_c, ln_w_c, ln_b_c, float(eps)
                )
            p_scale = None
            if ctx._mx_fused:
                ops_s = torch.ops.c_sm120_gemm_silu
                p_f32, p_scale, h_f32, h_fp8, h_sf = ops_s.tn_bias_silu_fwd_dual_ps16_mxfp8(x_norm_f32, w1_c, b1_c)
                h_bf16 = pk_c.new_empty(1, dtype=torch.bfloat16)
                del x_norm_f32
                y = ops_s.tn_bias_residual(h_f32, w2_c, b2_c, res_c)
                del h_f32
                _sm120_hit("rev_fwd")
                _SM120_AQ_COUNTS["act_quant_hits"] += 1
                p_anchor = pk_c.new_empty(1)
            elif ctx.use_sm120_silu and aq_modes[0] != 0:
                ops_s = torch.ops.c_sm120_gemm_silu
                p_f32, p_scale, h_f32, h_bf16 = ops_s.tn_bias_silu_fwd_dual_q(x_norm_f32, w1_c, b1_c, aq_modes[0])
                del x_norm_f32
                if D_e % 256 == 0:
                    y = ops_s.tn_bias_residual(h_f32, w2_c, b2_c, res_c)
                else:
                    with _cublas_tf32_mode(True):
                        y = _ensure_contig_aligned16(torch.mm(h_f32, w2_c.t()))
                    ops_ln.rev_add_bias_residual_generic_inplace(y, b2_c, res_c)
                del h_f32
                _sm120_hit("rev_fwd")
                _SM120_AQ_COUNTS["act_quant_hits"] += 1
                p_anchor = pk_c.new_empty(1)
            elif ctx.use_sm120_silu:
                ops_s = torch.ops.c_sm120_gemm_silu
                p_f32, h_f32, h_bf16 = ops_s.tn_bias_silu_fwd_dual(x_norm_f32, w1_c, b1_c)
                del x_norm_f32
                if D_e % 256 == 0:
                    y = ops_s.tn_bias_residual(h_f32, w2_c, b2_c, res_c)
                else:
                    with _cublas_tf32_mode(True):
                        y = _ensure_contig_aligned16(torch.mm(h_f32, w2_c.t()))
                    ops_ln.rev_add_bias_residual_generic_inplace(y, b2_c, res_c)
                del h_f32
                _sm120_hit("rev_fwd")
                p_anchor = p_f32.view_as(p_f32)
            else:
                with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                    p_f32 = _ensure_contig_aligned16(torch.addmm(b1_c, x_norm_f32, w1_c.t()))
                    del x_norm_f32
                    h_f32, h_bf16 = ops_ln.silu_fwd_f32_and_h_bf16(p_f32)
                    y = _ensure_contig_aligned16(torch.mm(h_f32, w2_c.t()))
                    del h_f32
                if _is_w256:
                    ops_p.add_bias_residual_w256_inplace(y, b2_c, res_c)
                else:
                    ops_ln.rev_add_bias_residual_generic_inplace(y, b2_c, res_c)
                p_anchor = p_f32.view_as(p_f32)

            packed_tok = pk_c.view_as(pk_c)
            ln_w_tok = ln_w_c.view_as(ln_w_c)
            p_tok = p_f32 if aq_modes[0] != 0 else p_anchor
            ctx._p_scale = p_scale
            ctx.save_for_backward(
                packed_tok, ln_w_tok, w1_c, w2_c, mean, rstd, x_norm_bf16, h_bf16, p_tok, p_anchor,
                x_norm_fp8, x_norm_sf, h_fp8, h_sf,
            )
            REV_FUSION_OP_COUNTS["fwd"] += 1
            return y, packed_tok, ln_w_tok, p_anchor

        x_norm, mean, rstd = _ln_fwd_py(packed, ln_w, ln_b, float(eps))
        p = F.linear(x_norm, w1, b1)
        h = _silu_fwd_py(p)
        y = residual + F.linear(h, w2, b2)
        packed_tok = packed.view_as(packed)
        ln_w_tok = ln_w.view_as(ln_w)
        p_tok = p.view_as(p)
        ctx.save_for_backward(
            packed_tok, ln_w_tok, w1, w2, mean, rstd, x_norm, h, p_tok, p_tok,
            None, None, None, None,
        )
        return y, packed_tok, ln_w_tok, p_tok

    @staticmethod
    def backward(ctx, dy, d_packed_b1, d_ln_w_b1, d_p_b1):
        if dy is None and d_packed_b1 is None and d_ln_w_b1 is None and d_p_b1 is None:
            return (None,) * 11
        (
            packed_tok, ln_w_tok, w1, w2, mean, rstd, x_norm_s, h_s, p_tok, p_anchor,
            x_norm_fp8, x_norm_sf, h_fp8, h_sf,
        ) = ctx.saved_tensors
        needs_pk, needs_res, needs_ln_w, needs_ln_b, needs_w1, needs_b1, needs_w2, needs_b2 = ctx.needs_input_grad[:8]

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * 11
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            stash = ctx._wgrad_stash if (ctx.use_cuda_fused and (getattr(ctx, "_mx_fused", False) or _wgrad_sm120)) else None
            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            act_stash = ctx._act_stash if aq_modes[0] != 0 else None
            dy_b1 = _ensure_contig_aligned16(dy) if (dy.is_cuda and dy.dtype == torch.float32) else dy
            d_packed, d_res = _RevFusionCB1Node.apply(
                dy_b1, packed_tok, ln_w_tok, w1, w2,
                p_anchor if aq_modes[0] != 0 else p_tok,
                mean, rstd,
                ctx.tf32_fwd_b1, ctx.use_cuda_fused, ctx.dgrad_tf32, stash,
                p_tok if aq_modes[0] != 0 else None,
                getattr(ctx, "_p_scale", None),
                act_stash, aq_modes, getattr(ctx, "use_sm120_silu", False),
            )
            return (d_packed if needs_pk else None, d_res if needs_res else None) + (None,) * 9

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_fused:
            ops_p = torch.ops.c_b2_precise
            ops_ln = torch.ops.c_rev_fusion
            x_norm_bf16, h_bf16, p_f32 = x_norm_s, h_s, p_tok
            _is_w256 = (ctx.D_e == 256 and ctx.W == 512)
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)

            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            _has_b1_arrival = (d_p_b1 is not None) or (d_packed_b1 is not None) or (d_ln_w_b1 is not None)
            if aq_modes[0] != 0:
                act_stash = getattr(ctx, "_act_stash", None)
                prior_p_c, prior_p_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
            else:
                prior_p_c = _ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None
                prior_p_scale = None
            d_packed_b1_c = _ensure_contig_aligned16(d_packed_b1) if d_packed_b1 is not None else None
            d_ln_w_b1_c = _ensure_contig_aligned16(d_ln_w_b1) if d_ln_w_b1 is not None else None

            _rev_sched = _wgrad_sm120 and _sm_sched_on("rev")
            _h_w2_fwd = None
            _h_w1_fwd = None
            mx_on = getattr(ctx, "_mx_fused", False)
            use_sm120 = bool(ctx.dgrad_tf32 and ctx.tf32_fwd_b1 and (ctx.W % 128 == 0) and (getattr(ctx, "use_sm120_silu", False) or is_c_sm120_silu_enabled()))
            try:
                if dy is not None:
                    dy_c = _ensure_contig_aligned16(dy)
                    if mx_on:
                        dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8(dy_c)
                        dy_bf16 = (dy_fp8, dy_sf)
                        h_w = (h_fp8, h_sf)
                    elif _is_w256:
                        dy_bf16, db2 = ops_p.cast_dy_colsum_db2(dy_c)
                        h_w = h_bf16
                    else:
                        dy_bf16, db2 = ops_ln.rev_cast_colsum_generic(dy_c)
                        h_w = h_bf16
                    stash = getattr(ctx, "_wgrad_stash", None) if _has_b1_arrival else None
                    _has_stash = bool(stash)
                    if needs_w2:
                        if _rev_sched:
                            dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", dy_bf16, h_w, site="rev", param=w2)
                        elif mx_on or _wgrad_sm120 or _has_stash:
                            dW2_fwd = _sm120_finish_wgrad(stash, "w2", dy_bf16, h_w, param=w2)
                        else:
                            dW2_fwd = ops_p.bf16_wgrad_f32(dy_bf16, h_bf16, True, False)
                    else:
                        dW2_fwd = None
                    del dy_bf16, h_w
                    dp_total_f16 = None
                    dp_total_scale = None
                    dp_total_f32 = None
                    if use_sm120 and aq_modes[0] == 2:
                        if mx_on:
                            dp_total_f16, dp_total_scale, dp_total_fp8, dp_total_sf, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_dp16_mxfp8(
                                dy_c, w2, p_f32, getattr(ctx, "_p_scale", None),
                                prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[2]
                            )
                            dp_total_bf16 = (dp_total_fp8, dp_total_sf)
                        else:
                            dp_total_f16, dp_total_scale, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_dp16(
                                dy_c, w2, p_f32, getattr(ctx, "_p_scale", None),
                                prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[2]
                            )
                        _sm120_hit("rev_b2_fwd")
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif use_sm120 and aq_modes[0] != 0:
                        dp_total_f32, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q(
                            dy_c, w2, p_f32, getattr(ctx, "_p_scale", None),
                            prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[0], aq_modes[2]
                        )
                        _sm120_hit("rev_b2_fwd")
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    elif use_sm120:
                        dp_total_f32, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual(
                            dy_c, w2, p_f32, prior_p_c, bool(needs_b1)
                        )
                        _sm120_hit("rev_b2_fwd")
                    else:
                        if ctx.dgrad_tf32:
                            with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                                dh_b2 = _ensure_contig_aligned16(torch.mm(dy_c, w2))
                        else:
                            dh_b2 = ops_p.gemm_3xtf32_f32(dy_c, w2, False)
                        if _is_w256:
                            dp_total_f32, dp_total_bf16, db1 = ops_p.silu_bwd_accum_f32_dual_db1(p_f32, dh_b2, prior_p_c)
                        else:
                            dp_total_f32, dp_total_bf16, db1 = ops_ln.rev_silu_bwd_accum_generic_db1(p_f32, dh_b2, prior_p_c)
                        del dh_b2
                elif prior_p_c is not None:
                    dp_total_f16 = dp_total_scale = None
                    stash = getattr(ctx, "_wgrad_stash", None) if _has_b1_arrival else None
                    _has_stash = bool(stash)
                    dy_c = None
                    if needs_w2 and (mx_on or _wgrad_sm120 or _has_stash):
                        if _rev_sched:
                            dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", None, None, site="rev", param=w2)
                        else:
                            dW2_fwd = _sm120_finish_wgrad(stash, "w2", None, None, param=w2)
                    else:
                        dW2_fwd = None
                    db2 = None
                    dp_total_f16 = None
                    dp_total_scale = None
                    dp_total_f32 = None
                    if aq_modes[2] == 2 and prior_p_scale is not None:
                        dp_deq_f32, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_swiglu.dequant_sfp16_colsum_bf16(prior_p_c, prior_p_scale)
                        if mx_on:
                            dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_deq_f32)
                        if use_sm120:
                            dp_total_f16, dp_total_scale = prior_p_c, prior_p_scale
                            del dp_deq_f32
                        else:
                            dp_total_f32 = dp_deq_f32
                    else:
                        dp_total_f32 = prior_p_c
                        if _is_w256:
                            dp_total_bf16, db1 = ops_p.col_sum_f32_cast_bf16_w512(dp_total_f32)
                        else:
                            dp_total_bf16, db1 = ops_ln.rev_cast_colsum_generic(dp_total_f32)
                        if mx_on:
                            dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_total_f32)
                else:
                    REV_FUSION_OP_COUNTS["b2_fwd"] += 1
                    return (
                        d_packed_b1_c if needs_pk else None,
                        None,
                        d_ln_w_b1_c if needs_ln_w else None,
                        None, None, None, None, None,
                        None, None, None,
                    )

                _has_ln_bwd = needs_pk or needs_ln_w or needs_ln_b
                xn_w = (x_norm_fp8, x_norm_sf) if mx_on else x_norm_bf16
                if needs_w1:
                    if _rev_sched and _has_ln_bwd:
                        dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, xn_w, site="rev", param=w1)
                    elif mx_on or _wgrad_sm120 or _has_stash:
                        dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, xn_w, site="rev", param=w1) if _rev_sched else (_sm120_finish_wgrad(stash, "w1", dp_total_bf16, xn_w, param=w1), None)
                    else:
                        dW1_fwd = ops_p.bf16_wgrad_f32(dp_total_bf16, x_norm_bf16, True, False)
                else:
                    dW1_fwd = None
                del dp_total_bf16, xn_w

                if _has_ln_bwd:
                    if dp_total_f16 is not None:
                        dx_norm_fwd = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm(
                            dp_total_f16, dp_total_scale, _get_w_f16(w1), -1
                        )
                        _SM120_AQ_COUNTS["act_quant_hits"] += 1
                        del dp_total_f16, dp_total_scale
                    elif use_sm120 and dp_total_f32.shape[0] <= 32768:
                        dx_norm_fwd = torch.ops.c_sm120_gemm_silu.nn_gemm_f32(dp_total_f32, w1)
                        del dp_total_f32
                    elif ctx.dgrad_tf32:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            dx_norm_fwd = _ensure_contig_aligned16(torch.mm(dp_total_f32, w1))
                        del dp_total_f32
                    else:
                        dx_norm_fwd = ops_p.gemm_3xtf32_f32(dp_total_f32, w1, False)
                        del dp_total_f32
                    if _is_w256:
                        d_packed_total, d_ln_w_total, d_ln_b = ops_ln.ln_bwd_accum_affine_w512_f32(
                            packed_tok, dx_norm_fwd, ln_w_tok, mean, rstd, d_packed_b1_c, d_ln_w_b1_c
                        )
                    else:
                        d_packed_total, d_ln_w_total, d_ln_b = ops_ln.ln_bwd_accum_affine_generic_f32(
                            packed_tok, dx_norm_fwd, ln_w_tok, mean, rstd, d_packed_b1_c, d_ln_w_b1_c
                        )
                    del dx_norm_fwd
                else:
                    dp_total_f32 = dp_total_f16 = dp_total_scale = None
                    d_packed_total = None
                    d_ln_w_total = None
                    d_ln_b = None
            finally:
                _err_j = None
                if _h_w2_fwd is not None:
                    try:
                        _sm_sched_join(_h_w2_fwd)
                    except BaseException as exc:
                        _err_j = exc
                if _h_w1_fwd is not None:
                    try:
                        _sm_sched_join(_h_w1_fwd)
                    except BaseException as exc:
                        if _err_j is None:
                            _err_j = exc
                if _err_j is not None:
                    raise _err_j
            REV_FUSION_OP_COUNTS["b2_fwd"] += 1
            return (
                d_packed_total if needs_pk else None,
                dy_c if needs_res else None,
                d_ln_w_total if needs_ln_w else None,
                d_ln_b if needs_ln_b else None,
                dW1_fwd,
                db1 if needs_b1 else None,
                dW2_fwd,
                db2 if needs_b2 else None,
                None, None, None,
            )

        # Exact FP64/FP32 PyTorch reference path (for gradgradcheck)
        x_norm, h = x_norm_s, h_s
        if dy is not None:
            dh = torch.mm(dy, w2)
            dW2_fwd = torch.mm(dy.t(), h) if needs_w2 else None
            db2 = dy.sum(dim=0) if needs_b2 else None
            dp_total = _silu_b1_py(p_tok, dh)
            if d_p_b1 is not None:
                dp_total = dp_total + d_p_b1
        elif d_p_b1 is not None:
            dW2_fwd = None
            db2 = None
            dp_total = d_p_b1
        else:
            return (
                d_packed_b1 if needs_pk else None,
                None,
                d_ln_w_b1 if needs_ln_w else None,
                None, None, None, None, None,
                None, None, None,
            )

        db1 = dp_total.sum(dim=0) if needs_b1 else None
        dW1_fwd = torch.mm(dp_total.t(), x_norm) if needs_w1 else None
        if needs_pk or needs_ln_w or needs_ln_b:
            dx_norm_fwd = torch.mm(dp_total, w1)
            d_packed_fwd = _ln_b1_py(packed_tok, dx_norm_fwd, ln_w_tok, mean, rstd)
            d_packed_total = (d_packed_fwd + d_packed_b1) if d_packed_b1 is not None else d_packed_fwd
            c = packed_tok - mean.unsqueeze(-1)
            d_ln_w_fwd = (dx_norm_fwd * c * rstd.unsqueeze(-1)).sum(dim=0)
            d_ln_w_total = (d_ln_w_fwd + d_ln_w_b1) if d_ln_w_b1 is not None else d_ln_w_fwd
            d_ln_b = dx_norm_fwd.sum(dim=0)
        else:
            d_packed_total = None
            d_ln_w_total = None
            d_ln_b = None

        return (
            d_packed_total if needs_pk else None,
            dy if needs_res else None,
            d_ln_w_total if needs_ln_w else None,
            d_ln_b if needs_ln_b else None,
            dW1_fwd,
            db1 if needs_b1 else None,
            dW2_fwd,
            db2 if needs_b2 else None,
            None, None, None,
        )


def rev_fusion_c_b2_fused_ln(
    packed: torch.Tensor,
    residual: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    eps: float = 1e-5,
    tf32_fwd_b1: bool = True,
    dgrad_tf32: bool = True,
) -> torch.Tensor:
    """Twice-differentiable C-phase fused Reverse-Edge LayerNorm(512) + MLP + residual."""
    if packed.is_cuda and packed.dtype == torch.float32:
        load_c_rev_fusion_library()
        packed = _ensure_contig_aligned16(packed)
        residual = _ensure_contig_aligned16(residual)
        ln_w = _ensure_contig_aligned16(ln_w)
        ln_b = _ensure_contig_aligned16(ln_b)
        w1 = _ensure_contig_aligned16(w1)
        b1 = _ensure_contig_aligned16(b1)
        w2 = _ensure_contig_aligned16(w2)
        b2 = _ensure_contig_aligned16(b2)
    y, _, _, _ = _RevFusionCFwdNode.apply(
        packed, residual, ln_w, ln_b, w1, b1, w2, b2,
        float(eps), bool(tf32_fwd_b1), bool(dgrad_tf32),
    )
    return y


def rev_fusion_c_b2_tf32dg_bf16wg(
    packed: torch.Tensor,
    residual: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    eps: float = 1e-5,
    tf32_fwd_b1: bool = True,
) -> torch.Tensor:
    """C-phase fused Reverse-Edge LayerNorm(512)+MLP+residual: TF32/FP32 dgrad + BF16 plain-wgrad B2."""
    return rev_fusion_c_b2_fused_ln(
        packed, residual, ln_w, ln_b, w1, b1, w2, b2,
        eps=eps, tf32_fwd_b1=tf32_fwd_b1, dgrad_tf32=True,
    )


# =============================================================================
#  Fused Reverse-Edge Gather + LayerNorm(512) + SFP16 d_packed_b1 + dp16!
# Takes raw (edges [E,256], baseline [E,256], cutoff [E], reverse [E], valid [E])
# directly — ZERO c_reverse_prepare_w256_kernel, ZERO [E,512] packed/u_packed!
# =============================================================================
class _RevFusionCRawB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,
        e_anchor: torch.Tensor,
        ln_w: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        p_tok: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        cutoff: torch.Tensor,
        reverse: torch.Tensor,
        valid: torch.Tensor,
        tf32_fwd_b1: bool,
        dgrad_tf32: bool,
        wgrad_stash: dict | None,
        p_data: torch.Tensor | None,
        p_scale: torch.Tensor | None,
        act_stash: dict | None,
        aq_modes: tuple[int, int, int],
        edges: torch.Tensor,
        use_rev_sfp16: bool = False,
        mx_fused: bool | None = None,
    ):
        ctx.set_materialize_grads(False)
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.dgrad_tf32 = bool(dgrad_tf32)
        ctx.wgrad_stash = wgrad_stash
        ctx.act_stash = act_stash
        ctx.aq_modes = aq_modes
        ctx._use_rev_sfp16 = bool(use_rev_sfp16)
        D_e = int(w2.shape[0])
        W = int(w1.shape[0])
        ctx.D_e = D_e
        ctx.W = W

        ops_p = torch.ops.c_b2_precise
        ops_ln = torch.ops.c_rev_fusion
        dy_c = _ensure_contig_aligned16(dy)
        dh_scale = None
        p_store = p_data
        dp_fp8 = dp_sf = dy_fp8 = dy_sf = None
        _is_w256 = (D_e == 256 and W == 512)
        _silu_w1_ok = bool(ctx.tf32_fwd_b1 and ctx.dgrad_tf32 and (W % 128 == 0) and (ctx._use_rev_sfp16 or (p_data is not None and p_data.dtype == torch.float16) or is_c_sm120_silu_enabled()))
        _wgrad_sm120_ok = bool((D_e % 64 == 0) and _sm120_wgrad_on())
        ctx._silu_w1_ok = _silu_w1_ok
        ctx._wgrad_sm120_ok = _wgrad_sm120_ok
        _mx_flag = bool(_wgrad_sm120_ok and (D_e % 128 == 0) and (W % 256 == 0) and _sm120_mx_fused()) if mx_fused is None else bool(mx_fused)
        ctx._mx_fused = bool(_silu_w1_ok and aq_modes == (2, 2, 2) and p_data is not None and p_scale is not None and _mx_flag)
        if _silu_w1_ok:
            ops_s = torch.ops.c_sm120_gemm_silu
            if aq_modes[0] == 2 and aq_modes[1] == 2 and p_data is not None and p_scale is not None:
                p_store = p_data
                if ctx._mx_fused:
                    _load_mx_lib()
                    if ctx._use_rev_sfp16 and (w2.shape[1] % 256 == 0) and (w2.shape[0] % 32 == 0):
                        dh_f32, dh_scale, dp_f16, dp_scale, dp_fp8, dp_sf, dy_fp8, dy_sf = ops_s.sfp16_nn_silu_b1_save_q_dp16_mxfp8(
                            dy_c, _get_w_f16(w2), p_data, p_scale
                        )
                    else:
                        dh_f32, dh_scale, dp_f16, dp_scale, dp_fp8, dp_sf, dy_fp8, dy_sf = ops_s.nn_silu_b1_save_q_dp16_mxfp8(
                            dy_c, w2, p_data, p_scale
                        )
                    dp_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                    dy_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                else:
                    dh_f32, dh_scale, dp_f16, dp_scale, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save_q_dp16(
                        dy_c, w2, p_data, p_scale
                    )
                dx_norm_f32 = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm(
                    dp_f16, dp_scale, _get_w_f16(w1), -1
                )
                del dp_f16, dp_scale
                _SM120_AQ_COUNTS["act_quant_hits"] += 2
            else:
                if aq_modes[0] != 0:
                    p_store = p_data
                    dh_f32, dh_scale, dp_f32, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save_q(
                        dy_c, w2, p_data, p_scale, aq_modes[0], aq_modes[1]
                    )
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                else:
                    dh_f32, dp_f32, dp_bf16, dy_bf16 = ops_s.nn_silu_b1_save(dy_c, w2, p_data)
                if dp_f32.shape[0] <= 32768:
                    dx_norm_f32 = ops_s.nn_gemm_f32(dp_f32, w1)
                else:
                    with _cublas_tf32_mode(True):
                        dx_norm_f32 = _ensure_contig_aligned16(torch.mm(dp_f32, w1))
                del dp_f32
            _sm120_hit("rev_b1")
        else:
            with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                dh_f32 = _ensure_contig_aligned16(torch.mm(dy_c, w2))
                if _is_w256:
                    dp_f32, dp_bf16, dy_bf16 = ops_p.silu_b1_f32_save_dp_dy_bf16(p_data, dh_f32, dy_c)
                else:
                    dp_f32, dp_bf16, dy_bf16 = ops_ln.rev_silu_b1_generic(p_data, dh_f32, dy_c)
                dx_norm_f32 = _ensure_contig_aligned16(torch.mm(dp_f32, w1))
                del dp_f32

        if _is_w256:
            d_edges = ops_ln.rev_ln_b1_w512_edges(
                edges, cutoff, reverse, valid, dx_norm_f32, dy_c, ln_w, mean, rstd
            )
        else:
            d_edges = ops_ln.rev_ln_b1_generic_edges(
                edges, cutoff, reverse, valid, dx_norm_f32, dy_c, ln_w, mean, rstd
            )
        ctx._p_scale = p_scale
        ctx._dh_scale = dh_scale
        ctx.save_for_backward(
            edges, ln_w, w1, w2, mean, rstd, cutoff, reverse, valid,
            dx_norm_f32, dy_bf16, dh_f32, dp_bf16, p_store,
            dp_fp8, dp_sf, dy_fp8, dy_sf,
        )
        REV_FUSION_OP_COUNTS["b1"] += 1
        return d_edges, dy_c

    @staticmethod
    def backward(ctx, u_edges: torch.Tensor, u_baseline: torch.Tensor):
        if u_edges is None and u_baseline is None:
            return (None,) * 21
        if u_edges is None:
            needs_dy = ctx.needs_input_grad[0]
            return (u_baseline if needs_dy else None,) + (None,) * 20
        (
            edges, ln_w, w1, w2, mean, rstd, cutoff, reverse, valid,
            dx_norm, dy_bf16, dh_f32, dp_bf16, p_f32,
            dp_fp8, dp_sf, dy_fp8, dy_sf,
        ) = ctx.saved_tensors
        needs_dy, needs_e, needs_ln_w, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:6]

        ops_p = torch.ops.c_b2_precise
        ops_ln = torch.ops.c_rev_fusion
        u_e_c = _ensure_contig_aligned16(u_edges) if u_edges is not None else None
        u_b_c = _ensure_contig_aligned16(u_baseline) if u_baseline is not None else None

        _is_w256 = (ctx.D_e == 256 and ctx.W == 512)
        _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
        _silu_w1_ok = getattr(ctx, "_silu_w1_ok", False)
        _rev_sched = _wgrad_sm120 and _sm_sched_on("rev")
        _defer_b1 = _sm_sched_defer_b1()
        _st_b1 = ctx.wgrad_stash if needs_p else None
        _h_w1_b1 = None
        _h_w2_b1 = None

        mx_on = getattr(ctx, "_mx_fused", False)
        _use_rev_sfp16 = bool(
            getattr(ctx, "_use_rev_sfp16", False)
            and mx_on
            and ctx.dgrad_tf32
            and ctx.tf32_fwd_b1
            and ctx.aq_modes == (2, 2, 2)
            and (w1.shape[0] % 128 == 0)
            and (w1.shape[1] % 32 == 0)
            and (w2.shape[0] % 128 == 0)
        )
        u_x_f16 = u_x_scale = u_h_f16 = u_h_scale = u_x_f32 = u_h_f32 = None
        if _use_rev_sfp16:
            if _is_w256:
                u_res, d_packed_b1_f16, d_packed_b1_scale, u_x_f16, u_x_scale, u_x_fp8, u_x_sf, d_ln_w_b1 = ops_ln.rev_ln_b2_w512_dual_q2_sfp16_mxfp8(
                    edges, u_e_c, u_b_c, cutoff, reverse, valid, dx_norm, ln_w, mean, rstd
                )
            else:
                u_res, d_packed_b1_f16, d_packed_b1_scale, u_x_f16, u_x_scale, u_x_fp8, u_x_sf, d_ln_w_b1 = ops_ln.rev_ln_b2_generic_dual_q2_sfp16_mxfp8(
                    edges, u_e_c, u_b_c, cutoff, reverse, valid, dx_norm, ln_w, mean, rstd
                )
            u_x_bf16 = (u_x_fp8, u_x_sf)
        elif mx_on:
            if _is_w256:
                u_res, d_packed_b1_f16, d_packed_b1_scale, u_x_f32, u_x_fp8, u_x_sf, d_ln_w_b1 = ops_ln.rev_ln_b2_w512_dual_q2_mxfp8(
                    edges, u_e_c, u_b_c, cutoff, reverse, valid, dx_norm, ln_w, mean, rstd
                )
            else:
                u_res, d_packed_b1_f16, d_packed_b1_scale, u_x_f32, u_x_fp8, u_x_sf, d_ln_w_b1 = ops_ln.rev_ln_b2_generic_dual_q2_mxfp8(
                    edges, u_e_c, u_b_c, cutoff, reverse, valid, dx_norm, ln_w, mean, rstd
                )
            u_x_bf16 = (u_x_fp8, u_x_sf)
        else:
            if _is_w256:
                u_res, d_packed_b1_f16, d_packed_b1_scale, u_x_f32, u_x_bf16, d_ln_w_b1 = ops_ln.rev_ln_b2_w512_dual_q2(
                    edges, u_e_c, u_b_c, cutoff, reverse, valid, dx_norm, ln_w, mean, rstd
                )
            else:
                u_res, d_packed_b1_f16, d_packed_b1_scale, u_x_f32, u_x_bf16, d_ln_w_b1 = ops_ln.rev_ln_b2_generic_dual_q2(
                    edges, u_e_c, u_b_c, cutoff, reverse, valid, dx_norm, ln_w, mean, rstd
                )
        del u_e_c, u_b_c

        try:
            dp_w = (dp_fp8, dp_sf) if mx_on else dp_bf16
            if needs_w1 and _rev_sched:
                dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                    _st_b1, "w1", dp_w, u_x_bf16, site="rev", defer_if_stashed=_defer_b1, param=w1)
                del u_x_bf16, dp_w
                _w1_b1_done = True
            else:
                _w1_b1_done = False

            d_p_b1_scale = None
            if _use_rev_sfp16:
                ops_s = torch.ops.c_sm120_gemm_silu
                u_h_f16, u_h_scale, u_h_fp8, u_h_sf, d_p_b1_f32, d_p_b1_scale = ops_s.sfp16_tn_silu_b2_dual_q_uh16_mxfp8(
                    u_x_f16, u_x_scale, _get_w_f16(w1), p_f32, ctx._p_scale, dh_f32, ctx._dh_scale
                )
                del u_x_f16, u_x_scale
                u_h_bf16 = (u_h_fp8, u_h_sf)
                _SM120_AQ_COUNTS["act_quant_hits"] += 1
                _sm120_hit("rev_b2_b1")
            elif _silu_w1_ok:
                ops_s = torch.ops.c_sm120_gemm_silu
                if mx_on and ctx.aq_modes == (2, 2, 2):
                    u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f32, d_p_b1_scale, _, _ = ops_s.tn_silu_b2_dual_q_mxfp8(
                        u_x_f32, w1, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale, None, False, ctx.aq_modes[2]
                    )
                    u_h_bf16 = (u_h_fp8, u_h_sf)
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                elif ctx.aq_modes[0] != 0:
                    u_h_f32, u_h_bf16, d_p_b1_f32, d_p_b1_scale, _ = ops_s.tn_silu_b2_dual_q(
                        u_x_f32, w1, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale, None, False,
                        ctx.aq_modes[0], ctx.aq_modes[1], ctx.aq_modes[2],
                    )
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                else:
                    u_h_f32, u_h_bf16, d_p_b1_f32, _ = ops_s.tn_silu_b2_dual(
                        u_x_f32, w1, p_f32, dh_f32, None, False
                    )
                del u_x_f32
                _sm120_hit("rev_b2_b1")
            else:
                if ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        u_p_f32 = _ensure_contig_aligned16(torch.mm(u_x_f32, w1.t()))
                else:
                    u_p_f32 = ops_p.gemm_3xtf32_f32(u_x_f32, w1, True)
                del u_x_f32
                if _is_w256:
                    u_h_f32, u_h_bf16, d_p_b1_f32 = ops_p.silu_b2_f32_dual(p_f32, dh_f32, u_p_f32)
                else:
                    u_h_f32, u_h_bf16, d_p_b1_f32 = ops_ln.rev_silu_b2_generic(p_f32, dh_f32, u_p_f32)
                del u_p_f32

            if not _w1_b1_done:
                if needs_w1:
                    dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dp_w, u_x_bf16, param=w1) if (_st_b1 is not None or mx_on or _wgrad_sm120) else ops_p.bf16_wgrad_f32(dp_bf16, u_x_bf16, True, False)
                else:
                    dW1_b1 = None
                del u_x_bf16, dp_w

            dy_w = (dy_fp8, dy_sf) if mx_on else dy_bf16
            if needs_w2 and _rev_sched and (needs_dy or (_defer_b1 and _st_b1 is not None)):
                dW2_b1, _h_w2_b1 = _sm_sched_stash_wgrad(
                    _st_b1, "w2", dy_w, u_h_bf16, site="rev", defer_if_stashed=_defer_b1, param=w2)
                del u_h_bf16, dy_w
                _w2_b1_done = True
            else:
                _w2_b1_done = False

            if needs_dy:
                if _use_rev_sfp16:
                    d_dy = torch.ops.c_sm120_gemm_silu.sfp16_tn_bias_residual(u_h_f16, u_h_scale, _get_w_f16(w2), None, u_res)
                elif _silu_w1_ok and (ctx.D_e % 256 == 0):
                    d_dy = torch.ops.c_sm120_gemm_silu.tn_bias_residual(u_h_f32, w2, None, u_res)
                elif ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        d_dy = torch.addmm(u_res, u_h_f32, w2.t())
                else:
                    d_dy = ops_p.gemm_3xtf32_add_f32(u_h_f32, w2, u_res, True)
            else:
                d_dy = None
            del u_h_f32, u_h_f16, u_h_scale, u_res

            if not _w2_b1_done:
                if needs_w2:
                    dW2_b1 = _sm120_stash_wgrad(_st_b1, "w2", dy_w, u_h_bf16, param=w2) if (_st_b1 is not None or mx_on or _wgrad_sm120) else ops_p.bf16_wgrad_f32(dy_bf16, u_h_bf16, True, False)
                else:
                    dW2_b1 = None
                del u_h_bf16, dy_w
        finally:
            _err_j = None
            if _h_w1_b1 is not None:
                try:
                    _sm_sched_join_stash(_st_b1, "w1", _h_w1_b1)
                except BaseException as exc:
                    _err_j = exc
            if _h_w2_b1 is not None:
                try:
                    _sm_sched_join_stash(_st_b1, "w2", _h_w2_b1)
                except BaseException as exc:
                    if _err_j is None:
                        _err_j = exc
            if _err_j is not None:
                raise _err_j

        REV_FUSION_OP_COUNTS["b2_b1"] += 1
        # Stash SFP16 d_packed_b1 and (optionally SFP16) d_p_b1 for FwdNode.backward!
        if ctx.act_stash is not None:
            if needs_e:
                _stash_b1_act(ctx.act_stash, "d_packed_b1", id(ctx), d_packed_b1_f16, d_packed_b1_scale)
            if needs_p:
                _stash_b1_act(ctx.act_stash, "d_p_b1", id(ctx), d_p_b1_f32, d_p_b1_scale)
            e_grad_ret = edges.new_zeros(1) if needs_e else None
            p_grad_ret = edges.new_zeros(1) if needs_p else None
        else:
            e_grad_ret = None
            p_grad_ret = d_p_b1_f32 if needs_p else None
        return (
            d_dy,
            e_grad_ret,
            d_ln_w_b1 if needs_ln_w else None,
            dW1_b1,
            dW2_b1,
            p_grad_ret,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


class _RevFusionCRawFwdNode(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        edges: torch.Tensor,
        baseline: torch.Tensor,
        cutoff: torch.Tensor,
        reverse: torch.Tensor,
        valid: torch.Tensor,
        ln_w: torch.Tensor,
        ln_b: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        eps: float,
        tf32_fwd_b1: bool,
        dgrad_tf32: bool,
        res_bridge: dict | None = None,
        res_bridge_idx: int = -1,
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        ctx._act_stash = {}
        ctx.eps = float(eps)
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.dgrad_tf32 = bool(dgrad_tf32)
        ctx.res_bridge = res_bridge
        ctx.res_bridge_idx = int(res_bridge_idx)
        ctx._b2_param = b2
        D_e = int(edges.shape[1])
        W = 2 * D_e
        ctx.D_e = D_e
        ctx.W = W

        ops_ln = torch.ops.c_rev_fusion
        edges_c = _ensure_contig_aligned16(edges)
        base_c = _ensure_contig_aligned16(baseline)
        cutoff_c = cutoff.contiguous()
        rev_c = reverse.contiguous()
        val_c = valid.contiguous()
        lw_c = _ensure_contig_aligned16(ln_w)
        lb_c = _ensure_contig_aligned16(ln_b)
        w1_c = _ensure_contig_aligned16(w1)
        b1_c = _ensure_contig_aligned16(b1)
        w2_c = _ensure_contig_aligned16(w2)
        b2_c = _ensure_contig_aligned16(b2)

        _is_w256 = (D_e == 256 and W == 512)
        use_sm120 = bool(tf32_fwd_b1 and dgrad_tf32 and (W % 128 == 0) and is_c_sm120_silu_enabled())
        _wgrad_sm120_ok = bool((D_e % 64 == 0) and _sm120_wgrad_on())
        ctx._silu_w1_ok = use_sm120
        ctx._wgrad_sm120_ok = _wgrad_sm120_ok
        aq_modes = _sm120_aq_modes() if use_sm120 else (0, 0, 0)
        ctx.aq_modes = aq_modes
        x_norm_fp8 = x_norm_sf = h_fp8 = h_sf = None
        ctx._mx_fused = bool(
            use_sm120
            and (D_e % 128 == 0)
            and (W % 256 == 0)
            and aq_modes == (2, 2, 2)
            and _wgrad_sm120_ok
            and _sm120_mx_fused()
        )
        _env_rev = os.environ.get("E113_C_REV_SFP16", "")
        _rev_opt = (_env_rev == "1") if _env_rev else is_c_sm120_sfp16_rev_edge_enabled()
        _use_rev_fwd_sfp16 = bool(
            ctx._mx_fused
            and (w1_c.shape[0] % 128 == 0)
            and (w1_c.shape[1] % 32 == 0)
            and (w2_c.shape[0] % 128 == 0)
            and (w2_c.shape[1] % 256 == 0)
            and _rev_opt
        )
        ctx._use_rev_sfp16 = _use_rev_fwd_sfp16
        x_norm_f16 = x_norm_scale = x_norm_f32 = None
        if _use_rev_fwd_sfp16:
            _load_mx_lib()
            if _is_w256:
                res_c, x_norm_f16, x_norm_scale, x_norm_fp8, x_norm_sf, mean, rstd = ops_ln.rev_ln_fwd_w512_sfp16_mxfp8(
                    edges_c, base_c, cutoff_c, rev_c, val_c, lw_c, lb_c, float(eps)
                )
            else:
                res_c, x_norm_f16, x_norm_scale, x_norm_fp8, x_norm_sf, mean, rstd = ops_ln.rev_ln_fwd_generic_sfp16_mxfp8(
                    edges_c, base_c, cutoff_c, rev_c, val_c, lw_c, lb_c, float(eps)
                )
            x_norm_bf16 = edges_c.new_empty(1, dtype=torch.bfloat16)
        elif ctx._mx_fused:
            _load_mx_lib()
            if _is_w256:
                res_c, x_norm_f32, x_norm_fp8, x_norm_sf, mean, rstd = ops_ln.rev_ln_fwd_w512_mxfp8(
                    edges_c, base_c, cutoff_c, rev_c, val_c, lw_c, lb_c, float(eps)
                )
            else:
                res_c, x_norm_f32, x_norm_fp8, x_norm_sf, mean, rstd = ops_ln.rev_ln_fwd_generic_mxfp8(
                    edges_c, base_c, cutoff_c, rev_c, val_c, lw_c, lb_c, float(eps)
                )
            x_norm_bf16 = edges_c.new_empty(1, dtype=torch.bfloat16)
        else:
            if _is_w256:
                res_c, x_norm_f32, x_norm_bf16, mean, rstd = ops_ln.rev_ln_fwd_w512(
                    edges_c, base_c, cutoff_c, rev_c, val_c, lw_c, lb_c, float(eps)
                )
            else:
                res_c, x_norm_f32, x_norm_bf16, mean, rstd = ops_ln.rev_ln_fwd_generic(
                    edges_c, base_c, cutoff_c, rev_c, val_c, lw_c, lb_c, float(eps)
                )
        p_scale = None
        if _use_rev_fwd_sfp16:
            p_f32, p_scale, h_f16, h_scale, h_fp8, h_sf = torch.ops.c_sm120_gemm_silu.sfp16_tn_bias_silu_fwd_dual_ps16_h16_mxfp8(
                x_norm_f16, x_norm_scale, _get_w_f16(w1), b1_c
            )
            h_bf16 = edges_c.new_empty(1, dtype=torch.bfloat16)
            del x_norm_f16, x_norm_scale
            y = torch.ops.c_sm120_gemm_silu.sfp16_tn_bias_residual(h_f16, h_scale, _get_w_f16(w2), b2_c, res_c)
            del h_f16, h_scale, res_c
            _sm120_hit("rev_fwd")
            _SM120_AQ_COUNTS["act_quant_hits"] += 1
            p_anchor = edges_c.new_empty(1)
        elif use_sm120 and aq_modes[0] != 0:
            if ctx._mx_fused:
                p_f32, p_scale, h_f32, h_fp8, h_sf = torch.ops.c_sm120_gemm_silu.tn_bias_silu_fwd_dual_ps16_mxfp8(
                    x_norm_f32, w1_c, b1_c
                )
                h_bf16 = edges_c.new_empty(1, dtype=torch.bfloat16)
            else:
                p_f32, p_scale, h_f32, h_bf16 = torch.ops.c_sm120_gemm_silu.tn_bias_silu_fwd_dual_q(
                    x_norm_f32, w1_c, b1_c, aq_modes[0]
                )
            del x_norm_f32
            if D_e % 256 == 0:
                y = torch.ops.c_sm120_gemm_silu.tn_bias_residual(h_f32, w2_c, b2_c, res_c)
            else:
                with _cublas_tf32_mode(True):
                    y = _ensure_contig_aligned16(torch.mm(h_f32, w2_c.t()))
                ops_ln.rev_add_bias_residual_generic_inplace(y, b2_c, res_c)
            del h_f32, res_c
            _sm120_hit("rev_fwd")
            _SM120_AQ_COUNTS["act_quant_hits"] += 1
            p_anchor = edges_c.new_empty(1)
        elif use_sm120:
            p_f32, h_f32, h_bf16 = torch.ops.c_sm120_gemm_silu.tn_bias_silu_fwd_dual(x_norm_f32, w1_c, b1_c)
            del x_norm_f32
            if D_e % 256 == 0:
                y = torch.ops.c_sm120_gemm_silu.tn_bias_residual(h_f32, w2_c, b2_c, res_c)
            else:
                with _cublas_tf32_mode(True):
                    y = _ensure_contig_aligned16(torch.mm(h_f32, w2_c.t()))
                ops_ln.rev_add_bias_residual_generic_inplace(y, b2_c, res_c)
            del h_f32, res_c
            _sm120_hit("rev_fwd")
            p_anchor = edges_c.new_empty(1)
        else:
            with _cublas_tf32_mode(tf32_fwd_b1):
                p_f32 = _ensure_contig_aligned16(F.linear(x_norm_f32, w1_c, b1_c))
                del x_norm_f32
                h_f32, h_bf16 = ops_ln.silu_fwd_f32_and_h_bf16(p_f32)
                y = _ensure_contig_aligned16(torch.mm(h_f32, w2_c.t()))
                del h_f32
            if _is_w256:
                torch.ops.c_b2_precise.add_bias_residual_w256_inplace(y, b2_c, res_c)
            else:
                ops_ln.rev_add_bias_residual_generic_inplace(y, b2_c, res_c)
            del res_c
            p_anchor = edges_c.new_empty(1)

        e_anchor = edges_c.new_empty(1)
        lw_tok = lw_c.view_as(lw_c)
        ctx.save_for_backward(
            edges_c, cutoff_c, rev_c, val_c, lw_c, w1_c, w2_c, mean, rstd,
            x_norm_bf16, h_bf16, p_f32, p_scale, e_anchor, p_anchor,
            x_norm_fp8, x_norm_sf, h_fp8, h_sf,
        )
        REV_FUSION_OP_COUNTS["fwd"] += 1
        return y, e_anchor, lw_tok, p_anchor

    @staticmethod
    def backward(ctx, dy, d_e_tok, d_ln_w_b1, d_p_tok):
        if dy is None and d_e_tok is None and d_ln_w_b1 is None and d_p_tok is None:
            return (None,) * 16
        (
            edges, cutoff, reverse, valid, ln_w, w1, w2, mean, rstd,
            x_norm_bf16, h_bf16, p_f32, p_scale, e_anchor, p_anchor,
            x_norm_fp8, x_norm_sf, h_fp8, h_sf,
        ) = ctx.saved_tensors
        needs_e, needs_b, _, _, _, needs_ln_w, needs_ln_b, needs_w1, needs_b1, needs_w2, needs_b2 = ctx.needs_input_grad[:11]

        # ---- B1 path (create_graph=True) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * 16
            _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
            stash = ctx._wgrad_stash if (getattr(ctx, "_mx_fused", False) or _wgrad_sm120) else None
            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            act_stash = ctx._act_stash
            dy_b1 = _ensure_contig_aligned16(dy) if (dy.is_cuda and dy.dtype == torch.float32) else dy
            d_edges, d_base = _RevFusionCRawB1Node.apply(
                dy_b1, e_anchor, ln_w, w1, w2,
                p_anchor,
                mean, rstd, cutoff, reverse, valid,
                ctx.tf32_fwd_b1, ctx.dgrad_tf32, stash,
                p_f32,
                p_scale,
                act_stash, aq_modes, edges.detach(),
                bool(getattr(ctx, "_use_rev_sfp16", False)),
                bool(getattr(ctx, "_mx_fused", False)),
            )
            _b1_bridged = False
            if (
                needs_b
                and d_base is not None
                and ctx.res_bridge is not None
                and 0 <= ctx.res_bridge_idx < int(ctx.res_bridge.get("n_blocks", 15)) - 1
            ):
                from kernels.c_geo_node_b2.geo_b2 import _stash_rev_res
                _b1_bridged = _stash_rev_res(ctx.res_bridge, "rev_res_b1", ctx.res_bridge_idx, d_base)
            return (
                d_edges if needs_e else None,
                None if _b1_bridged else (d_base if needs_b else None),
                None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # ---- B2 path (loss.backward(), GradMode=False) ----
        ops_p = torch.ops.c_b2_precise
        ops_ln = torch.ops.c_rev_fusion
        _is_w256 = (ctx.D_e == 256 and ctx.W == 512)
        _wgrad_sm120 = getattr(ctx, "_wgrad_sm120_ok", False)
        aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
        _has_b1_arrival = (d_e_tok is not None) or (d_p_tok is not None) or (d_ln_w_b1 is not None)
        act_stash = getattr(ctx, "_act_stash", None)
        d_packed_b1_f16, d_packed_b1_scale = _pop_b1_act(act_stash, "d_packed_b1", d_e_tok, want_sfp16=True)
        prior_p_c, prior_p_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_tok, want_sfp16=(aq_modes[2] == 2))
        if prior_p_c is None and d_p_tok is not None and d_p_tok.numel() > 1:
            prior_p_c = _ensure_contig_aligned16(d_p_tok)
        d_ln_w_b1_c = _ensure_contig_aligned16(d_ln_w_b1) if d_ln_w_b1 is not None else None
        use_sm120 = bool(getattr(ctx, "_silu_w1_ok", False))

        _rev_sched = _wgrad_sm120 and _sm_sched_on("rev")
        _h_w2_fwd = None
        _h_w1_fwd = None
        _b2p_pop = None
        _gb2_pop = None
        _rest_b2_fn = None
        mx_on = getattr(ctx, "_mx_fused", False)
        dp_total_f16 = dp_total_scale = dp_total_f32 = None
        try:
            stash = getattr(ctx, "_wgrad_stash", None) if _has_b1_arrival else None
            _has_stash = bool(stash)
            if dy is not None:
                dy_c = _ensure_contig_aligned16(dy)
                if mx_on:
                    _b2p = getattr(ctx, "_b2_param", None)
                    ctx._b2_param = None
                    _gb2 = None
                    if needs_b2:
                        from kernels.c_sm120_gemm_wgrad.wgrad_ops import (
                            pop_param_grad_for_beta1 as _pop_b1,
                            restore_param_grad_if_missing as _rest_b1,
                        )
                        from kernels.c_geo_node_b2.geo_b2 import _any_tensor_overlaps_py
                        _rest_b2_fn = _rest_b1
                        _gb2 = _pop_b1(_b2p)
                        _live_bwd = (
                            dy, dy_c, d_e_tok, d_p_tok, d_ln_w_b1, d_ln_w_b1_c,
                            d_packed_b1_f16, d_packed_b1_scale, prior_p_c, prior_p_scale,
                            stash,
                            edges, cutoff, reverse, valid, ln_w, w1, w2, mean, rstd,
                            x_norm_bf16, h_bf16, p_f32, p_scale, e_anchor, p_anchor,
                            x_norm_fp8, x_norm_sf, h_fp8, h_sf,
                        )
                        if _gb2 is not None and _any_tensor_overlaps_py(_gb2, _live_bwd):
                            _rest_b1(_b2p, _gb2)
                            _gb2 = None
                        elif _gb2 is not None:
                            _b2p_pop = _b2p
                            _gb2_pop = _gb2
                    if _is_w256:
                        if _gb2 is not None:
                            dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8_beta1(dy_c, _gb2)
                        else:
                            dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8(dy_c)
                    else:
                        if _gb2 is not None:
                            dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_silu.cast_dy_colsum_mxfp8_beta1(dy_c, _gb2)
                        else:
                            dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_silu.cast_dy_colsum_mxfp8(dy_c)
                    dy_bf16 = (dy_fp8, dy_sf)
                    h_w = (h_fp8, h_sf)
                elif _is_w256:
                    dy_bf16, db2 = ops_p.cast_dy_colsum_db2(dy_c)
                    h_w = h_bf16
                else:
                    dy_bf16, db2 = ops_ln.rev_cast_colsum_generic(dy_c)
                    h_w = h_bf16
                if needs_w2:
                    if _rev_sched:
                        dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", dy_bf16, h_w, site="rev", param=w2)
                    elif mx_on or _wgrad_sm120 or _has_stash:
                        dW2_fwd = _sm120_finish_wgrad(stash, "w2", dy_bf16, h_w, param=w2)
                    else:
                        dW2_fwd = ops_p.bf16_wgrad_f32(dy_bf16, h_bf16, True, False)
                else:
                    dW2_fwd = None
                del dy_bf16, h_w
                if use_sm120 and aq_modes[0] == 2:
                    if mx_on:
                        if getattr(ctx, "_use_rev_sfp16", False) and aq_modes[2] == 2 and (w2.shape[1] % 256 == 0) and (w2.shape[0] % 32 == 0):
                            dp_total_f16, dp_total_scale, dp_total_fp8, dp_total_sf, db1 = torch.ops.c_sm120_gemm_silu.sfp16_nn_silu_bwd_accum_dual_q_dp16_mxfp8(
                                dy_c, _get_w_f16(w2), p_f32, p_scale,
                                prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[2]
                            )
                        else:
                            dp_total_f16, dp_total_scale, dp_total_fp8, dp_total_sf, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_dp16_mxfp8(
                                dy_c, w2, p_f32, p_scale,
                                prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[2]
                            )
                        dp_total_bf16 = (dp_total_fp8, dp_total_sf)
                    else:
                        dp_total_f16, dp_total_scale, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q_dp16(
                            dy_c, w2, p_f32, p_scale,
                            prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[2]
                        )
                    dp_total_f32 = None
                    _sm120_hit("rev_b2_fwd")
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                elif use_sm120 and aq_modes[0] != 0:
                    dp_total_f32, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual_q(
                        dy_c, w2, p_f32, p_scale,
                        prior_p_c, prior_p_scale, bool(needs_b1), aq_modes[0], aq_modes[2]
                    )
                    _sm120_hit("rev_b2_fwd")
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                elif use_sm120:
                    dp_total_f32, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_silu.nn_silu_bwd_accum_dual(
                        dy_c, w2, p_f32, prior_p_c, bool(needs_b1)
                    )
                    _sm120_hit("rev_b2_fwd")
                else:
                    if ctx.dgrad_tf32:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            dh_b2 = _ensure_contig_aligned16(torch.mm(dy_c, w2))
                    else:
                        dh_b2 = ops_p.gemm_3xtf32_f32(dy_c, w2, False)
                    if _is_w256:
                        dp_total_f32, dp_total_bf16, db1 = ops_p.silu_bwd_accum_f32_dual_db1(p_f32, dh_b2, prior_p_c)
                    else:
                        dp_total_f32, dp_total_bf16, db1 = ops_ln.rev_silu_bwd_accum_generic_db1(p_f32, dh_b2, prior_p_c)
                    del dh_b2
            elif prior_p_c is not None:
                dy_c = None
                if needs_w2 and (mx_on or _wgrad_sm120 or _has_stash):
                    if _rev_sched:
                        dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", None, None, site="rev", param=w2)
                    else:
                        dW2_fwd = _sm120_finish_wgrad(stash, "w2", None, None, param=w2)
                else:
                    dW2_fwd = None
                db2 = None
                if aq_modes[2] == 2 and prior_p_scale is not None:
                    dp_deq_f32, dp_total_bf16, db1 = torch.ops.c_sm120_gemm_swiglu.dequant_sfp16_colsum_bf16(prior_p_c, prior_p_scale)
                    if mx_on:
                        dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_deq_f32)
                    if use_sm120:
                        dp_total_f16, dp_total_scale = prior_p_c, prior_p_scale
                        del dp_deq_f32
                    else:
                        dp_total_f32 = dp_deq_f32
                else:
                    dp_total_f32 = prior_p_c
                    if _is_w256:
                        dp_total_bf16, db1 = ops_p.col_sum_f32_cast_bf16_w512(dp_total_f32)
                    else:
                        dp_total_bf16, db1 = ops_ln.rev_cast_colsum_generic(dp_total_f32)
                    if mx_on:
                        dp_total_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(dp_total_f32)
            else:
                d_edges_only = None
                if needs_e and d_packed_b1_f16 is not None:
                    if _is_w256:
                        d_edges_only = ops_ln.rev_transpose_sfp16_w256(d_packed_b1_f16, d_packed_b1_scale, cutoff, reverse, valid)
                    else:
                        d_edges_only = ops_ln.rev_transpose_sfp16_generic(d_packed_b1_f16, d_packed_b1_scale, cutoff, reverse, valid)
                REV_FUSION_OP_COUNTS["b2_fwd"] += 1
                return (
                    d_edges_only, None, None, None, None,
                    d_ln_w_b1_c if needs_ln_w else None,
                    None, None, None, None, None, None, None, None, None, None,
                )

            _has_ln_bwd = needs_e or needs_ln_w or needs_ln_b
            xn_w = (x_norm_fp8, x_norm_sf) if mx_on else x_norm_bf16
            if needs_w1:
                if _rev_sched and _has_ln_bwd:
                    dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, xn_w, site="rev", param=w1)
                elif mx_on or _wgrad_sm120 or _has_stash:
                    dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, xn_w, site="rev", param=w1) if _rev_sched else (_sm120_finish_wgrad(stash, "w1", dp_total_bf16, xn_w, param=w1), None)
                else:
                    dW1_fwd = ops_p.bf16_wgrad_f32(dp_total_bf16, x_norm_bf16, True, False)
            else:
                dW1_fwd = None
            del dp_total_bf16, xn_w

            if _has_ln_bwd:
                if dp_total_f16 is not None:
                    dx_norm_fwd = torch.ops.c_sm120_gemm_swiglu.sfp16_f16_nn_gemm(
                        dp_total_f16, dp_total_scale, _get_w_f16(w1), -1
                    )
                    _SM120_AQ_COUNTS["act_quant_hits"] += 1
                    del dp_total_f16, dp_total_scale
                elif use_sm120 and dp_total_f32.shape[0] <= 32768:
                    dx_norm_fwd = torch.ops.c_sm120_gemm_silu.nn_gemm_f32(dp_total_f32, w1)
                    del dp_total_f32
                elif ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        dx_norm_fwd = _ensure_contig_aligned16(torch.mm(dp_total_f32, w1))
                    del dp_total_f32
                else:
                    dx_norm_fwd = ops_p.gemm_3xtf32_f32(dp_total_f32, w1, False)
                    del dp_total_f32

                if _is_w256:
                    d_edges_total, d_ln_w_total, d_ln_b = ops_ln.rev_ln_bwd_accum_edges_q2(
                        edges, cutoff, reverse, valid, dx_norm_fwd, dy_c,
                        ln_w, mean, rstd, d_packed_b1_f16, d_packed_b1_scale, d_ln_w_b1_c
                    )
                else:
                    d_edges_total, d_ln_w_total, d_ln_b = ops_ln.rev_ln_bwd_accum_generic_edges_q2(
                        edges, cutoff, reverse, valid, dx_norm_fwd, dy_c,
                        ln_w, mean, rstd, d_packed_b1_f16, d_packed_b1_scale, d_ln_w_b1_c
                    )
                del dx_norm_fwd
            else:
                dp_total_f32 = dp_total_f16 = dp_total_scale = None
                d_edges_total = None
                d_ln_w_total = None
                d_ln_b = None
        except BaseException:
            if _gb2_pop is not None and _rest_b2_fn is not None:
                _rest_b2_fn(_b2p_pop, _gb2_pop)
            raise
        finally:
            _err_j = None
            if _h_w2_fwd is not None:
                try:
                    _sm_sched_join(_h_w2_fwd)
                except BaseException as exc:
                    _err_j = exc
            if _h_w1_fwd is not None:
                try:
                    _sm_sched_join(_h_w1_fwd)
                except BaseException as exc:
                    if _err_j is None:
                        _err_j = exc
            if _err_j is not None:
                raise _err_j

        REV_FUSION_OP_COUNTS["b2_fwd"] += 1
        _b2_bridged = False
        if (
            needs_b
            and dy_c is not None
            and ctx.res_bridge is not None
            and 0 <= ctx.res_bridge_idx < int(ctx.res_bridge.get("n_blocks", 15)) - 1
        ):
            from kernels.c_geo_node_b2.geo_b2 import _stash_rev_res
            _b2_bridged = _stash_rev_res(ctx.res_bridge, "rev_res_b2", ctx.res_bridge_idx, dy_c)
        return (
            d_edges_total if needs_e else None,
            None if _b2_bridged else (dy_c if (needs_b and dy_c is not None) else None),
            None, None, None,
            d_ln_w_total if needs_ln_w else None,
            d_ln_b if needs_ln_b else None,
            dW1_fwd,
            db1 if needs_b1 else None,
            dW2_fwd,
            db2 if needs_b2 else None,
            None, None, None, None, None,
        )


def rev_fusion_c_b2_fused_ln_raw(
    edges: torch.Tensor,
    baseline: torch.Tensor,
    cutoff: torch.Tensor,
    reverse: torch.Tensor,
    valid: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    eps: float = 1e-5,
    tf32_fwd_b1: bool = True,
    dgrad_tf32: bool = True,
    res_bridge: dict | None = None,
    res_bridge_idx: int = -1,
) -> torch.Tensor:
    if res_bridge is not None:
        _br_ok = False
        if (
            isinstance(res_bridge, dict)
            and isinstance(res_bridge.get("rev_res_b1"), dict)
            and isinstance(res_bridge.get("rev_res_b2"), dict)
            and edges.ndim == 2
            and isinstance(res_bridge.get("width"), int)
            and not isinstance(res_bridge.get("width"), bool)
            and isinstance(res_bridge.get("n_blocks", 15), int)
            and not isinstance(res_bridge.get("n_blocks", 15), bool)
            and isinstance(res_bridge_idx, int)
            and not isinstance(res_bridge_idx, bool)
            and res_bridge.get("width") == int(edges.shape[1])
            and 0 <= res_bridge_idx < res_bridge.get("n_blocks", 15) - 1
            and edges.requires_grad
            and edges.grad_fn is not None
            and baseline.requires_grad
            and not baseline.is_inference()
        ):
            _lin = getattr(edges, "_e113_geo_lineage", None)
            if _lin is not None and len(_lin) == 5 and edges.grad_fn is _lin[3]():
                _base_ref, _stash_ref, _bidx, _, _base_sig = _lin
                if (
                    _stash_ref() is res_bridge
                    and int(_bidx) == int(res_bridge_idx)
                    and _base_ref() is baseline
                ):
                    _exp_leaf, _exp_ver, (_gkind, _gval) = _base_sig
                    _bgfn = baseline.grad_fn
                    _gfn_ok = (
                        (_gkind == 0 and _bgfn is None)
                        or (_gkind == 1 and _bgfn is not None and _bgfn is _gval())
                        or (_gkind == 2 and _bgfn is _gval)
                    )
                    if (
                        _gfn_ok
                        and bool(baseline.is_leaf) == _exp_leaf
                        and int(baseline._version) == _exp_ver
                    ):
                        _br_ok = True
        if not _br_ok:
            res_bridge = None
            res_bridge_idx = -1
    load_c_rev_fusion_library()
    if edges.is_cuda and edges.dtype == torch.float32:
        edges = _ensure_contig_aligned16(edges)
        baseline = _ensure_contig_aligned16(baseline)
        cutoff = _ensure_contig_aligned16(cutoff)
        ln_w = _ensure_contig_aligned16(ln_w)
        ln_b = _ensure_contig_aligned16(ln_b)
        w1 = _ensure_contig_aligned16(w1)
        b1 = _ensure_contig_aligned16(b1)
        w2 = _ensure_contig_aligned16(w2)
        b2 = _ensure_contig_aligned16(b2)
    y, _, _, _ = _RevFusionCRawFwdNode.apply(
        edges, baseline, cutoff, reverse, valid,
        ln_w, ln_b, w1, b1, w2, b2,
        float(eps), bool(tf32_fwd_b1), bool(dgrad_tf32),
        res_bridge, int(res_bridge_idx),
    )
    return y
