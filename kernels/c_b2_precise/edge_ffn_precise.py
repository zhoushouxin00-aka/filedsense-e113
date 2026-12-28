"""C-phase (double-backward) Precise B2 edge-FFN block (D=256, H=512, P=1024) — Stage-1 Optimized.

Drop-in replacement for kernels/c_b2_precise/edge_ffn_precise.py with identical API and precision contract:
  * Forward & B1 (forces = -dE/dx): exact TF32/FP32 GEMMs + exact FP32 elementwise math
    (RMSNorm, SwiGLU gate, bias+residual).
  * B2 (loss.backward through B1 + Fwd):
    - ALL cancellation-sensitive / propagating dgrad & tangent paths stay 100% FP32 in storage
      and elementwise math (3xTF32 or 1xTF32 dgrad GEMMs via `dgrad_tf32`).
    - ONLY the 4 plain wgrad GEMMs use BF16 Tensor-Core cuBLASLt GEMMs with FP32 accumulation.
"""
from __future__ import annotations

import os

from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F

from kernels.c_sm120_gemm_swiglu import get_c_sm120_act_quant_modes as _sm120_aq_modes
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
from kernels.c_bf16_b2.edge_ffn_c import (
    RMS_EPS,
    _cublas_tf32_mode,
    _ensure_contig_aligned16,
    _gate_b1_py,
    _gate_b2_py,
    _gate_fwd_py,
    _rms_b1_py,
    _rms_b2_py,
    _rms_fwd_py,
)

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_b2_precise.so"
_LIB_LOADED = False
_PROJ_OPS = None

EDGE_PRECISE_OP_COUNTS: Counter = Counter()


def get_c_edge_b2_precise_stats() -> dict[str, int]:
    return {
        "c_edge_b2_precise_fwd": int(EDGE_PRECISE_OP_COUNTS["fwd"]),
        "c_edge_b2_precise_b1": int(EDGE_PRECISE_OP_COUNTS["b1"]),
        "c_edge_b2_precise_b2_from_b1": int(EDGE_PRECISE_OP_COUNTS["b2_b1"]),
        "c_edge_b2_precise_b2_from_fwd": int(EDGE_PRECISE_OP_COUNTS["b2_fwd"]),
    }


def reset_c_edge_b2_precise_stats() -> None:
    EDGE_PRECISE_OP_COUNTS.clear()


def load_c_b2_precise_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_b2_precise, "gemm_3xtf32_f32"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


_PROJ_HELPERS = None
_SM120_SWIGLU_OPS = None
_SM120_SWIGLU_COUNTS = None


def _get_sm120_swiglu_ops():
    global _SM120_SWIGLU_OPS, _SM120_SWIGLU_COUNTS
    if _SM120_SWIGLU_OPS is None:
        from kernels.c_sm120_gemm_swiglu import (
            SM120_SWIGLU_COUNTS,
            load_sm120_gemm_swiglu_library,
        )

        load_sm120_gemm_swiglu_library()
        _SM120_SWIGLU_OPS = torch.ops.c_sm120_gemm_swiglu
        _SM120_SWIGLU_COUNTS = SM120_SWIGLU_COUNTS
    return _SM120_SWIGLU_OPS, _SM120_SWIGLU_COUNTS


_SM120_RECOMPUTE_OPS = None
_SM120_RECOMPUTE_COUNTS = None
_SM120_RECOMPUTE_W_NN = None


def _get_sm120_recompute_ops():
    global _SM120_RECOMPUTE_OPS, _SM120_RECOMPUTE_COUNTS, _SM120_RECOMPUTE_W_NN
    if _SM120_RECOMPUTE_OPS is None:
        from kernels.c_sm120_gemm_recompute import (
            SM120_RECOMPUTE_COUNTS,
            get_bf16_weight_nn,
            load_sm120_gemm_recompute_library,
        )

        load_sm120_gemm_recompute_library()
        _SM120_RECOMPUTE_OPS = torch.ops.c_sm120_gemm_recompute
        _SM120_RECOMPUTE_COUNTS = SM120_RECOMPUTE_COUNTS
        _SM120_RECOMPUTE_W_NN = get_bf16_weight_nn
    return _SM120_RECOMPUTE_OPS, _SM120_RECOMPUTE_COUNTS, _SM120_RECOMPUTE_W_NN


def _get_rmsnorm_proj_ops():
    global _PROJ_OPS, _PROJ_HELPERS
    if _PROJ_OPS is None:
        from kernels.c_rmsnorm_proj import (
            bf16_mm_f32,
            get_bf16_weight_t,
            load_rmsnorm_proj_library,
        )

        load_rmsnorm_proj_library()
        _PROJ_OPS = torch.ops.rmsnorm_proj
        _PROJ_HELPERS = (get_bf16_weight_t, bf16_mm_f32)
    return _PROJ_OPS



import weakref as _weakref

try:
    from mixprec.weight_epoch import get_weight_epoch as _get_weight_epoch
except Exception:
    def _get_weight_epoch() -> int:
        return 0

_W1_F16_CACHE: dict[int, tuple[_weakref.ReferenceType, int, int, int, tuple[int, ...], int, torch.Tensor]] = {}


def _get_w1_f16(w1: torch.Tensor) -> torch.Tensor:
    if not w1.is_cuda or torch.cuda.is_current_stream_capturing():
        return w1.detach().to(torch.float16).contiguous()
    wid = id(w1)
    ptr = w1.data_ptr()
    shp = tuple(w1.shape)
    dev_idx = int(w1.device.index or 0)
    ver = int(w1._version)
    epoch = _get_weight_epoch()
    entry = _W1_F16_CACHE.get(wid)
    if entry is not None:
        wref, e_ptr, e_ver, e_epoch, e_shp, e_dev, e_buf = entry
        if wref() is w1 and e_ptr == ptr and e_shp == shp and e_dev == dev_idx:
            if e_ver == ver and e_epoch == epoch:
                return e_buf
            e_buf.copy_(w1.detach())
            _W1_F16_CACHE[wid] = (wref, ptr, ver, epoch, shp, dev_idx, e_buf)
            return e_buf
    w1_h = w1.detach().to(torch.float16).contiguous()
    if len(_W1_F16_CACHE) > 64:
        dead = [k for k, v in _W1_F16_CACHE.items() if v[0]() is None]
        for k in dead:
            _W1_F16_CACHE.pop(k, None)
        if len(_W1_F16_CACHE) > 64:
            _W1_F16_CACHE.clear()
    _W1_F16_CACHE[wid] = (_weakref.ref(w1), ptr, ver, epoch, shp, dev_idx, w1_h)
    return w1_h


class _EdgeFFNCPreciseB1Node(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dy: torch.Tensor,
        x: torch.Tensor,
        gamma: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        p_f32: torch.Tensor,
        rstd: torch.Tensor,
        tf32_fwd_b1: bool,
        use_cuda_precise: bool,
        dgrad_tf32: bool = False,
        eps: float = RMS_EPS,
        proj_rms: bool = False,
        proj_bf16_u_gemm: bool = False,
        proj_bf16_up: bool = False,
        wgrad_stash: dict | None = None,
        sm120_swiglu: bool = False,
        p_data: torch.Tensor | None = None,
        p_scale: torch.Tensor | None = None,
        act_stash: dict | None = None,
        aq_modes: tuple[int, int, int] = (0, 0, 0),
        sm120_recompute: str = "none",
        x_hat_bf16_in: torch.Tensor | None = None,
        b1_in: torch.Tensor | None = None,
        rec_stash: dict | None = None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        ctx.use_cuda_precise = use_cuda_precise
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.dgrad_tf32 = bool(dgrad_tf32)
        ctx.eps = float(eps)
        ctx.proj_rms = bool(proj_rms)
        ctx.proj_bf16_u_gemm = bool(proj_bf16_u_gemm)
        ctx.proj_bf16_up = bool(proj_bf16_up)
        ctx.wgrad_stash = wgrad_stash
        ctx.sm120_swiglu = bool(sm120_swiglu)
        ctx.act_stash = act_stash
        ctx.aq_modes = aq_modes
        ctx.sm120_recompute = str(sm120_recompute or "none")
        ctx.rec_stash = rec_stash
        ctx._x_hat_bf16 = x_hat_bf16_in
        ctx._b1_c = b1_in

        if use_cuda_precise:
            ops = torch.ops.c_b2_precise
            _d_edge = int(x.shape[1])
            ctx._sm120_w1_ok = bool(ctx.sm120_swiglu and (_d_edge % 32 == 0))
            ctx._sm120_w2_ok = bool(ctx.sm120_swiglu and (_d_edge % 64 == 0))
            dy_c = _ensure_contig_aligned16(dy)
            dh_scale = None
            p_store = p_f32
            dp_fp8 = dp_sf = dy_fp8 = dy_sf = None
            _b1_rms_fused = False
            if ctx.sm120_recompute != "none" and tf32_fwd_b1 and x_hat_bf16_in is not None and b1_in is not None:
                rops, rcnt, _ = _get_sm120_recompute_ops()
                if ctx.sm120_recompute == "tf32":
                    dh_f32, dp_f32, dp_bf16 = rops.w2b_tf32p_bk16_gate_b1(
                        dy_c, w2.contiguous(), x, w1.contiguous(), rstd, gamma, b1_in
                    )
                else:
                    # Edge-FFN B1 W1 stays TF32 when c_sm120_sfp16_rev_edge is disabled; switches to fused
                    # SFP16-TC + RMSNorm B1 + MXFP8 when c_sm120_sfp16_rev_edge=true (or E113_C_EDGE_B1_SFP16=1).
                    _get_rmsnorm_proj_ops()
                    w1_bf16_t = _PROJ_HELPERS[0](w1)
                    save_dh = (ctx.sm120_recompute != "bf16_dh")
                    ctx._mx_fused = bool((not save_dh) and (_d_edge % 128 == 0) and proj_rms and proj_bf16_u_gemm and _sm120_wgrad_on() and _sm120_mx_fused())
                    from kernels.c_sm120_gemm_silu import is_c_sm120_sfp16_rev_edge_enabled as _sfp16_re_on
                    _env_eb1 = os.environ.get("E113_C_EDGE_B1_SFP16", "")
                    _eb1_opt = (_env_eb1 == "1") if _env_eb1 else _sfp16_re_on()
                    _use_edge_b1_sfp16 = (
                        ctx._mx_fused
                        and aq_modes == (2, 2, 2)
                        and (w1.shape[0] % 64 == 0)
                        and (w1.shape[1] % 64 == 0)
                        and _eb1_opt
                    )
                    _use_edge_b1_sfp16_nomx = (
                        (not ctx._mx_fused)
                        and (_d_edge != 256)
                        and (not save_dh)
                        and aq_modes == (2, 2, 2)
                        and (w1.shape[0] % 64 == 0)
                        and (w1.shape[1] % 64 == 0)
                        and _eb1_opt
                    )
                    if _use_edge_b1_sfp16:
                        _load_mx_lib()
                        sops, scnt = _get_sm120_swiglu_ops()
                        dp_f16, dp_scale, dp_fp8, dp_sf = rops.w2b_bf16p_gate_b1_dp16_mxfp8(
                            dy_c, w2.contiguous(), x_hat_bf16_in, w1_bf16_t, b1_in
                        )
                        if proj_rms and w1.shape[1] == 256 and os.environ.get("E113_C_EDGE_RMS_FUSE", "1") != "0":
                            dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, xbar_bf16 = sops.sfp16_f16_nn_gemm_rms_res_b1_mxfp8(
                                dp_f16, dp_scale, _get_w1_f16(w1), x, gamma, rstd, dy_c
                            )
                            dx_hat_f32 = None
                            _b1_rms_fused = True
                        else:
                            dx_hat_f32 = sops.sfp16_f16_nn_gemm(dp_f16, dp_scale, _get_w1_f16(w1), -1)
                        del dp_f16, dp_scale
                        dp_f32 = None
                        dp_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                        dh_f32 = torch.empty(0, device=x.device, dtype=torch.float32)
                        rcnt["edge_b1_rec"] += 1
                        scnt["act_quant_hits"] += 1
                    elif _use_edge_b1_sfp16_nomx:
                        sops, scnt = _get_sm120_swiglu_ops()
                        dp_f16, dp_scale, dp_bf16 = rops.w2b_bf16p_gate_b1_dp16(
                            dy_c, w2.contiguous(), x_hat_bf16_in, w1_bf16_t, b1_in
                        )
                        dx_hat_f32 = sops.sfp16_f16_nn_gemm(dp_f16, dp_scale, _get_w1_f16(w1), -1)
                        del dp_f16, dp_scale
                        dp_f32 = None
                        dh_f32 = torch.empty(0, device=x.device, dtype=torch.float32)
                        rcnt["edge_b1_rec"] += 1
                        scnt["act_quant_hits"] += 1
                    elif ctx._mx_fused:
                        _load_mx_lib()
                        dp_f32, dp_fp8, dp_sf = rops.w2b_bf16p_gate_b1_mxfp8(
                            dy_c, w2.contiguous(), x_hat_bf16_in, w1_bf16_t, b1_in
                        )
                        dp_bf16 = dy_c.new_empty(1, dtype=torch.bfloat16)
                        dh_f32 = torch.empty(0, device=x.device, dtype=torch.float32)
                    else:
                        dh_opt, dp_f32, dp_bf16 = rops.w2b_bf16p_gate_b1(
                            dy_c, w2.contiguous(), x_hat_bf16_in, w1_bf16_t, b1_in, save_dh
                        )
                        dh_f32 = dh_opt if dh_opt is not None else torch.empty(0, device=x.device, dtype=torch.float32)
                if dp_f32 is not None:
                    rcnt["edge_b1_rec"] += 1
                    with _cublas_tf32_mode(tf32_fwd_b1):
                        dx_hat_f32 = torch.mm(dp_f32, w1)
            elif ctx._sm120_w2_ok and tf32_fwd_b1 and aq_modes[0] != 0:
                sops, scnt = _get_sm120_swiglu_ops()
                p_store = p_data
                if aq_modes == (2, 2, 2):
                    dh_f32, dh_scale, dp_f16, dp_scale, dp_bf16 = sops.tf32_w2b_gate_b1_q_dp16(
                        dy_c, w2.contiguous(), p_data, p_scale, -1
                    )
                    dx_hat_f32 = sops.sfp16_f16_nn_gemm(dp_f16, dp_scale, _get_w1_f16(w1), -1)
                    del dp_f16, dp_scale
                    dp_f32 = None
                    scnt["edge_w2b_b1"] += 1
                    scnt["act_quant_hits"] += 2
                else:
                    dh_f32, dh_scale, dp_f32, dp_bf16 = sops.tf32_w2b_gate_b1_q(
                        dy_c, w2.contiguous(), p_data, p_scale, aq_modes[0], aq_modes[1], -1
                    )
                    scnt["edge_w2b_b1"] += 1
                    scnt["act_quant_hits"] += 1
                    with _cublas_tf32_mode(tf32_fwd_b1):
                        dx_hat_f32 = torch.mm(dp_f32, w1)
            elif ctx._sm120_w1_ok and tf32_fwd_b1:
                sops, scnt = _get_sm120_swiglu_ops()
                dh_f32, dp_f32, dp_bf16 = sops.tf32_w2b_gate_b1(dy_c, w2.contiguous(), p_f32, -1)
                scnt["edge_w2b_b1"] += 1
                with _cublas_tf32_mode(tf32_fwd_b1):
                    dx_hat_f32 = torch.mm(dp_f32, w1)
            else:
                with _cublas_tf32_mode(tf32_fwd_b1):
                    dh_f32 = torch.mm(dy_c, w2)
                    dp_f32, dp_bf16 = ops.gate_b1_f32_save_dp_bf16(p_f32, dh_f32)
                    dx_hat_f32 = torch.mm(dp_f32, w1)
            del dp_f32
            if proj_rms:
                if not _b1_rms_fused:
                    if getattr(ctx, "_mx_fused", False):
                        if _d_edge == 256:
                            dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, xbar_bf16 = torch.ops.c_sm120_gemm_wgrad_fp8.rms_res_b1_proj_w256_mxfp8(
                                x, gamma, rstd, dx_hat_f32, dy_c, True
                            )
                        else:
                            dx_f32, alpha_f32, dy_bf16, dy_fp8, dy_sf, xbar_bf16 = ops.rms_res_b1_proj_mxfp8_gen(
                                x, gamma, rstd, dx_hat_f32, dy_c, True
                            )
                    else:
                        if _d_edge == 256:
                            pops = _get_rmsnorm_proj_ops()
                            dx_f32, alpha_f32, dy_bf16, xbar_bf16 = pops.rms_res_b1_proj_bf16(
                                x, gamma, rstd, dx_hat_f32, dy_c, True
                            )
                        else:
                            dx_f32, alpha_f32, dy_bf16, xbar_bf16 = ops.rms_res_b1_proj_bf16_gen(
                                x, gamma, rstd, dx_hat_f32, dy_c, True
                            )
                del dx_hat_f32
                ctx._p_scale = p_scale
                ctx._dh_scale = dh_scale
                ctx.save_for_backward(
                    x, gamma, w1, w2, rstd, alpha_f32,
                    dy_bf16, dh_f32, dp_bf16, xbar_bf16, p_store,
                    dp_fp8, dp_sf, dy_fp8, dy_sf,
                )
            else:
                dx_f32, cross_f32, dy_bf16 = ops.rms_res_b1_f32_save_dy_bf16(
                    x, gamma, rstd, dx_hat_f32, dy_c
                )
                ctx._p_scale = p_scale
                ctx._dh_scale = dh_scale
                ctx.save_for_backward(
                    x, gamma, w1, w2, rstd, cross_f32,
                    dy_bf16, dh_f32, dp_bf16, dx_hat_f32, p_store,
                    None, None, None, None,
                )
            EDGE_PRECISE_OP_COUNTS["b1"] += 1
            return dx_f32

        with _cublas_tf32_mode(bool(tf32_fwd_b1)):
            dh = torch.mm(dy, w2)
            dp = _gate_b1_py(p_f32, dh)
            dx_hat = torch.mm(dp, w1)
            dx, cross = _rms_b1_py(x, gamma, rstd, dx_hat, dy)
        ctx.save_for_backward(x, gamma, w1, w2, rstd, cross, dy, dh, dp, dx_hat, p_f32)
        return dx

    @staticmethod
    def backward(ctx, u_x: torch.Tensor):
        if u_x is None:
            return (None,) * 24
        needs_dy, needs_x, needs_gamma, needs_w1, needs_w2, needs_p = ctx.needs_input_grad[:6]

        if ctx.use_cuda_precise:
            ops = torch.ops.c_b2_precise
            (
                x, gamma, w1, w2, rstd, scalar_s,
                dy_bf16, dh_f32, dp_bf16, dx_or_xbar, p_f32,
                dp_fp8, dp_sf, dy_fp8, dy_sf,
            ) = ctx.saved_tensors
            u_x_c = _ensure_contig_aligned16(u_x)

            _edge_sched = _sm120_wgrad_on() and _sm_sched_on("edge")
            _defer_b1 = _sm_sched_defer_b1()
            _st_b1 = ctx.wgrad_stash if needs_p else None
            _h_w1_b1 = None
            _h_w2_b1 = None

            # 1-3. RMSNorm B2 + w_in B1-backward + SwiGLU gate B2
            _d_edge = int(x.shape[1])
            if ctx.proj_rms:
                pops = _get_rmsnorm_proj_ops()
                get_wt, bf16_mm_f32 = _PROJ_HELPERS
                if ctx.proj_bf16_u_gemm:
                    mx_on = getattr(ctx, "_mx_fused", False)
                    if mx_on:
                        if _d_edge == 256:
                            u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, d_gamma_rms2 = torch.ops.c_sm120_gemm_wgrad_fp8.rms_b2_proj_w256_mxfp8(
                                x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c, ctx.eps, True, True
                            )
                        else:
                            u_xhat_bf16, u_xhat_fp8, u_xhat_sf, d_x_rms2, d_gamma_rms2 = ops.rms_b2_proj_mxfp8_gen(
                                x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c, ctx.eps, True, True
                            )
                        u_xhat_w = (u_xhat_fp8, u_xhat_sf)
                        dp_w = (dp_fp8, dp_sf)
                    else:
                        if _d_edge == 256:
                            u_xhat_bf16, d_x_rms2, d_gamma_rms2 = pops.rms_b2_proj_bf16_only(
                                x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c, ctx.eps, True, True
                            )
                        else:
                            _, u_xhat_bf16, d_x_rms2, d_gamma_rms2 = ops.rms_b2_proj_bf16_gen(
                                x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c, ctx.eps, True, True, False
                            )
                        u_xhat_w = u_xhat_bf16
                        dp_w = dp_bf16
                    w1_bf16_t = get_wt(w1)  # [256, 1024] contiguous -> SM120 NN fast path
                    if needs_w1:
                        if _edge_sched:
                            dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                                _st_b1, "w1", dp_w, u_xhat_w, site="edge", defer_if_stashed=_defer_b1, param=w1)
                        elif getattr(ctx, "_mx_fused", False) or _sm120_wgrad_on():
                            dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dp_w, u_xhat_w, param=w1)
                        else:
                            dW1_b1 = bf16_mm_f32(dp_bf16, u_xhat_bf16, True, False)
                    else:
                        dW1_b1 = None
                    del u_xhat_w, dp_w
                    d_p_b1_scale = None
                    if ctx.proj_bf16_up and ctx.sm120_recompute != "none":
                        rops, rcnt, get_w_nn = _get_sm120_recompute_ops()
                        if ctx.sm120_recompute == "bf16_dh" and ctx.aq_modes == (2, 2, 2) and ctx.sm120_swiglu:
                            w2_bf16 = get_w_nn(w2)
                            if mx_on:
                                u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f32, d_p_b1_scale = rops.bf16_w1_dual_dh_gate_b2_q2_mxfp8(
                                    u_xhat_bf16, ctx._x_hat_bf16, w1_bf16_t, dy_bf16, w2_bf16, ctx._b1_c
                                )
                                u_h_bf16 = (u_h_fp8, u_h_sf)
                            else:
                                u_h_f32, u_h_bf16, d_p_b1_f32, d_p_b1_scale = rops.bf16_w1_dual_dh_gate_b2_q2(
                                    u_xhat_bf16, ctx._x_hat_bf16, w1_bf16_t, dy_bf16, w2_bf16, ctx._b1_c
                                )
                            _, scnt = _get_sm120_swiglu_ops()
                            scnt["act_quant_hits"] += 1
                        elif ctx.sm120_recompute == "bf16_dh":
                            w2_bf16 = get_w_nn(w2)
                            if mx_on:
                                u_h_f32, u_h_fp8, u_h_sf, d_p_b1_f32 = rops.bf16_w1_dual_dh_gate_b2_mxfp8(
                                    u_xhat_bf16, ctx._x_hat_bf16, w1_bf16_t, dy_bf16, w2_bf16, ctx._b1_c
                                )
                                u_h_bf16 = (u_h_fp8, u_h_sf)
                            else:
                                u_h_f32, u_h_bf16, d_p_b1_f32 = rops.bf16_w1_dual_dh_gate_b2(
                                    u_xhat_bf16, ctx._x_hat_bf16, w1_bf16_t, dy_bf16, w2_bf16, ctx._b1_c
                                )
                        elif ctx.sm120_recompute == "bf16":
                            u_h_f32, u_h_bf16, d_p_b1_f32 = rops.bf16_w1_dual_gate_b2(
                                u_xhat_bf16, ctx._x_hat_bf16, w1_bf16_t, ctx._b1_c, dh_f32, 1
                            )
                        else:  # tf32 exact
                            u_h_f32, u_h_bf16, d_p_b1_f32 = rops.tf32_bf16_w1_dual_gate_b2_bk16(
                                u_xhat_bf16, x, w1.contiguous(), rstd, gamma, ctx._b1_c, dh_f32
                            )
                        rcnt["edge_b2b1_dual"] += 1
                    elif ctx.proj_bf16_up and ctx._sm120_w2_ok and ctx.aq_modes[0] != 0:
                        sops, scnt = _get_sm120_swiglu_ops()
                        u_h_f32, u_h_bf16, d_p_b1_f32, d_p_b1_scale = sops.bf16_w1_gate_b2_q(
                            u_xhat_bf16, w1_bf16_t, p_f32, ctx._p_scale, dh_f32, ctx._dh_scale,
                            ctx.aq_modes[0], ctx.aq_modes[1], ctx.aq_modes[2], -1
                        )
                        scnt["edge_bf16_gb2"] += 1
                        scnt["act_quant_hits"] += 1
                        del u_xhat_bf16
                    elif ctx.proj_bf16_up and ctx._sm120_w2_ok:
                        sops, scnt = _get_sm120_swiglu_ops()
                        u_h_f32, u_h_bf16, d_p_b1_f32 = sops.bf16_w1_gate_b2(
                            u_xhat_bf16, w1_bf16_t, p_f32, dh_f32, -1
                        )
                        scnt["edge_bf16_gb2"] += 1
                        del u_xhat_bf16
                    elif ctx.proj_bf16_up:
                        u_p_bf16 = torch.mm(u_xhat_bf16, w1_bf16_t)
                        del u_xhat_bf16
                        if _d_edge == 256:
                            u_h_f32, u_h_bf16, d_p_b1_f32 = pops.gate_b2_bf16_up_dual(p_f32, dh_f32, u_p_bf16)
                        else:
                            u_h_f32, u_h_bf16, d_p_b1_f32 = ops.gate_b2_bf16_up_dual_gen(p_f32, dh_f32, u_p_bf16)
                        del u_p_bf16
                    else:
                        u_p_f32 = bf16_mm_f32(u_xhat_bf16, w1_bf16_t, False, False)
                        del u_xhat_bf16
                        u_h_f32, u_h_bf16, d_p_b1_f32 = ops.gate_b2_f32_dual(p_f32, dh_f32, u_p_f32)
                        del u_p_f32
                else:
                    if _d_edge == 256:
                        u_xhat_f32, u_xhat_bf16, d_x_rms2, d_gamma_rms2 = pops.rms_b2_proj_bf16(
                            x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c, ctx.eps, True, False, True
                        )
                    else:
                        u_xhat_f32, u_xhat_bf16, d_x_rms2, d_gamma_rms2 = ops.rms_b2_proj_bf16_gen(
                            x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c, ctx.eps, True, False, True
                        )
                    if ctx.dgrad_tf32:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            u_p_f32 = torch.mm(u_xhat_f32, w1.t())
                    else:
                        u_p_f32 = ops.gemm_3xtf32_f32(u_xhat_f32, w1, True)
                    del u_xhat_f32
                    if needs_w1:
                        if _edge_sched:
                            dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                                _st_b1, "w1", dp_bf16, u_xhat_bf16, site="edge", defer_if_stashed=_defer_b1, param=w1)
                        elif _sm120_wgrad_on():
                            dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dp_bf16, u_xhat_bf16, param=w1)
                        else:
                            dW1_b1 = ops.bf16_wgrad_f32(dp_bf16, u_xhat_bf16, True, False)
                    else:
                        dW1_b1 = None
                    del u_xhat_bf16
                    u_h_f32, u_h_bf16, d_p_b1_f32 = ops.gate_b2_f32_dual(p_f32, dh_f32, u_p_f32)
                    del u_p_f32
            else:
                # Exact FP32 RMSNorm B2 -> u_xhat_f32, u_xhat_bf16 (L2-hot), d_x_rms2 (streaming), d_gamma_rms2
                u_xhat_f32, u_xhat_bf16, d_x_rms2, d_gamma_rms2 = ops.rms_b2_f32_dual(
                    x, gamma, rstd, scalar_s, dx_or_xbar, u_x_c
                )
                if ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        u_p_f32 = torch.mm(u_xhat_f32, w1.t())
                else:
                    u_p_f32 = ops.gemm_3xtf32_f32(u_xhat_f32, w1, True)
                del u_xhat_f32
                if needs_w1:
                    if _edge_sched:
                        dW1_b1, _h_w1_b1 = _sm_sched_stash_wgrad(
                            _st_b1, "w1", dp_bf16, u_xhat_bf16, site="edge", defer_if_stashed=_defer_b1, param=w1)
                    elif _sm120_wgrad_on():
                        dW1_b1 = _sm120_stash_wgrad(_st_b1, "w1", dp_bf16, u_xhat_bf16, param=w1)
                    else:
                        dW1_b1 = ops.bf16_wgrad_f32(dp_bf16, u_xhat_bf16, True, False)
                else:
                    dW1_b1 = None
                del u_xhat_bf16
                u_h_f32, u_h_bf16, d_p_b1_f32 = ops.gate_b2_f32_dual(p_f32, dh_f32, u_p_f32)
                del u_p_f32

            # 4. w_out B1-backward: launch dW2_b1 async BEFORE d_dy = u_h @ w2^T + u_x when overlapping!
            dy_w = (dy_fp8, dy_sf) if getattr(ctx, "_mx_fused", False) else dy_bf16
            if needs_w2 and _edge_sched and (needs_dy or (_defer_b1 and _st_b1 is not None)):
                dW2_b1, _h_w2_b1 = _sm_sched_stash_wgrad(
                    _st_b1, "w2", dy_w, u_h_bf16, site="edge", defer_if_stashed=_defer_b1, param=w2)
                del u_h_bf16, dy_w
                _w2_b1_done = True
            else:
                _w2_b1_done = False

            if needs_dy:
                if ctx.dgrad_tf32 and ctx._sm120_w2_ok and ctx.tf32_fwd_b1:
                    sops, scnt = _get_sm120_swiglu_ops()
                    d_dy = sops.tf32_w2_bias_res(u_h_f32, w2.contiguous(), None, u_x_c, -1)
                    scnt["edge_w2_b2"] += 1
                elif ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        d_dy = torch.addmm(u_x_c, u_h_f32, w2.t())
                else:
                    d_dy = ops.gemm_3xtf32_add_f32(u_h_f32, w2, u_x_c, True)
            else:
                d_dy = None
            del u_h_f32
            if not _w2_b1_done:
                if needs_w2:
                    if getattr(ctx, "_mx_fused", False) or _sm120_wgrad_on():
                        dW2_b1 = _sm120_stash_wgrad(_st_b1, "w2", dy_w, u_h_bf16, param=w2)
                    elif ctx.proj_rms and ctx.proj_bf16_u_gemm:
                        dW2_b1 = _PROJ_HELPERS[1](dy_bf16, u_h_bf16, True, False)
                    else:
                        dW2_b1 = ops.bf16_wgrad_f32(dy_bf16, u_h_bf16, True, False)
                else:
                    dW2_b1 = None
                del u_h_bf16, dy_w

            if _h_w1_b1 is not None:
                _sm_sched_join_stash(_st_b1, "w1", _h_w1_b1)
            if _h_w2_b1 is not None:
                _sm_sched_join_stash(_st_b1, "w2", _h_w2_b1)

            EDGE_PRECISE_OP_COUNTS["b2_b1"] += 1
            if ctx.sm120_recompute != "none" and ctx.rec_stash is not None:
                if needs_p:
                    _stash_b1_act(ctx.rec_stash, "d_p_b1", id(ctx), d_p_b1_f32, d_p_b1_scale)
                    p_grad_ret = torch.zeros(1, device=u_x_c.device, dtype=torch.float32)
                else:
                    p_grad_ret = None
            elif ctx.aq_modes[0] != 0:
                if needs_p and ctx.act_stash is not None:
                    _stash_b1_act(ctx.act_stash, "d_p_b1", id(ctx), d_p_b1_f32, d_p_b1_scale)
                    p_grad_ret = u_x_c.new_zeros(1)
                else:
                    p_grad_ret = None
            else:
                p_grad_ret = d_p_b1_f32 if needs_p else None
            _dx_stash = ctx.rec_stash if (ctx.sm120_recompute != "none" and ctx.rec_stash is not None) else ctx.act_stash
            from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key as _wg_skey
            if (
                needs_x
                and needs_p
                and _dx_stash is not None
                and d_x_rms2 is not None
                and d_x_rms2.is_cuda
                and d_x_rms2.dtype == torch.float32
                and d_x_rms2.is_contiguous()
                and not torch.is_grad_enabled()
                and _wg_skey("dx_b1") not in _dx_stash
            ):
                _stash_b1_act(_dx_stash, "dx_b1", id(ctx), d_x_rms2, None)
                dx_ret = None
            else:
                dx_ret = d_x_rms2 if needs_x else None
            return (
                d_dy,
                dx_ret,
                d_gamma_rms2 if needs_gamma else None,
                dW1_b1,
                dW2_b1,
                p_grad_ret,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        x, gamma, w1, w2, rstd, cross, dy, dh, dp, dx_hat, p_f32 = ctx.saved_tensors
        with _cublas_tf32_mode(bool(ctx.dgrad_tf32)):
            u_xhat, d_x_rms2, d_gamma_rms2 = _rms_b2_py(x, gamma, rstd, cross, dx_hat, u_x)
            u_p = torch.mm(u_xhat, w1.t())
            dW1_b1 = torch.mm(dp.t(), u_xhat) if needs_w1 else None
            u_h, d_p_b1 = _gate_b2_py(p_f32, dh, u_p)
            d_dy = (torch.mm(u_h, w2.t()) + u_x) if needs_dy else None
            dW2_b1 = torch.mm(dy.t(), u_h) if needs_w2 else None
        return (
            d_dy,
            d_x_rms2 if needs_x else None,
            d_gamma_rms2 if needs_gamma else None,
            dW1_b1,
            dW2_b1,
            d_p_b1 if needs_p else None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


class _EdgeFFNCPreciseFwdNode(torch.autograd.Function):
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
        tf32_fwd_b1: bool,
        dgrad_tf32: bool = False,
        proj_rms: bool = False,
        proj_bf16_u_gemm: bool = False,
        proj_bf16_up: bool = False,
        sm120_swiglu: bool = False,
        sm120_recompute: str = "none",
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        ctx._act_stash = {}
        ctx._rec_stash = {}
        ctx._b2_param = b2
        _d_edge = int(x.shape[1]) if x.ndim == 2 else 0
        _dev = x.device
        use_cuda_precise = (
            x.is_cuda
            and gamma.is_cuda and gamma.device == _dev
            and w1.is_cuda and w1.device == _dev
            and b1.is_cuda and b1.device == _dev
            and w2.is_cuda and w2.device == _dev
            and b2.is_cuda and b2.device == _dev
            and x.dtype == torch.float32
            and gamma.dtype == torch.float32
            and w1.dtype == torch.float32
            and b1.dtype == torch.float32
            and w2.dtype == torch.float32
            and b2.dtype == torch.float32
            and x.ndim == 2
            and 16 <= _d_edge <= 4096
            and (_d_edge % 16 == 0)
            and (bool(dgrad_tf32) or (_d_edge % 128 == 0))
            and gamma.shape == (_d_edge,)
            and w1.shape == (4 * _d_edge, _d_edge)
            and b1.shape == (4 * _d_edge,)
            and w2.shape == (_d_edge, 2 * _d_edge)
            and b2.shape == (_d_edge,)
        )
        ctx.use_cuda_precise = use_cuda_precise
        ctx.tf32_fwd_b1 = tf32_fwd_b1
        ctx.dgrad_tf32 = bool(dgrad_tf32)
        ctx.proj_rms = bool(proj_rms)
        ctx.proj_bf16_u_gemm = bool(proj_bf16_u_gemm)
        ctx.proj_bf16_up = bool(proj_bf16_up)
        ctx.sm120_swiglu = bool(sm120_swiglu)
        ctx._sm120_w1_ok = bool(sm120_swiglu and (_d_edge % 32 == 0))
        ctx._sm120_w2_ok = bool(sm120_swiglu and (_d_edge % 64 == 0))
        ctx.sm120_recompute = str(sm120_recompute or "none")
        _rec_width_ok = (_d_edge % 32 == 0) if ctx.sm120_recompute in ("bf16_dh", "tf32") else (_d_edge % 64 == 0)
        ctx.rec_on = (
            use_cuda_precise
            and _rec_width_ok
            and bool(tf32_fwd_b1)
            and bool(dgrad_tf32)
            and bool(proj_bf16_up)
            and ctx.sm120_recompute in ("tf32", "bf16", "bf16_dh")
        )
        ctx.eps = eps

        if use_cuda_precise:
            ops = torch.ops.c_b2_precise
            x_c = _ensure_contig_aligned16(x)
            gamma_c = _ensure_contig_aligned16(gamma)
            w1_c = _ensure_contig_aligned16(w1)
            b1_c = _ensure_contig_aligned16(b1)
            w2_c = _ensure_contig_aligned16(w2)
            b2_c = _ensure_contig_aligned16(b2)

            x_hat_fp8 = x_hat_sf = h_fp8 = h_sf = None
            ctx._mx_fused = bool(ctx.rec_on and ctx.sm120_recompute == "bf16_dh" and (_d_edge % 128 == 0) and ctx.proj_rms and ctx.proj_bf16_u_gemm and _sm120_wgrad_on() and _sm120_mx_fused())
            if ctx._mx_fused:
                _load_mx_lib()
                if _d_edge == 256:
                    x_hat_f32, x_hat_bf16, x_hat_fp8, x_hat_sf, rstd = torch.ops.c_sm120_gemm_wgrad_fp8.rms_fwd_w256_mxfp8(x_c, gamma_c, eps)
                else:
                    x_hat_f32, x_hat_bf16, x_hat_fp8, x_hat_sf, rstd = ops.rms_fwd_mxfp8_gen(x_c, gamma_c, eps)
            else:
                x_hat_f32, x_hat_bf16, rstd = ops.rms_norm_fwd_f32_and_bf16(x_c, gamma_c, eps)
            aq_modes = _sm120_aq_modes() if (ctx._sm120_w2_ok and tf32_fwd_b1 and ctx.proj_rms and ctx.proj_bf16_u_gemm and ctx.proj_bf16_up and ctx.dgrad_tf32) else (0, 0, 0)
            ctx.aq_modes = aq_modes
            p_scale = None
            if ctx.rec_on:
                rops, rcnt, _ = _get_sm120_recompute_ops()
                if ctx._mx_fused:
                    h_f32, h_fp8, h_sf = rops.tf32_w1_swiglu_fwd_nop_mxfp8(x_hat_f32, w1_c, b1_c)
                    h_bf16 = x_c.new_empty(1, dtype=torch.bfloat16)
                else:
                    h_f32, h_bf16 = rops.tf32_w1_swiglu_fwd_nop(x_hat_f32, w1_c, b1_c, 2)
                rcnt["edge_fwd_nop"] += 1
                del x_hat_f32
                if (_d_edge % 64 == 0):
                    sops, scnt = _get_sm120_swiglu_ops()
                    y = sops.tf32_w2_bias_res(h_f32, w2_c, b2_c, x_c, -1)
                    scnt["edge_w2_fwd"] += 1
                else:
                    with _cublas_tf32_mode(tf32_fwd_b1):
                        y = torch.mm(h_f32, w2_c.t())
                    ops.add_bias_residual_w256_inplace(y, b2_c, x_c)
                del h_f32
                p_f32 = torch.empty(1, device=x_c.device, dtype=torch.float32)  # 4-byte token (saves 96.2 MB!)
                ctx._b1_c = b1_c
                p_anchor = p_f32
            elif aq_modes[0] != 0:
                sops, scnt = _get_sm120_swiglu_ops()
                p_f32, p_scale, h_f32, h_bf16 = sops.tf32_w1_swiglu_fwd_q(x_hat_f32, w1_c, b1_c, aq_modes[0], -1)
                scnt["edge_w1_fwd"] += 1
                scnt["act_quant_hits"] += 1
                del x_hat_f32
                y = sops.tf32_w2_bias_res(h_f32, w2_c, b2_c, x_c, -1)
                scnt["edge_w2_fwd"] += 1
                del h_f32
                p_anchor = x_c.new_empty(1)
            elif ctx._sm120_w1_ok and tf32_fwd_b1:
                sops, scnt = _get_sm120_swiglu_ops()
                p_f32, h_f32, h_bf16 = sops.tf32_w1_swiglu_fwd(x_hat_f32, w1_c, b1_c, -1)
                scnt["edge_w1_fwd"] += 1
                del x_hat_f32
                if ctx._sm120_w2_ok:
                    y = sops.tf32_w2_bias_res(h_f32, w2_c, b2_c, x_c, -1)
                    scnt["edge_w2_fwd"] += 1
                else:
                    with _cublas_tf32_mode(tf32_fwd_b1):
                        y = torch.mm(h_f32, w2_c.t())
                    ops.add_bias_residual_w256_inplace(y, b2_c, x_c)
                del h_f32
                p_anchor = p_f32
            else:
                with _cublas_tf32_mode(tf32_fwd_b1):
                    p_f32 = torch.addmm(b1_c, x_hat_f32, w1_c.t())
                    del x_hat_f32
                    h_f32, h_bf16 = ops.gate_fwd_f32_and_h_bf16(p_f32)
                    y = torch.mm(h_f32, w2_c.t())
                    del h_f32
                ops.add_bias_residual_w256_inplace(y, b2_c, x_c)
                p_anchor = p_f32

            ctx._p_scale = p_scale
            ctx.save_for_backward(
                x_c, gamma_c, w1_c, w2_c, rstd, x_hat_bf16, h_bf16, p_f32, p_anchor,
                x_hat_fp8, x_hat_sf, h_fp8, h_sf,
            )
            EDGE_PRECISE_OP_COUNTS["fwd"] += 1
            return y, p_anchor

        with _cublas_tf32_mode(bool(tf32_fwd_b1)):
            x_hat, rstd = _rms_fwd_py(x, gamma, eps)
            p = F.linear(x_hat, w1, b1)
            h = _gate_fwd_py(p)
            y = x + F.linear(h, w2, b2)
        p_tok = p.view_as(p)
        ctx.save_for_backward(x, gamma, w1, w2, rstd, x_hat, h, p_tok, p_tok, None, None, None, None)
        return y, p_tok

    @staticmethod
    def backward(ctx, dy: torch.Tensor, d_p_b1: torch.Tensor):
        if dy is None and d_p_b1 is None:
            return (None,) * 14
        x, gamma, w1, w2, rstd, x_hat_s, h_s, p_tok, p_anchor, x_hat_fp8, x_hat_sf, h_fp8, h_sf = ctx.saved_tensors
        needs_x, needs_gamma, needs_w1, needs_b1, needs_w2, needs_b2 = ctx.needs_input_grad[:6]

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy is None:
                return (None,) * 14
            stash = ctx._wgrad_stash if (ctx.use_cuda_precise and (getattr(ctx, "_mx_fused", False) or _sm120_wgrad_on())) else None
            aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
            act_stash = ctx._act_stash if ((not ctx.rec_on) and aq_modes[0] != 0) else None
            rec_stash = ctx._rec_stash if ctx.rec_on else None
            dy_b1 = _ensure_contig_aligned16(dy) if (dy.is_cuda and dy.dtype == torch.float32) else dy
            dx = _EdgeFFNCPreciseB1Node.apply(
                dy_b1, x, gamma, w1, w2,
                p_anchor if (ctx.rec_on or aq_modes[0] != 0) else p_tok,
                rstd, ctx.tf32_fwd_b1, ctx.use_cuda_precise, ctx.dgrad_tf32,
                ctx.eps, ctx.proj_rms, ctx.proj_bf16_u_gemm, ctx.proj_bf16_up,
                stash, ctx.sm120_swiglu,
                p_tok if ((not ctx.rec_on) and aq_modes[0] != 0) else None,
                getattr(ctx, "_p_scale", None) if (not ctx.rec_on) else None,
                act_stash, aq_modes,
                ctx.sm120_recompute if ctx.rec_on else "none",
                x_hat_s if ctx.rec_on else None,
                getattr(ctx, "_b1_c", None) if ctx.rec_on else None,
                rec_stash,
            )
            return (dx if needs_x else None, None, None, None, None, None, None, None, None, None, None, None, None, None)

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_precise:
            ops = torch.ops.c_b2_precise
            x_hat_bf16, h_bf16, p_f32 = x_hat_s, h_s, p_tok
            _d_p_b1_arrived = (d_p_b1 is not None)
            d_p_b1_rec_scale = None
            if ctx.rec_on:
                rec_stash = getattr(ctx, "_rec_stash", None)
                _aq_rec = getattr(ctx, "aq_modes", (0, 0, 0))
                d_p_b1, d_p_b1_rec_scale = _pop_b1_act(
                    rec_stash, "d_p_b1", d_p_b1, want_sfp16=(_aq_rec[2] == 2)
                )

            _edge_sched = _sm120_wgrad_on() and _sm_sched_on("edge")
            _h_w2_fwd = None
            _h_w1_fwd = None
            mx_on = getattr(ctx, "_mx_fused", False)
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
                        _gb2 = _pop_b1(_b2p)
                    if _gb2 is not None:
                        try:
                            if x.shape[1] == 256:
                                dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8_beta1(dy_c, _gb2)
                            else:
                                dy_fp8, dy_sf, db2 = ops.cast_dy_colsum_mxfp8_beta1_gen(dy_c, _gb2)
                        except BaseException:
                            _rest_b1(_b2p, _gb2)
                            raise
                    else:
                        if x.shape[1] == 256:
                            dy_fp8, dy_sf, db2 = torch.ops.c_sm120_gemm_wgrad_fp8.cast_dy_colsum_w256_mxfp8(dy_c)
                        else:
                            dy_fp8, dy_sf, db2 = ops.cast_dy_colsum_mxfp8_gen(dy_c)
                    dy_bf16 = (dy_fp8, dy_sf)
                    h_w = (h_fp8, h_sf)
                else:
                    dy_bf16, db2 = ops.cast_dy_colsum_db2(dy_c)
                    h_w = h_bf16
                stash = getattr(ctx, "_wgrad_stash", None) if _d_p_b1_arrived else None
                _has_stash = bool(stash)
                if needs_w2:
                    if _edge_sched:
                        dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", dy_bf16, h_w, site="edge", param=w2)
                    elif mx_on or _sm120_wgrad_on() or _has_stash:
                        dW2_fwd = _sm120_finish_wgrad(stash, "w2", dy_bf16, h_w, param=w2)
                    else:
                        dW2_fwd = _PROJ_HELPERS[1](dy_bf16, h_bf16, True, False) if (ctx.proj_rms and ctx.proj_bf16_u_gemm and _PROJ_HELPERS is not None) else ops.bf16_wgrad_f32(dy_bf16, h_bf16, True, False)
                else:
                    dW2_fwd = None
                del dy_bf16
                aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
                dp_total_f16 = dp_total_scale = None
                if ctx.rec_on:
                    rops, rcnt, _ = _get_sm120_recompute_ops()
                    if ctx.sm120_recompute == "tf32":
                        prior_c = _ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None
                        dp_total_f32, dp_total_bf16, db1 = rops.w2b_tf32p_bk16_gate_bwd_accum(
                            dy_c, w2.contiguous(), x, w1.contiguous(), rstd, gamma, ctx._b1_c, prior_c
                        )
                    elif ctx.sm120_recompute == "bf16_dh" and aq_modes == (2, 2, 2) and ctx.dgrad_tf32 and ctx.sm120_swiglu and ctx.tf32_fwd_b1:
                        _get_rmsnorm_proj_ops()
                        w1_bf16_t = _PROJ_HELPERS[0](w1)
                        prior_c = d_p_b1.contiguous() if (d_p_b1 is not None and d_p_b1.dtype == torch.float16) else (_ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None)
                        if mx_on:
                            dp_total_f16, dp_total_scale, dp_total_fp8, dp_total_sf, db1 = rops.w2b_bf16p_gate_bwd_accum_q2_dp16_mxfp8(
                                dy_c, w2.contiguous(), x_hat_bf16, w1_bf16_t, ctx._b1_c, prior_c, d_p_b1_rec_scale
                            )
                            dp_total_bf16 = (dp_total_fp8, dp_total_sf)
                        else:
                            dp_total_f16, dp_total_scale, dp_total_bf16, db1 = rops.w2b_bf16p_gate_bwd_accum_q2_dp16(
                                dy_c, w2.contiguous(), x_hat_bf16, w1_bf16_t, ctx._b1_c, prior_c, d_p_b1_rec_scale
                            )
                        dp_total_f32 = None
                        _, scnt = _get_sm120_swiglu_ops()
                        scnt["act_quant_hits"] += 1
                    else:
                        prior_c = _ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None
                        _get_rmsnorm_proj_ops()
                        w1_bf16_t = _PROJ_HELPERS[0](w1)
                        if mx_on:
                            dp_total_f32, dp_total_fp8, dp_total_sf, db1 = rops.w2b_bf16p_gate_bwd_accum_mxfp8(
                                dy_c, w2.contiguous(), x_hat_bf16, w1_bf16_t, ctx._b1_c, prior_c
                            )
                            dp_total_bf16 = (dp_total_fp8, dp_total_sf)
                        else:
                            dp_total_f32, dp_total_bf16, db1 = rops.w2b_bf16p_gate_bwd_accum(
                                dy_c, w2.contiguous(), x_hat_bf16, w1_bf16_t, ctx._b1_c, prior_c
                            )
                    rcnt["edge_b2fwd_rec"] += 1
                elif aq_modes[0] != 0:
                    act_stash = getattr(ctx, "_act_stash", None)
                    prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
                    sops, scnt = _get_sm120_swiglu_ops()
                    if aq_modes == (2, 2, 2) and ctx.dgrad_tf32 and ctx.sm120_swiglu and ctx.tf32_fwd_b1:
                        dp_total_f16, dp_total_scale, dp_total_bf16, db1 = sops.tf32_w2b_gate_bwd_accum_q_dp16(
                            dy_c, w2.contiguous(), p_f32, getattr(ctx, "_p_scale", None),
                            prior_data, prior_scale, -1
                        )
                        dp_total_f32 = None
                        scnt["edge_w2b_acc"] += 1
                        scnt["act_quant_hits"] += 1
                    else:
                        dp_total_f32, dp_total_bf16, db1 = sops.tf32_w2b_gate_bwd_accum_q(
                            dy_c, w2.contiguous(), p_f32, getattr(ctx, "_p_scale", None),
                            prior_data, prior_scale, aq_modes[0], aq_modes[2], -1
                        )
                        scnt["edge_w2b_acc"] += 1
                        scnt["act_quant_hits"] += 1
                elif ctx.dgrad_tf32 and ctx._sm120_w1_ok and ctx.tf32_fwd_b1:
                    prior_c = _ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None
                    sops, scnt = _get_sm120_swiglu_ops()
                    dp_total_f32, dp_total_bf16, db1 = sops.tf32_w2b_gate_bwd_accum(
                        dy_c, w2.contiguous(), p_f32, prior_c, -1
                    )
                    scnt["edge_w2b_acc"] += 1
                else:
                    prior_c = _ensure_contig_aligned16(d_p_b1) if d_p_b1 is not None else None
                    if ctx.dgrad_tf32:
                        with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            dh_b2_f32 = torch.mm(dy_c, w2)
                    else:
                        dh_b2_f32 = ops.gemm_3xtf32_f32(dy_c, w2, False)
                    dp_total_f32, dp_total_bf16, db1 = ops.gate_bwd_accum_f32_dual_db1(p_f32, dh_b2_f32, prior_c)
                    del dh_b2_f32
            else:
                dp_total_f16 = dp_total_scale = None
                stash = getattr(ctx, "_wgrad_stash", None) if _d_p_b1_arrived else None
                _has_stash = bool(stash)
                dy_c = None
                if needs_w2 and (mx_on or _sm120_wgrad_on() or _has_stash):
                    dW2_fwd, _h_w2_fwd = _sm_sched_finish_wgrad(stash, "w2", None, None, site="edge", param=w2)
                else:
                    dW2_fwd = None
                db2 = None
                aq_modes = getattr(ctx, "aq_modes", (0, 0, 0))
                if ctx.rec_on and d_p_b1 is not None and d_p_b1.dtype == torch.float16 and d_p_b1_rec_scale is not None:
                    sops, _ = _get_sm120_swiglu_ops()
                    dp_total_f32, dp_total_bf16, db1 = sops.dequant_sfp16_colsum_bf16(d_p_b1, d_p_b1_rec_scale)
                elif (not ctx.rec_on) and aq_modes[0] != 0:
                    act_stash = getattr(ctx, "_act_stash", None)
                    prior_data, prior_scale = _pop_b1_act(act_stash, "d_p_b1", d_p_b1, want_sfp16=(aq_modes[2] == 2))
                    if aq_modes[2] == 2:
                        sops, _ = _get_sm120_swiglu_ops()
                        dp_total_f32, dp_total_bf16, db1 = sops.dequant_sfp16_colsum_bf16(prior_data, prior_scale)
                    else:
                        dp_total_f32 = _ensure_contig_aligned16(prior_data)
                        dp_total_bf16, db1 = ops.col_sum_f32_cast_bf16_w1024(dp_total_f32)
                else:
                    dp_total_f32 = _ensure_contig_aligned16(d_p_b1)
                    dp_total_bf16, db1 = ops.col_sum_f32_cast_bf16_w1024(dp_total_f32)

            # Launch dW1_fwd async BEFORE dx_hat_b2 + rms_res_bwd_f32 so it overlaps BOTH!
            x_hat_w = (x_hat_fp8, x_hat_sf) if mx_on else x_hat_bf16
            if needs_w1 and _edge_sched and (needs_x or needs_gamma):
                dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, x_hat_w, site="edge", param=w1)
                del dp_total_bf16, x_hat_w
                _w1_fwd_done = True
            else:
                _w1_fwd_done = False

            _dx_stash = getattr(ctx, "_rec_stash", None) if ctx.rec_on else getattr(ctx, "_act_stash", None)
            dx_b1_prior, _ = (
                _pop_b1_act(_dx_stash, "dx_b1", d_p_b1, want_sfp16=False)
                if ((needs_x or needs_gamma) and _d_p_b1_arrived)
                else (None, None)
            )
            _b2_rms_fused = False
            if needs_x or needs_gamma:
                if dp_total_f16 is not None:
                    sops, scnt = _get_sm120_swiglu_ops()
                    if w1.shape[1] == 256 and (w1.shape[0] % 32 == 0) and os.environ.get("E113_C_EDGE_RMS_FUSE", "1") != "0":
                        _dy_skip = dx_b1_prior if (dy_c is None and dx_b1_prior is not None and needs_x) else dy_c
                        dx_fwd, dgamma_fwd = sops.sfp16_f16_nn_gemm_rms_res_bwd(
                            dp_total_f16, dp_total_scale, _get_w1_f16(w1), x, gamma, rstd, _dy_skip
                        )
                        if dy_c is not None and dx_b1_prior is not None and needs_x:
                            dx_fwd = dx_fwd.add_(dx_b1_prior)
                        dx_hat_b2 = None
                        _b2_rms_fused = True
                    else:
                        dx_hat_b2 = sops.sfp16_f16_nn_gemm(dp_total_f16, dp_total_scale, _get_w1_f16(w1), -1)
                    scnt["act_quant_hits"] += 1
                elif ctx.dgrad_tf32:
                    with _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        dx_hat_b2 = torch.mm(dp_total_f32, w1)
                else:
                    dx_hat_b2 = ops.gemm_3xtf32_f32(dp_total_f32, w1, False)
            else:
                dx_hat_b2 = None
            del dp_total_f32, dp_total_f16, dp_total_scale
            if not _w1_fwd_done:
                if needs_w1:
                    if mx_on or _sm120_wgrad_on() or _has_stash:
                        dW1_fwd, _h_w1_fwd = _sm_sched_finish_wgrad(stash, "w1", dp_total_bf16, x_hat_w, site="edge", param=w1) if _edge_sched else (_sm120_finish_wgrad(stash, "w1", dp_total_bf16, x_hat_w, param=w1), None)
                    else:
                        dW1_fwd = _PROJ_HELPERS[1](dp_total_bf16, x_hat_bf16, True, False) if (ctx.proj_rms and ctx.proj_bf16_u_gemm and _PROJ_HELPERS is not None) else ops.bf16_wgrad_f32(dp_total_bf16, x_hat_bf16, True, False)
                else:
                    dW1_fwd = None
                del dp_total_bf16, x_hat_w
            if needs_x or needs_gamma:
                if not _b2_rms_fused:
                    if dx_b1_prior is not None and needs_x:
                        dx_fwd, dgamma_fwd = ops.rms_res_bwd_f32_inplace(dx_hat_b2, x, gamma, rstd, dy_c, dx_b1_prior)
                    else:
                        dx_fwd, dgamma_fwd = ops.rms_res_bwd_f32(dx_hat_b2, x, gamma, rstd, dy_c)
                del dx_hat_b2
            else:
                dx_fwd = dgamma_fwd = None

            if _h_w2_fwd is not None:
                _sm_sched_join(_h_w2_fwd)
            if _h_w1_fwd is not None:
                _sm_sched_join(_h_w1_fwd)
            EDGE_PRECISE_OP_COUNTS["b2_fwd"] += 1
            return (
                dx_fwd if needs_x else None,
                dgamma_fwd if needs_gamma else None,
                dW1_fwd,
                db1 if needs_b1 else None,
                dW2_fwd,
                db2 if needs_b2 else None,
                None, None, None, None, None, None, None, None,
            )

        x_hat, h = x_hat_s, h_s
        with _cublas_tf32_mode(bool(ctx.dgrad_tf32)):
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
            None, None, None, None, None, None, None, None,
        )


def edge_ffn_c_b2_precise(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    tf32_fwd_b1: bool = True,
    dgrad_tf32: bool = False,
    proj_rms: bool = False,
    proj_bf16_u_gemm: bool = False,
    proj_bf16_up: bool = False,
    sm120_swiglu: bool = False,
    sm120_recompute: str = "none",
) -> torch.Tensor:
    """Twice-differentiable C-phase edge FFN: TF32/FP32 Fwd+B1, 3xTF32/1xTF32/Proj-BF16 B2."""
    if x.is_cuda and x.dtype == torch.float32:
        load_c_b2_precise_library()
        if proj_rms:
            _get_rmsnorm_proj_ops()
        if sm120_swiglu or (sm120_recompute and sm120_recompute != "none"):
            _get_sm120_swiglu_ops()
        if sm120_recompute and sm120_recompute != "none":
            _get_sm120_recompute_ops()
    if x.is_cuda and x.dtype == torch.float32:
        x = _ensure_contig_aligned16(x)
        gamma = _ensure_contig_aligned16(gamma)
        w1 = _ensure_contig_aligned16(w1)
        b1 = _ensure_contig_aligned16(b1)
        w2 = _ensure_contig_aligned16(w2)
        b2 = _ensure_contig_aligned16(b2)
    y, _ = _EdgeFFNCPreciseFwdNode.apply(
        x, gamma, w1, b1, w2, b2, eps, tf32_fwd_b1, dgrad_tf32, proj_rms, proj_bf16_u_gemm, proj_bf16_up, sm120_swiglu, sm120_recompute
    )
    return y


def edge_ffn_c_b2_tf32dg_bf16wg(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    tf32_fwd_b1: bool = True,
    sm120_swiglu: bool = False,
) -> torch.Tensor:
    return edge_ffn_c_b2_precise(
        x, gamma, w1, b1, w2, b2, eps=eps, tf32_fwd_b1=tf32_fwd_b1, sm120_swiglu=sm120_swiglu, dgrad_tf32=True
    )


def edge_ffn_c_b2_proj_tf32dg_bf16wg(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    tf32_fwd_b1: bool = True,
    sm120_swiglu: bool = False,
) -> torch.Tensor:
    return edge_ffn_c_b2_precise(
        x, gamma, w1, b1, w2, b2,
        eps=eps, tf32_fwd_b1=tf32_fwd_b1, sm120_swiglu=sm120_swiglu, dgrad_tf32=True,
        proj_rms=True, proj_bf16_u_gemm=False,
    )


def edge_ffn_c_b2_proj_bf16_gemm(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    tf32_fwd_b1: bool = True,
    sm120_swiglu: bool = False,
) -> torch.Tensor:
    return edge_ffn_c_b2_precise(
        x, gamma, w1, b1, w2, b2,
        eps=eps, tf32_fwd_b1=tf32_fwd_b1, sm120_swiglu=sm120_swiglu, dgrad_tf32=True,
        proj_rms=True, proj_bf16_u_gemm=True,
    )


def edge_ffn_c_b2_proj_bf16_up(
    x: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    eps: float = RMS_EPS,
    *,
    tf32_fwd_b1: bool = True,
    sm120_swiglu: bool = False,
    sm120_recompute: str = "none",
) -> torch.Tensor:
    return edge_ffn_c_b2_precise(
        x, gamma, w1, b1, w2, b2,
        eps=eps, tf32_fwd_b1=tf32_fwd_b1, sm120_swiglu=sm120_swiglu, sm120_recompute=sm120_recompute, dgrad_tf32=True,
        proj_rms=True, proj_bf16_u_gemm=True, proj_bf16_up=True,
    )
