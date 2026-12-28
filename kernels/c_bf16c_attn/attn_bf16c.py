"""C-phase (double-backward) centred-BF16 LocalAttention block (c_attn_impl="bf16_centered*").

Design (FP32 Fwd/B1 pipeline with centred-BF16 Tensor-Core B2 / B1-in-B2):
  * Forward & B1 (forces = -dE/dx): exact TF32/FP32 GEMMs + prebuilt SM120 attention core
    (kernels.c_sm120_attn_fwd_b1.{c_attn_fwd, c_attn_b1}) + exact FP32 RMSNorm.
  * B2 (loss.backward through B1 + Fwd):
    - Projection GEMMs: BF16-B2 cuBLASLt (FP32 accumulate, FP32 master weights) with FP32
      outputs entering the attention core (`u_qkv_f32`, `d_context_fwd_f32`); `qkv_f32` saved in FP32.
    - Attention core B2 (`c_attn_b2_bf16c`) and B1-in-B2 (`c_attn_b1_b2_bf16c`): BF16 Tensor-Core MMA
      (FP32 accumulate) on operands that are CENTRED in FP32 per window/head/dim before BF16 rounding
      (cmode 1 = reference token, 2 = window mean; qside = also centre Q/UQ/G with exact FP32 column
      terms + rank-1 query-dim corrections). L > 128 windows use exact FP32 streaming kernels.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F

from kernels.c_sm120_gemm_wgrad import (
    finish_fwd_wgrad as _sm120_finish_wgrad,
    is_sm120_wgrad_enabled as _sm120_wgrad_on,
    stash_b1_wgrad as _sm120_stash_wgrad,
)
from kernels.c_sm120_gemm_wgrad_fp8 import (
    is_sm120_mxfp8_wgrad_fused as _sm120_mxfp8_fused_on,
)
from kernels.c_sm120_attn_b2 import (
    is_c_sm120_attn_b2_enabled as _sm120_attn_b2_on,
    run_c_attn_b1_b2_sm120 as _run_b1_b2_sm120,
    run_c_attn_b2_sm120 as _run_b2_sm120,
)
from kernels.c_sm120_sm_sched import (
    get_aux_wgrad_sm_limit as _sm_sched_aux_limit,
    get_c_sm120_sm_sched_mode as _sm_sched_mode,
    is_defer_b1_stash_enabled as _sm_sched_defer_b1,
    is_sm_sched_enabled_for as _sm_sched_on,
    join_async_wgrad as _sm_sched_join,
    join_stash_entry as _sm_sched_join_stash,
    launch_async_finish_wgrad as _sm_sched_finish_wgrad,
    launch_async_stash_wgrad as _sm_sched_stash_wgrad,
    launch_async_wgrad as _sm_sched_launch,
)


def _flatten_tensors(*items):
    out = []
    for x in items:
        if x is None:
            continue
        if isinstance(x, tuple):
            out.extend(t for t in x if t is not None)
        else:
            out.append(x)
    return tuple(out)


def _stash_tensors(stash, key):
    if stash is None:
        return ()
    from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key
    skey = _wgrad_stash_key(key)
    if skey not in stash:
        return ()
    e = stash[skey]
    return _flatten_tensors(e[1]) if e[0] == "accum" else _flatten_tensors(e[1], e[2])


_MXFP8_WGRAD_OPS = None


def _get_mxfp8_wgrad_ops():
    global _MXFP8_WGRAD_OPS
    if _MXFP8_WGRAD_OPS is None:
        from kernels.c_sm120_gemm_wgrad_fp8 import load_sm120_wgrad_fp8_library
        load_sm120_wgrad_fp8_library()
        _MXFP8_WGRAD_OPS = torch.ops.c_sm120_gemm_wgrad_fp8
    return _MXFP8_WGRAD_OPS
from kernels.c_bf16_attn.attn_c import (
    RMS_EPS,
    _attn_core_b1_py,
    _attn_core_b2_py,
    _attn_core_fwd_py,
    _cublas_tf32_mode,
    _ensure_contig_aligned16,
    _load_real_c_attn_lib,
    _rms_join_fwd_py,
    _rms_split_b1_py,
    _rms_split_b2_py,
    load_c_bf16_attn_library,
)

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_bf16c_attn.so"
_LIB_LOADED = False

ATTN_BF16C_OP_COUNTS: Counter = Counter()


def get_c_attn_bf16c_stats() -> dict[str, int]:
    return {
        "c_attn_bf16c_fwd": int(ATTN_BF16C_OP_COUNTS["c_attn_bf16c_fwd"]),
        "c_attn_bf16c_b1": int(ATTN_BF16C_OP_COUNTS["c_attn_bf16c_b1"]),
        "c_attn_bf16c_b2_from_b1": int(ATTN_BF16C_OP_COUNTS["c_attn_bf16c_b2_from_b1"]),
        "c_attn_bf16c_b2_from_fwd": int(ATTN_BF16C_OP_COUNTS["c_attn_bf16c_b2_from_fwd"]),
    }


def reset_c_attn_bf16c_stats() -> None:
    ATTN_BF16C_OP_COUNTS.clear()


def load_c_bf16c_attn_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    load_c_bf16_attn_library()
    if not hasattr(torch.ops.c_bf16c_attn, "c_attn_b2_bf16c"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


_EPILOGUE_OPS = None
_PROJ_OPS = None
_PROJ_HELPERS = None
_SM120_PROJ_OPS = None
_SM120_PROJ_COUNTS = None
_SM120_PROJ_ENABLED = False
_SM120_FWD_B1_OPS = None
_SM120_FWD_B1_COUNTS = None
_SM120_FWD_B1_ENABLED = False
_SM120_FWD_B1_PREC_MODE = int(__import__("os").environ.get("SM120_ATTN_PREC_MODE", "1"))
_SM120_RECOMPUTE_DP_POLICY = False


def set_c_sm120_attn_recompute_dp(enabled: bool) -> None:
    global _SM120_RECOMPUTE_DP_POLICY
    _SM120_RECOMPUTE_DP_POLICY = bool(enabled)


def get_c_sm120_attn_recompute_dp_policy() -> bool:
    return _SM120_RECOMPUTE_DP_POLICY


def is_c_sm120_attn_recompute_dp_enabled() -> bool:
    return _sm120_recompute_dp_on()


def _sm120_b1_prec_mode() -> int:
    v = __import__("os").environ.get("SM120_ATTN_B1_PREC", "").strip()
    if v != "":
        mode = int(v)
        if mode not in (0, 1, 2):
            raise ValueError(f"SM120_ATTN_B1_PREC must be 0, 1, or 2, got {v!r}")
        return mode
    return _SM120_FWD_B1_PREC_MODE


def _sm120_recompute_dp_on() -> bool:
    raw = __import__("os").environ.get("SM120_ATTN_RECOMPUTE_DP", None)
    if raw is not None and raw.strip() != "":
        v = raw.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"Invalid SM120_ATTN_RECOMPUTE_DP value: {raw!r}")
    return _SM120_RECOMPUTE_DP_POLICY


def set_c_sm120_attn_proj(enabled: bool) -> None:
    global _SM120_PROJ_ENABLED
    _SM120_PROJ_ENABLED = bool(enabled)


def is_c_sm120_attn_proj_enabled() -> bool:
    return _SM120_PROJ_ENABLED


def set_c_sm120_attn_fwd_b1(enabled: bool) -> None:
    global _SM120_FWD_B1_ENABLED
    _SM120_FWD_B1_ENABLED = bool(enabled)


def is_c_sm120_attn_fwd_b1_enabled() -> bool:
    return _SM120_FWD_B1_ENABLED


_MULTISCALE_MEANKV_IMPLS = frozenset({
    "bf16_centered_meankv",
    "bf16_centered_meankv_tf32dg",
    "bf16_centered_meankv_tf32dg_proj",
    "bf16_centered_meankv_proj_bf16gemm",
})


def supports_unpadded_c_attention(
    node_width: int,
    edge_width: int,
    num_heads: int,
    head_dim: int,
    *,
    policy=None,
) -> bool:
    """Authoritative capability predicate queried by mixprec.multiscale_compat.

    Returns True for stock (1024, 256, 8, 32) and for generalized SM120 multi-scale
    Attention shapes (1 <= H <= 64, 8 <= Dh <= 64, D_e = H*Dh <= 2048, D_e%8==0, D_n%8==0)
    whenever a Mean-KV C-attention policy with SM120 Fwd/B1 + B2 is active.
    """
    if (node_width, edge_width, num_heads, head_dim) == (1024, 256, 8, 32):
        return True
    if not (
        isinstance(num_heads, int) and not isinstance(num_heads, bool) and 1 <= num_heads <= 64
        and isinstance(head_dim, int) and not isinstance(head_dim, bool) and 8 <= head_dim <= 64
        and isinstance(edge_width, int) and not isinstance(edge_width, bool)
        and isinstance(node_width, int) and not isinstance(node_width, bool)
    ):
        return False
    if edge_width != num_heads * head_dim or (edge_width % 8) != 0 or edge_width > 2048:
        return False
    if node_width <= 0 or (node_width % 8) != 0:
        return False
    if policy is not None:
        impl = getattr(policy, "c_attn_impl", None)
        if impl not in _MULTISCALE_MEANKV_IMPLS:
            return False
        if not (bool(getattr(policy, "c_sm120_attn_fwd_b1", False)) and bool(getattr(policy, "c_sm120_attn_b2", False))):
            return False
    else:
        if not (is_c_sm120_attn_fwd_b1_enabled() and _sm120_attn_b2_on()):
            return False
    return True


def supports_unpadded_c_attention_1q(
    node_width: int,
    edge_width: int,
    num_heads: int,
    head_dim: int,
    *,
    policy=None,
) -> bool:
    """Native unpadded 1Q terminal C-attention currently supports stock (1024, 256, 8, 32);
    other scales cleanly route through double-differentiable eager CSR 1Q bridge."""
    return (node_width, edge_width, num_heads, head_dim) == (1024, 256, 8, 32)


def _no_cuda_autocast(fn):
    """Thread-safe per-call CUDA autocast suppression (avoids shared decorator context state)."""
    from functools import wraps as _wraps

    @_wraps(fn)
    def _wrapped(*args, **kwargs):
        with torch.amp.autocast(device_type="cuda", enabled=False):
            return fn(*args, **kwargs)

    return _wrapped


def _get_sm120_fwd_b1_ops():
    global _SM120_FWD_B1_OPS, _SM120_FWD_B1_COUNTS
    if _SM120_FWD_B1_OPS is None:
        from kernels.c_sm120_attn_fwd_b1 import SM120_ATTN_FWD_B1_COUNTS, load_sm120_attn_fwd_b1_library
        load_sm120_attn_fwd_b1_library()
        _SM120_FWD_B1_OPS = torch.ops.sm120_attn_fwd_b1
        _SM120_FWD_B1_COUNTS = SM120_ATTN_FWD_B1_COUNTS
    return _SM120_FWD_B1_OPS, _SM120_FWD_B1_COUNTS


def _get_sm120_proj_ops():
    global _SM120_PROJ_OPS, _SM120_PROJ_COUNTS
    if _SM120_PROJ_OPS is None:
        from kernels.c_sm120_gemm_attn import SM120_ATTN_PROJ_COUNTS, load_sm120_gemm_attn_library
        load_sm120_gemm_attn_library()
        _SM120_PROJ_OPS = torch.ops.sm120_gemm_attn
        _SM120_PROJ_COUNTS = SM120_ATTN_PROJ_COUNTS
    return _SM120_PROJ_OPS, _SM120_PROJ_COUNTS


def _get_epilogue_ops():
    global _EPILOGUE_OPS
    if _EPILOGUE_OPS is None:
        from kernels.c_attn_epilogue import load_c_attn_epilogue_library
        load_c_attn_epilogue_library()
        _EPILOGUE_OPS = torch.ops.attn_rms_cast_opt
    return _EPILOGUE_OPS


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


class _CAttnBF16CB1Node(torch.autograd.Function):
    @staticmethod
    @_no_cuda_autocast
    def forward(
        ctx,
        d_nodes_next: torch.Tensor,   # 0
        d_edges_next: torch.Tensor,   # 1
        nodes: torch.Tensor,          # 2
        edges: torch.Tensor,          # 3
        log_cutoff: torch.Tensor,     # 4
        gamma: torch.Tensor,          # 5
        w_con: torch.Tensor,          # 6
        w_qkv: torch.Tensor,          # 7
        w_out: torch.Tensor,          # 8
        w_exp: torch.Tensor,          # 9
        qkv_tok: torch.Tensor,        # 10 (FP32 on CUDA, exact dtype on FP64)
        nodes256_tok: torch.Tensor,   # 11 (FP32 [N, 256])
        inv_rms: torch.Tensor,        # 12
        P_saved,                      # 13
        row_ptr: torch.Tensor,        # 14
        csr_edges: torch.Tensor,      # 15
        center_order: torch.Tensor,   # 16
        quad_ptr: torch.Tensor,       # 17
        meta_ints: tuple,             # 18
        tf32_fwd_b1: bool,            # 19
        use_cuda_precise: bool,       # 20
        cmode: int,                     # 21
        qside: bool,                    # 22
        proj_dgrad_f32: bool = False,   # 23
        eps: float = RMS_EPS,           # 24
        proj_rms: bool = False,         # 25
        proj_bf16_u_gemm: bool = False, # 26
        wgrad_stash: dict | None = None,# 27
    ):
        ctx.set_materialize_grads(False)
        ctx.use_cuda_precise = use_cuda_precise
        ctx.tf32_fwd_b1 = bool(tf32_fwd_b1)
        ctx.proj_dgrad_f32 = bool(proj_dgrad_f32)
        ctx.eps = float(eps)
        ctx.proj_rms = bool(proj_rms)
        ctx.proj_bf16_u_gemm = bool(proj_bf16_u_gemm)
        ctx.wgrad_stash = wgrad_stash
        ctx.cmode = int(cmode)
        ctx.qside = bool(qside)
        ctx.meta_ints = meta_ints
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim = meta_ints
        D_n = int(nodes.size(1))
        D_e = int(edges.size(1))
        is_gen_attn = (num_heads != 8) or (head_dim != 32)
        ctx.is_gen_attn = is_gen_attn
        ctx.use_fast_w256 = (D_e == 256)
        ctx.use_sm120_proj = bool(_SM120_PROJ_ENABLED and tf32_fwd_b1 and proj_dgrad_f32 and use_cuda_precise and (D_e % 128 == 0))
        ctx.use_sm120_smallm = bool(_SM120_PROJ_ENABLED and tf32_fwd_b1 and proj_dgrad_f32 and use_cuda_precise and (D_n % 64 == 0) and (D_e % 64 == 0))
        ctx.use_mxfp8 = bool(ctx.use_sm120_proj and proj_rms and proj_bf16_u_gemm and _sm120_wgrad_on() and _sm120_mxfp8_fused_on())

        if use_cuda_precise:
            ops = torch.ops.c_bf16_attn
            dn_c = _ensure_contig_aligned16(d_nodes_next)
            de_c = _ensure_contig_aligned16(d_edges_next)
            qkv_f32 = _ensure_contig_aligned16(qkv_tok)

            with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(tf32_fwd_b1):
                d_raw_out_sf = None
                dqkv_b1_sf = None
                sm_ops, sm_cnt = _get_sm120_proj_ops() if (ctx.use_sm120_proj or ctx.use_sm120_smallm) else (None, None)
                if ctx.use_sm120_smallm:
                    d_nd_f32 = sm_ops.smallm_tf32_gemm(dn_c, w_exp, False, None, None)
                    sm_cnt["smallm_tf32"] += 1
                else:
                    d_nd_f32 = _ensure_contig_aligned16(torch.mm(dn_c, w_exp))
                if ctx.use_sm120_proj:
                    if ctx.use_mxfp8:
                        d_context_f32, d_raw_out_bf16, d_raw_out_sf, _ = sm_ops.attn_out_nn_fused_join_mxfp8(
                            d_nd_f32, de_c, w_out, n_nodes, n_edges, True, False
                        )
                    else:
                        d_context_f32, d_raw_out_bf16, _ = sm_ops.attn_out_nn_fused_join(
                            d_nd_f32, de_c, w_out, n_nodes, n_edges, True, False
                        )
                    sm_cnt["attn_out_nn_fused"] += 1
                    del d_nd_f32
                else:
                    if ctx.use_fast_w256:
                        d_raw_out_f32, d_raw_out_bf16 = ops.c_join_rows_w256_f32_and_bf16(d_nd_f32, de_c)
                    else:
                        d_raw_out_f32, d_raw_out_bf16 = _get_epilogue_ops().c_join_rows_f32_and_bf16_gen(d_nd_f32, de_c, n_nodes, n_edges)
                    del d_nd_f32
                    d_context_f32 = torch.mm(d_raw_out_f32, w_out).contiguous()
                    del d_raw_out_f32

                ctx.recompute_dp = bool(
                    (is_gen_attn or _SM120_FWD_B1_ENABLED)
                    and (is_gen_attn or _sm120_attn_b2_on())
                    and (n_gt128 == 0 or is_gen_attn)
                    and ctx.cmode == 3
                    and (not ctx.qside)
                    and _sm120_recompute_dp_on()
                )
                fb_ops, fb_cnt = _get_sm120_fwd_b1_ops()
                dqkv_f32, d_lc_f32, dP_f32, dL_f32 = fb_ops.c_attn_b1(
                    d_context_f32, qkv_f32, P_saved,
                    row_ptr, csr_edges, center_order, quad_ptr,
                    n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                    not ctx.recompute_dp,
                    _sm120_b1_prec_mode(),
                    num_heads, head_dim,
                )
                if ctx.recompute_dp:
                    dP_f32 = None
                    dL_f32 = None
                fb_cnt["b1"] += 1
                if ctx.use_sm120_proj:
                    dqkv_f32_c = _ensure_contig_aligned16(dqkv_f32)
                    if ctx.use_mxfp8:
                        d_x_norm_f32, dqkv_b1_bf16, dqkv_b1_sf, _ = sm_ops.attn_qkv_bwd_nn_fused_mxfp8(dqkv_f32_c, w_qkv, True, False)
                    else:
                        d_x_norm_f32, dqkv_b1_bf16, _ = sm_ops.attn_qkv_bwd_nn_fused(dqkv_f32_c, w_qkv, True, False)
                    sm_cnt["attn_qkv_bwd_fused"] += 1
                    del dqkv_f32_c, dqkv_f32
                else:
                    d_x_norm_f32 = _ensure_contig_aligned16(torch.mm(dqkv_f32, w_qkv))
                    dqkv_b1_bf16 = ops.c_cast_f32_to_bf16(dqkv_f32)
                    del dqkv_f32

                if proj_rms:
                    if ctx.use_fast_w256:
                        if ctx.use_mxfp8:
                            mx_ops = _get_mxfp8_wgrad_ops()
                            d_nodes_256_f32, d_nodes_256_bf16, d_edges_f32, d_x_norm_saved, alpha_f32 = (
                                mx_ops.rms_split_b1_proj_w256_mxfp8(
                                    d_x_norm_f32, nodes256_tok, edges, gamma, inv_rms, de_c
                                )
                            )
                        else:
                            rmsp = _get_rmsnorm_proj_ops()
                            d_nodes_256_f32, d_nodes_256_bf16, d_edges_f32, edges_xbar_bf16, alpha_f32 = (
                                rmsp.c_rms_split_b1_proj_bf16(
                                    d_x_norm_f32, nodes256_tok, edges, gamma, inv_rms, de_c, True
                                )
                            )
                            d_x_norm_saved = edges_xbar_bf16
                    else:
                        aops = _get_epilogue_ops()
                        d_nodes_256_f32, d_nodes_256_bf16, d_edges_f32, d_x_norm_saved, alpha_f32 = (
                            aops.c_rms_split_b1_proj_gen(
                                d_x_norm_f32, nodes256_tok, edges, gamma, inv_rms, de_c
                            )
                        )
                    del d_x_norm_f32
                    if ctx.use_sm120_smallm:
                        d_nodes_f32 = sm_ops.smallm_tf32_gemm(d_nodes_256_f32, w_con, False, None, dn_c)
                        sm_cnt["smallm_tf32"] += 1
                    else:
                        d_nodes_f32 = torch.addmm(dn_c, d_nodes_256_f32, w_con)
                    del d_nodes_256_f32
                elif proj_dgrad_f32:
                    aops = _get_epilogue_ops()
                    d_nodes_256_f32, d_nodes_256_bf16, d_edges_f32, _ = aops.c_rms_split_b1_f32_dual_nodes_opt(
                        d_x_norm_f32, nodes256_tok, edges, gamma, inv_rms, de_c, False
                    )
                    d_x_norm_saved = d_x_norm_f32
                    alpha_f32 = None
                    del d_x_norm_f32
                    d_nodes_f32 = torch.addmm(dn_c, d_nodes_256_f32, w_con)
                    del d_nodes_256_f32
                else:
                    d_nodes_256_f32, d_edges_f32, d_x_norm_bf16 = ops.c_rms_split_b1_f32_save_bf16(
                        d_x_norm_f32, nodes256_tok, edges, gamma, inv_rms, de_c
                    )
                    d_x_norm_saved = d_x_norm_bf16
                    alpha_f32 = None
                    del d_x_norm_f32, d_x_norm_bf16
                    d_nodes_f32 = torch.addmm(dn_c, d_nodes_256_f32, w_con)
                    d_nodes_256_bf16 = ops.c_cast_f32_to_bf16(d_nodes_256_f32)
                    del d_nodes_256_f32

            d_nodes_next_bf16 = ops.c_cast_f32_to_bf16(dn_c)

            # Save qkv_f32 and d_context_f32 in FP32 for exact 3xTF32 core B2!
            # P0-3: Save MXFP8 scale tensors via save_for_backward for retain_graph & split-VJP safety!
            ctx.save_for_backward(
                edges, gamma, w_con, w_qkv, w_out, w_exp,
                qkv_f32, nodes256_tok, inv_rms, P_saved, dP_f32, dL_f32,
                d_nodes_next_bf16, d_raw_out_bf16, d_context_f32, dqkv_b1_bf16,
                d_x_norm_saved, d_nodes_256_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
                alpha_f32, d_raw_out_sf, dqkv_b1_sf,
            )
            ATTN_BF16C_OP_COUNTS["c_attn_bf16c_b1"] += 1
            return d_nodes_f32, d_edges_f32, d_lc_f32

        # Exact PyTorch / FP64 reference path
        d_nd = torch.mm(d_nodes_next, w_exp)
        d_raw_out = torch.cat((d_nd, d_edges_next), dim=0)
        d_context = torch.mm(d_raw_out, w_out)
        dqkv, d_lc, dP_list, dL_list = _attn_core_b1_py(
            d_context, qkv_tok, P_saved, row_ptr, csr_edges,
            n_nodes, n_edges, num_heads, head_dim, True,
        )
        d_x_norm = torch.mm(dqkv, w_qkv)
        d_nodes_256, d_edges, _ = _rms_split_b1_py(
            d_x_norm, nodes256_tok, edges, gamma, inv_rms, None, d_edges_next, False
        )
        d_nodes = torch.mm(d_nodes_256, w_con) + d_nodes_next

        ctx.P_list = P_saved
        ctx.dP_list = dP_list
        ctx.dL_list = dL_list
        ctx.save_for_backward(
            edges, gamma, w_con, w_qkv, w_out, w_exp,
            qkv_tok, nodes256_tok, inv_rms,
            d_nodes_next, d_raw_out, d_context, dqkv, d_x_norm, d_nodes_256,
            row_ptr, csr_edges,
        )
        return d_nodes, d_edges, d_lc

    @staticmethod
    @_no_cuda_autocast
    def backward(ctx, u_nodes: torch.Tensor, u_edges: torch.Tensor, u_lc: torch.Tensor):
        if u_nodes is None and u_edges is None and u_lc is None:
            return (None,) * 28

        (
            needs_dn, needs_de, _needs_nodes, needs_edges, needs_lc, needs_gamma,
            needs_w_con, needs_w_qkv, needs_w_out, needs_w_exp,
            needs_qkv_tok, needs_n256_tok,
        ) = ctx.needs_input_grad[:12]
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim = ctx.meta_ints

        if ctx.use_cuda_precise:
            ops = torch.ops.c_bf16_attn
            pops = torch.ops.c_bf16c_attn
            (
                edges, gamma, w_con, w_qkv, w_out, w_exp,
                qkv_f32, nodes_256, inv_rms, P_f32, dP_f32, dL_f32,
                d_nodes_next_bf16, d_raw_out_bf16, d_context_f32, dqkv_b1_bf16,
                d_x_norm_bf16, d_nodes_256_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
                alpha_f32, _d_raw_out_sf, _dqkv_b1_sf,
            ) = ctx.saved_tensors

            d_raw_out_in = (d_raw_out_bf16, _d_raw_out_sf) if ctx.use_mxfp8 else d_raw_out_bf16
            dqkv_b1_in = (dqkv_b1_bf16, _dqkv_b1_sf) if ctx.use_mxfp8 else dqkv_b1_bf16
            _async_qkv_h = None
            _async_out_b1_h = None
            if ctx.proj_dgrad_f32:
                aops = _get_epilogue_ops()
                sm_ops, sm_cnt = _get_sm120_proj_ops() if (ctx.use_sm120_proj or ctx.use_sm120_smallm) else (None, None)
                if u_nodes is not None:
                    u_nodes_c = _ensure_contig_aligned16(u_nodes)
                    if ctx.use_sm120_smallm:
                        u_nodes_256_f32 = sm_ops.smallm_tf32_gemm(u_nodes_c, w_con, True, None, None)
                        sm_cnt["smallm_tf32"] += 1
                    else:
                        with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            u_nodes_256_f32 = _ensure_contig_aligned16(torch.mm(u_nodes_c, w_con.t()))
                    if needs_w_con:
                        u_nodes_bf16 = ops.c_cast_f32_to_bf16(u_nodes_c)
                        if ctx.use_mxfp8 or _sm120_wgrad_on():
                            dW_con_b1 = _sm120_stash_wgrad(ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None, "w_con", d_nodes_256_bf16, u_nodes_bf16, param=w_con)
                        elif ctx.proj_rms and ctx.proj_bf16_u_gemm:
                            _get_rmsnorm_proj_ops()
                            dW_con_b1 = _PROJ_HELPERS[1](d_nodes_256_bf16, u_nodes_bf16, True, False)
                        else:
                            dW_con_b1 = ops.bf16_gemm_f32(d_nodes_256_bf16, u_nodes_bf16, True, False)
                        del u_nodes_bf16
                    else:
                        dW_con_b1 = None
                else:
                    u_nodes_c = None
                    u_nodes_256_f32 = None
                    dW_con_b1 = None

                u_edges_c = _ensure_contig_aligned16(u_edges) if u_edges is not None else None

                if u_nodes_256_f32 is not None or u_edges_c is not None:
                    need_x_rms2 = needs_n256_tok or needs_edges
                    if ctx.proj_rms:
                        rmsp = _get_rmsnorm_proj_ops()
                        if ctx.proj_bf16_u_gemm:
                            if ctx.use_fast_w256:
                                if ctx.use_mxfp8:
                                    mx_ops = _get_mxfp8_wgrad_ops()
                                    u_x_norm_bf16, u_x_norm_fp8, u_x_norm_sf, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                                        mx_ops.rms_split_b2_proj_w256_mxfp8(
                                            u_nodes_256_f32, u_edges_c,
                                            d_x_norm_bf16[:n_nodes], d_x_norm_bf16[n_nodes:], alpha_f32,
                                            nodes_256, edges, gamma, inv_rms, ctx.eps, False, True
                                        )
                                    )
                                    u_x_norm_wgrad = (u_x_norm_fp8, u_x_norm_sf)
                                else:
                                    u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                                        rmsp.c_rms_split_b2_proj_bf16_only(
                                            u_nodes_256_f32, u_edges_c, d_nodes_256_bf16, d_x_norm_bf16, alpha_f32,
                                            nodes_256, edges, gamma, inv_rms, ctx.eps, True, True
                                        )
                                    )
                                    u_x_norm_wgrad = u_x_norm_bf16
                            else:
                                if ctx.use_mxfp8:
                                    u_x_norm_bf16, u_x_norm_fp8, u_x_norm_sf, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                                        aops.c_rms_split_b2_proj_mxfp8_gen(
                                            u_nodes_256_f32, u_edges_c, d_x_norm_bf16, alpha_f32,
                                            nodes_256, edges, gamma, inv_rms, ctx.eps, True
                                        )
                                    )
                                    u_x_norm_wgrad = (u_x_norm_fp8, u_x_norm_sf)
                                else:
                                    _, u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                                        aops.c_rms_split_b2_proj_gen(
                                            u_nodes_256_f32, u_edges_c, d_x_norm_bf16, alpha_f32,
                                            nodes_256, edges, gamma, inv_rms, ctx.eps, True, False
                                        )
                                    )
                                    u_x_norm_wgrad = u_x_norm_bf16
                            if not need_x_rms2:
                                d_nodes256_rms2 = None
                                d_edges_rms2 = None
                            if not needs_gamma:
                                d_gamma_rms2 = None
                            get_wt, bf16_mm_f32 = _PROJ_HELPERS
                            w_qkv_bf16_t = get_wt(w_qkv)  # [256, 768] contiguous -> SM120 NN fast path
                            _qkv_b1_done = False
                            if needs_w_qkv and _sm120_wgrad_on() and _sm_sched_on("attn"):
                                _st_target = ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None
                                dW_qkv_b1, _async_qkv_h = _sm_sched_stash_wgrad(
                                    _st_target, "w_qkv", dqkv_b1_in, u_x_norm_wgrad,
                                    site="attn", defer_if_stashed=_sm_sched_defer_b1(), param=w_qkv)
                                _qkv_b1_done = True
                            if ctx.use_sm120_proj:
                                u_qkv_f32 = sm_ops.attn_qkv_bf16_nn_f32(u_x_norm_bf16, w_qkv_bf16_t)
                                sm_cnt["attn_qkv_bf16"] += 1
                            else:
                                u_qkv_f32 = bf16_mm_f32(u_x_norm_bf16, w_qkv_bf16_t, False, False)
                            del u_x_norm_bf16
                            if not _qkv_b1_done:
                                if needs_w_qkv:
                                    if ctx.use_mxfp8 or _sm120_wgrad_on():
                                        _st_target = ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None
                                        dW_qkv_b1 = _sm120_stash_wgrad(_st_target, "w_qkv", dqkv_b1_in, u_x_norm_wgrad, param=w_qkv)
                                    else:
                                        dW_qkv_b1 = bf16_mm_f32(dqkv_b1_bf16, u_x_norm_wgrad, True, False)
                                else:
                                    dW_qkv_b1 = None
                            del u_x_norm_wgrad
                        else:
                            if ctx.use_fast_w256:
                                u_x_norm_f32, u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                                    rmsp.c_rms_split_b2_proj_bf16(
                                        u_nodes_256_f32, u_edges_c, d_nodes_256_bf16, d_x_norm_bf16, alpha_f32,
                                        nodes_256, edges, gamma, inv_rms, ctx.eps, True, False, True
                                    )
                                )
                            else:
                                u_x_norm_f32, u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                                    aops.c_rms_split_b2_proj_gen(
                                        u_nodes_256_f32, u_edges_c, d_x_norm_bf16, alpha_f32,
                                        nodes_256, edges, gamma, inv_rms, ctx.eps, False, True
                                    )
                                )
                            if not need_x_rms2:
                                d_nodes256_rms2 = None
                                d_edges_rms2 = None
                            if not needs_gamma:
                                d_gamma_rms2 = None
                            with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                                u_qkv_f32 = torch.mm(u_x_norm_f32, w_qkv.t()).contiguous()
                            del u_x_norm_f32
                            if needs_w_qkv:
                                dW_qkv_b1 = ops.bf16_gemm_f32(dqkv_b1_bf16, u_x_norm_bf16, True, False)
                            else:
                                dW_qkv_b1 = None
                            del u_x_norm_bf16
                    else:
                        u_x_norm_f32, u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = (
                            aops.c_rms_split_b2_f32_dual_opt(
                                u_nodes_256_f32, u_edges_c, d_x_norm_bf16, nodes_256, edges, gamma, inv_rms
                            )
                        )
                        if not need_x_rms2:
                            d_nodes256_rms2 = None
                            d_edges_rms2 = None
                        if not needs_gamma:
                            d_gamma_rms2 = None
                        with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            u_qkv_f32 = torch.mm(u_x_norm_f32, w_qkv.t()).contiguous()
                        del u_x_norm_f32
                        if needs_w_qkv:
                            dW_qkv_b1 = ops.bf16_gemm_f32(dqkv_b1_bf16, u_x_norm_bf16, True, False)
                        else:
                            dW_qkv_b1 = None
                        del u_x_norm_bf16
                else:
                    d_nodes256_rms2 = None
                    d_edges_rms2 = None
                    d_gamma_rms2 = None
                    dW_qkv_b1 = None
                    u_qkv_f32 = torch.zeros_like(qkv_f32)

                u_lc_c = u_lc.contiguous() if u_lc is not None else None
                if ctx.is_gen_attn or ctx.recompute_dp or _sm120_attn_b2_on():
                    grad_qkv_b1_f32, grad_lc_b1, grad_g_f32 = _run_b2_sm120(
                        qkv_f32, d_context_f32, P_f32, dP_f32, dL_f32,
                        u_qkv_f32, u_lc_c,
                        row_ptr, csr_edges, center_order, quad_ptr,
                        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                        False, ctx.cmode, ctx.qside,
                        num_heads=num_heads, head_dim=head_dim,
                    )
                else:
                    grad_qkv_b1_f32, grad_lc_b1, grad_g_f32 = pops.c_attn_b2_bf16c(
                        qkv_f32, d_context_f32, P_f32, dP_f32, dL_f32,
                        u_qkv_f32, u_lc_c,
                        row_ptr, csr_edges, center_order, quad_ptr,
                        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                        False, ctx.cmode, ctx.qside,
                    )
                del u_qkv_f32

                if ctx.use_sm120_proj:
                    grad_g_c = _ensure_contig_aligned16(grad_g_f32)
                    if ctx.use_mxfp8:
                        u_nd_f32, u_nd_bf16, d_de_out, grad_g_fp8, grad_g_sf = sm_ops.attn_out_nt_fused_split_mxfp8(
                            grad_g_c, w_out, None, u_edges_c, n_nodes, needs_w_exp, needs_de, needs_w_out
                        )
                        grad_g_in = (grad_g_fp8, grad_g_sf) if needs_w_out else None
                    else:
                        u_nd_f32, u_nd_bf16, d_de_out, grad_g_in = sm_ops.attn_out_nt_fused_split(
                            grad_g_c, w_out, None, u_edges_c, n_nodes, needs_w_exp, needs_de, needs_w_out
                        )
                    sm_cnt["attn_out_nt_fused"] += 1
                    del grad_g_c, grad_g_f32
                    if needs_w_out:
                        _st_out_b1 = ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None
                        if _sm120_wgrad_on() and _sm_sched_on("attn_extra") and (needs_dn or (_sm_sched_defer_b1() and _st_out_b1 is not None)):
                            dW_out_b1, _async_out_b1_h = _sm_sched_stash_wgrad(
                                _st_out_b1, "w_out", d_raw_out_in, grad_g_in, site="attn_extra", defer_if_stashed=_sm_sched_defer_b1(), param=w_out)
                        elif ctx.use_mxfp8 or _sm120_wgrad_on() or _st_out_b1 is not None:
                            dW_out_b1 = _sm120_stash_wgrad(_st_out_b1, "w_out", d_raw_out_in, grad_g_in, param=w_out)
                        else:
                            dW_out_b1 = _PROJ_HELPERS[1](d_raw_out_bf16, grad_g_in, True, False) if (ctx.proj_rms and ctx.proj_bf16_u_gemm and _PROJ_HELPERS is not None) else ops.bf16_gemm_f32(d_raw_out_bf16, grad_g_in, True, False)
                        del grad_g_in
                    else:
                        dW_out_b1 = None
                    d_de = d_de_out if needs_de else None
                else:
                    with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                        u_raw_out_f32 = _ensure_contig_aligned16(torch.mm(grad_g_f32, w_out.t()))
                    if needs_w_out:
                        grad_g_bf16 = ops.c_cast_f32_to_bf16(grad_g_f32)
                        if _sm120_wgrad_on():
                            dW_out_b1 = _sm120_stash_wgrad(ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None, "w_out", d_raw_out_bf16, grad_g_bf16, param=w_out)
                        else:
                            dW_out_b1 = _PROJ_HELPERS[1](d_raw_out_bf16, grad_g_bf16, True, False) if (ctx.proj_rms and ctx.proj_bf16_u_gemm and _PROJ_HELPERS is not None) else ops.bf16_gemm_f32(d_raw_out_bf16, grad_g_bf16, True, False)
                        del grad_g_bf16
                    else:
                        dW_out_b1 = None
                    del grad_g_f32

                    u_nd_f32, u_nd_bf16, d_de_out = aops.c_split_raw_out_b2_w256_opt(
                        u_raw_out_f32, u_edges_c, n_nodes, needs_de
                    )
                    d_de = d_de_out if needs_de else None
                    del u_raw_out_f32

                if needs_dn:
                    if ctx.use_sm120_smallm:
                        d_dn = sm_ops.smallm_tf32_gemm(u_nd_f32, w_exp, True, None, u_nodes_c)
                        sm_cnt["smallm_tf32"] += 1
                    else:
                        with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            if u_nodes_c is not None:
                                d_dn = torch.addmm(u_nodes_c, u_nd_f32, w_exp.t())
                            else:
                                d_dn = torch.mm(u_nd_f32, w_exp.t())
                else:
                    d_dn = None
                del u_nd_f32
                if needs_w_exp:
                    if ctx.use_mxfp8 or _sm120_wgrad_on():
                        dW_exp_b1 = _sm120_stash_wgrad(ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None, "w_exp", d_nodes_next_bf16, u_nd_bf16, param=w_exp)
                    else:
                        dW_exp_b1 = _PROJ_HELPERS[1](d_nodes_next_bf16, u_nd_bf16, True, False) if (ctx.proj_rms and ctx.proj_bf16_u_gemm and _PROJ_HELPERS is not None) else ops.bf16_gemm_f32(d_nodes_next_bf16, u_nd_bf16, True, False)
                else:
                    dW_exp_b1 = None
                del u_nd_bf16
            else:
                if u_nodes is not None:
                    u_nodes_c = _ensure_contig_aligned16(u_nodes)
                    u_nodes_bf16 = ops.c_cast_f32_to_bf16(u_nodes_c)
                    w_con_bf16 = w_con.to(torch.bfloat16).contiguous()
                    u_nodes_256_f32 = ops.bf16_gemm_f32(u_nodes_bf16, w_con_bf16, False, True)
                    dW_con_b1 = ops.bf16_gemm_f32(d_nodes_256_bf16, u_nodes_bf16, True, False) if needs_w_con else None
                    del u_nodes_bf16
                else:
                    u_nodes_c = None
                    u_nodes_256_f32 = None
                    dW_con_b1 = None

                u_edges_c = _ensure_contig_aligned16(u_edges) if u_edges is not None else None

                if u_nodes_256_f32 is not None or u_edges_c is not None:
                    u_x_norm_bf16, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = ops.c_rms_split_b2_bf16_io(
                        u_nodes_256_f32, u_edges_c, d_x_norm_bf16, nodes_256, edges, gamma, inv_rms
                    )
                    w_qkv_bf16 = w_qkv.to(torch.bfloat16).contiguous()
                    # Output FP32 u_qkv_f32 into the FP32-accurate 3xTF32 attention core!
                    u_qkv_f32 = ops.bf16_gemm_f32(u_x_norm_bf16, w_qkv_bf16, False, True)
                    dW_qkv_b1 = ops.bf16_gemm_f32(dqkv_b1_bf16, u_x_norm_bf16, True, False) if needs_w_qkv else None
                    del u_x_norm_bf16
                else:
                    d_nodes256_rms2 = None
                    d_edges_rms2 = None
                    d_gamma_rms2 = None
                    dW_qkv_b1 = None
                    u_qkv_f32 = torch.zeros_like(qkv_f32)

                u_lc_c = u_lc.contiguous() if u_lc is not None else None
                _b2_fn = _run_b2_sm120 if (ctx.recompute_dp or _sm120_attn_b2_on()) else pops.c_attn_b2_bf16c
                grad_qkv_b1_f32, grad_lc_b1, grad_g_bf16 = _b2_fn(
                    qkv_f32, d_context_f32, P_f32, dP_f32, dL_f32,
                    u_qkv_f32, u_lc_c,
                    row_ptr, csr_edges, center_order, quad_ptr,
                    n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                    True, ctx.cmode, ctx.qside,
                )
                del u_qkv_f32

                w_out_bf16 = w_out.to(torch.bfloat16).contiguous()
                u_raw_out_bf16 = ops.bf16_gemm_bf16(grad_g_bf16, w_out_bf16, False, True)
                dW_out_b1 = ops.bf16_gemm_f32(d_raw_out_bf16, grad_g_bf16, True, False) if needs_w_out else None
                del grad_g_bf16

                u_nd_bf16 = u_raw_out_bf16.narrow(0, 0, n_nodes).contiguous()
                d_de = (
                    ops.c_bf16_add_f32_to_f32(u_raw_out_bf16.narrow(0, n_nodes, n_edges), u_edges_c)
                    if needs_de
                    else None
                )
                del u_raw_out_bf16

                w_exp_bf16 = w_exp.to(torch.bfloat16).contiguous()
                if needs_dn:
                    if u_nodes_c is not None:
                        d_dn = ops.bf16_gemm_add_f32(u_nd_bf16, w_exp_bf16, u_nodes_c, False, True)
                    else:
                        d_dn = ops.bf16_gemm_f32(u_nd_bf16, w_exp_bf16, False, True)
                else:
                    d_dn = None
                dW_exp_b1 = ops.bf16_gemm_f32(d_nodes_next_bf16, u_nd_bf16, True, False) if needs_w_exp else None
                del u_nd_bf16

            from kernels.c_sm120_gemm_wgrad.wgrad_ops import (
                _wgrad_stash_key as _wg_skey,
                register_stash_cleanup as _reg_sc,
            )
            if _async_qkv_h is not None:
                _sm_sched_join(_async_qkv_h)
                _wk_qkv = _wg_skey("w_qkv")
                if ctx.wgrad_stash is not None and _wk_qkv in ctx.wgrad_stash:
                    _e = ctx.wgrad_stash[_wk_qkv]
                    if _e[0] == "accum" and _e[1] is not None:
                        _e[1].record_stream(torch.cuda.current_stream(_e[1].get_device()))
            if _async_out_b1_h is not None:
                _sm_sched_join_stash(ctx.wgrad_stash if (needs_qkv_tok or needs_n256_tok) else None, "w_out", _async_out_b1_h)
            ATTN_BF16C_OP_COUNTS["c_attn_bf16c_b2_from_b1"] += 1
            _de_stashed = False
            _ek_de = _wg_skey("d_edges_b1")
            if (
                needs_edges
                and (needs_qkv_tok or needs_n256_tok)
                and ctx.wgrad_stash is not None
                and d_edges_rms2 is not None
                and d_edges_rms2.is_cuda
                and d_edges_rms2.dtype == torch.float32
                and d_edges_rms2.is_contiguous()
                and not torch.is_grad_enabled()
                and _ek_de not in ctx.wgrad_stash
            ):
                _reg_sc(ctx.wgrad_stash)
                ctx.wgrad_stash[_ek_de] = ("eprior", d_edges_rms2)
                _de_stashed = True
            return (
                d_dn,
                d_de,
                None,
                None if _de_stashed else (d_edges_rms2 if needs_edges else None),
                grad_lc_b1 if needs_lc else None,
                d_gamma_rms2 if needs_gamma else None,
                dW_con_b1,
                dW_qkv_b1,
                dW_out_b1,
                dW_exp_b1,
                grad_qkv_b1_f32 if needs_qkv_tok else None,
                d_nodes256_rms2 if needs_n256_tok else None,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # Exact PyTorch / FP64 reference path
        (
            edges, gamma, w_con, w_qkv, w_out, w_exp,
            qkv, nodes_256, inv_rms,
            d_nodes_next, d_raw_out, d_context, dqkv, d_x_norm, d_nodes_256,
            row_ptr, csr_edges,
        ) = ctx.saved_tensors

        if u_nodes is not None:
            u_nodes_256 = torch.mm(u_nodes, w_con.t())
            dW_con_b1 = torch.mm(d_nodes_256.t(), u_nodes) if needs_w_con else None
        else:
            u_nodes_256 = None
            dW_con_b1 = None

        if u_nodes_256 is not None or u_edges is not None:
            u_x_norm, d_nodes256_rms2, d_edges_rms2, d_gamma_rms2 = _rms_split_b2_py(
                u_nodes_256, u_edges, d_x_norm, nodes_256, edges, gamma, inv_rms
            )
            u_qkv = torch.mm(u_x_norm, w_qkv.t())
            dW_qkv_b1 = torch.mm(dqkv.t(), u_x_norm) if needs_w_qkv else None
        else:
            d_nodes256_rms2 = None
            d_edges_rms2 = None
            d_gamma_rms2 = None
            dW_qkv_b1 = None
            u_qkv = torch.zeros_like(qkv)

        grad_qkv_b1, grad_lc_b1, grad_g = _attn_core_b2_py(
            qkv, d_context, ctx.P_list, ctx.dP_list, ctx.dL_list,
            u_qkv, u_lc, row_ptr, csr_edges, n_nodes, n_edges, num_heads, head_dim,
        )
        u_raw_out = torch.mm(grad_g, w_out.t())
        dW_out_b1 = torch.mm(d_raw_out.t(), grad_g) if needs_w_out else None
        u_nd = u_raw_out[:n_nodes]
        u_de_attn = u_raw_out[n_nodes:]
        d_de = (u_de_attn + u_edges if u_edges is not None else u_de_attn) if needs_de else None
        d_dn = (
            (torch.mm(u_nd, w_exp.t()) + u_nodes if u_nodes is not None else torch.mm(u_nd, w_exp.t()))
            if needs_dn
            else None
        )
        dW_exp_b1 = torch.mm(d_nodes_next.t(), u_nd) if needs_w_exp else None
        return (
            d_dn,
            d_de,
            None,
            d_edges_rms2 if needs_edges else None,
            grad_lc_b1 if needs_lc else None,
            d_gamma_rms2 if needs_gamma else None,
            dW_con_b1,
            dW_qkv_b1,
            dW_out_b1,
            dW_exp_b1,
            grad_qkv_b1 if needs_qkv_tok else None,
            d_nodes256_rms2 if needs_n256_tok else None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


class _CAttnBF16CFwdNode(torch.autograd.Function):
    @staticmethod
    @_no_cuda_autocast
    def forward(
        ctx,
        nodes: torch.Tensor,          # 0
        edges: torch.Tensor,          # 1
        log_cutoff: torch.Tensor,     # 2
        w_con: torch.Tensor,          # 3
        b_con: torch.Tensor,          # 4
        gamma: torch.Tensor,          # 5
        w_qkv: torch.Tensor,          # 6
        b_qkv: torch.Tensor | None,   # 7
        w_out: torch.Tensor,          # 8
        b_out: torch.Tensor,          # 9
        w_exp: torch.Tensor,          # 10
        b_exp: torch.Tensor,          # 11
        row_ptr: torch.Tensor,        # 12
        csr_edges: torch.Tensor,      # 13
        center_order: torch.Tensor,   # 14
        quad_ptr: torch.Tensor,       # 15
        n_nodes: int,                 # 16
        n_edges: int,                 # 17
        n_gt128: int,                 # 18
        n_gt64: int,                  # 19
        n_gt32: int,                  # 20
        max_len: int,                 # 21
        max_len_gt64: int,            # 22
        quad_total: int,              # 23
        num_heads: int,               # 24
        head_dim: int,                # 25
        eps: float,                   # 26
        tf32_fwd_b1: bool,            # 27
        cmode: int,                     # 28
        qside: bool,                    # 29
        proj_dgrad_f32: bool = False,   # 30
        proj_rms: bool = False,         # 31
        proj_bf16_u_gemm: bool = False, # 32
    ):
        ctx.set_materialize_grads(False)
        ctx._wgrad_stash = {}
        D_n = int(nodes.size(1)) if nodes.ndim == 2 else 0
        D_e = int(edges.size(1)) if edges.ndim == 2 else 0
        is_gen_attn = (num_heads != 8) or (head_dim != 32)
        gen_supported = (
            (not is_gen_attn)
            or (
                int(cmode) == 3
                and (not bool(qside))
                and _SM120_FWD_B1_ENABLED
                and _sm120_attn_b2_on()
                and (n_gt128 == 0 or (n_gt128 * num_heads <= 65535))
            )
        )
        use_cuda_precise = (
            nodes.is_cuda
            and nodes.dtype == torch.float32
            and edges.dtype == torch.float32
            and log_cutoff.ndim == 1
            and nodes.ndim == 2
            and edges.ndim == 2
            and 1 <= num_heads <= 64
            and 8 <= head_dim <= 64
            and D_e == num_heads * head_dim
            and 0 < D_e <= 2048 and (D_e % 8) == 0
            and D_n > 0 and (D_n % 8) == 0
            and gen_supported
        )
        ctx.use_cuda_precise = use_cuda_precise
        ctx.is_gen_attn = is_gen_attn
        ctx.use_fast_w256 = (D_e == 256)
        ctx.meta_ints = (n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim)
        ctx.tf32_fwd_b1 = tf32_fwd_b1
        ctx.cmode = int(cmode)
        ctx.qside = bool(qside)
        ctx.eps = float(eps)
        ctx.proj_dgrad_f32 = bool(proj_dgrad_f32)
        ctx.proj_rms = bool(proj_rms)
        ctx.proj_bf16_u_gemm = bool(proj_bf16_u_gemm)
        ctx.use_sm120_proj = bool(_SM120_PROJ_ENABLED and tf32_fwd_b1 and proj_dgrad_f32 and use_cuda_precise and (D_e % 128 == 0))
        ctx.use_sm120_smallm = bool(_SM120_PROJ_ENABLED and tf32_fwd_b1 and proj_dgrad_f32 and use_cuda_precise and (D_n % 64 == 0) and (D_e % 64 == 0))
        ctx.use_mxfp8 = bool(ctx.use_sm120_proj and proj_rms and proj_bf16_u_gemm and _sm120_wgrad_on() and _sm120_mxfp8_fused_on())
        ctx.has_b_qkv = b_qkv is not None

        if use_cuda_precise:
            ops = torch.ops.c_bf16_attn
            nodes_c = _ensure_contig_aligned16(nodes)
            edges_c = _ensure_contig_aligned16(edges)
            lc_c = log_cutoff.contiguous()
            w_con_c = _ensure_contig_aligned16(w_con)
            b_con_c = _ensure_contig_aligned16(b_con)
            gamma_c = _ensure_contig_aligned16(gamma)
            w_qkv_c = _ensure_contig_aligned16(w_qkv)
            b_qkv_c = _ensure_contig_aligned16(b_qkv) if b_qkv is not None else None
            w_out_c = _ensure_contig_aligned16(w_out)
            b_out_c = _ensure_contig_aligned16(b_out)
            w_exp_c = _ensure_contig_aligned16(w_exp)
            b_exp_c = _ensure_contig_aligned16(b_exp)

            with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(tf32_fwd_b1):
                sm_ops, sm_cnt = _get_sm120_proj_ops() if (ctx.use_sm120_proj or ctx.use_sm120_smallm) else (None, None)
                if ctx.use_sm120_smallm:
                    nodes_256 = sm_ops.smallm_tf32_gemm(nodes_c, w_con_c, True, b_con_c, None)
                    sm_cnt["smallm_tf32"] += 1
                else:
                    nodes_256 = _ensure_contig_aligned16(torch.addmm(b_con_c, nodes_c, w_con_c.t()))
                x_norm_sf = None
                context_sf = None
                if ctx.use_mxfp8:
                    if ctx.use_fast_w256:
                        mx_ops = _get_mxfp8_wgrad_ops()
                        x_norm_f32, x_norm_bf16, x_norm_sf, inv_rms = mx_ops.rms_split_fwd_w256_mxfp8(
                            nodes_256, edges_c, gamma_c, eps
                        )
                    else:
                        aops = _get_epilogue_ops()
                        x_norm_f32, x_norm_bf16, x_norm_sf, inv_rms = aops.c_rms_split_fwd_mxfp8_gen(
                            nodes_256, edges_c, gamma_c, eps
                        )
                elif proj_dgrad_f32:
                    aops = _get_epilogue_ops()
                    x_norm_f32, x_norm_bf16, inv_rms = aops.c_rms_join_fwd_f32_and_bf16_opt(
                        nodes_256, edges_c, gamma_c, eps
                    )
                else:
                    x_norm_f32, x_norm_bf16, inv_rms = ops.c_rms_join_fwd_f32_and_bf16(
                        nodes_256, edges_c, gamma_c, eps
                    )
                if ctx.use_sm120_proj:
                    qkv_f32 = sm_ops.attn_qkv_tf32_nt(x_norm_f32, w_qkv_c, b_qkv_c)
                    sm_cnt["attn_qkv_tf32"] += 1
                elif b_qkv_c is not None:
                    qkv_f32 = torch.addmm(b_qkv_c, x_norm_f32, w_qkv_c.t()).contiguous()
                else:
                    qkv_f32 = torch.mm(x_norm_f32, w_qkv_c.t()).contiguous()
                del x_norm_f32

                fb_ops, fb_cnt = _get_sm120_fwd_b1_ops()
                context_f32, P_f32 = fb_ops.c_attn_fwd(
                    qkv_f32, lc_c, row_ptr, csr_edges, center_order, quad_ptr,
                    n_nodes, n_gt128, n_gt64, n_gt32, max_len_gt64, quad_total,
                    _SM120_FWD_B1_PREC_MODE,
                    num_heads, head_dim,
                )
                fb_cnt["fwd"] += 1
                if ctx.use_sm120_proj:
                    ctx_c = _ensure_contig_aligned16(context_f32)
                    if ctx.use_mxfp8:
                        nd_f32, nd_bf16, edges_next, context_bf16, context_sf = sm_ops.attn_out_nt_fused_split_mxfp8(
                            ctx_c, w_out_c, b_out_c, edges_c, n_nodes, True, True, True
                        )
                    else:
                        nd_f32, nd_bf16, edges_next, context_bf16 = sm_ops.attn_out_nt_fused_split(
                            ctx_c, w_out_c, b_out_c, edges_c, n_nodes, True, True, True
                        )
                    sm_cnt["attn_out_nt_fused"] += 1
                    del ctx_c, context_f32
                else:
                    raw_out = _ensure_contig_aligned16(torch.mm(context_f32, w_out_c.t()))
                    nd_f32, edges_next = _get_epilogue_ops().c_bias_split_edge_residual_gen(
                        raw_out, b_out_c, edges_c, n_nodes
                    )
                    del raw_out
                    context_bf16 = ops.c_cast_f32_to_bf16(context_f32)
                    del context_f32
                    nd_bf16 = ops.c_cast_f32_to_bf16(nd_f32)
                if ctx.use_sm120_smallm:
                    nodes_next = sm_ops.smallm_tf32_gemm(nd_f32, w_exp_c, True, b_exp_c, nodes_c)
                    sm_cnt["smallm_tf32"] += 1
                else:
                    nodes_next = torch.addmm(b_exp_c, nd_f32, w_exp_c.t())
                    nodes_next.add_(nodes_c)
                del nd_f32

            nodes_bf16 = ops.c_cast_f32_to_bf16(nodes_c)

            qkv_tok = qkv_f32.view_as(qkv_f32)
            nodes256_tok = nodes_256.view_as(nodes_256)
            ctx.save_for_backward(
                nodes_c, edges_c, lc_c,
                w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                nodes_bf16, nodes256_tok, inv_rms, x_norm_bf16, qkv_tok, P_f32, context_bf16, nd_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
                x_norm_sf, context_sf,
            )
            ATTN_BF16C_OP_COUNTS["c_attn_bf16c_fwd"] += 1
            return nodes_next, edges_next, qkv_tok, nodes256_tok

        # Exact PyTorch / FP64 reference path
        nodes_256 = F.linear(nodes, w_con, b_con)
        x_norm, inv_rms = _rms_join_fwd_py(nodes_256, edges, gamma, eps)
        qkv = F.linear(x_norm, w_qkv, b_qkv)
        context, P_list = _attn_core_fwd_py(qkv, log_cutoff, row_ptr, csr_edges, n_nodes, num_heads, head_dim)
        raw_out = F.linear(context, w_out, b_out)
        nd = raw_out[:n_nodes]
        edges_next = edges + raw_out[n_nodes:]
        nodes_next = nodes + F.linear(nd, w_exp, b_exp)

        qkv_tok = qkv.view_as(qkv)
        nodes256_tok = nodes_256.view_as(nodes_256)
        ctx.P_list = P_list
        ctx.save_for_backward(
            nodes, edges, log_cutoff,
            w_con, gamma, w_qkv, w_out, w_exp,
            nodes, nodes256_tok, inv_rms, x_norm, qkv_tok, context, nd,
            row_ptr, csr_edges, center_order, quad_ptr,
        )
        return nodes_next, edges_next, qkv_tok, nodes256_tok

    @staticmethod
    @_no_cuda_autocast
    def backward(
        ctx,
        dy_nodes: torch.Tensor,
        dy_edges: torch.Tensor,
        d_qkv_b1: torch.Tensor,
        d_nodes256_b1: torch.Tensor,
    ):
        if dy_nodes is None and dy_edges is None and d_qkv_b1 is None and d_nodes256_b1 is None:
            return (None,) * 33

        (
            needs_nodes, needs_edges, needs_lc,
            needs_w_con, needs_b_con, needs_gamma,
            needs_w_qkv, needs_b_qkv,
            needs_w_out, needs_b_out,
            needs_w_exp, needs_b_exp,
        ) = ctx.needs_input_grad[:12]
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total, num_heads, head_dim = ctx.meta_ints

        # ---- B1 path (autograd.grad(..., create_graph=True)) ----
        if torch.is_grad_enabled():
            if dy_nodes is None and dy_edges is None:
                return (None,) * 33
            if ctx.use_cuda_precise:
                (
                    nodes_c, edges_c, lc_c,
                    w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                    _nodes_bf16, nodes256_tok, inv_rms, _x_norm_bf16, qkv_tok, P_f32, _ctx_bf16, _nd_bf16,
                    row_ptr, csr_edges, center_order, quad_ptr,
                    _x_norm_sf, _context_sf,
                ) = ctx.saved_tensors
                P_arg = P_f32
            else:
                (
                    nodes_c, edges_c, lc_c,
                    w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                    _n, nodes256_tok, inv_rms, _xn, qkv_tok, _c, _nd,
                    row_ptr, csr_edges, center_order, quad_ptr,
                ) = ctx.saved_tensors
                P_arg = ctx.P_list

            dn_in = (_ensure_contig_aligned16(dy_nodes) if (dy_nodes.is_cuda and dy_nodes.dtype == torch.float32) else dy_nodes) if dy_nodes is not None else torch.zeros_like(nodes_c)
            de_in = (_ensure_contig_aligned16(dy_edges) if (dy_edges.is_cuda and dy_edges.dtype == torch.float32) else dy_edges) if dy_edges is not None else torch.zeros_like(edges_c)
            stash = ctx._wgrad_stash if (ctx.use_cuda_precise and ctx.proj_dgrad_f32 and (ctx.use_mxfp8 or _sm120_wgrad_on())) else None
            d_nodes, d_edges, d_lc = _CAttnBF16CB1Node.apply(
                dn_in, de_in, nodes_c, edges_c, lc_c, gamma_c,
                w_con_c, w_qkv_c, w_out_c, w_exp_c,
                qkv_tok, nodes256_tok, inv_rms, P_arg,
                row_ptr, csr_edges, center_order, quad_ptr,
                ctx.meta_ints, ctx.tf32_fwd_b1, ctx.use_cuda_precise, ctx.cmode, ctx.qside, ctx.proj_dgrad_f32,
                ctx.eps, ctx.proj_rms, ctx.proj_bf16_u_gemm, stash,
            )
            return (
                d_nodes if needs_nodes else None,
                d_edges if needs_edges else None,
                d_lc if needs_lc else None,
                None, None, None, None, None, None, None, None, None,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # ---- B2 path (loss.backward(), GradMode=False) ----
        if ctx.use_cuda_precise:
            ops = torch.ops.c_bf16_attn
            pops = torch.ops.c_bf16c_attn
            (
                _nodes_c, edges_c, _lc_c,
                w_con_c, gamma_c, w_qkv_c, w_out_c, w_exp_c,
                nodes_bf16, nodes_256, inv_rms, x_norm_bf16, qkv_f32, P_f32, context_bf16, nd_bf16,
                row_ptr, csr_edges, center_order, quad_ptr,
                _x_norm_sf, _context_sf,
            ) = ctx.saved_tensors

            x_norm_in = (x_norm_bf16, _x_norm_sf) if ctx.use_mxfp8 else x_norm_bf16
            context_in = (context_bf16, _context_sf) if ctx.use_mxfp8 else context_bf16
            _async_out_h = None
            _async_exp_fwd_h = None
            _async_qkv_fwd_h = None
            _async_con_fwd_h = None
            if ctx.proj_dgrad_f32:
                aops = _get_epilogue_ops()
                _has_b1_arrival = (d_qkv_b1 is not None) or (d_nodes256_b1 is not None)
                stash = getattr(ctx, "_wgrad_stash", None) if _has_b1_arrival else None
                _use_sm120 = ctx.use_mxfp8 or _sm120_wgrad_on() or bool(stash)
                sm_ops, sm_cnt = _get_sm120_proj_ops() if (ctx.use_sm120_proj or ctx.use_sm120_smallm) else (None, None)
                if dy_nodes is not None:
                    dy_nodes_c = _ensure_contig_aligned16(dy_nodes)
                    if ctx.use_sm120_smallm:
                        d_nd_fwd_f32 = sm_ops.smallm_tf32_gemm(dy_nodes_c, w_exp_c, False, None, None)
                        sm_cnt["smallm_tf32"] += 1
                    else:
                        with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            d_nd_fwd_f32 = _ensure_contig_aligned16(torch.mm(dy_nodes_c, w_exp_c))
                    if needs_b_exp:
                        dy_nodes_bf16, db_exp = aops.c_cast_colsum_f32_bf16_opt(dy_nodes_c)
                        if needs_w_exp:
                            if _use_sm120 and _sm_sched_on("attn_extra"):
                                dW_exp_fwd, _async_exp_fwd_h = _sm_sched_finish_wgrad(stash, "w_exp", dy_nodes_bf16, nd_bf16, site="attn_extra", param=w_exp_c)
                            else:
                                dW_exp_fwd = _sm120_finish_wgrad(stash, "w_exp", dy_nodes_bf16, nd_bf16, param=w_exp_c) if _use_sm120 else ops.bf16_gemm_f32(dy_nodes_bf16, nd_bf16, True, False)
                        else:
                            dW_exp_fwd = None
                        del dy_nodes_bf16
                    elif needs_w_exp:
                        dy_nodes_bf16 = ops.c_cast_f32_to_bf16(dy_nodes_c)
                        if _use_sm120 and _sm_sched_on("attn_extra"):
                            dW_exp_fwd, _async_exp_fwd_h = _sm_sched_finish_wgrad(stash, "w_exp", dy_nodes_bf16, nd_bf16, site="attn_extra", param=w_exp_c)
                        else:
                            dW_exp_fwd = _sm120_finish_wgrad(stash, "w_exp", dy_nodes_bf16, nd_bf16, param=w_exp_c) if _use_sm120 else ops.bf16_gemm_f32(dy_nodes_bf16, nd_bf16, True, False)
                        del dy_nodes_bf16
                        db_exp = None
                    else:
                        dW_exp_fwd = None
                        db_exp = None
                else:
                    dy_nodes_c = None
                    d_nd_fwd_f32 = None
                    dW_exp_fwd = _sm120_finish_wgrad(stash, "w_exp", None, None, param=w_exp_c) if (needs_w_exp and _use_sm120) else None
                    db_exp = None

                dy_edges_c = _ensure_contig_aligned16(dy_edges) if dy_edges is not None else None

                if d_nd_fwd_f32 is not None or dy_edges_c is not None:
                    if ctx.use_sm120_proj:
                        if ctx.use_mxfp8:
                            d_context_fwd_f32, _dro_fp8, _dro_sf, db_out_all = sm_ops.attn_out_nn_fused_join_mxfp8(
                                d_nd_fwd_f32, dy_edges_c, w_out_c, n_nodes, n_edges, needs_w_out, needs_b_out
                            )
                            d_raw_out_fwd_in = (_dro_fp8, _dro_sf) if needs_w_out else None
                        else:
                            d_context_fwd_f32, d_raw_out_fwd_in, db_out_all = sm_ops.attn_out_nn_fused_join(
                                d_nd_fwd_f32, dy_edges_c, w_out_c, n_nodes, n_edges, needs_w_out, needs_b_out
                            )
                        sm_cnt["attn_out_nn_fused"] += 1
                        del d_nd_fwd_f32
                        db_out = db_out_all if needs_b_out else None
                    else:
                        d_raw_out_fwd_f32, d_raw_out_fwd_in, db_out_all = aops.c_join_rows_w256_f32_bf16_colsum_opt(
                            d_nd_fwd_f32, dy_edges_c, n_nodes, n_edges
                        )
                        del d_nd_fwd_f32
                        db_out = db_out_all if needs_b_out else None
                        with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                            d_context_fwd_f32 = torch.mm(d_raw_out_fwd_f32, w_out_c).contiguous()
                        del d_raw_out_fwd_f32
                    if needs_w_out:
                        if _use_sm120:
                            dW_out_fwd, _async_out_h = _sm_sched_finish_wgrad(
                                stash, "w_out", d_raw_out_fwd_in, context_in, site="attn", param=w_out_c)
                        else:
                            dW_out_fwd = ops.bf16_gemm_f32(d_raw_out_fwd_in, context_bf16, True, False)
                    else:
                        dW_out_fwd = None
                    del d_raw_out_fwd_in

                    prior_qkv_f32 = _ensure_contig_aligned16(d_qkv_b1) if d_qkv_b1 is not None else None
                    if ctx.is_gen_attn or _sm120_attn_b2_on():
                        dqkv_total_f32, d_lc_fwd = _run_b1_b2_sm120(
                            d_context_fwd_f32, qkv_f32, P_f32, prior_qkv_f32,
                            row_ptr, csr_edges, center_order, quad_ptr,
                            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                            False, ctx.cmode, ctx.qside,
                            num_heads=num_heads, head_dim=head_dim,
                        )
                    else:
                        dqkv_total_f32, d_lc_fwd = pops.c_attn_b1_b2_bf16c(
                            d_context_fwd_f32, qkv_f32, P_f32, prior_qkv_f32,
                            row_ptr, csr_edges, center_order, quad_ptr,
                            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                            False, ctx.cmode, ctx.qside,
                        )
                    del d_context_fwd_f32
                else:
                    db_out = None
                    if needs_w_out and _use_sm120:
                        dW_out_fwd, _async_out_h = _sm_sched_finish_wgrad(stash, "w_out", None, None, site="attn", param=w_out_c)
                    else:
                        dW_out_fwd = None
                    d_lc_fwd = None
                    dqkv_total_f32 = d_qkv_b1.contiguous() if d_qkv_b1 is not None else None

                d_n256_b1_c = _ensure_contig_aligned16(d_nodes256_b1) if d_nodes256_b1 is not None else None
                d_nodes_256_bf16 = None
                db_con_pre = None
                if dqkv_total_f32 is not None:
                    dqkv_total_f32 = _ensure_contig_aligned16(dqkv_total_f32)
                    need_rms_bwd = needs_nodes or needs_edges or needs_gamma or needs_w_con or needs_b_con
                    need_b_qkv_now = ctx.has_b_qkv and needs_b_qkv
                    if ctx.use_sm120_proj and need_rms_bwd:
                        if ctx.use_mxfp8:
                            d_x_norm_fwd_f32, _dqkv_fp8, _dqkv_sf, db_qkv = sm_ops.attn_qkv_bwd_nn_fused_mxfp8(
                                dqkv_total_f32, w_qkv_c, needs_w_qkv, need_b_qkv_now
                            )
                            dqkv_total_in = (_dqkv_fp8, _dqkv_sf) if needs_w_qkv else None
                        else:
                            d_x_norm_fwd_f32, dqkv_total_in, db_qkv = sm_ops.attn_qkv_bwd_nn_fused(
                                dqkv_total_f32, w_qkv_c, needs_w_qkv, need_b_qkv_now
                            )
                        sm_cnt["attn_qkv_bwd_fused"] += 1
                        if needs_w_qkv:
                            if _use_sm120:
                                dW_qkv_fwd, _async_qkv_fwd_h = _sm_sched_finish_wgrad(
                                    stash, "w_qkv", dqkv_total_in, x_norm_in, site="attn_extra", param=w_qkv_c)
                            else:
                                dW_qkv_fwd = ops.bf16_gemm_f32(dqkv_total_in, x_norm_bf16, True, False)
                            del dqkv_total_in
                        else:
                            dW_qkv_fwd = None
                    else:
                        if need_rms_bwd:
                            with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                                d_x_norm_fwd_f32 = _ensure_contig_aligned16(torch.mm(dqkv_total_f32, w_qkv_c))
                        else:
                            d_x_norm_fwd_f32 = None
                        if need_b_qkv_now:
                            if ctx.use_mxfp8 and needs_w_qkv:
                                db_qkv = dqkv_total_f32.sum(dim=0)
                                dqkv_total_in = _get_mxfp8_wgrad_ops().quant_f32_to_mxfp8(dqkv_total_f32)
                                dW_qkv_fwd, _async_qkv_fwd_h = _sm_sched_finish_wgrad(stash, "w_qkv", dqkv_total_in, x_norm_in, site="attn_extra", param=w_qkv_c)
                                del dqkv_total_in
                            else:
                                dqkv_total_bf16, db_qkv = aops.c_cast_colsum_f32_bf16_opt(dqkv_total_f32)
                                if needs_w_qkv:
                                    if _use_sm120:
                                        dW_qkv_fwd, _async_qkv_fwd_h = _sm_sched_finish_wgrad(stash, "w_qkv", dqkv_total_bf16, x_norm_in, site="attn_extra", param=w_qkv_c)
                                    else:
                                        dW_qkv_fwd = ops.bf16_gemm_f32(dqkv_total_bf16, x_norm_bf16, True, False)
                                else:
                                    dW_qkv_fwd = None
                                del dqkv_total_bf16
                        elif needs_w_qkv:
                            if ctx.use_mxfp8:
                                dqkv_total_in = _get_mxfp8_wgrad_ops().quant_f32_to_mxfp8(dqkv_total_f32)
                            else:
                                dqkv_total_in = ops.c_cast_f32_to_bf16(dqkv_total_f32)
                            if _use_sm120:
                                dW_qkv_fwd, _async_qkv_fwd_h = _sm_sched_finish_wgrad(stash, "w_qkv", dqkv_total_in, x_norm_in, site="attn_extra", param=w_qkv_c)
                            else:
                                dW_qkv_fwd = ops.bf16_gemm_f32(dqkv_total_in, x_norm_bf16, True, False)
                            del dqkv_total_in
                            db_qkv = None
                        else:
                            dW_qkv_fwd = None
                            db_qkv = None
                    del dqkv_total_f32

                    from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key as _wg_skey
                    _ep_entry = stash.pop(_wg_skey("d_edges_b1"), None) if (stash is not None and (d_qkv_b1 is not None or d_nodes256_b1 is not None)) else None
                    _de_prior = _ep_entry[1] if (_ep_entry is not None and _ep_entry[0] == "eprior") else None
                    if need_rms_bwd:
                        if _de_prior is not None and needs_edges:
                            d_nodes_256_fwd, d_nodes_256_bf16, d_edges_fwd, d_gamma_fwd, db_con_pre = (
                                aops.c_rms_split_b1_with_dgamma_dual_opt_eprior(
                                    d_x_norm_fwd_f32, nodes_256, edges_c, gamma_c, inv_rms,
                                    d_n256_b1_c, dy_edges_c, _de_prior,
                                )
                            )
                        else:
                            d_nodes_256_fwd, d_nodes_256_bf16, d_edges_fwd, d_gamma_fwd, db_con_pre = (
                                aops.c_rms_split_b1_with_dgamma_dual_opt(
                                    d_x_norm_fwd_f32, nodes_256, edges_c, gamma_c, inv_rms,
                                    d_n256_b1_c, dy_edges_c,
                                )
                            )
                        del d_x_norm_fwd_f32
                    else:
                        d_nodes_256_fwd = None
                        d_edges_fwd = _de_prior
                        d_gamma_fwd = None
                else:
                    from kernels.c_sm120_gemm_wgrad.wgrad_ops import _wgrad_stash_key as _wg_skey
                    _ep_entry = stash.pop(_wg_skey("d_edges_b1"), None) if (stash is not None and (d_qkv_b1 is not None or d_nodes256_b1 is not None)) else None
                    _de_prior = _ep_entry[1] if (_ep_entry is not None and _ep_entry[0] == "eprior") else None
                    if needs_w_qkv and _use_sm120:
                        dW_qkv_fwd, _async_qkv_fwd_h = _sm_sched_finish_wgrad(stash, "w_qkv", None, None, site="attn_extra", param=w_qkv_c)
                    else:
                        dW_qkv_fwd = None
                    db_qkv = None
                    d_gamma_fwd = None
                    d_nodes_256_fwd = d_n256_b1_c
                    if _de_prior is not None:
                        d_edges_fwd = _de_prior.add_(dy_edges_c) if dy_edges_c is not None else _de_prior
                    else:
                        d_edges_fwd = dy_edges_c

                if d_nodes_256_fwd is not None:
                    _con_fwd_done = False
                    if d_nodes_256_bf16 is not None and needs_w_con and needs_nodes and _use_sm120 and _sm_sched_on("attn_extra"):
                        dW_con_fwd, _async_con_fwd_h = _sm_sched_finish_wgrad(
                            stash, "w_con", d_nodes_256_bf16, nodes_bf16, site="attn_extra", param=w_con_c)
                        del d_nodes_256_bf16
                        d_nodes_256_bf16 = None
                        db_con = db_con_pre if needs_b_con else None
                        _con_fwd_done = True
                    if needs_nodes:
                        if ctx.use_sm120_smallm:
                            d_nodes_fwd = sm_ops.smallm_tf32_gemm(d_nodes_256_fwd, w_con_c, False, None, dy_nodes_c)
                            sm_cnt["smallm_tf32"] += 1
                        else:
                            with torch.amp.autocast(device_type="cuda", enabled=False), _cublas_tf32_mode(ctx.tf32_fwd_b1):
                                if dy_nodes_c is not None:
                                    d_nodes_fwd = torch.addmm(dy_nodes_c, d_nodes_256_fwd, w_con_c)
                                else:
                                    d_nodes_fwd = torch.mm(d_nodes_256_fwd, w_con_c)
                    else:
                        d_nodes_fwd = None
                    if _con_fwd_done:
                        pass
                    elif d_nodes_256_bf16 is not None:
                        dW_con_fwd = (_sm120_finish_wgrad(stash, "w_con", d_nodes_256_bf16, nodes_bf16, param=w_con_c) if _use_sm120 else ops.bf16_gemm_f32(d_nodes_256_bf16, nodes_bf16, True, False)) if needs_w_con else None
                        del d_nodes_256_bf16
                        db_con = db_con_pre if needs_b_con else None
                    else:
                        if needs_b_con:
                            d_nodes_256_bf16, db_con = aops.c_cast_colsum_f32_bf16_opt(d_nodes_256_fwd)
                            dW_con_fwd = (_sm120_finish_wgrad(stash, "w_con", d_nodes_256_bf16, nodes_bf16, param=w_con_c) if _use_sm120 else ops.bf16_gemm_f32(d_nodes_256_bf16, nodes_bf16, True, False)) if needs_w_con else None
                            del d_nodes_256_bf16
                        elif needs_w_con:
                            d_nodes_256_bf16 = ops.c_cast_f32_to_bf16(d_nodes_256_fwd)
                            dW_con_fwd = _sm120_finish_wgrad(stash, "w_con", d_nodes_256_bf16, nodes_bf16, param=w_con_c) if _use_sm120 else ops.bf16_gemm_f32(d_nodes_256_bf16, nodes_bf16, True, False)
                            del d_nodes_256_bf16
                            db_con = None
                        else:
                            dW_con_fwd = None
                            db_con = None
                    del d_nodes_256_fwd
                else:
                    d_nodes_fwd = dy_nodes_c if needs_nodes else None
                    dW_con_fwd = _sm120_finish_wgrad(stash, "w_con", None, None, param=w_con_c) if (needs_w_con and _use_sm120) else None
                    db_con = None
            else:
                if dy_nodes is not None:
                    dy_nodes_c = _ensure_contig_aligned16(dy_nodes)
                    dy_nodes_bf16 = ops.c_cast_f32_to_bf16(dy_nodes_c)
                    w_exp_bf16 = w_exp_c.to(torch.bfloat16).contiguous()
                    d_nd_fwd_bf16 = ops.bf16_gemm_bf16(dy_nodes_bf16, w_exp_bf16, False, False)
                    dW_exp_fwd = ops.bf16_gemm_f32(dy_nodes_bf16, nd_bf16, True, False) if needs_w_exp else None
                    db_exp = dy_nodes_c.sum(dim=0) if needs_b_exp else None
                    del dy_nodes_bf16
                else:
                    dy_nodes_c = None
                    d_nd_fwd_bf16 = None
                    dW_exp_fwd = None
                    db_exp = None

                dy_edges_c = _ensure_contig_aligned16(dy_edges) if dy_edges is not None else None

                if d_nd_fwd_bf16 is not None or dy_edges_c is not None:
                    d_raw_out_fwd_bf16, db_out = ops.c_join_bf16_f32_colsum_w256(
                        d_nd_fwd_bf16, dy_edges_c, n_nodes, n_edges
                    )
                    del d_nd_fwd_bf16
                    w_out_bf16 = w_out_c.to(torch.bfloat16).contiguous()
                    d_context_fwd_f32 = ops.bf16_gemm_f32(d_raw_out_fwd_bf16, w_out_bf16, False, False)
                    dW_out_fwd = ops.bf16_gemm_f32(d_raw_out_fwd_bf16, context_bf16, True, False) if needs_w_out else None
                    del d_raw_out_fwd_bf16

                    prior_qkv_f32 = _ensure_contig_aligned16(d_qkv_b1) if d_qkv_b1 is not None else None
                    _b1b2_fn = _run_b1_b2_sm120 if _sm120_attn_b2_on() else pops.c_attn_b1_b2_bf16c
                    dqkv_total_bf16, d_lc_fwd = _b1b2_fn(
                        d_context_fwd_f32, qkv_f32, P_f32, prior_qkv_f32,
                        row_ptr, csr_edges, center_order, quad_ptr,
                        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
                        True, ctx.cmode, ctx.qside,
                    )
                    del d_context_fwd_f32
                else:
                    db_out = None
                    dW_out_fwd = None
                    d_lc_fwd = None
                    dqkv_total_bf16 = ops.c_cast_f32_to_bf16(d_qkv_b1.contiguous()) if d_qkv_b1 is not None else None

                d_n256_b1_c = _ensure_contig_aligned16(d_nodes256_b1) if d_nodes256_b1 is not None else None
                if dqkv_total_bf16 is not None:
                    w_qkv_bf16 = w_qkv_c.to(torch.bfloat16).contiguous()
                    need_rms_bwd = needs_nodes or needs_edges or needs_gamma or needs_w_con or needs_b_con
                    d_x_norm_fwd_f32 = (
                        ops.bf16_gemm_f32(dqkv_total_bf16, w_qkv_bf16, False, False)
                        if need_rms_bwd
                        else None
                    )
                    dW_qkv_fwd = ops.bf16_gemm_f32(dqkv_total_bf16, x_norm_bf16, True, False) if needs_w_qkv else None
                    db_qkv = ops.c_col_sum_bf16_w768(dqkv_total_bf16) if (ctx.has_b_qkv and needs_b_qkv) else None
                    del dqkv_total_bf16

                    if need_rms_bwd:
                        d_nodes_256_fwd, d_edges_fwd, d_gamma_fwd = ops.c_rms_split_b1_with_dgamma(
                            d_x_norm_fwd_f32, nodes_256, edges_c, gamma_c, inv_rms,
                            d_n256_b1_c, dy_edges_c,
                        )
                        del d_x_norm_fwd_f32
                    else:
                        d_nodes_256_fwd = None
                        d_edges_fwd = None
                        d_gamma_fwd = None
                else:
                    dW_qkv_fwd = None
                    db_qkv = None
                    d_gamma_fwd = None
                    d_nodes_256_fwd = d_n256_b1_c
                    d_edges_fwd = dy_edges_c

                if d_nodes_256_fwd is not None:
                    d_nodes_256_bf16 = ops.c_cast_f32_to_bf16(d_nodes_256_fwd)
                    w_con_bf16 = w_con_c.to(torch.bfloat16).contiguous()
                    if needs_nodes:
                        if dy_nodes_c is not None:
                            d_nodes_fwd = ops.bf16_gemm_add_f32(d_nodes_256_bf16, w_con_bf16, dy_nodes_c, False, False)
                        else:
                            d_nodes_fwd = ops.bf16_gemm_f32(d_nodes_256_bf16, w_con_bf16, False, False)
                    else:
                        d_nodes_fwd = None
                    dW_con_fwd = ops.bf16_gemm_f32(d_nodes_256_bf16, nodes_bf16, True, False) if needs_w_con else None
                    db_con = d_nodes_256_fwd.sum(dim=0) if needs_b_con else None
                    del d_nodes_256_bf16
                else:
                    d_nodes_fwd = dy_nodes_c if needs_nodes else None
                    dW_con_fwd = None
                    db_con = None

            if _async_exp_fwd_h is not None:
                _sm_sched_join(_async_exp_fwd_h)
            if _async_out_h is not None:
                _sm_sched_join(_async_out_h)
            if _async_qkv_fwd_h is not None:
                _sm_sched_join(_async_qkv_fwd_h)
            if _async_con_fwd_h is not None:
                _sm_sched_join(_async_con_fwd_h)
            ATTN_BF16C_OP_COUNTS["c_attn_bf16c_b2_from_fwd"] += 1
            return (
                d_nodes_fwd if needs_nodes else None,
                d_edges_fwd if needs_edges else None,
                d_lc_fwd if needs_lc else None,
                dW_con_fwd,
                db_con if needs_b_con else None,
                d_gamma_fwd if needs_gamma else None,
                dW_qkv_fwd,
                db_qkv if (ctx.has_b_qkv and needs_b_qkv) else None,
                dW_out_fwd,
                db_out if needs_b_out else None,
                dW_exp_fwd,
                db_exp if needs_b_exp else None,
                None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )

        # Exact PyTorch / FP64 reference path
        (
            nodes, edges, _lc,
            w_con, gamma, w_qkv, w_out, w_exp,
            _nodes_dup, nodes_256, inv_rms, x_norm, qkv_tok, context, nd,
            row_ptr, csr_edges, _co, _qp,
        ) = ctx.saved_tensors

        if dy_nodes is not None:
            d_nd_fwd = torch.mm(dy_nodes, w_exp)
            dW_exp_fwd = torch.mm(dy_nodes.t(), nd) if needs_w_exp else None
            db_exp = dy_nodes.sum(dim=0) if needs_b_exp else None
        else:
            d_nd_fwd = None
            dW_exp_fwd = None
            db_exp = None

        if d_nd_fwd is not None or dy_edges is not None:
            dn_part = d_nd_fwd if d_nd_fwd is not None else torch.zeros_like(nodes_256)
            de_part = dy_edges if dy_edges is not None else torch.zeros_like(edges)
            d_raw_out_fwd = torch.cat((dn_part, de_part), dim=0)
            db_out = d_raw_out_fwd.sum(dim=0) if needs_b_out else None
            d_context_fwd = torch.mm(d_raw_out_fwd, w_out)
            dW_out_fwd = torch.mm(d_raw_out_fwd.t(), context) if needs_w_out else None
            dqkv_fwd, d_lc_fwd, _, _ = _attn_core_b1_py(
                d_context_fwd, qkv_tok, ctx.P_list, row_ptr, csr_edges,
                n_nodes, n_edges, num_heads, head_dim, False,
            )
            dqkv_total = dqkv_fwd + d_qkv_b1 if d_qkv_b1 is not None else dqkv_fwd
        else:
            db_out = None
            dW_out_fwd = None
            d_lc_fwd = None
            dqkv_total = d_qkv_b1

        if dqkv_total is not None:
            d_x_norm_fwd = torch.mm(dqkv_total, w_qkv)
            dW_qkv_fwd = torch.mm(dqkv_total.t(), x_norm) if needs_w_qkv else None
            db_qkv = dqkv_total.sum(dim=0) if (ctx.has_b_qkv and needs_b_qkv) else None
            d_nodes_256_fwd, d_edges_fwd, d_gamma_fwd = _rms_split_b1_py(
                d_x_norm_fwd, nodes_256, edges, gamma, inv_rms, d_nodes256_b1, dy_edges, needs_gamma
            )
        else:
            dW_qkv_fwd = None
            db_qkv = None
            d_gamma_fwd = None
            d_nodes_256_fwd = d_nodes256_b1
            d_edges_fwd = dy_edges

        if d_nodes_256_fwd is not None:
            d_nodes_fwd = torch.mm(d_nodes_256_fwd, w_con)
            if dy_nodes is not None:
                d_nodes_fwd = d_nodes_fwd + dy_nodes
            dW_con_fwd = torch.mm(d_nodes_256_fwd.t(), nodes) if needs_w_con else None
            db_con = d_nodes_256_fwd.sum(dim=0) if needs_b_con else None
        else:
            d_nodes_fwd = dy_nodes
            dW_con_fwd = None
            db_con = None

        return (
            d_nodes_fwd if needs_nodes else None,
            d_edges_fwd if needs_edges else None,
            d_lc_fwd if needs_lc else None,
            dW_con_fwd,
            db_con if needs_b_con else None,
            d_gamma_fwd if needs_gamma else None,
            dW_qkv_fwd,
            db_qkv if (ctx.has_b_qkv and needs_b_qkv) else None,
            dW_out_fwd,
            db_out if needs_b_out else None,
            dW_exp_fwd,
            db_exp if needs_b_exp else None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


def c_attention_bf16_centered(
    nodes: torch.Tensor,
    edges: torch.Tensor,
    log_cutoff: torch.Tensor,
    w_con: torch.Tensor,
    b_con: torch.Tensor,
    gamma: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor | None,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_exp: torch.Tensor,
    b_exp: torch.Tensor,
    csr_meta,
    *,
    num_heads: int = 8,
    head_dim: int = 32,
    eps: float = RMS_EPS,
    tf32_fwd_b1: bool = True,
    cmode: int = 2,
    qside: bool = True,
    proj_dgrad_f32: bool = False,
    proj_rms: bool = False,
    proj_bf16_u_gemm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Twice-differentiable C-phase LocalAttention: TF32/FP32 Fwd+B1, centred-BF16 TC core B2, BF16-B2 projections."""
    if nodes.is_cuda and nodes.dtype == torch.float32:
        if proj_rms:
            proj_dgrad_f32 = True
        if not (nodes.ndim == 2 and edges.ndim == 2 and nodes.size(1) == 1024 and edges.size(1) == 256 and num_heads == 8 and head_dim == 32):
            proj_dgrad_f32 = True
        load_c_bf16c_attn_library()
        if _SM120_FWD_B1_ENABLED:
            _get_sm120_fwd_b1_ops()
        if proj_dgrad_f32:
            _get_epilogue_ops()
        if proj_rms:
            _get_rmsnorm_proj_ops()
    if nodes.is_cuda and nodes.dtype == torch.float32:
        nodes = _ensure_contig_aligned16(nodes)
        edges = _ensure_contig_aligned16(edges)
        log_cutoff = _ensure_contig_aligned16(log_cutoff)
        w_con = _ensure_contig_aligned16(w_con)
        b_con = _ensure_contig_aligned16(b_con)
        gamma = _ensure_contig_aligned16(gamma)
        w_qkv = _ensure_contig_aligned16(w_qkv)
        if b_qkv is not None:
            b_qkv = _ensure_contig_aligned16(b_qkv)
        w_out = _ensure_contig_aligned16(w_out)
        b_out = _ensure_contig_aligned16(b_out)
        w_exp = _ensure_contig_aligned16(w_exp)
        b_exp = _ensure_contig_aligned16(b_exp)
    nodes_next, edges_next, _, _ = _CAttnBF16CFwdNode.apply(
        nodes, edges, log_cutoff,
        w_con, b_con, gamma, w_qkv, b_qkv, w_out, b_out, w_exp, b_exp,
        csr_meta.row_ptr, csr_meta.csr_edges, csr_meta.center_order, csr_meta.quad_ptr,
        int(csr_meta.n_nodes), int(csr_meta.n_edges),
        int(csr_meta.n_gt128), int(csr_meta.n_gt64), int(csr_meta.n_gt32),
        int(csr_meta.max_len), int(csr_meta.max_len_gt64), int(csr_meta.quad_total),
        int(num_heads), int(head_dim), float(eps),
        bool(tf32_fwd_b1), int(cmode), bool(qside), bool(proj_dgrad_f32),
        bool(proj_rms), bool(proj_bf16_u_gemm),
    )
    return nodes_next, edges_next


# c_attn_impl name -> (cmode, qside, proj_dgrad_f32, proj_rms, proj_bf16_u_gemm)
CENTER_VARIANTS = {
    "bf16_centered": (2, True, False, False, False),
    "bf16_centered_mean": (2, False, False, False, False),
    "bf16_centered_meankv": (3, False, False, False, False),
    "bf16_centered_meankv_tf32dg": (3, False, True, False, False),
    "bf16_centered_meankv_tf32dg_proj": (3, False, True, True, False),
    "bf16_centered_meankv_proj_bf16gemm": (3, False, True, True, True),
    "bf16_centered_tf32dg": (2, True, True, False, False),
    "bf16_centered_refq": (1, True, False, False, False),
    "bf16_centered_ref": (1, False, False, False, False),
    "bf16_centered_none": (0, False, False, False, False),
}


def c_attention_bf16_centered_variant(impl: str):
    cmode, qside, proj_dgrad_f32, proj_rms, proj_bf16_u_gemm = CENTER_VARIANTS[impl]

    def fn(*args, **kwargs):
        return c_attention_bf16_centered(
            *args,
            cmode=cmode,
            qside=qside,
            proj_dgrad_f32=proj_dgrad_f32,
            proj_rms=proj_rms,
            proj_bf16_u_gemm=proj_bf16_u_gemm,
            **kwargs,
        )

    fn.__name__ = f"c_attention_{impl}"
    return fn
