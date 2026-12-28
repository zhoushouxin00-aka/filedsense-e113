"""Python wrapper & runtime toggle for SM120a Mean-KV Attention Core B2 + B1-in-B2."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import Optional
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_sm120_attn_b2.so"
_LIB_LOADED = False
_ENABLED: Optional[bool] = None
_OVERLAP_BUCKETS: bool = True

SM120_ATTN_B2_COUNTS: Counter[str] = Counter()


def load_c_sm120_attn_b2_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_sm120_attn_b2, "c_attn_b2_sm120"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {_SO_PATH}; build with: python kernels/c_sm120_attn_b2/build.py"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def set_c_sm120_attn_b2_enabled(enabled: bool, overlap_buckets: bool = True) -> None:
    global _ENABLED, _OVERLAP_BUCKETS
    _ENABLED = bool(enabled)
    _OVERLAP_BUCKETS = bool(overlap_buckets)
    if _ENABLED:
        load_c_sm120_attn_b2_library()


def is_c_sm120_attn_b2_enabled() -> bool:
    if _ENABLED is not None:
        return _ENABLED
    return os.environ.get("E113_C_SM120_ATTN_B2", "0").strip().lower() in ("1", "true", "yes", "on")


def get_sm120_attn_b2_stats() -> dict[str, int]:
    return dict(SM120_ATTN_B2_COUNTS)


def reset_sm120_attn_b2_stats() -> None:
    SM120_ATTN_B2_COUNTS.clear()


_SUPPORTS_RDP: Optional[bool] = None


def supports_c_sm120_attn_b2_rdp() -> bool:
    """Return True if loaded lib_c_sm120_attn_b2.so exports optional Tensor? dP/dL ABI (P1-4)."""
    global _SUPPORTS_RDP
    if _SUPPORTS_RDP is not None:
        return _SUPPORTS_RDP
    load_c_sm120_attn_b2_library()
    schema = torch.ops.c_sm120_attn_b2.c_attn_b2_sm120.default._schema
    arg_map = {a.name: str(a.type) for a in schema.arguments}
    _SUPPORTS_RDP = (
        ("Optional" in arg_map.get("dP", ""))
        and ("Optional" in arg_map.get("dL", ""))
        and ("num_heads" in arg_map)
        and ("head_dim" in arg_map)
    )
    return _SUPPORTS_RDP


def run_c_attn_b2_sm120(
    qkv_f32: torch.Tensor,
    grad_out_f32: torch.Tensor,
    P: torch.Tensor,
    dP: Optional[torch.Tensor],
    dL: Optional[torch.Tensor],
    u_qkv_f32: torch.Tensor,
    u_log_cutoff: Optional[torch.Tensor],
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    center_order: torch.Tensor,
    quad_ptr: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    n_gt128: int,
    n_gt64: int,
    n_gt32: int,
    max_len: int,
    quad_total: int,
    out_g_bf16: bool,
    cmode: int,
    qside: bool,
    num_heads: int = 8,
    head_dim: int = 32,
):
    if n_nodes < 0 or n_edges < 0:
        raise ValueError(f"run_c_attn_b2_sm120: n_nodes ({n_nodes}) and n_edges ({n_edges}) must be >= 0")
    if n_nodes == 0 and n_edges > 0:
        raise ValueError(f"run_c_attn_b2_sm120: n_edges ({n_edges}) must be 0 when n_nodes == 0")
    if num_heads < 1 or num_heads > 64 or head_dim < 1 or head_dim > 64:
        raise ValueError(f"run_c_attn_b2_sm120: unsupported num_heads={num_heads}, head_dim={head_dim}")
    if n_nodes > 0:
        min_quad_total = n_nodes + 3 * n_edges
        if quad_total < min_quad_total or quad_total < 1:
            raise ValueError(
                f"run_c_attn_b2_sm120: quad_total ({quad_total}) must be >= n_nodes + 3*n_edges ({min_quad_total})"
            )
        req_p = quad_total * num_heads
        dP_absent = (dP is None) or (dP.numel() == 0)
        dL_absent = (dL is None) or (dL.numel() == 0)
        if dP_absent != dL_absent:
            raise ValueError(
                "run_c_attn_b2_sm120: asymmetric dP/dL (one absent/empty and one non-empty)"
            )
        if dP_absent and dL_absent:
            dP = None
            dL = None
        else:
            if dP.numel() < req_p or dL.numel() < req_p:
                raise ValueError(
                    f"run_c_attn_b2_sm120: dP/dL numel must be >= {req_p}, "
                    f"got dP={dP.numel()}, dL={dL.numel()}"
                )
    is_gen = (num_heads != 8) or (head_dim != 32)
    if cmode == 3 and (not qside) and (n_gt128 == 0 or is_gen):
        load_c_sm120_attn_b2_library()
        if (dP is None or dL is None) and (not supports_c_sm120_attn_b2_rdp()):
            raise RuntimeError(
                "Loaded lib_c_sm120_attn_b2.so uses stale pre-ABI without optional dP/dL; "
                "rebuild with: python kernels/c_sm120_attn_b2/build.py"
            )
        SM120_ATTN_B2_COUNTS["b2"] += 1
        return torch.ops.c_sm120_attn_b2.c_attn_b2_sm120(
            qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff,
            row_ptr, csr_edges, center_order, quad_ptr,
            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
            out_g_bf16, True, _OVERLAP_BUCKETS, num_heads, head_dim,
        )
    if is_gen:
        raise ValueError(
            f"run_c_attn_b2_sm120: generalized (H={num_heads}, Dh={head_dim}) requires cmode=3, qside=False "
            f"(got cmode={cmode}, qside={qside})"
        )
    if dP is None or dL is None:
        raise ValueError(
            "run_c_attn_b2_sm120: fallback to c_bf16c_attn requires non-None, non-empty dP and dL "
            f"(n_gt128={n_gt128}, cmode={cmode}, qside={qside})"
        )
    if n_nodes < 0 or n_edges < 0 or quad_total < 0:
        raise ValueError(f"run_c_attn_b2_sm120: invalid metadata n_nodes={n_nodes}, n_edges={n_edges}, quad_total={quad_total}")
    if n_nodes > 0 and P.numel() < quad_total * 8:
        raise ValueError(f"run_c_attn_b2_sm120: fallback requires P.numel() >= {quad_total * 8}, got {P.numel()}")
    if n_nodes > 0 and (dP.numel() < quad_total * 8 or dL.numel() < quad_total * 8):
        raise ValueError(
            f"run_c_attn_b2_sm120: fallback requires dP/dL numel >= {quad_total * 8}, "
            f"got dP={dP.numel()}, dL={dL.numel()}"
        )
    SM120_ATTN_B2_COUNTS["fallback"] += 1
    return torch.ops.c_bf16c_attn.c_attn_b2_bf16c(
        qkv_f32, grad_out_f32, P, dP, dL, u_qkv_f32, u_log_cutoff,
        row_ptr, csr_edges, center_order, quad_ptr,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
        out_g_bf16, cmode, qside,
    )


def run_c_attn_b1_b2_sm120(
    grad_out_f32: torch.Tensor,
    qkv_f32: torch.Tensor,
    P: torch.Tensor,
    prior_dqkv_f32: Optional[torch.Tensor],
    row_ptr: torch.Tensor,
    csr_edges: torch.Tensor,
    center_order: torch.Tensor,
    quad_ptr: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    n_gt128: int,
    n_gt64: int,
    n_gt32: int,
    max_len: int,
    quad_total: int,
    out_bf16: bool,
    cmode: int,
    qside: bool,
    num_heads: int = 8,
    head_dim: int = 32,
):
    is_gen = (num_heads != 8) or (head_dim != 32)
    if cmode == 3 and (not qside) and (n_gt128 == 0 or is_gen):
        load_c_sm120_attn_b2_library()
        SM120_ATTN_B2_COUNTS["b1_b2"] += 1
        return torch.ops.c_sm120_attn_b2.c_attn_b1_b2_sm120(
            grad_out_f32, qkv_f32, P, prior_dqkv_f32,
            row_ptr, csr_edges, center_order, quad_ptr,
            n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
            out_bf16, True, _OVERLAP_BUCKETS, num_heads, head_dim,
        )
    if is_gen:
        raise ValueError(
            f"run_c_attn_b1_b2_sm120: generalized (H={num_heads}, Dh={head_dim}) requires cmode=3, qside=False"
        )
    if n_nodes < 0 or n_edges < 0 or quad_total < 0:
        raise ValueError(f"run_c_attn_b1_b2_sm120: invalid metadata n_nodes={n_nodes}, n_edges={n_edges}, quad_total={quad_total}")
    if n_nodes > 0 and P.numel() < quad_total * 8:
        raise ValueError(f"run_c_attn_b1_b2_sm120: fallback requires P.numel() >= {quad_total * 8}, got {P.numel()}")
    SM120_ATTN_B2_COUNTS["fallback"] += 1
    return torch.ops.c_bf16c_attn.c_attn_b1_b2_bf16c(
        grad_out_f32, qkv_f32, P, prior_dqkv_f32,
        row_ptr, csr_edges, center_order, quad_ptr,
        n_nodes, n_edges, n_gt128, n_gt64, n_gt32, max_len, quad_total,
        out_bf16, cmode, qside,
    )
