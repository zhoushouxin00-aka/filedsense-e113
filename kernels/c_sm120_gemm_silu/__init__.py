"""SM120 (Blackwell) TMA 2D + PTX TF32 GEMM + Fused SiLU / Residual / Pack15 Kernels.

Opt-in C-stage accelerator for Reverse-Edge MLP (15 layers) and Geometry G (15 grouped blocks
+ stacked init), controlled via `c_sm120_silu = true` in mixprec Policy.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_sm120_gemm_silu.so"
_LIB_LOADED = False
_ENABLED = False
_SFP16_REV_EDGE_ENABLED = False

SM120_SILU_OP_COUNTS: Counter = Counter()


def is_c_sm120_silu_enabled() -> bool:
    return _ENABLED


def set_c_sm120_silu_enabled(enabled: bool) -> None:
    global _ENABLED
    flag = bool(enabled)
    if flag:
        load_c_sm120_gemm_silu_library()
    _ENABLED = flag


def is_c_sm120_sfp16_rev_edge_enabled() -> bool:
    return _SFP16_REV_EDGE_ENABLED


def set_c_sm120_sfp16_rev_edge_enabled(enabled: bool) -> None:
    global _SFP16_REV_EDGE_ENABLED
    flag = bool(enabled)
    if flag:
        load_c_sm120_gemm_silu_library()
    _SFP16_REV_EDGE_ENABLED = flag


def load_c_sm120_gemm_silu_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.c_sm120_gemm_silu, "tn_bias_silu_fwd_dual"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def record_hit(key: str) -> None:
    SM120_SILU_OP_COUNTS[key] += 1


def record_fallback(key: str = "fallback") -> None:
    SM120_SILU_OP_COUNTS["fallback"] += 1
    if key != "fallback":
        SM120_SILU_OP_COUNTS[f"fb_{key}"] += 1


def get_c_sm120_silu_stats() -> dict[str, int]:
    return {
        "rev_fwd": int(SM120_SILU_OP_COUNTS["rev_fwd"]),
        "rev_b1": int(SM120_SILU_OP_COUNTS["rev_b1"]),
        "rev_b2_b1": int(SM120_SILU_OP_COUNTS["rev_b2_b1"]),
        "rev_b2_fwd": int(SM120_SILU_OP_COUNTS["rev_b2_fwd"]),
        "geo_init_b1": int(SM120_SILU_OP_COUNTS["geo_init_b1"]),
        "geo_init_b2_fwd": int(SM120_SILU_OP_COUNTS["geo_init_b2_fwd"]),
        "geo_blk_fwd": int(SM120_SILU_OP_COUNTS["geo_blk_fwd"]),
        "geo_blk_b1": int(SM120_SILU_OP_COUNTS["geo_blk_b1"]),
        "geo_blk_b2_b1": int(SM120_SILU_OP_COUNTS["geo_blk_b2_b1"]),
        "geo_blk_b2_fwd": int(SM120_SILU_OP_COUNTS["geo_blk_b2_fwd"]),
        "fallback": int(SM120_SILU_OP_COUNTS["fallback"]),
    }


def reset_c_sm120_silu_stats() -> None:
    SM120_SILU_OP_COUNTS.clear()


def format_c_sm120_silu_stats(rank: str = "0") -> str:
    st = get_c_sm120_silu_stats()
    return (
        f"E113_C_SM120_SILU rank={rank} "
        f"rev_fwd={st['rev_fwd']} rev_b1={st['rev_b1']} "
        f"rev_b2_b1={st['rev_b2_b1']} rev_b2_fwd={st['rev_b2_fwd']} "
        f"geo_init_b1={st['geo_init_b1']} geo_init_b2_fwd={st['geo_init_b2_fwd']} "
        f"geo_blk_fwd={st['geo_blk_fwd']} geo_blk_b1={st['geo_blk_b1']} "
        f"geo_blk_b2_b1={st['geo_blk_b2_b1']} geo_blk_b2_fwd={st['geo_blk_b2_fwd']} "
        f"fallback={st['fallback']}"
    )


__all__ = [
    "SM120_SILU_OP_COUNTS",
    "is_c_sm120_silu_enabled",
    "set_c_sm120_silu_enabled",
    "load_c_sm120_gemm_silu_library",
    "record_hit",
    "record_fallback",
    "get_c_sm120_silu_stats",
    "reset_c_sm120_silu_stats",
    "format_c_sm120_silu_stats",
]
