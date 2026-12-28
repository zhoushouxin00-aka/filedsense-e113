"""SM120 TMA + PTX Attention Projections & Small-M Split-K GEMM extension."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_sm120_gemm_attn.so"
_LIB_LOADED = False

SM120_ATTN_PROJ_COUNTS: Counter = Counter()


def load_sm120_gemm_attn_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.sm120_gemm_attn, "smallm_tf32_gemm"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def get_sm120_attn_proj_stats() -> dict[str, int]:
    return {
        "smallm_tf32": int(SM120_ATTN_PROJ_COUNTS["smallm_tf32"]),
        "attn_out_nt_fused": int(SM120_ATTN_PROJ_COUNTS["attn_out_nt_fused"]),
        "attn_out_nn_fused": int(SM120_ATTN_PROJ_COUNTS["attn_out_nn_fused"]),
        "attn_qkv_tf32": int(SM120_ATTN_PROJ_COUNTS["attn_qkv_tf32"]),
        "attn_qkv_bf16": int(SM120_ATTN_PROJ_COUNTS["attn_qkv_bf16"]),
        "attn_qkv_bwd_fused": int(SM120_ATTN_PROJ_COUNTS["attn_qkv_bwd_fused"]),
        "fallback": int(SM120_ATTN_PROJ_COUNTS["fallback"]),
    }


def reset_sm120_attn_proj_stats() -> None:
    SM120_ATTN_PROJ_COUNTS.clear()
