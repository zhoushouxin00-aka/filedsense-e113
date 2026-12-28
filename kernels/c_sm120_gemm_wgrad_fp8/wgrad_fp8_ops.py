"""SM120a Native MXFP8 / FP8-Tile16x32 + Pure Pre-Quantized MXFP8 Full-TMA Persistent Stream-K Wgrad ops."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
from typing import Optional, Tuple, Union
import torch

_SO_PATH = Path(__file__).resolve().parent / "lib_c_sm120_gemm_wgrad_fp8.so"
_LIB_LOADED = False

VALID_FP8_MODES = ("none", "mxfp8", "fp8_tile")
_POLICY_MODE: Optional[str] = None
_FUSED_MXFP8_POLICY: Optional[bool] = None

SM120_WGRAD_FP8_COUNTS: Counter[str] = Counter()

Mxfp8Pair = Tuple[torch.Tensor, torch.Tensor]


def load_sm120_wgrad_fp8_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops, "c_sm120_gemm_wgrad_fp8") or not hasattr(
        torch.ops.c_sm120_gemm_wgrad_fp8, "wgrad_pure_single"
    ):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {_SO_PATH}. Build it with: python kernels/c_sm120_gemm_wgrad_fp8/build.py"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def set_sm120_wgrad_fp8_mode(mode: str) -> None:
    global _POLICY_MODE
    m = str(mode).strip().lower()
    if m not in VALID_FP8_MODES:
        raise ValueError(f"c_sm120_wgrad_fp8 must be one of {VALID_FP8_MODES}, got {mode!r}")
    if m != "none":
        load_sm120_wgrad_fp8_library()
    _POLICY_MODE = m


def get_sm120_wgrad_fp8_mode() -> str:
    if _POLICY_MODE is not None:
        return _POLICY_MODE
    v = os.environ.get("E113_C_SM120_WGRAD_FP8", "none").strip().lower()
    return v if v in VALID_FP8_MODES else "none"


def set_sm120_mxfp8_wgrad_fused(enabled: bool) -> None:
    global _FUSED_MXFP8_POLICY
    flag = bool(enabled)
    if flag:
        load_sm120_wgrad_fp8_library()
    _FUSED_MXFP8_POLICY = flag


def is_sm120_mxfp8_wgrad_fused() -> bool:
    if _FUSED_MXFP8_POLICY is not None:
        return _FUSED_MXFP8_POLICY
    v = os.environ.get("E113_C_SM120_MXFP8_WGRAD_FUSED", "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def reset_sm120_wgrad_fp8_counts() -> None:
    SM120_WGRAD_FP8_COUNTS.clear()


def is_mxfp8_pair(x: object) -> bool:
    return isinstance(x, tuple) and len(x) == 2


def can_use_sm120_wgrad_fp8(a: torch.Tensor, b: torch.Tensor, k_total: Optional[int] = None) -> bool:
    if not (a.is_cuda and b.is_cuda):
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False
    if a.shape[0] != b.shape[0]:
        return False
    m = a.shape[1]
    n = b.shape[1]
    if m == 0 or n == 0 or (m & 127) != 0 or (n & 127) != 0:
        return False
    if not (a.is_contiguous() and b.is_contiguous()):
        return False
    if (a.data_ptr() & 15) != 0 or (b.data_ptr() & 15) != 0:
        return False
    kt = a.shape[0] if k_total is None else k_total
    if kt <= 1600 and (m * n) <= 393216:
        return False
    return True


def quant_bf16_to_mxfp8(x: torch.Tensor) -> Mxfp8Pair:
    load_sm120_wgrad_fp8_library()
    SM120_WGRAD_FP8_COUNTS["q_bf16"] += 1
    return torch.ops.c_sm120_gemm_wgrad_fp8.quant_bf16_to_mxfp8(x)


def quant_f32_to_mxfp8(x: torch.Tensor) -> Mxfp8Pair:
    load_sm120_wgrad_fp8_library()
    SM120_WGRAD_FP8_COUNTS["q_f32"] += 1
    return torch.ops.c_sm120_gemm_wgrad_fp8.quant_f32_to_mxfp8(x)


def sm120_pure_mxfp8_wgrad_f32(
    a_mx: Mxfp8Pair,
    b_mx: Mxfp8Pair,
    out: Optional[torch.Tensor] = None,
    beta_one: bool = False,
    sm_limit: Optional[int] = None,
    tile_mode: int = 0,
) -> torch.Tensor:
    load_sm120_wgrad_fp8_library()
    suf = "b1" if beta_one else "s"
    SM120_WGRAD_FP8_COUNTS[f"pure_{suf}"] += 1
    return torch.ops.c_sm120_gemm_wgrad_fp8.wgrad_pure_single(
        a_mx[0], a_mx[1], b_mx[0], b_mx[1],
        out, 1 if beta_one else 0,
        int(sm_limit) if (sm_limit is not None and sm_limit > 0) else 0,
        int(tile_mode),
    )


def sm120_pure_mxfp8_wgrad_dual_f32(
    a1_mx: Mxfp8Pair,
    b1_mx: Mxfp8Pair,
    a2_mx: Mxfp8Pair,
    b2_mx: Mxfp8Pair,
    out: Optional[torch.Tensor] = None,
    beta_one: bool = False,
    sm_limit: Optional[int] = None,
    tile_mode: int = 0,
) -> torch.Tensor:
    load_sm120_wgrad_fp8_library()
    suf = "_b1" if beta_one else ""
    SM120_WGRAD_FP8_COUNTS[f"pure_dual{suf}"] += 1
    return torch.ops.c_sm120_gemm_wgrad_fp8.wgrad_pure_dual(
        a1_mx[0], a1_mx[1], b1_mx[0], b1_mx[1],
        a2_mx[0], a2_mx[1], b2_mx[0], b2_mx[1],
        out, 1 if beta_one else 0,
        int(sm_limit) if (sm_limit is not None and sm_limit > 0) else 0,
        int(tile_mode),
    )


def sm120_fp8_wgrad_f32(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    beta_one: bool = False,
    mode: str = "mxfp8",
    sm_limit: Optional[int] = None,
) -> torch.Tensor:
    load_sm120_wgrad_fp8_library()
    if mode == "prequant":
        mode_id = 2
    elif mode == "fp8_tile":
        mode_id = 1
    else:
        mode_id = 0
    suf = "b1" if beta_one else "s"
    SM120_WGRAD_FP8_COUNTS[f"{mode}_{suf}"] += 1
    return torch.ops.c_sm120_gemm_wgrad_fp8.wgrad_single(
        a, b, out, 1 if beta_one else 0, mode_id, int(sm_limit) if (sm_limit is not None and sm_limit > 0) else 0
    )


def sm120_fp8_wgrad_dual_f32(
    a1: torch.Tensor,
    b1: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    beta_one: bool = False,
    mode: str = "mxfp8",
    sm_limit: Optional[int] = None,
) -> torch.Tensor:
    load_sm120_wgrad_fp8_library()
    if mode == "prequant":
        mode_id = 2
    elif mode == "fp8_tile":
        mode_id = 1
    else:
        mode_id = 0
    suf = "_b1" if beta_one else ""
    SM120_WGRAD_FP8_COUNTS[f"{mode}_dual{suf}"] += 1
    return torch.ops.c_sm120_gemm_wgrad_fp8.wgrad_dual(
        a1, b1, a2, b2, out, 1 if beta_one else 0, mode_id, int(sm_limit) if (sm_limit is not None and sm_limit > 0) else 0
    )
