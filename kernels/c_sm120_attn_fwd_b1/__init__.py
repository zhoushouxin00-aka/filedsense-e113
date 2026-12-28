from __future__ import annotations

from collections import Counter
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_sm120_attn_fwd_b1.so"
_LIB_LOADED = False

SM120_ATTN_FWD_B1_COUNTS: Counter = Counter()


def load_sm120_attn_fwd_b1_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.sm120_attn_fwd_b1, "c_attn_fwd"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def get_sm120_attn_fwd_b1_stats() -> dict[str, int]:
    return {k: int(v) for k, v in sorted(SM120_ATTN_FWD_B1_COUNTS.items())}


def reset_sm120_attn_fwd_b1_stats() -> None:
    SM120_ATTN_FWD_B1_COUNTS.clear()
