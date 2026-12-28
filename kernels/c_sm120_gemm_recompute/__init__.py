from __future__ import annotations

from collections import Counter
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_c_sm120_gemm_recompute.so"
_LOADED = False
_MODE = "none"

SM120_RECOMPUTE_COUNTS: Counter = Counter()


def load_sm120_gemm_recompute_library() -> None:
    global _LOADED
    if _LOADED:
        return
    if not hasattr(torch.ops.c_sm120_gemm_recompute, "tf32_w1_swiglu_fwd_nop"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {_SO_PATH}. Build with: python {_HERE / build.py}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LOADED = True


def set_sm120_recompute_mode(mode: str) -> None:
    global _MODE
    mode = str(mode or "none").lower()
    if mode not in ("none", "tf32", "bf16", "bf16_dh"):
        raise ValueError(f"Invalid c_sm120_recompute mode: {mode!r}")
    if mode != "none":
        load_sm120_gemm_recompute_library()
    _MODE = mode


def get_sm120_recompute_mode() -> str:
    return _MODE


def reset_sm120_recompute_stats() -> None:
    SM120_RECOMPUTE_COUNTS.clear()


def format_sm120_recompute_stats(rank: str = "0") -> str:
    keys = (
        "edge_fwd_nop", "edge_b1_rec", "edge_b2b1_dual", "edge_b2fwd_rec",
        "rev_fwd_nop", "rev_b1_rec", "rev_b2b1_dual", "rev_b2fwd_rec",
        "fallback",
    )
    parts = [f"{k}={int(SM120_RECOMPUTE_COUNTS[k])}" for k in keys]
    return f"E113_C_SM120_RECOMPUTE rank={rank} mode={_MODE} " + " ".join(parts)

import weakref

try:
    from mixprec.weight_epoch import get_weight_epoch as _get_weight_epoch
except Exception:
    def _get_weight_epoch() -> int:
        return 0

_BF16_W_CACHE: dict[int, tuple] = {}


def get_bf16_weight_nn(w: torch.Tensor) -> torch.Tensor:
    if not w.is_cuda or torch.cuda.is_current_stream_capturing():
        return w.detach().to(torch.bfloat16).contiguous()
    wid = id(w)
    ver = int(w._version)
    epoch = _get_weight_epoch()
    ptr = w.data_ptr()
    shp = tuple(w.shape)
    dev_idx = int(w.device.index)
    entry = _BF16_W_CACHE.get(wid)
    if entry is not None:
        ref, c_ver, c_epoch, c_ptr, c_shape, c_dev, c_out = entry
        if ref() is w and c_ptr == ptr and c_shape == shp and c_dev == dev_idx:
            if c_ver == ver and c_epoch == epoch:
                return c_out
            c_out.copy_(w.detach())
            _BF16_W_CACHE[wid] = (ref, ver, epoch, ptr, shp, dev_idx, c_out)
            return c_out
    if len(_BF16_W_CACHE) > 256:
        dead = [k for k, v in _BF16_W_CACHE.items() if v[0]() is None]
        for k in dead:
            _BF16_W_CACHE.pop(k, None)
        if len(_BF16_W_CACHE) > 256:
            _BF16_W_CACHE.clear()
    out = w.detach().to(torch.bfloat16).contiguous()
    _BF16_W_CACHE[wid] = (weakref.ref(w), ver, epoch, ptr, shp, dev_idx, out)
    return out
