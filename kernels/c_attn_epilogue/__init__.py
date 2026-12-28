"""Stage-1 fused Attention RMSNorm + cast/colsum/split epilogue kernels (sm_120)."""
from __future__ import annotations

from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_SO_PATH = _HERE / "lib_attn_rms_cast_opt.so"
_LIB_LOADED = False


def load_c_attn_epilogue_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops.attn_rms_cast_opt, "c_rms_join_fwd_f32_and_bf16_opt"):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing compiled extension {_SO_PATH}. Build with: "
                f"TORCH_CUDA_ARCH_LIST=12.0 python {_HERE / 'build.py'}"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


__all__ = ["load_c_attn_epilogue_library"]
