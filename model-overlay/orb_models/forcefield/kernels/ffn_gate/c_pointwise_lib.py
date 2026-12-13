"""Load the prebuilt SM120 exact float4 C pointwise & bucket-pack library."""

from pathlib import Path
import torch

_LOADED = False
_LIB_PATH = (
    Path(__file__).resolve().parents[5]
    / "other-optimization"
    / "captures"
    / "c-pointwise-exact-sm120.so"
)


def ensure_c_pointwise_loaded() -> bool:
    global _LOADED
    if _LOADED:
        return True
    if hasattr(torch.ops.e113_c_pointwise_exact, "gate_forward"):
        _LOADED = True
        return True
    if _LIB_PATH.is_file():
        torch.ops.load_library(str(_LIB_PATH))
        _LOADED = True
        return True
    return False
