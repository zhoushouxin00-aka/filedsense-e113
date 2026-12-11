"""Python loader for self-adjoint varlen CUTLASS backward & live-row extraction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_library(path: str | Path | None = None):
    if path is None:
        path = (
            Path(__file__).resolve().parents[5]
            / "other-optimization"
            / "captures"
            / "nc-ghost-cutlass-b1-sm120.so"
        )
    resolved = Path(path).resolve(strict=True)
    torch.ops.load_library(str(resolved))
    return torch.ops.e113_ghost_cutlass_b1
