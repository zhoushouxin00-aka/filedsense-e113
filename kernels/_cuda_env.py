"""Portable CUDA toolchain & header discovery for E113 SM120 extension builds."""
from __future__ import annotations

import os
from pathlib import Path
import shutil


def _cuda_roots() -> list[Path]:
    """Return existing CUDA installation roots in priority order."""
    candidates: list[Path] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    nvcc_env = os.environ.get("NVCC")
    if nvcc_env:
        p = Path(nvcc_env)
        if p.parent.name == "bin":
            candidates.append(p.parent.parent)
    try:
        from torch.utils.cpp_extension import CUDA_HOME as _TORCH_CUDA_HOME

        if _TORCH_CUDA_HOME:
            candidates.append(Path(_TORCH_CUDA_HOME))
    except Exception:
        pass
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        p = Path(which_nvcc).resolve()
        if p.parent.name == "bin":
            candidates.append(p.parent.parent)
    candidates.append(Path("/usr/local/cuda"))
    usr_local = Path("/usr/local")
    if usr_local.is_dir():
        for d in sorted(usr_local.glob("cuda-*"), reverse=True):
            if d.is_dir():
                candidates.append(d)

    seen: set[Path] = set()
    out: list[Path] = []
    for cand in candidates:
        try:
            res = cand.resolve()
        except OSError:
            continue
        if res.is_dir() and res not in seen:
            seen.add(res)
            out.append(res)
    return out


def find_cuda_bin(name: str) -> str | None:
    """Locate a CUDA binary (e.g. 'nvcc' or 'cuobjdump') without hardcoded user paths."""
    env_override = os.environ.get(name.upper())
    if env_override and Path(env_override).is_file():
        return env_override
    for root in _cuda_roots():
        cand = root / "bin" / name
        if cand.is_file():
            return str(cand)
    found = shutil.which(name)
    return found if found else None


def find_nvcc() -> str:
    """Locate nvcc or raise FileNotFoundError."""
    nvcc = find_cuda_bin("nvcc")
    if nvcc is None:
        raise FileNotFoundError(
            "Unable to locate 'nvcc'. Install CUDA Toolkit >= 12.8 or set CUDA_HOME / NVCC."
        )
    return nvcc


def find_cuobjdump() -> str | None:
    """Locate cuobjdump if installed."""
    return find_cuda_bin("cuobjdump")


def cuda_include_flags() -> list[str]:
    """Return ['-I', ...] flags for every discovered CUDA Toolkit include directory."""
    flags: list[str] = []
    seen: set[Path] = set()
    for root in _cuda_roots():
        for rel in ("include", "targets/x86_64-linux/include"):
            inc = root / rel
            if inc.is_dir():
                res = inc.resolve()
                if res not in seen:
                    seen.add(res)
                    flags.extend(["-I", str(res)])
    return flags


def cccl_include_flags() -> list[str]:
    """Return ['-isystem', ...] flags for CCCL & CUDA Toolkit headers (including CUDA 12.8 include/nv/target)."""
    flags: list[str] = []
    seen: set[Path] = set()
    for root in _cuda_roots():
        for rel in (
            "targets/x86_64-linux/include/cccl",
            "include/cccl",
            "targets/x86_64-linux/include",
            "include",
        ):
            inc = root / rel
            if inc.is_dir():
                res = inc.resolve()
                if res not in seen:
                    seen.add(res)
                    flags.extend(["-isystem", str(res)])
    return flags
