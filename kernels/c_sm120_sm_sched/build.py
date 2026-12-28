#!/usr/bin/env python3
"""Build lib_c_sm120_sm_sched.so (CUDA Driver API Multi-Stream + Green Context engine)."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, cuda_include_flags as _cuda_inc_flags, find_cuobjdump as _find_cuobjdump, find_nvcc as _find_nvcc
import os, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
SO_PATH = HERE / "lib_c_sm120_sm_sched.so"


def main() -> None:
    import torch
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = Path(torch.__file__).resolve().parent.parent
    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    torch_inc = sp / "torch" / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = sp / "torch" / "lib"
    cudart_lib = sp / "nvidia" / "cuda_runtime" / "lib"
    triton_inc = sp / "triton" / "backends" / "nvidia" / "include"
    nvidia_incs = sorted(str(p) for p in (sp / "nvidia").glob("*/include"))

    obj = BUILD_DIR / "ops.o"
    cxx = os.environ.get("CXX", "g++")
    subprocess.run([
        cxx, "-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *_cuda_inc_flags(),
        *[f"-I{inc}" for inc in nvidia_incs],
        f"-I{triton_inc}", f"-I{torch_inc}", f"-I{torch_api_inc}",
        *_cccl_flags(),
        "-c", str(HERE / "ops.cpp"), "-o", str(obj),
    ], check=True)

    tmp_so = BUILD_DIR / "lib_c_sm120_sm_sched.so.tmp"
    subprocess.run([
        cxx, "-shared", str(obj), "-o", str(tmp_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"), "-lcuda",
    ], check=True)
    tmp_so.replace(SO_PATH)
    torch.ops.load_library(str(SO_PATH))
    assert hasattr(torch.ops.c_sm120_sm_sched, "init_green_ctx")
    print(f"[build] Built & verified {SO_PATH} ({SO_PATH.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
