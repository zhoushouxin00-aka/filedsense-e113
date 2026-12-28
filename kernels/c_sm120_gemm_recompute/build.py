#!/usr/bin/env python3
"""Build lib_c_sm120_gemm_recompute.so + kernels_sm120a.cubin (CUDA 13.1 sm_120a TMA+PTX)."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import (
    cccl_include_flags as _cccl_flags,
    cuda_include_flags as _cuda_inc_flags,
    find_cuobjdump as _find_cuobjdump,
    find_nvcc as _find_nvcc,
)

import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = HERE / "kernels_sm120a.cubin"
SO_PATH = HERE / "lib_c_sm120_gemm_recompute.so"
NVCC = _find_nvcc()


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def compile_cubin() -> None:
    cmd = [
        NVCC,
        "-arch=sm_120a",
        "-cubin",
        "-O3",
        "--std=c++17",
        "--ptxas-options=-v",
        str(HERE / "kernels.cu"),
        "-o",
        str(CUBIN_PATH),
    ]
    print("[build]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    cuobjdump = Path(NVCC).with_name("cuobjdump")
    if cuobjdump.is_file():
        out = subprocess.check_output([str(cuobjdump), "--dump-resource-usage", str(CUBIN_PATH)], text=True)
        print(out.strip(), flush=True)


def compile_and_link_cpp(sp: Path) -> None:
    import torch

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    torch_inc = sp / "torch" / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = sp / "torch" / "lib"
    cudart_lib = sp / "nvidia" / "cuda_runtime" / "lib"

    obj_path = BUILD_DIR / "ops.o"
    cxx = os.environ.get("CXX", "g++")
    nvidia_incs = sorted(str(p) for p in (sp / "nvidia").glob("*/include"))

    compile_cmd = [
        cxx, "-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *_cuda_inc_flags(),
        *[f"-I{inc}" for inc in nvidia_incs],
        f"-I{torch_inc}",
        f"-I{torch_api_inc}",
        *_cccl_flags(),
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-c", str(HERE / "ops.cpp"),
        "-o", str(obj_path),
    ]
    print("[build] Compiling ops.cpp ...", flush=True)
    subprocess.run(compile_cmd, check=True)

    tmp_so = BUILD_DIR / "lib_c_sm120_gemm_recompute.so.tmp"
    link_cmd = [
        cxx, "-shared", str(obj_path), "-o", str(tmp_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"),
        "-lcuda", "-ldl",
    ]
    print("[build] Linking lib_c_sm120_gemm_recompute.so ...", flush=True)
    subprocess.run(link_cmd, check=True)
    tmp_so.replace(SO_PATH)
    print(f"[build] Done: {SO_PATH} ({SO_PATH.stat().st_size} bytes)", flush=True)


def main() -> None:
    sp = _find_site_packages()
    compile_cubin()
    compile_and_link_cpp(sp)


if __name__ == "__main__":
    main()
