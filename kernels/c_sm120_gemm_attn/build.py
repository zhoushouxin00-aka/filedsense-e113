#!/usr/bin/env python3
"""Build lib_sm120_gemm_attn.so (CUDA 13.1 sm_120a TMA + PTX CUBIN via nvcc + C++17 ATen)."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, cuda_include_flags as _cuda_inc_flags, find_cuobjdump as _find_cuobjdump, find_nvcc as _find_nvcc

import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120.cubin"
CUBIN_HEADER = BUILD_DIR / "kernels_sm120_cubin.h"
SO_PATH = HERE / "lib_sm120_gemm_attn.so"
NVCC = _find_nvcc()


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def compile_cubin_nvcc(cu_path: Path, cubin_path: Path, header_path: Path) -> bytes:
    cmd = [
        NVCC,
        "-arch=sm_120a",
        "-cubin",
        "-O3",
        "-std=c++17",
        "--ptxas-options=-v",
        f"-I{HERE}",
        str(cu_path),
        "-o",
        str(cubin_path),
    ]
    print("[build] Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, flush=True)
    if res.stderr:
        print(res.stderr, flush=True)

    cubin = cubin_path.read_bytes()
    hex_lines = [
        "  " + ", ".join(f"0x{b:02x}" for b in cubin[i : i + 16]) + ","
        for i in range(0, len(cubin), 16)
    ]
    header_path.write_text(
        "#pragma once\n#include <cstddef>\n"
        f"static constexpr size_t kKernelsSm120CubinSize = {len(cubin)};\n"
        "alignas(16) static const unsigned char kKernelsSm120Cubin[] = {\n"
        + "\n".join(hex_lines)
        + "\n};\n"
    )
    print(f"[build] Wrote {cubin_path} ({len(cubin)} bytes)", flush=True)
    return cubin


def inspect_cubin_resources(cubin_path: Path) -> None:
    for cand in ([_find_cuobjdump()] if _find_cuobjdump() else []):
        if Path(cand).is_file():
            out = subprocess.check_output([cand, "--dump-resource-usage", str(cubin_path)], text=True)
            print(out.strip(), flush=True)
            return


def compile_and_link_cpp(cpp_path: Path, so_path: Path, sp: Path) -> None:
    import torch

    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    torch_inc = sp / "torch" / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = sp / "torch" / "lib"
    cudart_lib = sp / "nvidia" / "cuda_runtime" / "lib"
    nvidia_incs = sorted(str(p) for p in (sp / "nvidia").glob("*/include"))

    obj_path = BUILD_DIR / "ops.o"
    cxx = os.environ.get("CXX", "g++")
    subprocess.run([
        cxx, "-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-I{BUILD_DIR}", *_cuda_inc_flags(),
        *[f"-I{inc}" for inc in nvidia_incs],
        f"-I{torch_inc}", f"-I{torch_api_inc}",
        *_cccl_flags(),
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-c", str(cpp_path), "-o", str(obj_path),
    ], check=True)

    tmp_so = BUILD_DIR / "lib_sm120_gemm_attn.so.tmp"
    subprocess.run([
        cxx, "-shared", str(obj_path), "-o", str(tmp_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"), "-lcuda",
    ], check=True)
    tmp_so.replace(so_path)
    print(f"[build] Built {so_path} ({so_path.stat().st_size} bytes)", flush=True)


def verify_load(so_path: Path) -> None:
    import torch
    torch.ops.load_library(str(so_path))
    ns = torch.ops.sm120_gemm_attn
    expected = [
        "smallm_tf32_gemm",
        "attn_out_nt_fused_split",
        "attn_out_nn_fused_join",
        "attn_qkv_tf32_nt",
        "attn_qkv_bf16_nn_f32",
        "attn_qkv_bwd_nn_fused",
        "attn_out_nt_fused_split_mxfp8",
        "attn_out_nn_fused_join_mxfp8",
        "attn_qkv_bwd_nn_fused_mxfp8",
    ]
    for name in expected:
        assert hasattr(ns, name), f"Missing op sm120_gemm_attn.{name}"
    print(f"[build] Verified torch.ops.load_library OK ({len(expected)} ops registered)", flush=True)


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = _find_site_packages()
    compile_cubin_nvcc(HERE / "kernels.cu", CUBIN_PATH, CUBIN_HEADER)
    inspect_cubin_resources(CUBIN_PATH)
    compile_and_link_cpp(HERE / "ops.cpp", SO_PATH, sp)
    verify_load(SO_PATH)


if __name__ == "__main__":
    main()
