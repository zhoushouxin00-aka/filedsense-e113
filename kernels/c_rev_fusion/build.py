#!/usr/bin/env python3
"""Build lib_c_rev_fusion.so (CUDA 12.8 sm_120 CUBIN via NVRTC + C++17 ATen).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, cuda_include_flags as _cuda_inc_flags, find_cuobjdump as _find_cuobjdump, find_nvcc as _find_nvcc

import ctypes
import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120.cubin"
CUBIN_HEADER = BUILD_DIR / "kernels_sm120_cubin.h"
SO_PATH = HERE / "lib_c_rev_fusion.so"
ARCH = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def compile_cubin_nvrtc(cu_path: Path, cubin_path: Path, header_path: Path, sp: Path) -> bytes:
    nvrtc_lib = sp / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
    nvrtc = ctypes.CDLL(str(nvrtc_lib))
    maj, minv = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))

    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode(), 0, None, None) == 0

    sm_arch = f"sm_{ARCH.replace('.', '')}".encode()
    opts_list = [b"--gpu-architecture=" + sm_arch, b"--std=c++17"]
    opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
    print(f"[build] NVRTC {maj.value}.{minv.value} compiling {cu_path.name} -> {sm_arch.decode()} CUBIN", flush=True)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts)

    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    if log_sz.value > 1:
        log = ctypes.create_string_buffer(log_sz.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        print(log.value.decode("utf-8", errors="replace"), flush=True)
    if rc != 0:
        raise RuntimeError(f"nvrtcCompileProgram failed: rc={rc}")

    sz = ctypes.c_size_t()
    assert nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0
    buf = ctypes.create_string_buffer(sz.value)
    assert nvrtc.nvrtcGetCUBIN(prog, buf) == 0
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    cubin = buf.raw
    cubin_path.write_bytes(cubin)
    hex_lines = ["  " + ", ".join(f"0x{b:02x}" for b in cubin[i : i + 16]) + "," for i in range(0, len(cubin), 16)]
    header_path.write_text(
        "#pragma once\n#include <cstddef>\n"
        f"static constexpr size_t kKernelsSm120CubinSize = {len(cubin)};\n"
        "alignas(16) static const unsigned char kKernelsSm120Cubin[] = {\n"
        + "\n".join(hex_lines) + "\n};\n"
    )
    print(f"[build] Wrote {cubin_path} ({len(cubin)} bytes)", flush=True)
    return cubin


def inspect_cubin_resources(cubin_path: Path) -> None:
    for cand in ([_find_cuobjdump()] if _find_cuobjdump() else []):
        if Path(cand).is_file():
            print(subprocess.check_output([cand, "--dump-resource-usage", str(cubin_path)], text=True).strip(), flush=True)
            return


def compile_and_link_cpp(cpp_path: Path, so_path: Path, sp: Path) -> None:
    import torch

    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    torch_inc = sp / "torch" / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = sp / "torch" / "lib"
    cudart_lib = sp / "nvidia" / "cuda_runtime" / "lib"
    triton_inc = sp / "triton" / "backends" / "nvidia" / "include"
    nvidia_incs = sorted(str(p) for p in (sp / "nvidia").glob("*/include"))

    obj_path = BUILD_DIR / "ops.o"
    cxx = os.environ.get("CXX", "g++")
    subprocess.run([
        cxx, "-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-I{BUILD_DIR}",
        *[f"-I{inc}" for inc in nvidia_incs], f"-I{triton_inc}",
        f"-I{torch_inc}", f"-I{torch_api_inc}",
        *_cuda_inc_flags(),
        *_cccl_flags(),
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-c", str(cpp_path), "-o", str(obj_path),
    ], check=True)

    tmp_so = BUILD_DIR / "lib_c_rev_fusion.so.tmp"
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
    ns = torch.ops.c_rev_fusion
    expected = [
        "ln_fwd_w512_f32_and_bf16",
        "silu_fwd_f32_and_h_bf16",
        "ln_b1_w512_f32",
        "ln_b2_w512_f32_dual",
        "ln_bwd_accum_affine_w512_f32",
    ]
    for name in expected:
        assert hasattr(ns, name), f"Missing op c_rev_fusion.{name}"
    print(f"[build] Verified torch.ops.load_library OK ({len(expected)} ops registered)", flush=True)


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = _find_site_packages()
    compile_cubin_nvrtc(HERE / "kernels.cu", CUBIN_PATH, CUBIN_HEADER, sp)
    inspect_cubin_resources(CUBIN_PATH)
    compile_and_link_cpp(HERE / "ops.cpp", SO_PATH, sp)
    verify_load(SO_PATH)


if __name__ == "__main__":
    main()
