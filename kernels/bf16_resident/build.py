#!/usr/bin/env python3
"""Build libbf16_resident.so (CUDA 12.8 sm_120 CUBIN via NVRTC + C++17 ATen/cuBLASLt).

Why NVRTC 12.8 instead of nvcc?
  - The runtime ships PyTorch+cu128 (libcudart.so.12, libcublasLt.so.12, libnvrtc.so.12)
    and the host GPU driver is 580.126.20 (CUDA 13.0).
  - nvcc emits CUDA 13.1 cubin/PTX (0x83 / .version 9.1), which
    is newer than both libcudart.so.12 and driver 580.126.20.
  - Bundled libnvrtc.so.12 (V12.8.93) compiles kernels.cu directly to a genuine CUDA 12.8
    sm_120 CUBIN on CPU (no GPU touched).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, find_cuobjdump as _find_cuobjdump, find_nvcc as _find_nvcc

import ctypes
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120.cubin"
CUBIN_HEADER = BUILD_DIR / "kernels_sm120_cubin.h"
SO_PATH = HERE / "libbf16_resident.so"
ARCH = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def compile_cubin_nvrtc(cu_path: Path, cubin_path: Path, header_path: Path, sp: Path) -> bytes:
    nvrtc_lib = sp / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
    if not nvrtc_lib.is_file():
        raise FileNotFoundError(f"Missing {nvrtc_lib}")

    nvrtc = ctypes.CDLL(str(nvrtc_lib))
    maj, minv = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))
    print(f"[build] NVRTC {maj.value}.{minv.value} compiling {cu_path.name} -> sm_120 CUBIN", flush=True)

    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode(), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")

    sm_arch = f"sm_{ARCH.replace('.', '')}".encode()
    opts_list = [b"--gpu-architecture=" + sm_arch, b"--std=c++17"]
    opts = (ctypes.c_char_p * len(opts_list))(*opts_list)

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
    rc = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
    if rc != 0 or sz.value == 0:
        raise RuntimeError(f"nvrtcGetCUBINSize failed: rc={rc}, sz={sz.value}")
    buf = ctypes.create_string_buffer(sz.value)
    rc = nvrtc.nvrtcGetCUBIN(prog, buf)
    if rc != 0:
        raise RuntimeError(f"nvrtcGetCUBIN failed: rc={rc}")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    cubin = buf.raw
    cubin_path.write_bytes(cubin)
    print(f"[build] Wrote {cubin_path} ({len(cubin)} bytes)", flush=True)

    # Emit C header with embedded byte array
    hex_lines = []
    for i in range(0, len(cubin), 16):
        chunk = cubin[i : i + 16]
        hex_lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    header = (
        "#pragma once\n"
        "#include <cstddef>\n"
        f"static constexpr size_t kKernelsSm120CubinSize = {len(cubin)};\n"
        "alignas(16) static const unsigned char kKernelsSm120Cubin[] = {\n"
        + "\n".join(hex_lines)
        + "\n};\n"
    )
    header_path.write_text(header)
    return cubin


def inspect_cubin_resources(cubin_path: Path) -> None:
    cuobjdump = Path(_find_cuobjdump() or "/usr/local/cuda/bin/cuobjdump")
    if not cuobjdump.is_file():
        return
    out = subprocess.check_output(
        [str(cuobjdump), "--dump-resource-usage", str(cubin_path)],
        text=True,
    )
    print("[build] CUBIN resource usage:", flush=True)
    print(out.strip(), flush=True)


def compile_and_link_cpp(cpp_path: Path, so_path: Path, sp: Path) -> None:
    import torch

    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    torch_inc = sp / "torch" / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = sp / "torch" / "lib"
    cublas_inc = sp / "nvidia" / "cublas" / "include"
    cublas_lib = sp / "nvidia" / "cublas" / "lib"
    cudart_inc = sp / "nvidia" / "cuda_runtime" / "include"
    cudart_lib = sp / "nvidia" / "cuda_runtime" / "lib"
    triton_inc = sp / "triton" / "backends" / "nvidia" / "include"

    obj_path = BUILD_DIR / "ops.o"
    cxx = os.environ.get("CXX", "g++")

    nvidia_incs = sorted(
        str(p) for p in (sp / "nvidia").glob("*/include") if p.is_dir()
    )
    compile_cmd = [
        cxx, "-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-I{BUILD_DIR}",
        *[f"-I{inc}" for inc in nvidia_incs],
        f"-I{triton_inc}",
        f"-I{torch_inc}",
        f"-I{torch_api_inc}",
        *_cccl_flags(),
        "-D__CUDA_NO_HALF_OPERATORS__",
        "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__",
        "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-c", str(cpp_path),
        "-o", str(obj_path),
    ]
    print(f"[build] Compiling {cpp_path.name} -> {obj_path.name} ...", flush=True)
    subprocess.run(compile_cmd, check=True)

    tmp_so = BUILD_DIR / "libbf16_resident.so.tmp"
    link_cmd = [
        cxx, "-shared", str(obj_path), "-o", str(tmp_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        f"-L{cublas_lib}", f"-Wl,-rpath,{cublas_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"),
        str(cublas_lib / "libcublasLt.so.12"),
        "-lcuda",
    ]
    print(f"[build] Linking {so_path.name} ...", flush=True)
    subprocess.run(link_cmd, check=True)
    tmp_so.replace(so_path)
    print(f"[build] Built {so_path} ({so_path.stat().st_size} bytes)", flush=True)


def verify_load(so_path: Path) -> None:
    import torch

    torch.ops.load_library(str(so_path))
    ns = torch.ops.bf16_resident
    expected = [
        "rms_norm_f32_to_bf16",
        "gate_bf16_bias_fwd",
        "cast_dy_colsum_db2",
        "gate_bwd_bf16_db1",
        "rms_norm_residual_bwd_f32",
        "reduce_partials_f32",
        "bf16_gemm_bf16",
        "bf16_gemm_f32",
        "bf16_gemm_bias_res_f32",
        "w_out_epilogue_stats",
    ]
    for name in expected:
        assert hasattr(ns, name), f"Missing op bf16_resident.{name}"
    print(f"[build] Verified torch.ops.load_library OK ({len(expected)} ops registered)", flush=True)


def main() -> None:
    if ARCH != "12.0":
        raise SystemExit(f"Expected TORCH_CUDA_ARCH_LIST=12.0, got {ARCH}")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = _find_site_packages()
    compile_cubin_nvrtc(HERE / "kernels.cu", CUBIN_PATH, CUBIN_HEADER, sp)
    inspect_cubin_resources(CUBIN_PATH)
    compile_and_link_cpp(HERE / "ops.cpp", SO_PATH, sp)
    verify_load(SO_PATH)


if __name__ == "__main__":
    main()
