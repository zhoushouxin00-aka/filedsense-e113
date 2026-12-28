#!/usr/bin/env python3
"""Build lib_c_geo_node_b2.so (CUDA 12.8 sm_120 CUBIN via NVRTC + C++17 ATen/CUDA Driver).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="").
Audits CUBIN resource usage (STACK:0 LOCAL:0 REG<=64) and SASS CALL count (CALL:0).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, find_cuobjdump as _portable_cuobjdump, find_nvcc as _find_nvcc

import ctypes
import os
import re
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120.cubin"
CUBIN_HEADER = BUILD_DIR / "kernels_sm120_cubin.h"
SO_PATH = HERE / "lib_c_geo_node_b2.so"
ARCH = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def _find_cuobjdump() -> str | None:
    for cand in ([_portable_cuobjdump()] if _portable_cuobjdump() else []):
        if Path(cand).is_file():
            return cand
    return None


def compile_cubin_nvrtc(cu_path: Path, cubin_path: Path, header_path: Path, sp: Path) -> bytes:
    nvrtc_lib = sp / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
    if not nvrtc_lib.is_file():
        raise FileNotFoundError(f"Missing {nvrtc_lib}")

    nvrtc = ctypes.CDLL(str(nvrtc_lib))
    maj, minv = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))
    sm_str = f"sm_{ARCH.replace('.', '')}"
    print(f"[build] NVRTC {maj.value}.{minv.value} compiling {cu_path.name} -> {sm_str} CUBIN", flush=True)

    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode(), 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")

    opts_list = [b"--gpu-architecture=" + sm_str.encode(), b"--std=c++17"]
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

    hex_lines = [
        "  " + ", ".join(f"0x{b:02x}" for b in cubin[i : i + 16]) + ","
        for i in range(0, len(cubin), 16)
    ]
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


def audit_cubin(cubin_path: Path) -> None:
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        print("[build] WARNING: cuobjdump not found, skipping CUBIN audit", flush=True)
        return

    res_out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
    print(res_out.strip(), flush=True)

    cur_fn = None
    violations = []
    fn_count = 0
    for line in res_out.splitlines():
        m_fn = re.match(r"\s*Function\s+(\S+):", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        if cur_fn and "REG:" in line:
            fn_count += 1
            reg = int(re.search(r"REG:(\d+)", line).group(1))
            stack = int(re.search(r"STACK:(\d+)", line).group(1))
            local = int(re.search(r"LOCAL:(\d+)", line).group(1))
            if stack != 0 or local != 0 or reg > 64:
                violations.append(f"{cur_fn}: REG={reg} STACK={stack} LOCAL={local}")
            cur_fn = None

    sass_out = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
    calls = [ln.strip() for ln in sass_out.splitlines() if re.search(r"\bCALL\b", ln)]
    print(f"[audit] Functions: {fn_count}, SASS CALL count: {len(calls)}", flush=True)
    if calls:
        for ln in calls[:10]:
            print("  CALL:", ln, flush=True)
        violations.append(f"Found {len(calls)} SASS CALL instructions")
    if violations:
        raise RuntimeError("CUBIN audit violations:\n  " + "\n  ".join(violations))
    print("[audit] PASS: ALL kernels have STACK:0 LOCAL:0 CALL:0 and REG<=64!", flush=True)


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

    tmp_so = BUILD_DIR / "lib_c_geo_node_b2.so.tmp"
    link_cmd = [
        cxx, "-shared", str(obj_path), "-o", str(tmp_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"),
        "-lcuda",
    ]
    print(f"[build] Linking {so_path.name} ...", flush=True)
    subprocess.run(link_cmd, check=True)
    tmp_so.replace(so_path)
    print(f"[build] Built {so_path} ({so_path.stat().st_size} bytes)", flush=True)


def verify_load(so_path: Path) -> None:
    import torch

    torch.ops.load_library(str(so_path))
    ns = torch.ops.c_geo_node_b2
    expected = [
        "cast_f32_to_bf16",
        "node_rms_fwd_w1024",
        "node_gate_fwd_w4096",
        "node_add_bias_residual_w1024",
        "node_gate_b1_w4096",
        "node_rms_res_b1_w1024",
        "node_rms_b2_w1024",
        "node_gate_b2_w4096",
        "node_cast_dy_colsum_w1024",
        "node_gate_bwd_accum_w4096",
        "node_colsum_cast_bf16_w4096",
        "node_rms_res_bwd_w1024",
        "geo_add_silu_fwd_w256",
        "geo_silu_b1_w256",
        "geo_pack15_w256",
        "geo_pack15_w256_colsum",
        "geo_silu_b2_w256",
        "geo_silu_bwd_accum_w256",
        "geo_cast_dy_colsum_w256",
    ]
    for name in expected:
        assert hasattr(ns, name), f"Missing op c_geo_node_b2.{name}"
    print(f"[build] Verified torch.ops.load_library OK ({len(expected)} ops registered)", flush=True)


def main() -> None:
    if ARCH != "12.0":
        raise SystemExit(f"Expected TORCH_CUDA_ARCH_LIST=12.0, got {ARCH}")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = _find_site_packages()
    compile_cubin_nvrtc(HERE / "kernels.cu", CUBIN_PATH, CUBIN_HEADER, sp)
    audit_cubin(CUBIN_PATH)
    compile_and_link_cpp(HERE / "ops.cpp", SO_PATH, sp)
    verify_load(SO_PATH)


if __name__ == "__main__":
    main()
