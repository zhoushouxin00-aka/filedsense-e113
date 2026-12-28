#!/usr/bin/env python3
"""Build lib_c_sm120_attn_b2.so via CUDA 13.1 nvcc -arch=sm_120a -cubin + cuobjdump audit."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, cuda_include_flags as _cuda_inc_flags, find_cuda_bin as _portable_cuda_bin, find_cuobjdump as _find_cuobjdump, find_nvcc as _find_nvcc
import os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120a.cubin"
CUBIN_HEADER = BUILD_DIR / "kernels_sm120a_cubin.h"
CUBIN_OBJ = BUILD_DIR / "kernels_sm120a_cubin.o"
SO_PATH = HERE / "lib_c_sm120_attn_b2.so"


def _find_cuda_bin(name: str) -> str:
    found = _portable_cuda_bin(name)
    if found is None:
        raise FileNotFoundError(f"Could not find CUDA tool {name!r}; set CUDA_HOME or PATH.")
    return found

def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def compile_cubin() -> None:
    nvcc = _find_cuda_bin("nvcc")
    cmd = [
        nvcc, "-arch=sm_120a", "-cubin", "-O3", "-std=c++17",
        "--ptxas-options=-v",
        str(HERE / "kernels.cu"), "-o", str(CUBIN_PATH),
    ]
    print("[build]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    cubin = CUBIN_PATH.read_bytes()
    asm_path = BUILD_DIR / "kernels_sm120a_cubin.S"
    asm_path.write_text(
        ".section .rodata\n.balign 16\n"
        ".global kKernelsSm120aCubin\nkKernelsSm120aCubin:\n"
        f".incbin \"{CUBIN_PATH}\"\n"
        ".global kKernelsSm120aCubinEnd\nkKernelsSm120aCubinEnd:\n"
        ".section .note.GNU-stack,\"\",@progbits\n"
    )
    subprocess.run(["gcc", "-c", str(asm_path), "-o", str(CUBIN_OBJ)], check=True)
    CUBIN_HEADER.write_text(
        "#pragma once\n#include <cstddef>\nextern \"C\" {\n"
        "  extern const unsigned char kKernelsSm120aCubin[];\n"
        "  extern const unsigned char kKernelsSm120aCubinEnd[];\n}\n"
        f"static constexpr size_t kKernelsSm120aCubinSize = {len(cubin)};\n"
    )


def audit_cubin() -> None:
    cuobjdump = _find_cuda_bin("cuobjdump")
    res_out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(CUBIN_PATH)], text=True)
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
            if stack != 0 or local != 0:
                violations.append(f"{cur_fn}: REG={reg} STACK={stack} LOCAL={local}")
            cur_fn = None
    sass_out = subprocess.check_output([cuobjdump, "--dump-sass", str(CUBIN_PATH)], text=True)
    calls = [ln.strip() for ln in sass_out.splitlines() if re.search(r"\bCALL\b", ln)]
    print(f"[audit] Functions: {fn_count}, SASS CALL count: {len(calls)}", flush=True)
    if calls:
        violations.append(f"Found {len(calls)} SASS CALL instructions")
    if violations:
        raise RuntimeError("CUBIN audit violations:\n  " + "\n  ".join(violations))
    print("[audit] PASS: ALL kernels have STACK:0 LOCAL:0 CALL:0!", flush=True)


def compile_and_link() -> None:
    import torch
    sp = _find_site_packages()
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
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-I{HERE}", f"-I{BUILD_DIR}",
        *_cuda_inc_flags(),
        *[f"-I{inc}" for inc in nvidia_incs],
        f"-I{triton_inc}", f"-I{torch_inc}", f"-I{torch_api_inc}",
        *_cccl_flags(),
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-c", str(HERE / "ops.cpp"), "-o", str(obj_path),
    ], check=True)

    tmp_so = BUILD_DIR / "lib_c_sm120_attn_b2.so.tmp"
    subprocess.run([
        cxx, "-shared", str(obj_path), str(CUBIN_OBJ), "-o", str(tmp_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"), "-lcuda",
    ], check=True)
    tmp_so.replace(SO_PATH)
    print(f"[build] Built {SO_PATH} ({SO_PATH.stat().st_size} bytes)", flush=True)


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    compile_cubin()
    if os.environ.get("E113_SKIP_SPILL_AUDIT", "0") != "1":
        audit_cubin()
    compile_and_link()
    import torch
    torch.ops.load_library(str(SO_PATH))
    assert hasattr(torch.ops.c_sm120_attn_b2, "c_attn_b2_sm120")
    assert hasattr(torch.ops.c_sm120_attn_b2, "c_attn_b1_b2_sm120")
    print("[build] Verified torch.ops.c_sm120_attn_b2 OK!", flush=True)


if __name__ == "__main__":
    main()
