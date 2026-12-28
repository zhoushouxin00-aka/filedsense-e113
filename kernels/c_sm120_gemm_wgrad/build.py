#!/usr/bin/env python3
"""Build lib_c_sm120_gemm_wgrad.so (CUDA 13.1 nvcc -arch=sm_120a CUBIN + C++17 ATen/CUDA Driver)."""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import (
    cccl_include_flags as _cccl_flags,
    cuda_include_flags as _cuda_inc_flags,
    find_cuda_bin as _portable_cuda_bin,
    find_cuobjdump as _find_cuobjdump,
    find_nvcc as _find_nvcc,
)

import os
import re
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120.cubin"
CUBIN_HEADER = BUILD_DIR / "kernels_sm120_cubin.h"
CUBIN_OBJ = BUILD_DIR / "kernels_sm120_cubin.o"
SO_PATH = HERE / "lib_c_sm120_gemm_wgrad.so"


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def _find_cuda_bin(tool: str) -> str:
    found = _portable_cuda_bin(tool)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {tool}")


def compile_cubin_nvcc(cu_path: Path, cubin_path: Path, header_path: Path, obj_path: Path) -> bytes:
    nvcc = _find_cuda_bin("nvcc")
    cmd = [
        nvcc,
        "-arch=sm_120a",
        "-cubin",
        "-O3",
        "-std=c++17",
        "--ptxas-options=-v",
        str(cu_path),
        "-o",
        str(cubin_path),
    ]
    print("[build] Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, flush=True)
    if res.stderr:
        print(res.stderr, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc failed with rc={res.returncode}")

    cubin = cubin_path.read_bytes()
    print(f"[build] Wrote {cubin_path} ({len(cubin)} bytes)", flush=True)

    # Embed CUBIN cleanly into an ELF object via assembler .incbin (0.05s instead of 90s C array!)
    asm_path = BUILD_DIR / "kernels_sm120_cubin.S"
    asm_path.write_text(
        ".section .rodata\n" +
        ".balign 16\n" +
        ".global kKernelsSm120Cubin\n" +
        "kKernelsSm120Cubin:\n" +
        f".incbin \"{cubin_path}\"\n" +
        ".global kKernelsSm120CubinEnd\n" +
        "kKernelsSm120CubinEnd:\n" +
        ".section .note.GNU-stack,\"\",@progbits\n"
    )
    subprocess.run(["gcc", "-c", str(asm_path), "-o", str(obj_path)], check=True)
    header_path.write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "extern \"C\" {\n"
        "  extern const unsigned char kKernelsSm120Cubin[];\n"
        "  extern const unsigned char kKernelsSm120CubinEnd[];\n"
        "}\n"
        f"static constexpr size_t kKernelsSm120CubinSize = {len(cubin)};\n"
    )
    return cubin


def audit_cubin(cubin_path: Path) -> None:
    cuobjdump = _find_cuda_bin("cuobjdump")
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
            if stack != 0 or local != 0:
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
    print("[audit] PASS: ALL kernels have STACK:0 LOCAL:0 CALL:0!", flush=True)


def compile_and_link_cpp(cpp_path: Path, cubin_obj: Path, so_path: Path, sp: Path) -> None:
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
        *_cuda_inc_flags(),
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

    tmp_so = BUILD_DIR / "lib_c_sm120_gemm_wgrad.so.tmp"
    link_cmd = [
        cxx, "-shared", str(obj_path), str(cubin_obj), "-o", str(tmp_so),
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
    ns = torch.ops.c_sm120_gemm_wgrad
    assert hasattr(ns, "wgrad_single_sk")
    assert hasattr(ns, "wgrad_dual_sk")
    print("[build] Verified torch.ops.load_library OK!", flush=True)


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = _find_site_packages()
    compile_cubin_nvcc(HERE / "kernels.cu", CUBIN_PATH, CUBIN_HEADER, CUBIN_OBJ)
    if os.environ.get("E113_SKIP_SPILL_AUDIT", "0") != "1":
        audit_cubin(CUBIN_PATH)
    compile_and_link_cpp(HERE / "ops.cpp", CUBIN_OBJ, SO_PATH, sp)
    verify_load(SO_PATH)


if __name__ == "__main__":
    main()
