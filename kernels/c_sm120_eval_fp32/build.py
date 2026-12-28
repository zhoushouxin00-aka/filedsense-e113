#!/usr/bin/env python3
"""Build lib_sm120_eval_fp32.so (sm_120 CUBIN via NVRTC + C++17 ATen).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES=""), builds in an isolated staging
directory, enforces 100% STACK:0, LOCAL:0, CALL:0 across all 40 kernels,
and verifies the staged shared library before atomic publication.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from kernels._cuda_env import cccl_include_flags as _cccl_flags, find_cuobjdump as _portable_cuobjdump, find_nvcc as _find_nvcc

import ctypes
import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
CUBIN_PATH = BUILD_DIR / "kernels_sm120.cubin"
SO_PATH = HERE / "lib_sm120_eval_fp32.so"
ARCH = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")

EXPECTED_CUDA_SYMBOLS = frozenset({
    "add_scaled_kernel",
    "classify_csr_buckets_kernel",
    "eval_attn_1q_b1_d32",
    "eval_attn_1q_b1_d64",
    "eval_attn_1q_fwd_d32",
    "eval_attn_1q_fwd_d64",
    "eval_attn_b1_w128_d32",
    "eval_attn_b1_w128_d64",
    "eval_attn_b1_w32_d32",
    "eval_attn_b1_w32_d64",
    "eval_attn_b1_w64_d32",
    "eval_attn_b1_w64_d64",
    "eval_attn_fwd_w128_d32",
    "eval_attn_fwd_w128_d64",
    "eval_attn_fwd_w32_d32",
    "eval_attn_fwd_w32_d64",
    "eval_attn_fwd_w64_d32",
    "eval_attn_fwd_w64_d64",
    "eval_attn_gt128_b1_d32",
    "eval_attn_gt128_b1_d64",
    "eval_attn_gt128_fwd_d32",
    "eval_attn_gt128_fwd_d64",
    "eval_sgemm_3xfp16_128x128_nt",
    "eval_sgemm_3xfp16_nn",
    "eval_sgemm_3xfp16_nt",
    "eval_sgemm_3xfp16_presplit_nt",
    "fast_reverse_edges_i64_kernel",
    "reverse_ln_stats_b1_kernel",
    "reverse_postadd_fwd_kernel",
    "reverse_prenorm_fwd_kernel",
    "reverse_prenorm_gather_b1_kernel",
    "rmsnorm_b1_kernel",
    "rmsnorm_fwd_kernel",
    "silu_b1_kernel",
    "silu_fwd_kernel",
    "split_rmsnorm_b1_kernel",
    "split_rmsnorm_fwd_kernel",
    "sum_dbias_to_dcutoff_kernel",
    "swiglu_b1_kernel",
    "swiglu_fwd_kernel",
})


def _find_site_packages() -> Path:
    import torch
    return Path(torch.__file__).resolve().parent.parent


def compile_cubin_nvrtc(cu_path: Path, cubin_path: Path, header_path: Path, sp: Path) -> bytes:
    nvrtc_lib = sp / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
    nvrtc = ctypes.CDLL(str(nvrtc_lib))
    src = cu_path.read_bytes()
    prog = ctypes.c_void_p()
    rc_create = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, cu_path.name.encode(), 0, None, None)
    if rc_create != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc_create}")

    try:
        sm_arch = b"sm_120"
        opts_list = [b"--gpu-architecture=" + sm_arch, b"--std=c++17"]
        opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts_list), opts)
        log_sz = ctypes.c_size_t()
        if nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz)) == 0 and log_sz.value > 1:
            log = ctypes.create_string_buffer(log_sz.value)
            if nvrtc.nvrtcGetProgramLog(prog, log) == 0:
                print(log.value.decode("utf-8", errors="replace"), flush=True)
        if rc != 0:
            raise RuntimeError(f"nvrtcCompileProgram failed: rc={rc}")

        sz = ctypes.c_size_t()
        if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) != 0 or sz.value <= 0:
            raise RuntimeError("nvrtcGetCUBINSize failed")
        buf = ctypes.create_string_buffer(sz.value)
        if nvrtc.nvrtcGetCUBIN(prog, buf) != 0:
            raise RuntimeError("nvrtcGetCUBIN failed")
        cubin = buf.raw
    finally:
        if prog.value:
            rc_destroy = nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            if rc_destroy != 0:
                raise RuntimeError(f"nvrtcDestroyProgram failed: rc={rc_destroy}")

    cubin_path.write_bytes(cubin)
    hex_lines = []
    for i in range(0, len(cubin), 16):
        chunk = cubin[i : i + 16]
        hex_lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    header_text = (
        "#pragma once\n"
        "alignas(64) static const unsigned char kKernelsSm120Cubin[] = {\n"
        + "\n".join(hex_lines)
        + "\n};\n"
        f"static const unsigned long long kKernelsSm120CubinSize = {len(cubin)}ULL;\n"
    )
    header_path.write_text(header_text)
    print(f"[build] Compiled {cubin_path} ({len(cubin)} bytes)", flush=True)
    return cubin


def _find_cuobjdump() -> str:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.exists(cuobjdump):
        for cand in ([_portable_cuobjdump()] if _portable_cuobjdump() else []):
            if os.path.exists(cand):
                return cand
    return cuobjdump


def inspect_cubin_resources(cubin_path: Path) -> None:
    cuobjdump = _find_cuobjdump()
    out = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
    funcs: dict[str, str] = {}
    cur_fn: str | None = None
    bad: list[str] = []
    for line in out.splitlines():
        m_fn = re.search(r"Function\s+([A-Za-z0-9_]+)\s*:", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            funcs[cur_fn] = ""
            print(f"[res] {line.strip()}", flush=True)
        elif "REG:" in line and cur_fn is not None:
            funcs[cur_fn] = line.strip()
            print(f"      {line.strip()}", flush=True)
            m_st = re.search(r"STACK:(\d+)", line)
            m_lo = re.search(r"LOCAL:(\d+)", line)
            if m_st is None or m_lo is None:
                bad.append(f"{cur_fn}: incomplete resource record ({line.strip()})")
            elif int(m_st.group(1)) != 0 or int(m_lo.group(1)) != 0:
                bad.append(f"{cur_fn}: {line.strip()}")

    missing_rec = [fn for fn, rec in funcs.items() if not rec]
    if missing_rec:
        raise RuntimeError(f"Missing resource records for kernels: {missing_rec}")
    found_syms = frozenset(funcs.keys())
    if found_syms != EXPECTED_CUDA_SYMBOLS:
        missing = sorted(EXPECTED_CUDA_SYMBOLS - found_syms)
        extra = sorted(found_syms - EXPECTED_CUDA_SYMBOLS)
        raise RuntimeError(f"CUDA symbol mismatch! missing={missing}, extra={extra}")
    if bad:
        raise RuntimeError(f"Non-zero STACK/LOCAL detected in CUBIN: {bad}")

    # Also verify 0 ABI / stack-frame CALL instructions in SASS (excluding ptxas internal zero-stack CALL.REL.NOINC)
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin_path)], text=True)
    call_hits = [
        ln.strip()
        for ln in sass.splitlines()
        if re.search(r"\bCALL(?:\.[A-Z0-9_]+)?\b", ln) and "CALL.REL.NOINC" not in ln
    ]
    if call_hits:
        raise RuntimeError(f"Non-zero ABI CALL instructions detected in CUBIN SASS ({len(call_hits)}): {call_hits[:5]}")
    print(
        f"[build] CUBIN audit PASS: {len(funcs)}/{len(EXPECTED_CUDA_SYMBOLS)} kernels "
        f"100% STACK:0, LOCAL:0, ABI-CALL:0!",
        flush=True,
    )


def compile_and_link_cpp(cpp_path: Path, stage_dir: Path, staged_so: Path, sp: Path) -> None:
    import torch
    torch_dir = Path(torch.__file__).resolve().parent
    torch_inc = torch_dir / "include"
    torch_api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
    torch_lib = torch_dir / "lib"
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    cudart_lib = sp / "nvidia" / "cuda_runtime" / "lib"
    triton_inc = sp / "triton" / "backends" / "nvidia" / "include"
    nvidia_incs = sorted(str(p) for p in (sp / "nvidia").glob("*/include"))

    cccl_flags = _cccl_flags()

    obj_path = stage_dir / "ops.o"
    cxx = os.environ.get("CXX", "g++")
    subprocess.run([
        cxx, "-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-I{stage_dir}",
        *[f"-I{inc}" for inc in nvidia_incs], f"-I{triton_inc}",
        f"-I{torch_inc}", f"-I{torch_api_inc}",
        *cccl_flags,
        "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
        "-D__CUDA_NO_HALF2_OPERATORS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-c", str(cpp_path), "-o", str(obj_path),
    ], check=True)

    subprocess.run([
        cxx, "-shared", str(obj_path), "-o", str(staged_so),
        f"-L{torch_lib}", f"-Wl,-rpath,{torch_lib}",
        f"-L{cudart_lib}", f"-Wl,-rpath,{cudart_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda",
        str(cudart_lib / "libcudart.so.12"), "-lcuda",
    ], check=True)
    print(f"[build] Linked staged {staged_so} ({staged_so.stat().st_size} bytes)", flush=True)


def verify_load(so_path: Path) -> None:
    expected = [
        "eval_sgemm_3xtf32",
        "eval_sgemm_3xtf32_out",
        "eval_sgemm_3xfp16_presplit",
        "eval_sgemm_3xfp16_presplit_out",
        "classify_csr_buckets",
        "fast_reverse_edges",
        "eval_attn_fwd",
        "eval_attn_b1",
        "eval_attn_1q_fwd",
        "eval_attn_1q_b1",
        "rmsnorm_fwd",
        "rmsnorm_b1",
        "split_rmsnorm_fwd",
        "split_rmsnorm_b1",
        "swiglu_fwd",
        "swiglu_b1",
        "silu_fwd",
        "silu_b1",
        "reverse_prenorm_fwd",
        "reverse_prenorm_b1",
        "reverse_postadd_fwd",
        "add_scaled",
    ]
    probe = (
        "import sys, torch\n"
        "torch.ops.load_library(sys.argv[1])\n"
        "ns = torch.ops.sm120_eval_fp32\n"
        f"exp = {expected!r}\n"
        "missing = [n for n in exp if not hasattr(ns, n)]\n"
        "if missing:\n"
        "    raise RuntimeError(f'Missing ops: {missing}')\n"
    )
    subprocess.run([sys.executable, "-c", probe, str(so_path)], check=True)
    print(f"[build] Verified torch.ops.load_library OK ({len(expected)} ops registered)", flush=True)


def main() -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sp = _find_site_packages()
    with tempfile.TemporaryDirectory(prefix="sm120_eval_fp32_", dir=str(BUILD_DIR)) as tmp:
        stage = Path(tmp)
        staged_cubin = stage / "kernels_sm120.cubin"
        staged_header = stage / "kernels_sm120_cubin.h"
        staged_so = stage / "lib_sm120_eval_fp32.so"

        compile_cubin_nvrtc(HERE / "kernels.cu", staged_cubin, staged_header, sp)
        inspect_cubin_resources(staged_cubin)
        compile_and_link_cpp(HERE / "ops.cpp", stage, staged_so, sp)
        # Verify staged .so BEFORE atomic publication!
        verify_load(staged_so)

        # Lockfile-guarded atomic publish so concurrent builds never mix cubin/.so generations
        lock_path = BUILD_DIR / ".publish.lock"
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            pub_cubin_tmp = BUILD_DIR / f".kernels_sm120.cubin.{os.getpid()}.tmp"
            pub_so_tmp = HERE / f".lib_sm120_eval_fp32.so.{os.getpid()}.tmp"
            try:
                shutil.copy2(staged_cubin, pub_cubin_tmp)
                os.replace(pub_cubin_tmp, CUBIN_PATH)

                shutil.copy2(staged_so, pub_so_tmp)
                os.replace(pub_so_tmp, SO_PATH)
            finally:
                for p in (pub_cubin_tmp, pub_so_tmp):
                    try:
                        if p.exists():
                            p.unlink()
                    except OSError:
                        pass
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        print(f"[build] Published {SO_PATH} ({SO_PATH.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
