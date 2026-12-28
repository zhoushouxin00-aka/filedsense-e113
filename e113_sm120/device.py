"""Hardware, CUDA Driver API (Green Context), and prebuilt SM120 binary discovery."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch


@dataclass(frozen=True)
class ExtensionSpec:
    """Descriptor for one compiled CUDA/PTX extension in kernels/."""

    key: str
    rel_dir: str
    so_name: str
    cubin_rel: str | None = None
    description: str = ""
    is_sm120_core: bool = True
    optional: bool = False


SM120_EXTENSIONS: tuple[ExtensionSpec, ...] = (
    ExtensionSpec(
        key="wgrad",
        rel_dir="kernels/c_sm120_gemm_wgrad",
        so_name="lib_c_sm120_gemm_wgrad.so",
        cubin_rel="build/kernels_sm120.cubin",
        description="TMA Stream-K BF16->FP32 leaf wgrad (single, accum, dual)",
    ),
    ExtensionSpec(
        key="wgrad_fp8",
        rel_dir="kernels/c_sm120_gemm_wgrad_fp8",
        so_name="lib_c_sm120_gemm_wgrad_fp8.so",
        cubin_rel="build/kernels_fp8_sm120a.cubin",
        description="SM120a Native Pure-MXFP8 QMMA.SF Persistent Stream-K Wgrad (single, accum, dual)",
    ),
    ExtensionSpec(
        key="swiglu",
        rel_dir="kernels/c_sm120_gemm_swiglu",
        so_name="lib_c_sm120_gemm_swiglu.so",
        cubin_rel="kernels_sm120a.cubin",
        description="TMA+PTX SwiGLU FFN + SFP16-E8M0-G32 activation quantization",
    ),
    ExtensionSpec(
        key="silu",
        rel_dir="kernels/c_sm120_gemm_silu",
        so_name="lib_c_sm120_gemm_silu.so",
        cubin_rel="build/kernels_sm120.cubin",
        description="TMA+PTX SiLU MLP / Rev-MLP / Geo Pack15 fused GEMMs",
    ),
    ExtensionSpec(
        key="attn_proj",
        rel_dir="kernels/c_sm120_gemm_attn",
        so_name="lib_sm120_gemm_attn.so",
        cubin_rel="build/kernels_sm120.cubin",
        description="TMA+PTX Attention QKV/Out fused projections & Small-M Split-K",
    ),
    ExtensionSpec(
        key="attn_fwd_b1",
        rel_dir="kernels/c_sm120_attn_fwd_b1",
        so_name="lib_sm120_attn_fwd_b1.so",
        cubin_rel="build/kernels_sm120.cubin",
        description="1D-TMA + TF32/3xTF32 Tensor Core LocalAttention Fwd & B1",
    ),
    ExtensionSpec(
        key="attn_b2",
        rel_dir="kernels/c_sm120_attn_b2",
        so_name="lib_c_sm120_attn_b2.so",
        cubin_rel="build/kernels_sm120a.cubin",
        description="SM120a Mean-KV LocalAttention Core B2 & B1-in-B2",
    ),
    ExtensionSpec(
        key="sm_sched",
        rel_dir="kernels/c_sm120_sm_sched",
        so_name="lib_c_sm120_sm_sched.so",
        cubin_rel=None,
        description="CUDA Driver API Green Context + priority-stream async wgrad scheduler",
    ),
    ExtensionSpec(
        key="recompute",
        rel_dir="kernels/c_sm120_gemm_recompute",
        so_name="lib_c_sm120_gemm_recompute.so",
        cubin_rel="kernels_sm120a.cubin",
        description="TMA+PTX on-the-fly micro-recomputation (Edge-FFN p/dh & Rev dh)",
    ),
    ExtensionSpec(
        key="csr_scatter",
        rel_dir="kernels/c_sm120_csr_scatter",
        so_name="lib_c_sm120_csr_scatter.so",
        cubin_rel="build/kernels_sm120.cubin",
        description="SM120 CSR Scatter-Add & Fused Geometric Atom-Edge Reductions",
        optional=False,
    ),
    ExtensionSpec(
        key="eval_fp32",
        rel_dir="kernels/c_sm120_eval_fp32",
        so_name="lib_sm120_eval_fp32.so",
        cubin_rel="build/kernels_sm120.cubin",
        description="SM120 High-precision 3xFP16/FP32-accum Inference Kernels",
        optional=False,
    ),
)

BASE_C_EXTENSIONS: tuple[ExtensionSpec, ...] = (
    ExtensionSpec("c_b2_precise", "kernels/c_b2_precise", "lib_c_b2_precise.so", "build/kernels_sm120.cubin", "C-stage Edge/Rev precise B2 foundation", False),
    ExtensionSpec("c_bf16_b2", "kernels/c_bf16_b2", "lib_c_bf16_b2.so", "build/kernels_sm120.cubin", "C-stage BF16 B2 foundation", False),
    ExtensionSpec("c_bf16_attn", "kernels/c_bf16_attn", "lib_c_bf16_attn.so", "build/kernels_sm120.cubin", "C-stage Attention foundation", False),
    ExtensionSpec("c_bf16c_attn", "kernels/c_bf16c_attn", "lib_c_bf16c_attn.so", "build/kernels_sm120.cubin", "C-stage Mean-KV centered Attention block", False),
    ExtensionSpec("c_attn_epilogue", "kernels/c_attn_epilogue", "lib_attn_rms_cast_opt.so", "build/kernels_sm120.cubin", "C-stage Attention RMSNorm + cast epilogue", False),
    ExtensionSpec("c_rev_fusion", "kernels/c_rev_fusion", "lib_c_rev_fusion.so", "build/kernels_sm120.cubin", "C-stage fused LayerNorm Rev-MLP", False),
    ExtensionSpec("c_rmsnorm_proj", "kernels/c_rmsnorm_proj", "lib_rmsnorm_proj.so", "build/kernels_sm120.cubin", "C-stage Projection-Residual RMSNorm B1/B2", False),
    ExtensionSpec("c_geo_node_b2", "kernels/c_geo_node_b2", "lib_c_geo_node_b2.so", "build/kernels_sm120.cubin", "C-stage Node-FFN & Geo-G B2 foundation", False),
)

NC_EXTENSIONS: tuple[ExtensionSpec, ...] = (
    ExtensionSpec("bf16_resident", "kernels/bf16_resident", "libbf16_resident.so", "build/kernels_sm120.cubin", "NC-stage BF16-resident Edge-FFN", False),
    ExtensionSpec("bf16_rev_geo", "kernels/bf16_rev_geo", "libbf16_rev_geo.so", "build/kernels_sm120.cubin", "NC-stage BF16-resident Reverse-Edge & Geometry Fusion", False),
    ExtensionSpec("bf16_attention", "kernels/bf16_attention", "libbf16_attention.so", "build/kernels_sm120.cubin", "NC-stage BF16-resident LocalAttention", False),
)


def repo_root() -> Path:
    """Return the repository root directory containing kernels/ and mixprec/."""
    here = Path(__file__).resolve().parent
    cand = here.parent
    if (cand / "kernels").is_dir():
        return cand
    return Path.cwd()


def ensure_repo_on_syspath() -> Path:
    """Ensure the repository root is on sys.path so `kernels.*` and `mixprec.*` import cleanly."""
    root = repo_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _resolve_device_index(device: int | torch.device | None) -> int | None:
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return None
    if device is None:
        # In DDP (torchrun), read LOCAL_RANK BEFORE torch.cuda.current_device() so
        # non-zero ranks never accidentally initialize a CUDA context on GPU 0!
        lr = os.environ.get("LOCAL_RANK")
        if lr is not None and lr.strip().isdigit():
            idx = int(lr.strip())
            if 0 <= idx < torch.cuda.device_count():
                return idx
        return int(torch.cuda.current_device())
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        return 0 if device.index is None else int(device.index)
    return int(device)


def _probe_green_ctx_driver_symbol() -> bool:
    """Safely check if the CUDA Driver library exports cuGreenCtxCreate."""
    for libname in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(libname)
            if hasattr(lib, "cuGreenCtxCreate"):
                return True
        except OSError:
            continue
    return False


def _extension_status(spec: ExtensionSpec, root: Path) -> dict[str, Any]:
    ext_dir = root / spec.rel_dir
    present_in_tree = ext_dir.is_dir()
    so_path = ext_dir / spec.so_name
    so_exists = so_path.is_file()
    cubin_path = (ext_dir / spec.cubin_rel) if spec.cubin_rel is not None else None
    cubin_exists = cubin_path.is_file() if cubin_path is not None else None
    # Note: extensions with build/kernels_sm120*.cubin embed the cubin inside .so,
    # whereas top-level kernels_sm120a.cubin (swiglu, recompute) is loaded at runtime from disk.
    needs_runtime_cubin = spec.cubin_rel is not None and not spec.cubin_rel.startswith("build/")
    ready = so_exists and (bool(cubin_exists) if needs_runtime_cubin else True)
    required = (not spec.optional) or present_in_tree
    return {
        "key": spec.key,
        "present_in_tree": present_in_tree,
        "optional": spec.optional,
        "required": required,
        "so_exists": so_exists,
        "cubin_exists": cubin_exists,
        "needs_runtime_cubin": needs_runtime_cubin,
        "ready": ready,
        "so_path": str(so_path),
        "cubin_path": str(cubin_path) if cubin_path is not None else None,
        "description": spec.description,
    }


def extension_ready(key: str) -> bool:
    """Return True if the specified extension binary (and runtime cubin if needed) is present."""
    root = repo_root()
    for spec in SM120_EXTENSIONS + BASE_C_EXTENSIONS + NC_EXTENSIONS:
        if spec.key == key:
            return bool(_extension_status(spec, root)["ready"])
    raise KeyError(f"Unknown extension key {key!r}")


def device_info(device: int | torch.device | None = None) -> dict[str, Any]:
    """Inspect GPU compute capability, CUDA GreenCtx support, and prebuilt SM120 binaries."""
    root = repo_root()
    cuda_ok = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    dev_idx = _resolve_device_index(device)

    cc: tuple[int, int] | None = None
    dev_name: str | None = None
    sm_count = 0
    total_mem_gb = 0.0
    if cuda_ok and dev_idx is not None:
        props = torch.cuda.get_device_properties(dev_idx)
        cc = (int(props.major), int(props.minor))
        dev_name = str(props.name)
        sm_count = int(props.multi_processor_count)
        total_mem_gb = round(props.total_memory / (1024**3), 2)

    # sm_120a architecture-specific binaries require exact Compute Capability (12, 0).
    sm120_ok = cc == (12, 0)
    sm120_exts = {s.key: _extension_status(s, root) for s in SM120_EXTENSIONS}
    base_exts = {s.key: _extension_status(s, root) for s in BASE_C_EXTENSIONS}
    nc_exts = {s.key: _extension_status(s, root) for s in NC_EXTENSIONS}
    missing = [k for k, v in sm120_exts.items() if v["required"] and not v["ready"]]
    missing_base = [k for k, v in base_exts.items() if not v["ready"]]
    missing_nc = [k for k, v in nc_exts.items() if not v["ready"]]
    all_c_ready = len(missing) == 0 and len(missing_base) == 0
    all_nc_ready = len(missing_nc) == 0
    green_ctx_ok = bool(
        cuda_ok
        and cc is not None
        and cc >= (9, 0)
        and _probe_green_ctx_driver_symbol()
        and sm120_exts["sm_sched"]["ready"]
    )

    return {
        "cuda_available": cuda_ok,
        "device_count": int(torch.cuda.device_count()) if cuda_ok else 0,
        "device_index": dev_idx,
        "device_name": dev_name,
        "compute_capability": cc,
        "sm_120_capable": sm120_ok,
        "sm_count": sm_count,
        "total_memory_gb": total_mem_gb,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "green_ctx_supported": green_ctx_ok,
        "all_sm120_binaries_ready": all_c_ready,
        "all_c_binaries_ready": all_c_ready,
        "all_nc_binaries_ready": all_nc_ready,
        "missing_extensions": missing,
        "missing_base_extensions": missing_base,
        "missing_nc_extensions": missing_nc,
        "extensions": sm120_exts,
        "base_extensions": base_exts,
        "nc_extensions": nc_exts,
        "repo_root": str(root),
    }


def is_available(
    min_sm: tuple[int, int] = (12, 0),
    *,
    require_binaries: bool = True,
    phase: str = "c",
    exact_sm120a: bool = True,
    device: int | torch.device | None = None,
) -> bool:
    """Return True if an eligible CUDA GPU and all required phase binaries are available.

    For `sm_120a` binary compatibility (default `min_sm=(12, 0)` with `exact_sm120a=True`),
    exact Compute Capability `(12, 0)` is required per NVIDIA architecture-specific rules.
    For `phase='c'` with `require_binaries=True`, verifies BOTH SM120 core AND base C
    foundation extensions (e.g. `c_b2_precise`, `c_bf16c_attn`).
    """
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return False
    dev_idx = _resolve_device_index(device)
    if dev_idx is None:
        return False
    cc = tuple(torch.cuda.get_device_capability(dev_idx))
    if exact_sm120a and tuple(min_sm) == (12, 0):
        if cc != (12, 0):
            return False
    elif cc < tuple(min_sm):
        return False
    if not require_binaries:
        return True
    root = repo_root()
    if phase == "nc":
        specs: tuple[ExtensionSpec, ...] = NC_EXTENSIONS
    elif phase == "eval":
        specs = tuple(s for s in SM120_EXTENSIONS if s.key == "eval_fp32")
    else:
        specs = SM120_EXTENSIONS + BASE_C_EXTENSIONS
    return all((not st["required"]) or st["ready"] for st in (_extension_status(s, root) for s in specs))


def main() -> None:
    """CLI entrypoint (`python -m e113_sm120.device` / `e113-sm120-info`)."""
    info = device_info()
    print(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
