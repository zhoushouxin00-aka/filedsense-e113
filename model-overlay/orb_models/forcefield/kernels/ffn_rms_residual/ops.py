"""Pinned first-order FFN residual and RMSNorm VJP boundary."""

import os
from pathlib import Path

import torch

from ..rms_norm.native import first_vjp
from ..rms_norm_columns import TORCH_COMMIT


def build(directory):
    from torch.utils.cpp_extension import load

    if not os.getenv("TORCH_CUDA_ARCH_LIST"):
        raise ValueError("Set TORCH_CUDA_ARCH_LIST to the target CUDA architecture")
    folder = Path(directory).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    sources = Path(__file__).resolve().parent
    return load(name="e113_ffn_rms_residual", is_python_module=False, build_directory=str(folder),
                sources=[str(sources / name) for name in ("rows.cpp", "rows.cu")],
                extra_cuda_cflags=["-O3", "--ftz=false", "--fmad=false"])


def native(upstream, input, weight, inv, residual):
    if input.is_cuda and not torch.is_grad_enabled():
        dx, gamma = torch.ops.aten._fused_rms_norm_backward.default(
            upstream, input, [input.shape[-1]], inv, weight, [True, True])
    else:
        dx, gamma = first_vjp(upstream, input, weight, inv)
    return residual + dx, gamma


def candidate(upstream, input, weight, inv, residual, *, rows_at_once=4, contract_dx=True):
    """Run the isolated source-shaped CUDA prototype."""
    if (torch.version.git_version != TORCH_COMMIT or torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda") or not input.is_cuda):
        raise ValueError("Expected the pinned CUDA first-order FP32 path")
    return torch.ops.e113_ffn_rms_residual.first(
        upstream, input, weight, inv, residual, rows_at_once, contract_dx)
