"""Experimental FP32 RMSNorm scale gradient with the native reduction order."""

import os
from pathlib import Path

import torch


TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


def build(directory):
    from torch.utils.cpp_extension import load

    if not os.getenv("TORCH_CUDA_ARCH_LIST"):
        raise ValueError("Set TORCH_CUDA_ARCH_LIST to the target CUDA architecture")
    source = Path(__file__).resolve().parent
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return load(
        name="e113_rms_norm_columns", is_python_module=False, build_directory=str(directory),
        sources=[str(source / file) for file in ("columns.cpp", "columns.cu")],
        extra_cuda_cflags=["-O3", "--ftz=false"],
    )


def _dense_fp32(tensor, device):
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.device == device and tensor.dtype == torch.float32
        and tensor.layout == torch.strided and tensor.is_contiguous()
        and not tensor.is_conj() and not tensor.is_neg() and not tensor._is_zerotensor()
    )


def _eligible_first_vjp(upstream, input, weight, inv_rms, columns):
    width = input.shape[-1]
    device = input.device
    return (
        not torch.is_grad_enabled() and torch.version.git_version == TORCH_COMMIT
        and device.type == "cuda" and not torch.is_autocast_enabled("cuda")
        and columns in (4, 8) and hasattr(torch.ops.e113_rms_norm_columns, "scale_gradient")
        and input.ndim in (2, 3) and width in (256, 1024)
        and 256 <= input.numel() // width <= 65536
        and all(_dense_fp32(tensor, device) for tensor in (upstream, input, weight, inv_rms))
        and upstream.shape == input.shape and weight.shape == (width,)
        and inv_rms.numel() == input.numel() // width
    )


def _native_first_vjp(upstream, input, weight, inv_rms, needs_input, needs_weight):
    return torch.ops.aten._fused_rms_norm_backward.default(
        upstream, input, [input.shape[-1]], inv_rms, weight, [needs_input, needs_weight],
    )


def _columns_first_vjp(upstream, input, weight, inv_rms, needs_input, columns):
    dx = _native_first_vjp(upstream, input, weight, inv_rms, True, False)[0] if needs_input else None
    scale_grad = torch.ops.e113_rms_norm_columns.scale_gradient(upstream, input, inv_rms, columns)
    return dx, scale_grad


def first_vjp(upstream, input, weight, inv_rms, *, needs_input=True, needs_weight=True, columns=8):
    """Use the candidate only for the pinned native first-order reduction regime."""
    if needs_weight and _eligible_first_vjp(upstream, input, weight, inv_rms, columns):
        return _columns_first_vjp(upstream, input, weight, inv_rms, needs_input, columns)
    return _native_first_vjp(upstream, input, weight, inv_rms, needs_input, needs_weight)
