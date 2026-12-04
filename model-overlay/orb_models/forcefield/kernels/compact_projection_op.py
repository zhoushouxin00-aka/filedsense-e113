"""Strict FP32 compact F and dX, with native padded weight/bias reductions."""

from pathlib import Path

import torch
from torch.nn import functional as F


_INSTALLED = False


def build(directory):
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "linear" / "compact_projection.cpp"
    return load(name="e113_compact_projection_native", sources=[str(source)],
                build_directory=str(Path(directory).resolve(strict=True)),
                extra_cflags=["-O2"], is_python_module=False)


def install(library):
    global _INSTALLED
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    _INSTALLED = True


def native_compact_projection(active, weight, bias, live, dense_rows):
    padded = active.new_zeros((dense_rows, active.shape[-1])).index_copy(0, live, active)
    return F.linear(padded, weight, bias).index_select(0, live)


def _supported(tensor, weight, bias, live, verified):
    return (verified and _INSTALLED
            and type(tensor) is torch.Tensor and type(live) is torch.Tensor
            and all(type(value) in (torch.Tensor, torch.nn.Parameter) for value in (weight, bias))
            and tensor.ndim == 2 and weight.ndim == 2 and bias.ndim == 1 and live.ndim == 1
            and tensor.shape[1] == weight.shape[1] and bias.shape[0] == weight.shape[0]
            and tensor.device.type in {"cpu", "cuda"} and live.dtype == torch.int64
            and live.is_contiguous() and live.device == tensor.device
            and all(value.dtype == torch.float32 and value.device == tensor.device and value.is_contiguous()
                    for value in (tensor, weight, bias))
            and not torch.is_autocast_enabled(tensor.device.type)
            and (not tensor.is_cuda or (not torch.backends.cuda.matmul.allow_tf32
                                       and torch.get_float32_matmul_precision() == "highest")))


def compact_projection(active, weight, bias, live, dense_rows, *, verified=False):
    """Project live rows supplied in the same compact order as the bucket."""
    if (not _supported(active, weight, bias, live, verified)
            or active.shape[0] != len(live) or not 0 < len(live) <= dense_rows):
        return native_compact_projection(active, weight, bias, live, dense_rows)
    return torch.ops.e113_compact_projection.linear(active, weight, bias, live, dense_rows)


def compact_projection_from_dense(tensor, weight, bias, live, *, verified=False):
    """Select live input and reuse the original dense tensor in the weight adjoint."""
    if not _supported(tensor, weight, bias, live, verified) or not 0 < len(live) <= len(tensor):
        return F.linear(tensor, weight, bias).index_select(0, live)
    return torch.ops.e113_compact_projection.linear_from_dense(tensor, weight, bias, live)
