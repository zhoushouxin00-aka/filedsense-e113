"""Install the C reverse terminal affine route over the fused row norm."""

import argparse
import atexit
from collections import Counter
from functools import wraps
import os
from pathlib import Path

import torch

from ..reverse_pair_norm.ops import _TORCH_COMMIT


_SYMBOL = "_e113_exact_reverse_norm"
_NATIVE_OP = "e113_norm_affine_small::reverse"


def _require_wheel():
    if torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("C terminal reverse affine requires the frozen PyTorch 2.11.0+cu128 wheel")


def build(directory):
    """Compile a separate registration with the incumbent row CUDA source and flags."""
    from torch.utils.cpp_extension import load

    _require_wheel()
    if os.environ.get("TORCH_CUDA_ARCH_LIST") != "12.0":
        raise ValueError("Build the C terminal reverse affine library with TORCH_CUDA_ARCH_LIST=12.0")
    source = Path(__file__).resolve()
    original = source.parents[5] / "other-optimization" / "kernel-sources" / "reverse_norm_exact"
    row = source.parents[1] / "reverse_layer_norm" / "row_cuda.cu"
    return load(name="e113_reverse_norm_terminal_affine", is_python_module=False,
                build_directory=str(Path(directory).resolve(strict=True)),
                sources=[str(original.with_suffix(".cpp")), str(original.with_suffix(".cu")), str(row)],
                extra_cflags=["-O3", "-DE113_REVERSE_NORM_FUSE_ROWS", "-DE113_REVERSE_NORM_TERMINAL_AFFINE"],
                extra_cuda_cflags=["-O3", "--fmad=false", "--ftz=false"])


def _eligible(layer, tensor):
    return (type(layer) is torch.nn.LayerNorm and layer.training and layer.normalized_shape == (512,)
            and type(tensor) is torch.Tensor and tensor.is_cuda and tensor.dtype == torch.float32
            and tensor.ndim == 2 and tensor.size(1) == 512 and 256 <= len(tensor) <= 65536
            and tensor.is_contiguous() and tensor.requires_grad and not tensor.is_neg() and not tensor.is_conj()
            and all(param is not None and param.device == tensor.device and param.dtype == torch.float32
                    for param in (layer.weight, layer.bias))
            and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
            and torch.cuda.get_device_capability(tensor.device) == (12, 0))


def install(library, *, affine_library, report=False):
    """Call after the existing C rows installer, before the neighborhood installer."""
    from orb_models.forcefield.local_recipe_processor import ReverseFusion

    _require_wheel()
    reverse = ReverseFusion.forward
    incumbent = reverse.__globals__.get(_SYMBOL)
    if (_SYMBOL not in reverse.__code__.co_names or not getattr(incumbent, "_e113_reduce_rows", False)
            or getattr(incumbent, "_e113_terminal_affine", False)):
        raise RuntimeError("Expected the existing C reverse fused row norm callback")
    torch.ops.load_library(str(Path(affine_library).resolve(strict=True)))
    if not torch._C._dispatch_has_kernel_for_dispatch_key(_NATIVE_OP, "CUDA"):
        raise RuntimeError("The R87 library did not register its affine CUDA kernel")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    variant = torch.ops.e113_reverse_norm_terminal_affine
    operation = variant.layer_norm.default
    counters = Counter()
    baseline = (variant.activation_count(), variant.terminal_affine_count(), variant.terminal_native_count())

    @wraps(incumbent)
    def norm(layer, tensor):
        if _eligible(layer, tensor):
            counters["variant_forward"] += 1
            return operation(tensor, layer.weight, layer.bias, layer.eps)
        counters["incumbent_forward"] += 1
        return incumbent(layer, tensor)

    norm._e113_terminal_affine = True
    reverse.__globals__[_SYMBOL] = norm
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                row, terminal, native = (latest - initial for latest, initial in zip(
                    (variant.activation_count(), variant.terminal_affine_count(), variant.terminal_native_count()),
                    baseline, strict=True))
                rank = os.getenv("RANK", "0")
                print(f"E113_C_REVERSE_AFFINE_SMALL rank={rank} b2_calls={row} terminal_affine={terminal} "
                      f"terminal_native={native} variant_forward={counters['variant_forward']} "
                      f"incumbent_forward={counters['incumbent_forward']}", flush=True)
    return counters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    print(build(parser.parse_args().build_dir))
