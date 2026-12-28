"""Exact native split-row LayerNorm and RMSNorm affine reductions."""

import atexit
from collections import Counter
from functools import cache
import os
from pathlib import Path

import torch

from ..reverse_pair_norm.ops import _TORCH_COMMIT, _plain
from ..shape_routes import record


CONFIGS = ((1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (2, 8), (4, 1), (4, 2), (4, 4), (4, 8))
SMALL_CONFIGS = ((4, 1), (4, 2), (8, 1), (8, 2), (16, 1))
_REVERSE_CONFIG = (2, 4)
_REVERSE_UNSPLIT_CONFIG = (8, 1)


@cache
def _supports_large_reverse(device):
    return torch.cuda.get_device_properties(device).multi_processor_count // 2 > 16


class _ReverseAffine:
    def __init__(self, partials, unsplit=None):
        self.partials = partials
        self.unsplit = unsplit
        self.counts = Counter()

    def miss(self, reason):
        self.counts[f"fallback_{reason}"] += 1

    def eligible(self, grad, packed, mean, inverse):
        rows = len(packed)
        use_unsplit = self.unsplit is not None and 256 <= rows <= 65536
        reason = None
        if not use_unsplit and not 65536 < rows <= 131072:
            reason = "row_count"
        elif (not packed.is_cuda or grad.shape != packed.shape or packed.shape != (rows, 512)
              or mean.numel() != rows or inverse.numel() != rows
              or not all(_plain(tensor, packed.device) for tensor in (grad, packed, mean, inverse))):
            reason = "layout"
        elif not use_unsplit and (grad.data_ptr() % 8 or packed.data_ptr() % 8):
            reason = "alignment"
        elif (torch.is_autocast_enabled("cuda")
              or (use_unsplit and (torch.is_grad_enabled() or torch.cuda.get_device_capability(packed.device) != (12, 0)))
              or (not use_unsplit and not _supports_large_reverse(packed.device))):
            reason = "device_or_autocast"
        if reason is not None:
            self.miss(reason)
            record("norm_affine_large", "B1", "delegated", reason, (grad, packed, mean, inverse))
        return reason is None

    def __call__(self, grad, packed, mean, inverse):
        self.counts["attempted"] += 1
        if self.unsplit is not None and 256 <= len(packed) <= 65536:
            result = self.unsplit(grad, packed, mean, inverse, *_REVERSE_UNSPLIT_CONFIG)
            self.counts["launched"] += 1
            record("norm_affine_large", "B1", "custom_kernel", "packed_unsplit_affine",
                   (grad, packed, mean, inverse), context=_REVERSE_UNSPLIT_CONFIG)
            return result
        gamma, beta = self.partials(grad, packed, mean, inverse, *_REVERSE_CONFIG)
        result = gamma.sum(0), beta.sum(0)
        self.counts["launched"] += 1
        record("norm_affine_large", "B1", "custom_kernel", "split_affine_partials",
               (grad, packed, mean, inverse), context=_REVERSE_CONFIG)
        return result


def load_reverse_affine(library, *, unsplit_library=None, report=False):
    """Load the certified reverse-only NC affine route once at worker setup."""
    if torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("The NC reverse affine library requires pinned PyTorch 2.11.0+cu128")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    name = "e113_norm_affine_large::partials"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "CUDA"):
        raise RuntimeError("The NC reverse affine library did not register its CUDA kernel")
    unsplit = None
    if unsplit_library is not None:
        torch.ops.load_library(str(Path(unsplit_library).resolve(strict=True)))
        if not torch._C._dispatch_has_kernel_for_dispatch_key("e113_norm_affine_small::reverse", "CUDA"):
            raise RuntimeError("The packed unsplit library did not register its CUDA kernel")
        unsplit = torch.ops.e113_norm_affine_small.reverse.default
    reduction = _ReverseAffine(torch.ops.e113_norm_affine_large.partials.default, unsplit=unsplit)
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                counts = reduction.counts
                reasons = sorted((key, value) for key, value in counts.items() if key.startswith("fallback_"))
                fields = " ".join(f"{key}={value}" for key, value in reasons)
                rank = os.getenv("RANK", "0")
                print(f"E113_NC_REVERSE_AFFINE_LARGE rank={rank} attempted={counts['attempted']} "
                      f"launched={counts['launched']} fallback={sum(value for _, value in reasons)} "
                      f"skipped_no_affine={counts['skipped_no_affine']}" + (f" {fields}" if fields else ""),
                      flush=True)
    return reduction


def build(directory, *, small=False):
    from torch.utils.cpp_extension import load

    directory = Path(directory).resolve(strict=True)
    variant = "small" if small else "large"
    source = "affine_small.cu" if small else "affine.cu"
    return load(name=f"e113_norm_affine_{variant}", sources=[str(Path(__file__).with_name(source))],
                build_directory=str(directory), extra_cuda_cflags=["-O3", "--ftz=false"], is_python_module=False)


def native(dy, input, mean, inverse, weight, bias):
    if mean is None:
        _, dgamma = torch.ops.aten._fused_rms_norm_backward.default(
            dy, input, [256], inverse, weight, [False, True],
        )
        return dgamma, None
    _, dgamma, dbeta = torch.ops.aten.native_layer_norm_backward.default(
        dy, input, [512], mean, inverse, weight, bias, [False, True, True],
    )
    return dgamma, dbeta


@torch.no_grad()
def affine(dy, input, mean, inverse, *, config=(4, 4)):
    """Return the affine outputs with the original partition rows and ATen sum."""
    if torch.version.git_version != _TORCH_COMMIT or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("The isolated affine probe requires the pinned strict PyTorch CUDA path")
    gamma, beta = torch.ops.e113_norm_affine_large.partials(dy, input, mean, inverse, *config)
    return gamma.sum(0), beta.sum(0) if beta is not None else None


@torch.no_grad()
def reverse_small(dy, input, mean, inverse, *, config=(4, 2)):
    """Isolated C-width probe retaining native small-row warp reduction."""
    if torch.version.git_version != _TORCH_COMMIT or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("The isolated affine probe requires the pinned strict PyTorch CUDA path")
    return torch.ops.e113_norm_affine_small.reverse(dy, input, mean, inverse, *config)
