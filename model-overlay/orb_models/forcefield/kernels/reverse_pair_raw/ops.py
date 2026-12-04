"""NC reverse LayerNorm that saves raw edges and rebuilds the pack on fallback."""

import atexit
from collections import Counter
from functools import cache
import os
from pathlib import Path

import torch

from ..reverse_neighborhood.ops import _Transpose, _native_transpose, prepare_reverse
from ..reverse_pair_norm.nc_affine import _native_backward, joint_nc
from ..reverse_pair_norm.ops import LiveCudaPairPlan, _TORCH_COMMIT, _plain
from ..reverse_pair_norm.triton_impl import launch

_LIBRARY = "e113_reverse_pair_raw"
_KERNELS = ("forward", "affine_partials")


def build(directory):
    from torch.utils.cpp_extension import load

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    folder = Path(__file__).resolve().parent
    return load(
        name="e113_reverse_pair_raw", build_directory=str(directory), is_python_module=False,
        sources=[str(folder / "forward.cu"), str(folder / "affine.cu")],
        extra_cuda_cflags=["-O3", "--ftz=false"],
    )


@cache
def _supported_device(device):
    properties = torch.cuda.get_device_properties(device)
    return (properties.major, properties.minor) == (12, 0) and properties.multi_processor_count // 2 > 16


def _forward_miss(edge, baseline, weight, bias, cutoff, plan, eps):
    rows = len(edge)
    if type(plan) is not LiveCudaPairPlan:
        return "nonlive_pair_plan"
    if not edge.is_cuda or not _supported_device(edge.device) or torch.is_autocast_enabled("cuda"):
        return "device_or_autocast"
    if eps != 1e-5:
        return "epsilon"
    if not 65536 < rows <= 131072:
        return "row_count"
    if (cutoff.shape != plan.reverse.shape or plan.reverse.shape != (rows,)
            or any(value.device != edge.device for value in (plan.reverse, plan.valid))
            or (plan.reverse._version, plan.valid._version) != plan.versions):
        return "pair_metadata"
    if (weight is None or bias is None or weight.shape != (512,) or bias.shape != (512,)
            or edge.shape != (rows, 256) or baseline.shape != (rows, 256)
            or not all(_plain(value, edge.device) for value in (edge, baseline, weight, bias, cutoff))):
        return "layout"
    if any(value.data_ptr() % 16 for value in (edge, baseline, weight, bias)):
        return "alignment"
    return None


def _backward_miss(edge, grad, residual, needs_edge, needs_weight, needs_bias):
    if not edge.is_cuda:
        return "device"
    if torch.is_grad_enabled():
        return "higher_order"
    if not (needs_edge and needs_weight and needs_bias):
        return "grad_mask"
    if grad is None or residual is None:
        return "unpaired_adjoint"
    if not _plain(grad, edge.device) or not _plain(residual, edge.device) or grad.data_ptr() % 16:
        return "layout"
    return None


def _rebuild_pack(edge, cutoff, reverse, valid):
    if edge.is_cuda and not torch.is_grad_enabled():
        from ..reverse_neighborhood.triton_impl import prepare

        packed, _ = prepare(edge, None, cutoff, reverse, valid, write_residual=False)
    else:
        packed, _ = prepare_reverse(edge, edge, cutoff, reverse, valid, verified=True)
    return packed


class _RawPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, baseline, weight, bias, cutoff, reverse, valid, owners, eps, counts):
        if edge.is_cuda:
            residual, normalized, mean, inv = torch.ops.e113_reverse_pair_raw.forward(
                edge, baseline, weight, bias, cutoff, reverse, valid, owners, eps,
            )
        else:
            packed, residual = prepare_reverse(edge, baseline, cutoff, reverse, valid, verified=True)
            normalized, mean, inv = torch.ops.aten.native_layer_norm.default(packed, [512], weight, bias, eps)
        ctx.save_for_backward(edge, weight, bias, mean, inv, cutoff, reverse, valid, owners)
        ctx.counts = counts
        ctx.set_materialize_grads(False)
        return normalized, residual

    @staticmethod
    def backward(ctx, grad, residual):
        edge, weight, bias, mean, inv, cutoff, reverse, valid, owners = ctx.saved_tensors
        needs_edge, needs_baseline, needs_weight, needs_bias = ctx.needs_input_grad[:4]
        needs_norm = needs_edge or needs_weight or needs_bias
        counts = ctx.counts
        if counts is not None:
            counts["backward_attempted"] += 1
        reason = _backward_miss(edge, grad, residual, needs_edge, needs_weight, needs_bias)
        if reason is None:
            gamma, beta = torch.ops.e113_reverse_pair_raw.affine_partials(
                grad, edge, cutoff, reverse, valid, mean, inv,
            )
            grad_weight, grad_bias = gamma.sum(0), beta.sum(0)
            grad_edge = launch(edge, grad, weight, mean, inv, residual, cutoff, reverse, valid, owners)
            if counts is not None:
                counts["backward_launched"] += 1
        else:
            if counts is not None:
                counts[f"backward_fallback_{reason}"] += 1
            grad_packed, grad_weight, grad_bias = None, None, None
            if grad is not None and needs_norm:
                packed = _rebuild_pack(edge, cutoff, reverse, valid)
                if counts is not None:
                    counts["backward_rebuilt"] += 1
                grad_packed, grad_weight, grad_bias = _native_backward(
                    grad, packed, weight, bias, mean, inv, [needs_edge, needs_weight, needs_bias],
                )
            grad_edge = None
            if needs_edge and (grad_packed is not None or residual is not None):
                if edge.is_cuda and all(value is None or _plain(value, edge.device)
                                        for value in (grad_packed, residual)):
                    grad_edge = _Transpose.apply(grad_packed, residual, cutoff, reverse, valid)
                else:
                    grad_edge = _native_transpose(grad_packed, residual, cutoff, reverse, valid)
        return (grad_edge, residual if needs_baseline else None, grad_weight, grad_bias,
                None, None, None, None, None, None)


class _RawRunner:
    def __init__(self, forward_preparation, affine_reduction):
        self.forward_preparation = forward_preparation
        self.affine_reduction = affine_reduction
        self.counts = Counter()

    def miss(self, reason):
        self.counts["forward_attempted"] += 1
        self.counts[f"forward_fallback_{reason}"] += 1

    def __call__(self, edge, baseline, weight, bias, cutoff, plan, *, eps=1e-5):
        reason = _forward_miss(edge, baseline, weight, bias, cutoff, plan, eps)
        if reason is not None:
            self.miss(reason)
            return joint_nc(edge, baseline, weight, bias, cutoff, plan, eps=eps,
                            forward_preparation=self.forward_preparation, affine_reduction=self.affine_reduction)
        self.counts["forward_attempted"] += 1
        result = _RawPair.apply(edge, baseline, weight, bias, cutoff, plan.reverse, plan.valid, plan.owners,
                                eps, self.counts)
        self.counts["forward_launched"] += 1
        return result

    def report(self):
        counts = self.counts
        fields = []
        for stage in ("forward", "backward"):
            reasons = sorted((key, count) for key, count in counts.items() if key.startswith(f"{stage}_fallback_"))
            fields.extend((f"{stage}_attempted={counts[f'{stage}_attempted']}",
                           f"{stage}_launched={counts[f'{stage}_launched']}",
                           f"{stage}_fallback={sum(count for _, count in reasons)}"))
            fields.extend(f"{key}={count}" for key, count in reasons)
        fields.append(f"backward_rebuilt={counts['backward_rebuilt']}")
        print(f"E113_NC_REVERSE_PAIR_RAW rank={os.getenv('RANK', '0')} " + " ".join(fields), flush=True)


def load_reverse_pair_raw(library, *, forward_preparation, affine_reduction, report=False):
    """Load the no-pack route with the configured R77 and R81 paired fallbacks."""
    if torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("The NC raw reverse library requires pinned PyTorch 2.11.0+cu128")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    if not all(torch._C._dispatch_has_kernel_for_dispatch_key(f"{_LIBRARY}::{name}", "CUDA") for name in _KERNELS):
        raise RuntimeError("The NC raw reverse library did not register both CUDA kernels")
    runner = _RawRunner(forward_preparation, affine_reduction)
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                runner.report()

    return runner
