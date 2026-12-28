"""NC reverse normalization with paired input VJP and native affine gradients."""

import atexit
from collections import Counter
from importlib.util import find_spec
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from ..reverse_neighborhood.ops import _Transpose, _native_transpose, prepare_reverse
from ..shape_routes import record
from .ops import LiveCudaPairPlan, _TORCH_COMMIT, _plain

_HAS_TRITON = find_spec("triton") is not None
_FORWARD_OP = "e113_reverse_pair_forward::launch"


class _ForwardPreparation:
    def __init__(self, launch):
        self.launch = launch
        self.counts = Counter()

    def miss(self, reason):
        self.counts[f"fallback_{reason}"] += 1

    def __call__(self, edge, baseline, weight, bias, cutoff, reverse, valid, eps):
        self.counts["attempted"] += 1
        states = self.launch(edge, baseline, weight, bias, cutoff, reverse, valid, None, eps)
        self.counts["launched"] += 1
        record("reverse_pair_forward", "F", "custom_kernel", "paired_layer_norm",
               (edge, baseline, weight, bias, cutoff, reverse, valid))
        return states


def load_forward_preparation(library, *, report=False):
    """Load the certified SM120 preparation once during NC mode installation."""
    if torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise RuntimeError("The NC reverse forward library requires pinned PyTorch 2.11.0+cu128")
    torch.ops.load_library(str(Path(library).resolve(strict=True)))
    if not torch._C._dispatch_has_kernel_for_dispatch_key(_FORWARD_OP, "CUDA"):
        raise RuntimeError("The NC reverse forward library did not register its CUDA kernel")
    preparation = _ForwardPreparation(torch.ops.e113_reverse_pair_forward.launch.default)
    if report:
        owner = os.getpid()

        @atexit.register
        def activation():
            if os.getpid() == owner:
                counts = preparation.counts
                reasons = " ".join(f"{key}={count}" for key, count in sorted(counts.items())
                                   if key.startswith("fallback_"))
                fallback = sum(count for key, count in counts.items() if key.startswith("fallback_"))
                rank = os.getenv("RANK", "0")
                print(f"E113_NC_REVERSE_PAIR_FORWARD rank={rank} attempted={counts['attempted']} "
                      f"launched={counts['launched']} fallback={fallback}" + (f" {reasons}" if reasons else ""),
                      flush=True)
    return preparation


def _native_backward(grad, packed, weight, bias, mean, inv, mask):
    return torch.ops.aten.native_layer_norm_backward.default(
        grad, packed, [512], mean, inv, weight, bias, mask,
    )


def _paired_backward(grad, packed, weight, bias, mean, inv, residual, cutoff,
                     reverse, valid, owners, needs_weight, needs_bias, affine_reduction=None):
    from .triton_impl import launch_packed

    if needs_weight or needs_bias:
        use_affine_reduction = False
        if affine_reduction is not None:
            if needs_weight and needs_bias:
                use_affine_reduction = affine_reduction.eligible(grad, packed, mean, inv)
            else:
                affine_reduction.miss("affine_mask")
                record("norm_affine_large", "B1", "delegated", "affine_mask", (grad, packed, mean, inv))
        if use_affine_reduction:
            grad_weight, grad_bias = affine_reduction(grad, packed, mean, inv)
        else:
            _, grad_weight, grad_bias = _native_backward(
                grad, packed, weight, bias, mean, inv, [False, needs_weight, needs_bias],
            )
            record("norm_affine_large", "B1", "native", "layer_norm_affine",
                   (grad, packed, mean, inv), context=(needs_weight, needs_bias))
    else:
        if affine_reduction is not None:
            affine_reduction.counts["skipped_no_affine"] += 1
        grad_weight, grad_bias = None, None
    grad_edge = launch_packed(
        packed, grad, weight, mean, inv, residual, cutoff, reverse, valid, owners,
    )
    return grad_edge, grad_weight, grad_bias


class _NCAffinePair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, baseline, weight, bias, cutoff, reverse, valid, owners, eps, forward_preparation,
                affine_reduction):
        if forward_preparation is None:
            packed, residual = prepare_reverse(edge, baseline, cutoff, reverse, valid, verified=True)
            normalized, mean, inv = torch.ops.aten.native_layer_norm.default(packed, [512], weight, bias, eps)
            record("reverse_pair_norm", "F", "native", "packed_layer_norm", (packed, weight, bias))
        else:
            packed, residual, normalized, mean, inv = forward_preparation(
                edge, baseline, weight, bias, cutoff, reverse, valid, eps,
            )
            record("reverse_pair_norm", "F", "custom_graph", "paired_preparation",
                   (edge, baseline, weight, bias, cutoff, reverse, valid))
        ctx.save_for_backward(packed, weight, bias, mean, inv, cutoff, reverse, valid, owners)
        ctx.affine_reduction = affine_reduction
        ctx.set_materialize_grads(False)
        return normalized, residual, packed

    @staticmethod
    def backward(ctx, grad, residual, direct_pack):
        packed, weight, bias, mean, inv, cutoff, reverse, valid, owners = ctx.saved_tensors
        needs_edge, needs_baseline, needs_weight, needs_bias = ctx.needs_input_grad[:4]
        affine_reduction = ctx.affine_reduction
        higher_order = torch.is_grad_enabled()
        if (not higher_order and needs_edge and direct_pack is None
                and grad is not None and residual is not None
                and _plain(grad, packed.device) and grad.data_ptr() % 16 == 0
                and _plain(residual, packed.device)):
            grad_edge, grad_weight, grad_bias = _paired_backward(
                grad, packed, weight, bias, mean, inv, residual, cutoff,
                reverse, valid, owners, needs_weight, needs_bias, affine_reduction,
            )
            record("reverse_pair_norm", "B1", "custom_kernel", "packed_input_vjp",
                   (packed, grad, residual, weight, bias, cutoff, reverse, valid, mean, inv))
        else:
            if affine_reduction is not None:
                if grad is not None and (needs_weight or needs_bias):
                    affine_reduction.miss("higher_order" if higher_order else "unpaired_adjoint")
                    record("norm_affine_large", "B1", "delegated", "higher_order" if higher_order else "unpaired_adjoint",
                           (grad, packed, mean, inv))
                else:
                    affine_reduction.counts["skipped_no_affine"] += 1
            grad_pack, grad_weight, grad_bias = None, None, None
            if grad is not None and (needs_edge or needs_weight or needs_bias):
                grad_pack, grad_weight, grad_bias = _native_backward(
                    grad, packed, weight, bias, mean, inv, [needs_edge, needs_weight, needs_bias],
                )
                record("reverse_pair_norm", "B1", "native", "higher_order" if higher_order else "unpaired_adjoint",
                       (packed, grad, residual, direct_pack, weight, bias, mean, inv))
            if needs_edge and direct_pack is not None:
                grad_pack = direct_pack if grad_pack is None else grad_pack + direct_pack
            grad_edge = None
            if needs_edge and (grad_pack is not None or residual is not None):
                values = grad_pack, residual
                if all(value is None or _plain(value, packed.device) for value in values):
                    grad_edge = _Transpose.apply(grad_pack, residual, cutoff, reverse, valid)
                else:
                    grad_edge = _native_transpose(grad_pack, residual, cutoff, reverse, valid)
        return (grad_edge, residual if needs_baseline else None, grad_weight, grad_bias,
                None, None, None, None, None, None, None)


def joint_nc(edge, baseline, weight, bias, cutoff, plan, *, eps=1e-5, forward_preparation=None,
             affine_reduction=None):
    """Return normalized features and the reverse residual for the NC block."""
    metadata = plan.reverse, plan.valid, plan.owners
    checked = metadata[:2] if plan.owners is None else metadata
    if any(tensor._version != version for tensor, version in zip(checked, plan.versions, strict=True)):
        raise ValueError("Reverse pair metadata changed after validation")
    rows = len(edge)
    if len(plan.reverse) != rows or any(tensor.device != edge.device for tensor in checked):
        raise ValueError("Reverse pair metadata must match the edge count and device")
    supported = (
        _HAS_TRITON and edge.is_cuda and torch.version.git_version == _TORCH_COMMIT
        and torch.cuda.get_device_capability(edge.device) == (12, 0)
        and not torch.is_autocast_enabled("cuda") and 0 < rows and rows * 512 < 2**31
        and edge.shape == baseline.shape == (rows, 256) and weight is not None and bias is not None
        and weight.shape == bias.shape == (512,) and cutoff.shape == (rows,)
        and all(_plain(tensor, edge.device) for tensor in (edge, baseline, weight, bias, cutoff))
        and weight.data_ptr() % 16 == 0 and bias.data_ptr() % 16 == 0
    )
    if supported:
        if forward_preparation is not None:
            reason = None
            if type(plan) is not LiveCudaPairPlan:
                reason = "nonlive_owners"
            elif eps != 1e-5:
                reason = "epsilon"
            elif edge.data_ptr() % 16 or baseline.data_ptr() % 16:
                reason = "alignment"
            if reason is not None:
                forward_preparation.miss(reason)
                record("reverse_pair_forward", "F", "delegated", reason,
                       (edge, baseline, weight, bias, cutoff, *metadata))
                forward_preparation = None
        normalized, residual, _ = _NCAffinePair.apply(edge, baseline, weight, bias, cutoff, *metadata, eps,
                                                      forward_preparation, affine_reduction)
    else:
        if forward_preparation is not None:
            forward_preparation.miss("unsupported_pair")
            record("reverse_pair_forward", "F", "delegated", "unsupported_pair",
                   (edge, baseline, weight, bias, cutoff, *metadata))
        if affine_reduction is not None:
            affine_reduction.miss("unsupported_pair")
        packed, residual = prepare_reverse(edge, baseline, cutoff, plan.reverse, plan.valid, verified=True)
        normalized = F.layer_norm(packed, (512,), weight, bias, eps)
        record("reverse_pair_norm", "F", "native", "unsupported_pair", (edge, baseline, weight, bias, cutoff, *metadata))
    return normalized, residual
