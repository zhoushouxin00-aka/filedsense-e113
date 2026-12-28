"""Isolated reverse-pair B1 and its native derivative fallback."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..reverse_neighborhood.ops import _native_transpose


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


@dataclass(frozen=True)
class PairPlan:
    reverse: torch.Tensor
    valid: torch.Tensor
    owners: torch.Tensor
    versions: tuple[int, int, int]


@dataclass(frozen=True)
class LiveCudaPairPlan:
    reverse: torch.Tensor
    valid: torch.Tensor
    versions: tuple[int, int]
    owners: None = None


def prepare_live_pairs(reverse, valid, *, verified):
    """Use the frozen producer's verified CUDA result without new tensor operations."""
    if not verified:
        raise ValueError("Live pair metadata must come from the verified reverse edge producer")
    if (not reverse.is_cuda or valid.device != reverse.device or reverse.ndim != 1
            or reverse.dtype != torch.int64 or valid.dtype != torch.bool or valid.shape != reverse.shape
            or not reverse.is_contiguous() or not valid.is_contiguous()):
        raise ValueError("Expected contiguous CUDA reverse metadata")
    return LiveCudaPairPlan(reverse, valid, (reverse._version, valid._version))


def prepare_pairs(reverse, valid, *, device=None):
    """Prepare owners from CPU metadata before dispatch, with no GPU synchronization."""
    if (reverse.device.type != "cpu" or valid.device.type != "cpu" or reverse.ndim != 1
            or reverse.dtype != torch.int64 or valid.dtype != torch.bool or valid.shape != reverse.shape):
        raise ValueError("Expected matching CPU reverse metadata")
    edge = torch.arange(reverse.numel(), dtype=torch.int64)
    mates = reverse[valid]
    if (not torch.all((mates >= 0) & (mates < edge.numel()))
            or not torch.all(valid[mates]) or not torch.equal(reverse[mates], edge[valid])):
        raise ValueError("Expected mutually paired valid reverse edges")
    owners = edge[~valid | (reverse >= edge)]
    distinct = valid[owners] & (reverse[owners] != owners)
    covered = torch.cat((owners, reverse[owners[distinct]])).sort().values
    if not torch.equal(covered, edge):
        raise ValueError("Pair owners must cover each edge exactly once")
    reverse = torch.where(valid, reverse, 0).contiguous().to(device)
    valid = valid.contiguous().clone().to(device)
    owners = owners.to(device=device, dtype=torch.int32)
    versions = tuple(tensor._version for tensor in (reverse, valid, owners))
    return PairPlan(reverse, valid, owners, versions)


def _packed(edge, cutoff, reverse, valid):
    active = torch.where((cutoff > 0)[:, None], edge, 0.0)
    positions = torch.where(valid, reverse, 0)
    reflected = torch.where(valid[:, None], active.index_select(0, positions), 0.0)
    return torch.cat((active, reflected), dim=-1)


def native_pair_input_vjp(edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid):
    packed = _packed(edge, cutoff, reverse, valid)
    dx, _, _ = torch.ops.aten.native_layer_norm_backward.default(
        upstream, packed, [512], mean, inv, weight, None, [True, False, False],
    )
    return _native_transpose(dx, residual, cutoff, reverse, valid)


def _plain(tensor, device):
    return (type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.device == device
            and tensor.dtype == torch.float32 and tensor.layout == torch.strided and tensor.is_contiguous()
            and not tensor.is_neg() and not tensor.is_conj() and not tensor._is_zerotensor())


class _PairInputAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, eps, fused):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid)
        ctx.eps = eps
        if fused:
            from .triton_impl import launch

            return launch(edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners)
        return native_pair_input_vjp(edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid)

    @staticmethod
    def backward(ctx, direction):
        if direction is None:
            return (None,) * 12
        edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid = ctx.saved_tensors
        eligible = ctx.needs_input_grad
        wants = tuple((i, t) for i, t in ((0, edge), (1, upstream), (2, weight), (5, residual)) if eligible[i])
        results = [None] * 12
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            if create_graph:
                packed = _packed(edge, cutoff, reverse, valid)
                if not packed.requires_grad:
                    packed.requires_grad_()
                normalized = F.layer_norm(packed, [512], weight, None, ctx.eps)
                dx, = torch.autograd.grad(normalized, packed, upstream, create_graph=True)
                result = _native_transpose(dx, residual, cutoff, reverse, valid)
            else:
                result = native_pair_input_vjp(edge, upstream, weight, mean, inv, residual, cutoff, reverse, valid)
            grads = torch.autograd.grad(result, tuple(t for _, t in wants), direction,
                                        allow_unused=True, create_graph=create_graph)
        for (index, _), grad in zip(wants, grads, strict=True):
            results[index] = grad
        return tuple(results)


def pair_input_vjp(edge, upstream, weight, mean, inv, residual, cutoff, plan, *, eps=1e-5):
    """Apply the candidate when eligible. This API is for isolated replay."""
    metadata = plan.reverse, plan.valid, plan.owners
    if any(tensor._version != version for tensor, version in zip(metadata, plan.versions, strict=True)):
        raise ValueError("Reverse pair metadata changed after validation")
    rows = len(edge)
    use_triton = (
        edge.is_cuda and torch.version.git_version == _TORCH_COMMIT and not torch.is_autocast_enabled("cuda")
        and all(_plain(tensor, edge.device) for tensor in (edge, upstream, weight, mean, inv, residual, cutoff))
        and edge.shape == residual.shape == (rows, 256) and upstream.shape == (rows, 512)
        and weight.shape == (512,) and mean.numel() == inv.numel() == rows and cutoff.shape == (rows,)
        and 0 < rows and rows * 512 < 2**31 and len(plan.reverse) == rows
        and all(tensor.device == edge.device for tensor in metadata)
    )
    return _PairInputAdjoint.apply(edge, upstream, weight, mean, inv, residual, cutoff, *metadata, eps, use_triton)
