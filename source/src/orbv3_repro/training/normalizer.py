"""DDP-consistent online target normalizers for the public ORB semantics."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist

from orb_models.forcefield.nn_util import ScalarNormalizer


class SynchronizedRunningBatchNorm1d(torch.nn.BatchNorm1d):
    """BatchNorm-compatible buffers updated from one global DDP mini-batch.

    ORB uses ``BatchNorm1d(1, affine=False, momentum=None)`` only as a running
    statistics accumulator. This class preserves its state-dict layout and
    cumulative-per-batch update rule while aggregating the current target values
    across ranks. It does not claim to reproduce an unpublished ORB trainer.
    """

    @classmethod
    def from_batch_norm(
        cls, source: torch.nn.BatchNorm1d
    ) -> "SynchronizedRunningBatchNorm1d":
        if source.num_features != 1 or source.affine or not source.track_running_stats:
            raise ValueError(
                "ORB scalar normalizers require one non-affine tracked feature"
            )
        if source.running_mean is None or source.running_var is None:
            raise ValueError("source BatchNorm has no running statistics")
        result = cls(
            1,
            eps=source.eps,
            momentum=None,
            affine=False,
            track_running_stats=True,
            device=source.running_mean.device,
            dtype=source.running_mean.dtype,
        )
        result.load_state_dict(source.state_dict(), strict=True)
        result.train(source.training)
        return result

    @torch.no_grad()
    def update_from_global_batch(self, values: torch.Tensor) -> None:
        """Update once from target values, allowing unequal local element counts."""
        flattened = values.detach().reshape(-1).to(dtype=torch.float64)
        statistics = torch.zeros(3, dtype=torch.float64, device=values.device)
        statistics[0] = flattened.numel()
        if flattened.numel():
            statistics[1] = flattened.sum()
            statistics[2] = torch.square(flattened).sum()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(statistics, op=dist.ReduceOp.SUM)

        count = int(statistics[0].item())
        # Public ORB skips updates when the flattened batch has fewer than two
        # values. Apply that condition to the global rather than rank-local batch.
        if count <= 1:
            return
        total = statistics[1]
        mean = total / count
        centered_sum_squares = torch.clamp(
            statistics[2] - total.square() / count,
            min=0.0,
        )
        unbiased_variance = centered_sum_squares / (count - 1)

        assert self.num_batches_tracked is not None
        assert self.running_mean is not None
        assert self.running_var is not None
        self.num_batches_tracked.add_(1)
        factor = 1.0 / float(self.num_batches_tracked.item())
        self.running_mean.mul_(1.0 - factor).add_(
            mean.to(self.running_mean), alpha=factor
        )
        self.running_var.mul_(1.0 - factor).add_(
            unbiased_variance.to(self.running_var), alpha=factor
        )


class SynchronizedScalarNormalizer(ScalarNormalizer):
    """ScalarNormalizer with global target-stat updates under DDP."""

    @classmethod
    def from_scalar_normalizer(
        cls, source: ScalarNormalizer
    ) -> "SynchronizedScalarNormalizer":
        result = cls(online=source.online)
        result.bn = SynchronizedRunningBatchNorm1d.from_batch_norm(source.bn)
        result.train(source.training)
        return result

    def forward(self, x: torch.Tensor, online: bool | None = None) -> torch.Tensor:
        """Update only an online training target, then normalize it."""
        use_online = self.online if online is None else online
        if self.training and use_online:
            self.bn.update_from_global_batch(x)

        assert self.bn.running_mean is not None
        assert self.bn.running_var is not None
        mean = self.bn.running_mean
        sigma = torch.sqrt(self.bn.running_var)
        if bool(sigma < 1e-6):
            raise ValueError("ScalarNormalizer has ~zero std.")
        return (x - mean) / sigma


def _replace_children(module: torch.nn.Module) -> int:
    replacements = 0
    for name, child in list(module.named_children()):
        if isinstance(child, SynchronizedScalarNormalizer):
            continue
        if isinstance(child, ScalarNormalizer):
            setattr(
                module,
                name,
                SynchronizedScalarNormalizer.from_scalar_normalizer(child),
            )
            replacements += 1
        else:
            replacements += _replace_children(child)
    return replacements


def install_synchronized_normalizers(model: torch.nn.Module) -> int:
    """Replace public ORB scalar normalizers without changing checkout files."""
    return _replace_children(model)


def iter_synchronized_normalizers(
    model: torch.nn.Module,
) -> Iterator[SynchronizedScalarNormalizer]:
    for module in model.modules():
        if isinstance(module, SynchronizedScalarNormalizer):
            yield module


def normalizer_state_vector(model: torch.nn.Module) -> torch.Tensor:
    """Flatten all running statistics in module traversal order."""
    values: list[torch.Tensor] = []
    device: torch.device | None = None
    for normalizer in iter_synchronized_normalizers(model):
        running_mean = normalizer.bn.running_mean
        running_var = normalizer.bn.running_var
        num_batches = normalizer.bn.num_batches_tracked
        assert running_mean is not None and running_var is not None
        assert num_batches is not None
        device = running_mean.device
        values.extend(
            (
                running_mean.detach().reshape(-1).to(torch.float64),
                running_var.detach().reshape(-1).to(torch.float64),
                num_batches.detach().reshape(-1).to(torch.float64),
            )
        )
    if values:
        return torch.cat(values)
    return torch.empty(0, dtype=torch.float64, device=device or torch.device("cpu"))


@torch.no_grad()
def normalizer_max_rank_delta(model: torch.nn.Module) -> float:
    """Return the largest buffer difference across ranks, or zero locally."""
    state = normalizer_state_vector(model)
    if not (dist.is_available() and dist.is_initialized()) or state.numel() == 0:
        return 0.0
    minimum = state.clone()
    maximum = state.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return float(torch.max(torch.abs(maximum - minimum)).item())


def synchronized_normalizer_record(model: torch.nn.Module) -> dict[str, Any]:
    normalizers = list(iter_synchronized_normalizers(model))
    return {
        "implementation": "public-online-semantics-multirank-consistency",
        "normalizer_count": len(normalizers),
        "target_updates_only": True,
        "prediction_updates": False,
        "eval_updates": False,
        "cumulative_momentum": None,
    }
