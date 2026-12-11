"""DDP-safe confidence loss while preserving public ORB target semantics."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as functional

from orb_models.forcefield import base
from orb_models.forcefield.forcefield_heads import ConfidenceHead


class DistributedSafeConfidenceHead(torch.nn.Module):
    """Confidence head with a global valid-atom mean and an empty-target guard.

    Public ORB 0.5.4 marks force errors above ``max_error`` with
    ``ignore_index`` before applying cross entropy. PyTorch's mean-reduced cross
    entropy is non-finite when every target is ignored. This adapter keeps the
    public binning and hard-clamp semantics, but computes the mean over valid
    atoms across all ranks and returns a differentiable zero when that global
    set is empty.

    The module and buffer names intentionally match ``ConfidenceHead`` so
    existing ORB-compatible state dictionaries remain loadable with
    ``strict=True``.
    """

    def __init__(self, source: ConfidenceHead):
        super().__init__()
        self.target = source.target
        self.num_bins = source.num_bins
        self.max_error = source.max_error
        self.detach_node_features = source.detach_node_features
        self.hard_clamp = source.hard_clamp
        self.ignore_index = source.ignore_index
        self.register_buffer("bin_edges", source.bin_edges.detach().clone())
        self.mlp = source.mlp
        self.train(source.training)

    @classmethod
    def from_confidence_head(
        cls, source: ConfidenceHead
    ) -> "DistributedSafeConfidenceHead":
        return cls(source)

    def get_error_bins(self, force_error: torch.Tensor) -> torch.Tensor:
        """Apply the public ORB 0.5.4 error binning unchanged."""
        clamped_error = torch.clamp(force_error, 0, self.max_error)
        bins = torch.bucketize(clamped_error, self.bin_edges) - 1
        clamped = torch.clamp(bins, 0, self.num_bins - 1)
        if self.hard_clamp:
            clamped[force_error > self.max_error] = self.ignore_index
        return clamped

    def forward(
        self, node_features: torch.Tensor, batch: base.AtomGraphs
    ) -> torch.Tensor:
        if self.detach_node_features:
            node_features = node_features.detach()
        return self.mlp(node_features)

    def predict(
        self, node_features: torch.Tensor, batch: base.AtomGraphs
    ) -> torch.Tensor:
        return torch.softmax(self(node_features, batch), dim=-1)

    def loss(
        self,
        confidence_logits: torch.Tensor,
        force_error: torch.Tensor,
        batch: base.AtomGraphs,
    ) -> base.ModelOutput:
        """Return the exact global valid-atom mean under DDP.

        DDP averages parameter gradients across ranks. Multiplying each local
        differentiable sum by ``world_size / global_valid_atoms`` therefore
        produces the same parameter gradient as one global valid-atom mean.
        """
        true_bins = self.get_error_bins(force_error)
        valid = true_bins != self.ignore_index
        per_atom_loss = functional.cross_entropy(
            confidence_logits,
            true_bins,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        local_loss_sum = per_atom_loss[valid].sum()
        pred_bins = torch.argmax(confidence_logits, dim=-1)

        statistics = torch.stack(
            (
                valid.sum(dtype=torch.int64),
                torch.tensor(
                    true_bins.numel(),
                    dtype=torch.int64,
                    device=confidence_logits.device,
                ),
                ((pred_bins == true_bins) & valid).sum(dtype=torch.int64),
            )
        )
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
        global_valid, global_total, global_correct = (
            int(value.item()) for value in statistics
        )
        world_size = dist.get_world_size() if distributed else 1

        if global_valid == 0:
            # Retain a graph edge to every confidence parameter even on an
            # all-ignore batch, keeping DDP parameter usage consistent.
            loss = confidence_logits.sum() * 0.0
        else:
            loss = local_loss_sum * (float(world_size) / float(global_valid))

        global_ignored = global_total - global_valid
        dtype = confidence_logits.dtype
        device = confidence_logits.device
        accuracy = torch.tensor(
            global_correct / global_total if global_total else 0.0,
            dtype=dtype,
            device=device,
        )
        ignored_fraction = torch.tensor(
            global_ignored / global_total if global_total else 0.0,
            dtype=dtype,
            device=device,
        )
        metrics = {
            "confidence_loss": loss,
            "confidence_loss_raw": loss,
            "confidence_accuracy": accuracy,
            "confidence_valid_atoms": torch.tensor(
                global_valid, dtype=torch.int64, device=device
            ),
            "confidence_ignored_atoms": torch.tensor(
                global_ignored, dtype=torch.int64, device=device
            ),
            "confidence_ignored_fraction": ignored_fraction,
            "confidence_guard_active": torch.tensor(
                float(global_valid == 0), dtype=dtype, device=device
            ),
        }
        return base.ModelOutput(loss=loss, log=metrics)


def _replace_children(module: torch.nn.Module) -> int:
    replacements = 0
    for name, child in list(module.named_children()):
        if isinstance(child, DistributedSafeConfidenceHead):
            continue
        if isinstance(child, ConfidenceHead):
            setattr(
                module,
                name,
                DistributedSafeConfidenceHead.from_confidence_head(child),
            )
            replacements += 1
        else:
            replacements += _replace_children(child)
    return replacements


def install_distributed_safe_confidence_heads(model: torch.nn.Module) -> int:
    """Replace official heads without modifying the pinned source checkout."""
    return _replace_children(model)


def iter_distributed_safe_confidence_heads(
    model: torch.nn.Module,
) -> Iterator[DistributedSafeConfidenceHead]:
    for module in model.modules():
        if isinstance(module, DistributedSafeConfidenceHead):
            yield module


def distributed_safe_confidence_record(model: torch.nn.Module) -> dict[str, Any]:
    heads = list(iter_distributed_safe_confidence_heads(model))
    return {
        "implementation": "global-valid-atom-mean-with-empty-target-guard",
        "head_count": len(heads),
        "public_binning_preserved": True,
        "all_ignore_behavior": "differentiable-zero",
        "warning_metric": "confidence_guard_active",
    }
