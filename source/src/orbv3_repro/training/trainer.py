"""Rank-safe training, validation, logging, and exact-state resume."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import math
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from orbv3_repro.config import RuntimeConfig, is_inherit_finetune, validation_steps_for_schedule
from orbv3_repro.data.ase_data import DataBundle, set_bundle_epoch
from orbv3_repro.data.denoising import rebuild_noisy_neighbors
from orbv3_repro.provenance import EventLogger
from orbv3_repro.training.checkpoint import (
    CheckpointManager,
    capture_rng_state,
    restore_rng_state,
    unwrap_model,
)
from orbv3_repro.training.distributed import DistributedContext
from orbv3_repro.training.normalizer import (
    normalizer_max_rank_delta,
    normalizer_state_vector,
)
from orbv3_repro.training.losses import (
    add_canonical_supervised_loss_metrics,
    supervised_model_loss,
)
from orbv3_repro.training.metric_reduction import (
    is_private_metric_metadata,
    metric_counts,
)
from orbv3_repro.training.precision import verify_fp32_tensors_across_ranks
from orbv3_repro.training.optimizer_attribution import AdamUpdateProbe
from orbv3_repro.training.kappa_validation import kappa_steps, validate_kappa


_WEIGHTED_GRADIENT_COMPONENTS = {
    "energy": "energy_loss_weighted",
    "forces": "forces_loss_weighted",
    "stress": "stress_loss_weighted",
    "equigrad": "equigrad_loss_weighted",
}
_ONLINE_GRADIENT_PREFIX = "gradient_percent/"
_ONLINE_ALL_GRADIENT_PREFIX = "gradient_percent_all/"
_LEGACY_GRADIENT_COMPONENTS = ("energy", "forces", "stress")
_OPTIMIZER_ATTRIBUTION_PREFIXES = (
    "optimizer_update/", "optimizer_shapley/", "optimizer_shapley_background/", "optimizer_shapley_efs/",
)


def _optimizer_attribution_due(interval: int, step: int, final_step: int) -> bool:
    """Sample the first, periodic and last executed optimizer updates."""
    return interval > 0 and (step == 1 or step % interval == 0 or step == final_step)


def _gradient_percentage_metrics(
    norms: Mapping[str, float],
) -> dict[str, float]:
    """Keep the historical E/F/S denominator and add an explicit E/F/S/EquiGrad view."""
    metrics: dict[str, float] = {}
    groups = (
        (_ONLINE_GRADIENT_PREFIX, _LEGACY_GRADIENT_COMPONENTS),
        (_ONLINE_ALL_GRADIENT_PREFIX, tuple(_WEIGHTED_GRADIENT_COMPONENTS)),
    )
    for prefix, names in groups:
        denominator = sum(norms.get(name, 0.0) for name in names)
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise FloatingPointError(
                f"invalid online component-gradient denominator for {prefix}"
            )
        group = {
            f"{prefix}{name}": 100.0 * norms.get(name, 0.0) / denominator
            for name in names
        }
        if not math.isclose(sum(group.values()), 100.0, abs_tol=1e-5):
            raise RuntimeError(
                f"online gradient percentages do not sum to 100 for {prefix}"
            )
        metrics.update(group)
    return metrics


@dataclass
class TrainerState:
    epoch: int = 0
    batch_in_epoch: int = 0
    global_step: int = 0
    best_validation_loss: float = math.inf


def _epoch_coordinate(
    state: TrainerState, epoch_batch_counts: Sequence[int] | None
) -> float:
    """Return a resume-stable fractional epoch coordinate for logging."""
    if epoch_batch_counts is None:
        return float(state.epoch)
    if state.epoch >= len(epoch_batch_counts):
        return float(len(epoch_batch_counts))
    batches = int(epoch_batch_counts[state.epoch])
    if batches <= 0:
        raise ValueError("epoch batch counts must be positive")
    return float(state.epoch) + state.batch_in_epoch / batches


class LossModule(torch.nn.Module):
    """Expose ``model.loss`` through forward so DDP prepares each iteration."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, batch: Any):
        return add_canonical_supervised_loss_metrics(
            self.model, supervised_model_loss(self.model, batch)
        )


def wrap_for_training(
    model: torch.nn.Module,
    distributed: DistributedContext,
    find_unused_parameters: bool,
) -> torch.nn.Module:
    wrapper = LossModule(model)
    if not distributed.enabled:
        return wrapper
    kwargs: dict[str, Any] = {"find_unused_parameters": find_unused_parameters}
    if distributed.device.type == "cuda":
        kwargs.update(
            device_ids=[distributed.local_rank], output_device=distributed.local_rank
        )
    return DistributedDataParallel(wrapper, **kwargs)


class _MetricAccumulator:
    def __init__(self) -> None:
        self.sums: dict[str, float] = {}
        self.counts: dict[str, float] = {}
        self.reductions: dict[str, str] = {}

    def update(
        self,
        values: Mapping[str, Any],
        *,
        reductions: Mapping[str, str] | None = None,
        default_weight: float = 1.0,
    ) -> None:
        explicit_counts = metric_counts(values)
        reductions = reductions or {}
        for key, value in values.items():
            if is_private_metric_metadata(key):
                continue
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.detach().item()
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                reduction = reductions.get(key, "mean")
                if reduction not in {"mean", "sum", "max", "min"}:
                    raise ValueError(
                        f"unsupported metric reduction {reduction!r} for {key}"
                    )
                previous = self.reductions.setdefault(key, reduction)
                if previous != reduction:
                    raise ValueError(
                        f"metric {key} changed reduction from {previous} to {reduction}"
                    )
                scalar = float(value)
                if reduction == "mean":
                    weight = explicit_counts.get(key, default_weight)
                    if weight <= 0.0:
                        continue
                    self.sums[key] = self.sums.get(key, 0.0) + scalar * weight
                    self.counts[key] = self.counts.get(key, 0.0) + weight
                elif reduction == "sum":
                    self.sums[key] = self.sums.get(key, 0.0) + scalar
                    self.counts[key] = 1.0
                elif reduction == "max":
                    self.sums[key] = max(self.sums.get(key, -math.inf), scalar)
                    self.counts[key] = 1.0
                else:
                    self.sums[key] = min(self.sums.get(key, math.inf), scalar)
                    self.counts[key] = 1.0

    def averages(self) -> dict[str, float]:
        output: dict[str, float] = {}
        for key, total in self.sums.items():
            if self.counts.get(key, 0.0) <= 0.0:
                continue
            if self.reductions.get(key, "mean") == "mean":
                output[key] = total / self.counts[key]
            else:
                output[key] = total
        return output

    def clear(self) -> None:
        self.sums.clear()
        self.counts.clear()
        self.reductions.clear()


class _RollingMetricWindow:
    """Detached per-optimizer-step records; overlapping weighted MAE, not smoothing."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("rolling metric capacity must be positive")
        self.capacity = capacity
        self.values: deque[dict[str, float]] = deque(maxlen=capacity)

    def update(self, values: Mapping[str, Any]) -> None:
        scalars = {}
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.detach().item()
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                scalars[key] = float(value)
        self.values.append(scalars)

    def accumulator(self) -> _MetricAccumulator:
        accumulator = _MetricAccumulator()
        for values in self.values:
            accumulator.update(values, reductions=_training_window_reductions(values))
        return accumulator

    def state_dict(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "values": list(self.values)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state["capacity"] != self.capacity or len(state["values"]) > self.capacity:
            raise ValueError("rolling metric window state does not match capacity")
        self.values.clear()
        for values in state["values"]:
            self.update(values)


def observation_policy(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize legacy defaults so only a real reporting change triggers a gate."""
    runtime = config.get("runtime", {})
    source = runtime.get("validation_weights_source", "auto")
    if source == "auto":
        source = "ema" if (
            is_inherit_finetune(config.get("model", {}).get("initialization", "scratch"))
            and runtime.get("ema_decay", 0) > 0
        ) else "raw"
    policy = {
        "training_metric_window_steps": runtime.get("training_metric_window_steps", 0),
        "log_instant_metrics": runtime.get("log_instant_metrics", False),
        "log_gradient_percent_at_validation_steps": runtime.get(
            "log_gradient_percent_at_validation_steps", False
        ),
        "validation_weights_source": source,
        "log_raw_validation": runtime.get("log_raw_validation", False),
        "explicit_validation_steps": tuple(
            runtime.get("explicit_validation_steps", ())
        ),
    }

    interval = int(runtime.get("optimizer_attribution_every_steps", 0))
    if interval:
        policy["optimizer_attribution_every_steps"] = interval
    if runtime.get("kappa_validation_contract"):
        policy["kappa_validation_contract"] = runtime["kappa_validation_contract"]
        policy["kappa_validation_every_epochs"] = runtime.get("kappa_validation_every_epochs", 0.5)
    return policy


def _training_window_reductions(values: Mapping[str, Any]) -> dict[str, str]:
    """Select non-mean reductions for counts, peaks, and numerical guards."""
    reductions: dict[str, str] = {}
    for key in values:
        if key in {"confidence_valid_atoms", "confidence_ignored_atoms"}:
            reductions[key] = "sum"
        elif key.startswith("max_memory_") or key == "normalizer_max_rank_delta":
            reductions[key] = "max"
        elif key in {"confidence_guard_active", "gradient_clip_triggered"}:
            reductions[key] = "max"
        elif key in {"targets_all_finite", "gradients_all_finite"}:
            reductions[key] = "min"
    return reductions


def _validation_metric_reductions(values: Mapping[str, Any]) -> dict[str, str]:
    return {
        key: "sum"
        for key in ("confidence_valid_atoms", "confidence_ignored_atoms")
        if key in values
    }


def _finalize_training_metric_window(
    accumulator: _MetricAccumulator,
    latest: Mapping[str, Any],
    *,
    window_steps: int,
) -> dict[str, Any]:
    """Average scalar optimizer-step metrics and retain endpoint coordinates."""
    if window_steps < 1:
        raise ValueError("training metric window must contain at least one step")
    metrics: dict[str, Any] = accumulator.averages()
    rate_denominator = accumulator.sums.get("end_to_end_step_seconds", 0.0)
    if rate_denominator > 0.0:
        metrics["steps_per_second"] = window_steps / rate_denominator
        for count_key, rate_key in (
            ("global_batch_structures", "structures_per_second"),
            ("global_batch_atoms", "atoms_per_second"),
            ("global_batch_edges", "edges_per_second"),
        ):
            total = accumulator.sums.get(count_key)
            if total is not None:
                metrics[rate_key] = total / rate_denominator
    if "learning_rate" in latest:
        metrics["learning_rate"] = latest["learning_rate"]
    for key, value in latest.items():
        if is_private_metric_metadata(key):
            continue
        if key not in metrics:
            metrics[key] = value
    metrics["metric_window_steps"] = float(window_steps)
    return metrics


def _metric_is_finite(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def _is_empty_bucket_metric(
    name: str, value: Any, metrics: Mapping[str, Any]
) -> bool:
    """Identify ORB diagnostic buckets with no observations in this rank batch."""
    if "_bucket_" not in name:
        return False
    if isinstance(value, torch.Tensor):
        is_nan = value.numel() == 1 and bool(torch.isnan(value).all())
    elif isinstance(value, (int, float)):
        is_nan = math.isnan(float(value))
    else:
        return False
    if not is_nan:
        return False

    base_name = name.split("_bucket_", maxsplit=1)[0]
    base_value = metrics.get(base_name)
    return base_value is not None and _metric_is_finite(base_value)


def _verify_training_metrics(metrics: Mapping[str, Any], step: int) -> list[str]:
    """Reject numerical failures while allowing NaN from unsupported ORB buckets."""
    empty_buckets: list[str] = []
    for name, value in metrics.items():
        if _metric_is_finite(value):
            continue
        if _is_empty_bucket_metric(name, value, metrics):
            empty_buckets.append(name)
            continue
        raise FloatingPointError(f"non-finite training metric {name} at step {step}")
    return sorted(empty_buckets)


def _confidence_guard_warning(
    metrics: Mapping[str, Any], *, phase: str, step: int
) -> str | None:
    """Format a rank-zero raw-log warning when the empty-target guard fires."""
    active = metrics.get("confidence_guard_active")
    if isinstance(active, torch.Tensor):
        if active.numel() != 1:
            return None
        active = active.detach().item()
    if not isinstance(active, (int, float)) or float(active) <= 0.0:
        return None

    def scalar(name: str) -> int:
        value = metrics.get(name, 0)
        if isinstance(value, torch.Tensor):
            value = value.detach().item()
        return int(value) if isinstance(value, (int, float)) else 0

    return (
        "WARNING: confidence-loss guard activated "
        f"phase={phase} step={step}: global_valid_atoms="
        f"{scalar('confidence_valid_atoms')}, global_ignored_atoms="
        f"{scalar('confidence_ignored_atoms')}; using differentiable zero "
        "confidence loss for this batch."
    )


class Trainer:
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        scaler: torch.amp.GradScaler,
        data: DataBundle,
        runtime: RuntimeConfig,
        distributed: DistributedContext,
        checkpoint_manager: CheckpointManager,
        logger: EventLogger,
        config: Mapping[str, Any],
        config_hash: str,
        provenance: Mapping[str, Any],
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.data = data
        self.runtime = runtime
        self.distributed = distributed
        self.checkpoints = checkpoint_manager
        self.logger = logger
        self.config = config
        self.config_hash = config_hash
        self.provenance = dict(provenance)
        self.state = TrainerState()
        self._seen_training_sample_ids: set[int] = set()
        self._strict_fp32_first_step_checked = False
        self._rolling_metrics = (
            _RollingMetricWindow(runtime.training_metric_window_steps)
            if runtime.training_metric_window_steps else None
        )
        self.ema_model: torch.optim.swa_utils.AveragedModel | None = None
        if runtime.ema_decay > 0.0:
            self.ema_model = torch.optim.swa_utils.AveragedModel(
                unwrap_model(model),
                device=distributed.device,
                multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(
                    runtime.ema_decay
                ),
                use_buffers=False,
            )
            # Treat the initialization weights as the first EMA observation so
            # the first optimizer update applies decay instead of replacing them.
            self.ema_model.n_averaged.fill_(1)

    def _synchronize_device(self) -> None:
        if self.distributed.device.type == "cuda":
            torch.cuda.synchronize(self.distributed.device)

    def _prepare_batch(self, batch: Any) -> tuple[Any, float]:
        """Move a batch to its rank and optionally rebuild noisy edges there."""
        batch = batch.to(self.distributed.device)
        denoising = self.config.get("denoising", {})
        rebuild = bool(denoising.get("enabled")) and bool(
            denoising.get("recompute_neighbors")
        ) and denoising.get("neighbor_rebuild_mode") == "rank_device"
        if not rebuild:
            return batch, 0.0
        if self.runtime.profile_performance:
            self._synchronize_device()
            started = time.perf_counter()
        batch = rebuild_noisy_neighbors(batch, device=self.distributed.device)
        if not self.runtime.profile_performance:
            return batch, 0.0
        self._synchronize_device()
        return batch, time.perf_counter() - started

    def _performance_metrics(
        self,
        batches: Sequence[Any],
        *,
        data_wait_seconds: float,
        graph_rebuild_seconds: float,
        train_step_seconds: float,
    ) -> dict[str, float]:
        """Aggregate global counts, slowest-rank timing, and peak GPU memory."""
        local = torch.tensor(
            [
                float(sum(len(batch.n_node) for batch in batches)),
                float(sum(batch.n_node.sum().item() for batch in batches)),
                float(sum(batch.n_edge.sum().item() for batch in batches)),
                data_wait_seconds,
                graph_rebuild_seconds,
                train_step_seconds,
                data_wait_seconds + train_step_seconds,
            ],
            dtype=torch.float64,
            device=self.distributed.device,
        )
        counts = local[:3].clone()
        timings = local[3:].clone()
        if self.distributed.enabled:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        global_structures, global_atoms, global_edges = counts.tolist()
        data_wait, graph_rebuild, train_step, end_to_end = timings.tolist()
        output = {
            "global_batch_structures": global_structures,
            "global_batch_atoms": global_atoms,
            "global_batch_edges": global_edges,
            "data_wait_seconds": data_wait,
            "graph_rebuild_seconds": graph_rebuild,
            "train_step_seconds": train_step,
            "end_to_end_step_seconds": end_to_end,
            "structures_per_second": global_structures / end_to_end,
            "atoms_per_second": global_atoms / end_to_end,
            "edges_per_second": global_edges / end_to_end,
        }
        if self.distributed.device.type == "cuda":
            memory = torch.tensor(
                [
                    float(torch.cuda.max_memory_allocated(self.distributed.device)),
                    float(torch.cuda.max_memory_reserved(self.distributed.device)),
                ],
                dtype=torch.float64,
                device=self.distributed.device,
            )
            if self.distributed.enabled:
                dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            output["max_memory_allocated_bytes"] = float(memory[0].item())
            output["max_memory_reserved_bytes"] = float(memory[1].item())
        return output

    def _packing_contract(self):
        if not self.runtime.balanced_batching:
            return None
        if (self.config['model']['architecture'] != 'conservative'
                or self.runtime.logical_force_group_size != 2
                or self.config['model'].get('confidence_loss_weight', 1) != 0
                or self.config.get('denoising', {}).get('enabled', False)
                or self.runtime.amp_dtype != 'none'):
            raise ValueError('Balanced packing requires FP32 conservative EFS/force2, no confidence/denoising')
        world = self.distributed.world_size
        if self.config['data'].get('logical_batch_world_size') != world:
            raise ValueError('Balanced packing requires identity logical/physical ranks')
        from orbv3_repro.data.balanced import Budget
        from dataclasses import asdict
        budget = Budget(self.runtime.balanced_max_atoms, self.runtime.balanced_max_edges,
                        self.runtime.balanced_max_attention, self.runtime.balanced_max_structures)
        explicit_gbs = self.runtime.balanced_global_batch_size
        gbs = explicit_gbs or world * self.config['data']['max_structures_per_batch'] * self.runtime.gradient_accumulation_steps
        from orbv3_repro.data.balanced import rank_pair_quotas
        rank_pair_quotas(gbs, world)
        return {'schema': 2 if explicit_gbs else 1,
                'algorithm': 'pair-lpt-v2-global-weight' if explicit_gbs else 'pair-lpt-v1',
                'global_batch_size': gbs,
                'world_size': world, 'force_group_size': 2, 'budget': asdict(budget)}

    def restore(self, payload: Mapping[str, Any]) -> None:
        source_policy = observation_policy(payload.get("config", {}))
        target_policy = observation_policy(self.config)
        policy_changed = source_policy != target_policy
        if policy_changed and not self.runtime.allow_observability_change_on_resume:
            raise ValueError(
                "resume observation policy changed; explicitly set "
                "allow_observability_change_on_resume after reviewing the transition"
            )
        self.state = TrainerState(**payload["trainer_state"])
        if policy_changed:
            reset_best = (source_policy["validation_weights_source"] !=
                          target_policy["validation_weights_source"])
            self.provenance["observation_policy_transition"] = {
                "source": source_policy, "target": target_policy,
                "source_global_step": self.state.global_step,
                "source_best_validation_loss": (
                    self.state.best_validation_loss
                    if math.isfinite(self.state.best_validation_loss) else None
                ),
                "best_selection_baseline_reset": reset_best,
                "model_optimizer_scheduler_ema_reset": False,
                "historical_metrics_recomputed": False,
            }
            if reset_best:
                # A raw validation minimum is not an EMA validation minimum.
                # The old best pointer remains until a new EMA evaluation exists.
                self.state.best_validation_loss = math.inf
        elif "observation_policy_transition" in payload.get("provenance", {}):
            self.provenance["observation_policy_transition"] = payload["provenance"]["observation_policy_transition"]
        rank_states = {
            int(state["rank"]): state for state in payload["rank_states"]
        }
        if self.distributed.rank not in rank_states:
            raise ValueError(
                f"checkpoint has no runtime state for rank {self.distributed.rank}"
            )
        rank_state = rank_states[self.distributed.rank]
        packing_contract = self._packing_contract()
        saved_contract = rank_state.get('balanced_packing_contract')
        if saved_contract is not None and saved_contract != packing_contract:
            raise ValueError('Checkpoint packing contract differs from requested runtime')
        if packing_contract is not None:
            if payload.get('config', {}).get('runtime', {}).get('balanced_batching', False) and saved_contract is None:
                raise ValueError('Dynamic checkpoint is missing its packing contract')
            expected_cursor = self.state.batch_in_epoch * packing_contract['global_batch_size']
            for saved_rank in rank_states.values():
                sampler = saved_rank['sampler']
                if (int(sampler['sample_cursor']) != expected_cursor
                        or sampler['sampling_mode'] != 'global_permutation'
                        or int(sampler['epoch']) != self.state.epoch):
                    raise ValueError('Incomplete or inconsistent full optimizer-update sampler cursor')
        if self._rolling_metrics is not None:
            saved_window = rank_state.get("training_metric_window")
            if saved_window is not None and saved_window["capacity"] == self._rolling_metrics.capacity:
                self._rolling_metrics.load_state_dict(saved_window)
            elif not policy_changed:
                raise ValueError("checkpoint has no matching rolling metric window state")
        self.data.train_sampler.load_state_dict(dict(rank_state["sampler"]))
        self.data.train_generator.set_state(rank_state["train_generator"].cpu())
        if (
            self.data.validation_generator is not None
            and rank_state["validation_generator"] is not None
        ):
            self.data.validation_generator.set_state(
                rank_state["validation_generator"].cpu()
            )
        restore_rng_state(rank_state["rng"])
        if "world_migration_rng_seed" in rank_state:
            # A one-time explicit cross-world transition derives destination CUDA
            # streams. Subsequent checkpoints save real states and omit this marker.
            seed = int(rank_state["world_migration_rng_seed"])
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            self.provenance["world_migration"] = payload["provenance"]["world_migration"]


    def _autocast(self):
        if self.runtime.amp_dtype == "none":
            return nullcontext()
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[self.runtime.amp_dtype]
        return torch.autocast(
            device_type=self.distributed.device.type,
            dtype=dtype,
            enabled=True,
        )

    def _save(self, label: str) -> Path | None:
        if (self._packing_contract() is not None
                and self.state.batch_in_epoch == 0
                and self.data.train_sampler.epoch != self.state.epoch):
            set_bundle_epoch(self.data, self.state.epoch)
        sampler_state = self.data.train_sampler.state_dict()
        if "shard_cursor" not in sampler_state:
            # Backward-compatible in-memory sampler state.
            sampler_state["epoch"] = self.state.epoch
            sampler_state["start_batch"] = self.state.batch_in_epoch * (
                self.runtime.gradient_accumulation_steps
                if getattr(self.data.train_sampler, "require_full_batches", False) else 1
            )
        local_rank_state = {
            "rank": self.distributed.rank,
            "sampler": sampler_state,
            "train_generator": self.data.train_generator.get_state(),
            "validation_generator": (
                self.data.validation_generator.get_state()
                if self.data.validation_generator is not None
                else None
            ),
            "rng": capture_rng_state(),
        }
        if self._packing_contract() is not None:
            local_rank_state['balanced_packing_contract'] = self._packing_contract()
        if self._rolling_metrics is not None:
            local_rank_state["training_metric_window"] = self._rolling_metrics.state_dict()
        if self.distributed.enabled:
            gathered: list[dict[str, Any] | None] = [
                None for _ in range(self.distributed.world_size)
            ]
            dist.all_gather_object(gathered, local_rank_state)
            rank_states = [state for state in gathered if state is not None]
        else:
            rank_states = [local_rank_state]
        return self.checkpoints.save(
            label=label,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            trainer_state=self.state,
            rank_states=rank_states,
            config=self.config,
            config_hash=self.config_hash,
            data_fingerprint=self.data.manifest["fingerprint"],
            provenance=self.provenance,
            ema_model=self.ema_model,
        )

    def _verify_batch_targets(self, batch: Any) -> list[str]:
        verified: list[str] = []
        for domain, targets in (
            ("node", batch.node_targets),
            ("system", batch.system_targets),
        ):
            for name, value in targets.items():
                allowed_missing = getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1"
                valid = ~torch.isinf(value) if allowed_missing else torch.isfinite(value)
                if not bool(valid.all()):
                    raise FloatingPointError(
                        f"non-finite {domain} target {name} at step "
                        f"{self.state.global_step}"
                    )
                verified.append(f"{domain}:{name}")
        return sorted(verified)

    def _global_sample_ids(self, batch: Any) -> list[int]:
        if batch.system_id is None:
            raise ValueError("distributed invariant check requires system_id")
        local_ids = [int(value) for value in batch.system_id.detach().cpu().tolist()]
        if self.distributed.enabled:
            gathered: list[list[int] | None] = [
                None for _ in range(self.distributed.world_size)
            ]
            dist.all_gather_object(gathered, local_ids)
            global_ids = [
                sample_id
                for rank_ids in gathered
                if rank_ids is not None
                for sample_id in rank_ids
            ]
        else:
            global_ids = local_ids
        if len(global_ids) != len(set(global_ids)):
            raise RuntimeError(
                f"duplicate training sample IDs within step {self.state.global_step}"
            )
        repeated = self._seen_training_sample_ids.intersection(global_ids)
        if repeated:
            raise RuntimeError(
                f"training sample IDs repeated before resume: {sorted(repeated)}"
            )
        self._seen_training_sample_ids.update(global_ids)
        return global_ids

    def _verify_gradients(self) -> None:
        local_finite = all(
            bool(torch.isfinite(parameter.grad).all())
            for parameter in self.model.parameters()
            if parameter.grad is not None
        )
        status = torch.tensor(
            1 if local_finite else 0,
            dtype=torch.int32,
            device=self.distributed.device,
        )
        if self.distributed.enabled:
            dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if not bool(status.item()):
            raise FloatingPointError(
                f"non-finite gradient at step {self.state.global_step}"
            )

    def _gradient_metrics(self) -> dict[str, float]:
        squared_norm = torch.zeros(
            (), dtype=torch.float64, device=self.distributed.device
        )
        confidence_squared_norm = torch.zeros_like(squared_norm)
        confidence_max_abs = torch.zeros_like(squared_norm)
        confidence_with_grad = 0
        confidence_without_grad = 0
        for name, parameter in self.model.named_parameters():
            is_confidence = "heads.confidence." in name
            if parameter.grad is None:
                if is_confidence and parameter.requires_grad:
                    confidence_without_grad += 1
                continue
            grad = parameter.grad.detach().to(torch.float64)
            squared_norm += torch.sum(grad * grad)
            if is_confidence:
                confidence_with_grad += 1
                confidence_squared_norm += torch.sum(grad * grad)
                if grad.numel():
                    confidence_max_abs = torch.maximum(
                        confidence_max_abs, torch.max(torch.abs(grad))
                    )
        return {
            "gradient_norm": float(torch.sqrt(squared_norm).item()),
            "confidence_gradient_norm": float(
                torch.sqrt(confidence_squared_norm).item()
            ),
            "confidence_gradient_max_abs": float(confidence_max_abs.item()),
            "confidence_parameters_with_grad": float(confidence_with_grad),
            "confidence_parameters_without_grad": float(confidence_without_grad),
        }

    def _train_step(
        self,
        batches: Sequence[Any],
        *,
        data_wait_seconds: float = 0.0,
        record_gradient_percent: bool = False,
        record_optimizer_attribution: bool = False,
    ) -> dict[str, Any]:
        """Train one optimizer step from one complete accumulation window."""
        from orbv3_repro.data.balanced import PlannedBatches
        planned = isinstance(batches, PlannedBatches)
        accumulation = len(batches) if planned else self.runtime.gradient_accumulation_steps
        if planned:
            if self.runtime.logical_force_group_size != 2:
                raise ValueError("balanced packing requires original force2 objective")
            if self.distributed.rank != batches.rank or len(batches.plan.slots) != self.distributed.world_size:
                raise ValueError("balanced packing rank/world mismatch")
            batches.plan.audit()
            if self.distributed.enabled:
                signatures = [None] * self.distributed.world_size
                dist.all_gather_object(signatures, batches.plan.signature)
                if len(set(signatures)) != 1:
                    raise ValueError("ranks disagree on optimizer-update plan")
        if hasattr(batches, "n_node") and accumulation == 1:
            batches = [batches]
        if len(batches) != accumulation:
            raise ValueError(
                f"optimizer step requires {accumulation} microbatches, "
                f"received {len(batches)}"
            )
        logical_accumulation = accumulation
        self.model.train()
        logical_world = int(self.config.get("data", {}).get("logical_batch_world_size", 0))
        loss_scale = 1.0 / accumulation
        logical_group_size = 0
        if logical_world:
            from orbv3_repro.data.sampler import logical_rank_interval
            architecture = self.config["model"]["architecture"]
            conservative_identity = architecture == "conservative" and logical_world == self.distributed.world_size
            if (architecture != "direct" and not conservative_identity) or self.config["model"].get("confidence_loss_weight", 1) != 0:
                raise ValueError("logical batching requires direct EFS or conservative identity-rank mapping, with confidence weight zero")
            lo, hi = logical_rank_interval(self.distributed.rank, self.distributed.world_size, logical_world)
            logical_group_size = int(self.config["data"]["max_structures_per_batch"])
            if not planned and any(len(b.n_node) != (hi - lo) * logical_group_size for b in batches):
                raise ValueError("physical batch does not match logical group contract")
            loss_scale *= self.distributed.world_size * (hi - lo) / logical_world
        if self.runtime.profile_performance:
            if self.distributed.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.distributed.device)
            self._synchronize_device()
            train_step_started = time.perf_counter()

        if self.runtime.pet_physical_merge_factor != 1:
            if planned or logical_world or self.config['model'].get('loss_recipe') != 'pet_efs_v1':
                raise ValueError("PET physical merge requires native rank-local PET windows")
            from .pet_recipe import merge_physical_batches
            batches = merge_physical_batches(batches, self.runtime.pet_physical_merge_factor)
            accumulation = len(batches)

        strict_fp32_first_step = (
            self.runtime.amp_dtype == "none"
            and not self._strict_fp32_first_step_checked
        )
        first_step_tensor_gates: dict[str, Any] = {
            "microbatch_batch": [],
            "microbatch_output_and_loss": [],
        }

        self.optimizer.zero_grad(set_to_none=True)
        prepared_batches: list[Any] = []
        accumulator = _MetricAccumulator()
        sample_ids: list[int] = []
        finite_target_names: set[str] = set()
        empty_bucket_metrics: list[str] = []
        normalizer_delta = 0.0
        graph_rebuild_seconds = 0.0
        gradient_parameters = tuple(
            parameter for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        component_vectors = None
        component_metrics = dict(_WEIGHTED_GRADIENT_COMPONENTS)
        if (record_gradient_percent or record_optimizer_attribution) and (
            self.config.get("model", {}).get("equigrad_loss_mode", "off") == "off"
        ):
            # The off route has no differentiable EquiGrad objective.
            component_metrics.pop("equigrad", None)
        if record_gradient_percent or record_optimizer_attribution:
            if self.runtime.amp_dtype != "none" or self.scaler.is_enabled():
                raise RuntimeError(
                    "online gradient/update diagnostics require unscaled FP32 gradients"
                )
            parameter_count = sum(parameter.numel() for parameter in gradient_parameters)
            component_vectors = {
                name: torch.zeros(
                    parameter_count,
                    dtype=torch.float32,
                    device=self.distributed.device,
                )
                for name in component_metrics
            }

        pet_counts = None
        if self.config['model'].get('loss_recipe') == 'pet_efs_v1':
            from .pet_recipe import accumulation_counts
            if getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1":
                from .valid_labels import counts_for_window
                pet_counts = counts_for_window(batches, self.distributed.device)
            else:
                pet_counts = accumulation_counts(batches,self.distributed.device)
            loss_scale = 1.0
        for microbatch_index, raw_batch in enumerate(batches):
            if planned:
                # DDP divides by world size. Weight each E/S and force2 mean
                # by world * n_micro / global_samples, including unequal ranks.
                loss_scale = batches.loss_weight(len(raw_batch.n_node))
            batch, rebuild_seconds = self._prepare_batch(raw_batch)
            prepared_batches.append(batch)
            graph_rebuild_seconds += rebuild_seconds
            if strict_fp32_first_step:
                first_step_tensor_gates["microbatch_batch"].append(
                    verify_fp32_tensors_across_ranks(
                        batch,
                        label=f"first training microbatch {microbatch_index} batch",
                        distributed=self.distributed,
                    )
                )
            if self.runtime.verify_distributed_invariants:
                finite_target_names.update(self._verify_batch_targets(batch))
            if (
                self.runtime.verify_distributed_invariants
                and self.runtime.verify_sample_ids
            ):
                sample_ids.extend(self._global_sample_ids(batch))

            sync_context = nullcontext()
            if self.distributed.enabled and microbatch_index + 1 < accumulation:
                no_sync = getattr(self.model, "no_sync", None)
                if not callable(no_sync):
                    raise RuntimeError("DDP model does not expose no_sync")
                sync_context = no_sync()
            with sync_context:
                with self._autocast():
                    from orbv3_repro.training.losses import LOGICAL_FORCE_GROUP_SIZE
                    token = LOGICAL_FORCE_GROUP_SIZE.set(self.runtime.logical_force_group_size or logical_group_size)
                    try:
                        from .pet_recipe import PET_DENOMINATORS
                        pet_token=PET_DENOMINATORS.set(pet_counts)
                        try:
                            output = self.model(batch)
                        finally:
                            PET_DENOMINATORS.reset(pet_token)
                    finally:
                        LOGICAL_FORCE_GROUP_SIZE.reset(token)
                    loss = output.loss * loss_scale
                if strict_fp32_first_step:
                    first_step_tensor_gates["microbatch_output_and_loss"].append(
                        verify_fp32_tensors_across_ranks(
                            output,
                            label=(
                                "first training microbatch "
                                f"{microbatch_index} output and loss"
                            ),
                            distributed=self.distributed,
                        )
                    )
                if self.distributed.is_primary:
                    warning = _confidence_guard_warning(
                        output.log,
                        phase="train",
                        step=self.state.global_step + 1,
                    )
                    if warning is not None:
                        print(warning, file=sys.stderr, flush=True)
                if pet_counts is not None and pet_counts.get("valid_labels", False) and not pet_counts["packed"].any():
                    raise ValueError("optimizer window contains no valid labels")
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"non-finite training loss at step {self.state.global_step}"
                    )
                if self.runtime.verify_distributed_invariants:
                    empty_bucket_metrics.extend(
                        _verify_training_metrics(output.log, self.state.global_step)
                    )
                metric_logs = output.log
                if self.runtime.pet_physical_merge_factor != 1 and getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "rank-local-v1":
                    # Legacy PET logs average window-normalized contributions
                    # across logical microbatches. Preserve that display scale.
                    metric_logs = {k: v * (accumulation / logical_accumulation)
                                   if k == "loss" or k.endswith("_loss") else v
                                   for k, v in output.log.items()}
                accumulator.update(metric_logs, default_weight=len(batch.n_node) if planned else 1.0)
                if component_vectors is not None:
                    for name, metric in component_metrics.items():
                        term = output.log.get(metric)
                        if not isinstance(term, torch.Tensor) or term.numel() != 1:
                            raise RuntimeError(
                                f"missing differentiable scalar {metric!r} for gradient probe"
                            )
                        if not term.requires_grad or not torch.isfinite(term):
                            raise RuntimeError(
                                f"invalid differentiable scalar {metric!r} for gradient probe"
                            )
                        gradients = torch.autograd.grad(
                            term * loss_scale,
                            gradient_parameters,
                            retain_graph=True,
                            allow_unused=True,
                        )
                        offset = 0
                        for parameter, gradient in zip(
                            gradient_parameters, gradients, strict=True
                        ):
                            count = parameter.numel()
                            if gradient is not None:
                                component_vectors[name][offset:offset + count].add_(
                                    gradient.detach().reshape(-1)
                                )
                            offset += count
                        if offset != parameter_count:
                            raise RuntimeError("gradient-vector packing mismatch")
                self.scaler.scale(loss).backward()
            if self.runtime.verify_distributed_invariants:
                batch_delta = normalizer_max_rank_delta(self.model)
                normalizer_delta = max(normalizer_delta, batch_delta)
                if batch_delta != 0.0:
                    raise RuntimeError(
                        f"normalizer buffers differ across ranks by {batch_delta}"
                    )

        self.scaler.unscale_(self.optimizer)
        online_gradient_metrics: dict[str, float] = {}
        if component_vectors is not None:
            if record_gradient_percent and any(
                parameter.grad is None for parameter in gradient_parameters
            ):
                raise RuntimeError(
                    "online gradient probe observed an unused trainable parameter"
                )
            for vector in component_vectors.values():
                if self.distributed.enabled:
                    dist.all_reduce(vector, op=dist.ReduceOp.SUM)
                    vector.div_(self.distributed.world_size)
                if not torch.isfinite(vector).all():
                    raise FloatingPointError("non-finite online component gradient")
            norms = {
                name: float(vector.norm().item())
                for name, vector in component_vectors.items()
            }
            # Preserve the original raw-gradient denominators. New optimizer
            # sampling does not add confidence as a separately measured player.
            legacy_sum = sum(norms.get(name, 0.0) for name in _LEGACY_GRADIENT_COMPONENTS)
            if record_gradient_percent or legacy_sum > 0.0:
                online_gradient_metrics = _gradient_percentage_metrics(norms)
            elif record_optimizer_attribution:
                online_gradient_metrics["optimizer_update/raw_gradient_percent_defined"] = 0.0
        if strict_fp32_first_step:
            first_step_tensor_gates["backward_gradients"] = (
                verify_fp32_tensors_across_ranks(
                    [parameter.grad for parameter in self.model.parameters()],
                    label="first accumulated backward gradients",
                    distributed=self.distributed,
                )
            )
        if self.runtime.verify_distributed_invariants:
            self._verify_gradients()
        gradient_metrics = self._gradient_metrics()
        confidence_weight = float(
            self.config.get("model", {}).get("confidence_loss_weight", 1.0)
        )
        if confidence_weight == 0.0:
            if gradient_metrics["confidence_parameters_without_grad"] != 0.0:
                raise RuntimeError(
                    "zero-weight confidence head has unused trainable parameters"
                )
            if gradient_metrics["confidence_gradient_max_abs"] != 0.0:
                raise RuntimeError(
                    "zero-weight confidence head contributed a nonzero gradient"
                )
        # Snapshot the complete accumulation window before the actual clip.
        # Each rank has the same DDP-averaged vectors; diagnostics never step
        # the real optimizer. Unmeasured objectives stay in other_gradient.
        optimizer_probe = None
        if record_optimizer_attribution:
            assert component_vectors is not None
            optimizer_probe = AdamUpdateProbe(
                self.optimizer,
                gradient_parameters,
                component_vectors,
                clip_norm=float(self.runtime.gradient_clip_norm),
            )
        if self.runtime.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.runtime.gradient_clip_norm
            )
        gradient_metrics["gradient_norm_before_clip"] = gradient_metrics.pop(
            "gradient_norm"
        )
        gradient_metrics["gradient_norm_after_clip"] = self._gradient_metrics()[
            "gradient_norm"
        ]
        gradient_metrics["gradient_clip_threshold"] = float(
            self.runtime.gradient_clip_norm
        )
        gradient_metrics["gradient_clip_triggered"] = float(
            self.runtime.gradient_clip_norm > 0
            and gradient_metrics["gradient_norm_before_clip"]
            > self.runtime.gradient_clip_norm
        )
        scale_before = self.scaler.get_scale() if self.scaler.is_enabled() else None
        self.scaler.step(self.optimizer)
        self.scaler.update()
        optimizer_step_succeeded = (
            scale_before is None or self.scaler.get_scale() >= scale_before
        )
        optimizer_attribution_metrics: dict[str, float] = {}
        if optimizer_probe is not None:
            if not optimizer_step_succeeded:
                raise RuntimeError("FP32 optimizer-attribution step unexpectedly skipped")
            # Read the actual parameter delta before EMA or scheduler changes.
            optimizer_attribution_metrics = optimizer_probe.finish()
            del optimizer_probe
        if self.ema_model is not None and optimizer_step_succeeded:
            self.ema_model.update_parameters(unwrap_model(self.model))
        if self.scheduler is not None:
            self.scheduler.step()
        if strict_fp32_first_step:
            first_step_tensor_gates["optimizer_and_ema_state"] = (
                verify_fp32_tensors_across_ranks(
                    {
                        "optimizer": self.optimizer.state,
                        "ema": (
                            self.ema_model.module.state_dict()
                            if self.ema_model is not None
                            else {}
                        ),
                    },
                    label="first optimizer and EMA state",
                    distributed=self.distributed,
                )
            )
            self._strict_fp32_first_step_checked = True
            if isinstance(self.provenance, dict):
                self.provenance.setdefault("precision", {})[
                    "first_step_tensor_gates"
                ] = first_step_tensor_gates

        performance: dict[str, float] = {}
        if self.runtime.profile_performance:
            self._synchronize_device()
            performance = self._performance_metrics(
                prepared_batches,
                data_wait_seconds=data_wait_seconds,
                graph_rebuild_seconds=graph_rebuild_seconds,
                train_step_seconds=time.perf_counter() - train_step_started,
            )

        accumulator.update(gradient_metrics)
        accumulator.update(online_gradient_metrics)
        accumulator.update(optimizer_attribution_metrics)
        accumulator.update(
            {
                "batch_structures": sum(
                    len(batch.n_node) for batch in prepared_batches
                ),
                "batch_nodes": sum(
                    batch.n_node.sum().item() for batch in prepared_batches
                ),
                "batch_edges": sum(
                    batch.n_edge.sum().item() for batch in prepared_batches
                ),
                "gradient_accumulation_steps": accumulation,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            }
        )
        metrics: dict[str, Any] = self.distributed.reduce_metrics(
            accumulator.sums,
            accumulator.counts,
            include_counts=True,
        )
        if getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1":
            from .valid_labels import complete_loss_metrics
            complete_loss_metrics(metrics)
        metrics.update(performance)
        if self.runtime.verify_distributed_invariants:
            if self.distributed.enabled:
                gathered_empty_buckets: list[list[str] | None] = [
                    None for _ in range(self.distributed.world_size)
                ]
                dist.all_gather_object(gathered_empty_buckets, empty_bucket_metrics)
            else:
                gathered_empty_buckets = [empty_bucket_metrics]
            metrics.update(
                {
                    ("target_masks_valid" if getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1" else "targets_all_finite"): 1.0,
                    "gradients_all_finite": 1.0,
                    "normalizer_max_rank_delta": normalizer_delta,
                    "finite_target_names": sorted(finite_target_names),
                    "empty_bucket_metrics_skipped_by_rank": [
                        {
                            "rank": rank,
                            "metrics": names if names is not None else [],
                        }
                        for rank, names in enumerate(gathered_empty_buckets)
                    ],
                }
            )
        if (
            self.runtime.verify_distributed_invariants
            and self.runtime.verify_sample_ids
        ):
            metrics["sample_ids"] = sample_ids
        return metrics

    def _uses_inherit_finetune(self) -> bool:
        return is_inherit_finetune(self.config.get("model", {}).get("initialization", "scratch"))

    def _uses_ema_validation(self) -> bool:
        runtime = getattr(self, "runtime", None)
        source = getattr(runtime, "validation_weights_source", "auto")
        if source == "ema" and self.ema_model is None:
            raise ValueError("EMA validation requested without EMA state")
        return self.ema_model is not None and (
            source == "ema" or (source == "auto" and self._uses_inherit_finetune())
        )

    def _validation_forward(self, batch: Any) -> Any:
        """Evaluate EMA weights when enabled, matching the peer fine-tune path."""
        if not self._uses_ema_validation():
            return self.model(batch)
        model = self.ema_model.module
        return add_canonical_supervised_loss_metrics(
            model, supervised_model_loss(model, batch)
        )

    def _log_training_metric_window(
        self,
        accumulator: _MetricAccumulator,
        latest: Mapping[str, Any],
        *,
        window_steps: int,
        epoch_batch_counts: Sequence[int] | None,
    ) -> None:
        metrics = _finalize_training_metric_window(
            accumulator,
            latest,
            window_steps=window_steps,
        )
        rolling_steps = getattr(self.runtime, "training_metric_window_steps", 0)
        if not self._uses_inherit_finetune() and not rolling_steps:
            metrics = {key: value for key, value in latest.items() if not is_private_metric_metadata(key)}
        if getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1":
            from .valid_labels import complete_loss_metrics
            complete_loss_metrics(metrics)
        if rolling_steps:
            metrics["metric_window_capacity_steps"] = float(rolling_steps)
            metrics.update({f"window/{k}": v for k, v in list(metrics.items())
                            if isinstance(v, (int, float))})
        if self.runtime.log_instant_metrics:
            metrics.update({f"instant/{k}": v for k, v in latest.items()
                            if not is_private_metric_metadata(k) and isinstance(v, (int, float))})
        metrics["epoch"] = _epoch_coordinate(self.state, epoch_batch_counts)
        self.logger.log("train", self.state.global_step, metrics)
        if self.distributed.is_primary:
            profile_suffix = ""
            if self.runtime.profile_performance:
                profile_suffix = (
                    f" atoms_s={metrics.get('atoms_per_second', float('nan')):.3g}"
                    f" step_s={metrics.get('end_to_end_step_seconds', float('nan')):.3g}"
                    f" peak_gib={metrics.get('max_memory_allocated_bytes', 0.0) / 2**30:.3g}"
                )
            print(
                f"step={self.state.global_step} "
                f"loss={metrics.get('loss', float('nan')):.6g} "
                f"nodes={metrics.get('batch_nodes', float('nan')):.0f} "
                f"edges={metrics.get('batch_edges', float('nan')):.0f}"
                f" window_steps={window_steps}"
                f"{profile_suffix}",
                flush=True,
            )

    def validate(self) -> dict[str, float]:
        if self.data.validation_loader is None:
            return {}
        reset_validation = getattr(
            self.data.validation_sampler, "reset_cursor", None
        )
        if reset_validation is not None:
            reset_validation()
        self.model.eval()
        validation_model = self.model
        use_ema = self._uses_ema_validation()
        if use_ema:
            self.ema_model.eval()
            validation_model = self.ema_model.module
        accumulator = _MetricAccumulator()
        raw_accumulator = (
            _MetricAccumulator() if use_ema and self.runtime.log_raw_validation else None
        )
        validation_models = [validation_model] + ([self.model] if raw_accumulator is not None else [])
        if self.runtime.profile_performance:
            self._synchronize_device()
        validation_started = time.perf_counter()
        validation_structures = validation_atoms = 0
        normalizer_before = (
            [normalizer_state_vector(model).clone() for model in validation_models]
            if self.runtime.verify_distributed_invariants
            else None
        )
        # Conservative ORB obtains forces/stress by differentiating energy, so
        # validation cannot be wrapped in torch.no_grad(). No backward pass is made.
        with torch.set_grad_enabled(True):
            for batch_index, batch in enumerate(self.data.validation_loader):
                if (
                    self.runtime.max_validation_batches > 0
                    and batch_index >= self.runtime.max_validation_batches
                ):
                    break
                valid_counts = None
                if getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1":
                    from .valid_labels import counts_for_window
                    valid_counts = counts_for_window([batch], self.distributed.device, distributed=False)
                batch, _ = self._prepare_batch(batch)
                validation_structures += len(batch.n_node)
                validation_atoms += int(batch.n_node.sum())
                if self.runtime.verify_distributed_invariants:
                    self._verify_batch_targets(batch)
                with self._autocast():
                    from .pet_recipe import PET_DENOMINATORS
                    valid_token = PET_DENOMINATORS.set(valid_counts)
                    try:
                        output = self._validation_forward(batch)
                    finally:
                        PET_DENOMINATORS.reset(valid_token)
                if self.distributed.is_primary:
                    warning = _confidence_guard_warning(
                        output.log,
                        phase="validation",
                        step=self.state.global_step,
                    )
                    if warning is not None:
                        print(warning, file=sys.stderr, flush=True)
                if not torch.isfinite(output.loss):
                    raise FloatingPointError(
                        f"non-finite validation loss at step {self.state.global_step}"
                    )
                accumulator.update(
                    output.log,
                    reductions=_validation_metric_reductions(output.log),
                )
                del output
                if raw_accumulator is not None:
                    # Same validation structures, full set, no second data-loader
                    # traversal and no optimizer or EMA update.
                    with self._autocast():
                        raw_token = PET_DENOMINATORS.set(valid_counts)
                        try:
                            raw_output = self.model(batch)
                        finally:
                            PET_DENOMINATORS.reset(raw_token)
                    if not torch.isfinite(raw_output.loss):
                        raise FloatingPointError(f"non-finite raw validation loss at step {self.state.global_step}")
                    raw_accumulator.update(raw_output.log, reductions=_validation_metric_reductions(raw_output.log))
                    del raw_output
        metrics = self.distributed.reduce_metrics(
            accumulator.sums, accumulator.counts
        )
        if self.runtime.profile_performance:
            self._synchronize_device()
            counts = torch.tensor([validation_structures, validation_atoms],
                                  device=self.distributed.device, dtype=torch.float64)
            elapsed = torch.tensor(time.perf_counter() - validation_started,
                                   device=self.distributed.device, dtype=torch.float64)
            if self.distributed.enabled:
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            metrics['structures_per_second'] = float(counts[0] / elapsed)
            metrics['atoms_per_second'] = float(counts[1] / elapsed)
        if getattr(self.runtime, "pet_loss_normalization", "rank-local-v1") == "global-valid-v1":
            from .valid_labels import complete_loss_metrics
            complete_loss_metrics(metrics)
        metrics["weights_source_ema"] = float(use_ema)
        if self.ema_model is not None:
            metrics["ema_updates"] = float(
                int(self.ema_model.n_averaged.item()) - 1
            )
        if self.runtime.verify_distributed_invariants:
            assert normalizer_before is not None
            eval_delta = max(
                (float(torch.max(torch.abs(normalizer_state_vector(model) - before)).item())
                 if before.numel() else 0.0)
                for model, before in zip(validation_models, normalizer_before)
            )
            eval_delta_tensor = torch.tensor(
                eval_delta, dtype=torch.float64, device=self.distributed.device
            )
            if self.distributed.enabled:
                dist.all_reduce(eval_delta_tensor, op=dist.ReduceOp.MAX)
            rank_delta = max(normalizer_max_rank_delta(model) for model in validation_models)
            if eval_delta_tensor.item() != 0.0 or rank_delta != 0.0:
                raise RuntimeError(
                    "validation changed normalizer state or exposed a rank mismatch"
                )
            metrics["normalizer_eval_state_delta"] = float(
                eval_delta_tensor.item()
            )
            metrics["normalizer_max_rank_delta"] = rank_delta
        if use_ema:
            metrics.update({f"ema/{k}": v for k, v in list(metrics.items())})
        elif self.runtime.log_raw_validation:
            metrics.update({f"raw/{k}": v for k, v in list(metrics.items())})
        if raw_accumulator is not None:
            raw_metrics = self.distributed.reduce_metrics(raw_accumulator.sums, raw_accumulator.counts)
            raw_metrics["weights_source_ema"] = 0.0
            metrics.update({f"raw/{k}": v for k, v in raw_metrics.items()})
        self.model.train()
        return metrics

    def fit(
        self,
        total_steps: int,
        stop_after_steps: int = 0,
        epoch_batch_counts: Sequence[int] | None = None,
    ) -> TrainerState:
        if self.state.global_step >= total_steps:
            raise ValueError(
                f"checkpoint is already at step {self.state.global_step}, "
                f"not below requested total_steps={total_steps}"
            )
        run_until_step = total_steps
        if stop_after_steps > 0:
            if stop_after_steps <= self.state.global_step:
                raise ValueError(
                    "stop_after_steps must be above the restored global step"
                )
            run_until_step = min(total_steps, stop_after_steps)

        validation_steps = (
            set(
                validation_steps_for_schedule(
                    total_steps,
                    initial_validation_step=self.runtime.initial_validation_step,
                    validation_every_steps=self.runtime.validation_every_steps,
                    explicit_validation_steps=self.runtime.explicit_validation_steps,
                    validate_final_step=self.runtime.validate_final_step,
                )
            )
            if self.data.validation_loader is not None
            else set()
        )
        kappa_validation_steps = (kappa_steps(epoch_batch_counts, self.runtime.kappa_validation_every_epochs)
            if self.runtime.kappa_validation_contract else set())
        training_metric_window = _MetricAccumulator()
        training_metric_window_steps = 0
        latest_training_metrics: Mapping[str, Any] = {}

        while self.state.epoch < self.runtime.epochs:
            if (
                self.runtime.verify_distributed_invariants
                and self.runtime.verify_sample_ids
                and self.state.batch_in_epoch == 0
            ):
                self._seen_training_sample_ids.clear()
            set_bundle_epoch(self.data, self.state.epoch)
            set_start_batch = getattr(self.data.train_sampler, "set_start_batch", None)
            if set_start_batch is not None:
                set_start_batch(self.state.batch_in_epoch * (
                    self.runtime.gradient_accumulation_steps
                    if getattr(self.data.train_sampler, "require_full_batches", False) else 1
                ))
            saw_batch = False
            packing_contract = self._packing_contract()
            if packing_contract is not None:
                from orbv3_repro.data.balanced import BalancedUpdateLoader, Budget
                update_loader = BalancedUpdateLoader(
                    self.data.train_sampler, self.data.train_dataset,
                    self.data.train_loader.collate_fn, rank=self.distributed.rank,
                    world=self.distributed.world_size,
                    global_batch_size=packing_contract['global_batch_size'],
                    budget=Budget(**packing_contract['budget']),
                    data_fingerprint=self.data.manifest['fingerprint'])
                loader = None
            else:
                update_loader = None
                # Resuming mid-epoch recreates a loader iterator, which draws
                # an extra worker base seed. Full-batch datasets seed every
                # sample/epoch independently; preserve the saved generator so
                # subsequent epoch seeds and checkpoint state match full runs.
                resumed_generator = (
                    self.data.train_generator.get_state()
                    if self.state.batch_in_epoch > 0
                    and getattr(self.data.train_sampler, "require_full_batches", False)
                    else None
                )
                loader = iter(self.data.train_loader)
                if resumed_generator is not None:
                    self.data.train_generator.set_state(resumed_generator)
            while True:
                batches: list[Any] = []
                data_wait_seconds = 0.0
                if update_loader is not None:
                    fetch_started = time.perf_counter()
                    try:
                        batches = update_loader.next_update()
                    except StopIteration:
                        break
                    finally:
                        data_wait_seconds = time.perf_counter() - fetch_started
                else:
                    for _ in range(self.runtime.gradient_accumulation_steps):
                        fetch_started = time.perf_counter()
                        try:
                            batches.append(next(loader))
                        except StopIteration:
                            break
                        finally:
                            data_wait_seconds += time.perf_counter() - fetch_started
                if not batches:
                    break
                saw_batch = True
                if (update_loader is None and len(batches) != self.runtime.gradient_accumulation_steps
                        and not getattr(self, "pet_e10_execution", False)):
                    # Preserve the original epoch tail; never train a partial GBS.
                    break
                metrics = self._train_step(
                    batches,
                    data_wait_seconds=data_wait_seconds,
                    record_gradient_percent=(
                        self.runtime.log_gradient_percent_at_validation_steps
                        and self.state.global_step + 1 in validation_steps
                    ),
                    record_optimizer_attribution=_optimizer_attribution_due(
                        int(getattr(self.runtime, "optimizer_attribution_every_steps", 0)),
                        self.state.global_step + 1,
                        run_until_step,
                    ),
                )
                if update_loader is not None:
                    update_loader.mark_consumed(batches.plan.signature)
                else:
                    commit_batch = getattr(self.data.train_sampler, 'commit_batch', None)
                    if commit_batch is not None:
                        for _ in batches:
                            commit_batch()
                self.state.global_step += 1
                self.state.batch_in_epoch += 1
                gradient_percent = {
                    key: metrics.pop(key)
                    for key in tuple(metrics)
                    if key.startswith(
                        (_ONLINE_GRADIENT_PREFIX, _ONLINE_ALL_GRADIENT_PREFIX)
                        + _OPTIMIZER_ATTRIBUTION_PREFIXES
                    )
                }
                if gradient_percent:
                    gradient_percent["epoch"] = _epoch_coordinate(
                        self.state, epoch_batch_counts
                    )
                    self.logger.log(
                        "train", self.state.global_step, gradient_percent
                    )
                if self.config['model'].get('loss_recipe') == 'pet_efs_v1':
                    metrics['clip_fraction'] = metrics['gradient_clip_triggered']
                if self._rolling_metrics is not None:
                    self._rolling_metrics.update(metrics)
                else:
                    training_metric_window.update(
                        metrics,
                        reductions=_training_window_reductions(metrics),
                    )
                training_metric_window_steps += 1
                latest_training_metrics = metrics

                if (
                    self.state.global_step % self.runtime.log_every_steps == 0
                    or self.state.global_step >= run_until_step
                ):
                    self._log_training_metric_window(
                        self._rolling_metrics.accumulator() if self._rolling_metrics is not None else training_metric_window,
                        latest_training_metrics,
                        window_steps=len(self._rolling_metrics.values) if self._rolling_metrics is not None else training_metric_window_steps,
                        epoch_batch_counts=epoch_batch_counts,
                    )
                    training_metric_window.clear()
                    training_metric_window_steps = 0

                if self.state.global_step in kappa_validation_steps:
                    kappa_metrics = validate_kappa(self, _epoch_coordinate(self.state, epoch_batch_counts))
                    self.logger.log("validation", self.state.global_step, kappa_metrics)

                if self.state.global_step in validation_steps:
                    validation = self.validate()
                    validation["epoch"] = _epoch_coordinate(
                        self.state, epoch_batch_counts
                    )
                    self.logger.log("validation", self.state.global_step, validation)
                    if self.distributed.is_primary:
                        print(
                            f"validation step={self.state.global_step} "
                            f"loss={validation.get('loss', float('nan')):.6g}",
                            flush=True,
                        )
                    validation_loss = validation.get("loss")
                    if getattr(self, 'pet_e10_execution', False):
                        validation_loss = validation['native_mae_product']
                    elif self.config['model'].get('loss_recipe') == 'pet_efs_v1':
                        validation_loss = (validation['primary_energy_mae'] * validation['primary_force_mae'] * validation['primary_stress_mae'])
                    if (
                        validation_loss is not None
                        and validation_loss < self.state.best_validation_loss
                    ):
                        self.state.best_validation_loss = validation_loss
                        checkpoint = self._save(
                            f"step-{self.state.global_step:08d}"
                        )
                        if checkpoint is not None:
                            self.checkpoints.mark_best(
                                checkpoint, self.state.global_step, validation_loss,
                                weights_source="ema" if self._uses_ema_validation() else "raw",
                            )

                if (
                    self.runtime.checkpoint_every_steps > 0
                    and self.state.global_step % self.runtime.checkpoint_every_steps == 0
                ):
                    self._save(f"step-{self.state.global_step:08d}")

                if self.state.global_step >= run_until_step:
                    break

            if self.state.global_step >= run_until_step:
                if (
                    epoch_batch_counts is not None
                    and self.state.epoch < len(epoch_batch_counts)
                    and self.state.batch_in_epoch
                    == epoch_batch_counts[self.state.epoch]
                ):
                    self.state.epoch += 1
                    self.state.batch_in_epoch = 0
                break
            if not saw_batch and self.state.batch_in_epoch == 0:
                raise RuntimeError("training loader produced no batches")
            self.state.epoch += 1
            self.state.batch_in_epoch = 0

        if training_metric_window_steps:
            self._log_training_metric_window(
                self._rolling_metrics.accumulator() if self._rolling_metrics is not None else training_metric_window,
                latest_training_metrics,
                window_steps=len(self._rolling_metrics.values) if self._rolling_metrics is not None else training_metric_window_steps,
                epoch_batch_counts=epoch_batch_counts,
            )
        self._save(f"step-{self.state.global_step:08d}")
        self.distributed.barrier()
        return self.state
