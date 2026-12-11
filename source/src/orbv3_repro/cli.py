"""ORB-v3 pretraining and single-recipe inherited-head fine-tuning entrypoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence, Sized
import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch

from orbv3_repro.config import ExperimentConfig, load_config, validate_config, is_inherit_finetune
from orbv3_repro.data import build_data_bundle
from orbv3_repro.models import (
    build_scratch_denoiser,
    build_supervised_model,
    denoising_initialization_record,
    initialization_record,
)
from orbv3_repro.provenance import (
    CompositeLogger,
    JsonlLogger,
    atomic_write_json,
    environment_record,
    git_record,
    sha256_file,
)
from orbv3_repro.tracking import WandbLogger
from orbv3_repro.training.checkpoint import CheckpointManager, load_checkpoint
from orbv3_repro.training.output_paths import checkpoint_directory
from orbv3_repro.training.distributed import (
    DistributedContext,
    initialize_distributed,
)
from orbv3_repro.training.optim import build_optimizer, build_scheduler
from orbv3_repro.training.precision import (
    configure_training_precision,
    verify_fp32_tensors_across_ranks,
    verify_precision_across_ranks,
)
from orbv3_repro.training.trainer import Trainer, wrap_for_training


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ORB-v3 training; fine-tuning uses the Inherit-FT recipe"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage", choices=["supervised", "denoising", "finetune"], default="supervised"
    )
    parser.add_argument("--train-path")
    parser.add_argument("--validation-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--checkpoint-dir", help="Absolute physical checkpoint directory; independent of run metadata")
    parser.add_argument("--resume-from")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-structures-per-batch", type=int)
    parser.add_argument("--max-atoms-per-batch", type=int)
    parser.add_argument("--max-edges-per-batch", type=int)
    parser.add_argument(
        "--neighbor-rebuild-mode", choices=["worker_cpu", "rank_device"]
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--profile-performance", action="store_true")
    parser.add_argument(
        "--backbone-checkpoint",
        help=(
            "Override the initialization checkpoint before config validation; "
            "fine-tuning still requires its matching frozen SHA-256"
        ),
    )
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        default=0,
        help="Simulate a clean interruption without changing the configured schedule",
    )
    return parser.parse_args(argv)


def _apply_overrides(
    config: ExperimentConfig, args: argparse.Namespace
) -> ExperimentConfig:
    data = config.data
    runtime = config.runtime
    if args.train_path:
        data = replace(data, train_path=args.train_path)
    if args.validation_path:
        data = replace(data, validation_path=args.validation_path)
    data_overrides = {
        "num_workers": args.num_workers,
        "max_structures_per_batch": args.max_structures_per_batch,
        "max_atoms_per_batch": args.max_atoms_per_batch,
        "max_edges_per_batch": args.max_edges_per_batch,
    }
    data = replace(
        data,
        **{key: value for key, value in data_overrides.items() if value is not None},
    )
    denoising = config.denoising
    if args.neighbor_rebuild_mode is not None:
        denoising = replace(
            denoising, neighbor_rebuild_mode=args.neighbor_rebuild_mode
        )
    if args.output_dir:
        runtime = replace(runtime, output_dir=args.output_dir)
    if args.resume_from:
        runtime = replace(runtime, resume_from=args.resume_from)
    if args.max_steps is not None:
        runtime = replace(runtime, max_steps=args.max_steps)
    if args.profile_performance:
        runtime = replace(runtime, profile_performance=True)
    updated = replace(config, data=data, denoising=denoising, runtime=runtime)
    validate_config(updated)
    return updated


def _resume_config_hash(config: ExperimentConfig) -> str:
    # resume_from selects the state source and is not part of training semantics.
    normalized = replace(config, runtime=replace(config.runtime, resume_from=""))
    payload = normalized.as_dict()
    for key, default in (("beta1", 0.9), ("beta2", 0.999), ("epsilon", 1e-8)):
        if payload["optimizer"].get(key) == default:
            payload["optimizer"].pop(key, None)
    if payload["runtime"].get("gradient_accumulation_steps") == 1:
        payload["runtime"].pop("gradient_accumulation_steps", None)
    # Observability can be enabled, disabled, or redirected without changing the
    # optimizer/model/data state represented by a training checkpoint. Omitting it
    # also preserves strict resume compatibility with pre-W&B checkpoints.
    payload.pop("tracking", None)
    # Profiling only adds synchronization and measurements; it does not alter
    # model, optimizer, scheduler, sampler, or checkpoint state.
    payload["runtime"].pop("profile_performance", None)
    # Full-inventory jobs cannot retain every sample ID for an entire epoch.
    # This observability switch does not alter training state or sampler order.
    payload["runtime"].pop("verify_sample_ids", None)
    # These reporting-only fields are separately gated by Trainer.restore.
    # Excluding them keeps old checkpoint numeric-state hashes unchanged; a
    # policy transition still requires explicit permission and provenance.
    for key in (
        "training_metric_window_steps", "log_instant_metrics",
        "log_gradient_percent_at_validation_steps",
        "optimizer_attribution_every_steps",
        "kappa_validation_contract", "kappa_validation_every_epochs",
        "validation_weights_source", "log_raw_validation",
        "allow_observability_change_on_resume", "explicit_validation_steps",
    ):
        payload["runtime"].pop(key, None)
    # The initial/final validation triggers were added after existing checkpoints.
    # Omit their disabled defaults to preserve those strict-resume hashes, while
    # retaining non-default values as part of the new run contract.
    if payload["runtime"].get("initial_validation_step") == 0:
        payload["runtime"].pop("initial_validation_step", None)
    if payload["runtime"].get("validate_final_step") is False:
        payload["runtime"].pop("validate_final_step", None)
    # The legacy shard-contiguous order predates this explicit switch.  Keep
    # its strict-resume hash stable, while making global mixing part of the
    # numerical sampler contract for new checkpoints.
    if payload["data"].get("train_sampling_mode") == "shard_sequential":
        payload["data"].pop("train_sampling_mode", None)
    denoising = payload["denoising"]
    compatibility_mode = (
        denoising["neighbor_rebuild_mode"] == "rank_device"
        and payload["data"]["num_workers"] == 0
    ) or (
        denoising["neighbor_rebuild_mode"] == "worker_cpu"
        and payload["runtime"]["device"] == "cpu"
    )
    if (
        not denoising["enabled"]
        or not denoising["recompute_neighbors"]
        or compatibility_mode
    ):
        # Rebuild placement is irrelevant when no denoising graph is rebuilt.
        # The two compatibility cases reproduce the old implicit placement;
        # omitting the new field preserves strict resume for those checkpoints.
        denoising.pop("neighbor_rebuild_mode", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _resolve_training_schedule(
    config: ExperimentConfig,
    train_sampler: Sized,
    distributed: DistributedContext,
    saved_schedule: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve an exact schedule without duplicating a full manifest scan per rank."""
    if config.runtime.max_steps:
        return {
            "source": "max_steps",
            "epochs": config.runtime.epochs,
            "local_batches_per_epoch": None,
            "total_steps": config.runtime.max_steps,
        }

    if config.runtime.balanced_global_batch_size:
        if not config.runtime.balanced_batching:
            raise ValueError('Explicit balanced GBS requires balanced batching')
        from orbv3_repro.data.balanced import rank_pair_quotas
        gbs = config.runtime.balanced_global_batch_size
        rank_pair_quotas(gbs, distributed.world_size)
        sample_count = getattr(train_sampler, 'sample_count', None)
        if not isinstance(sample_count, int) or sample_count < gbs:
            raise ValueError('Explicit GBS requires complete global sampler sample count')
        steps = sample_count // gbs
        expected = [steps] * config.runtime.epochs
        if saved_schedule is not None:
            if (saved_schedule.get('source') != 'epochs'
                    or saved_schedule.get('epochs') != config.runtime.epochs
                    or saved_schedule.get('local_batches_by_epoch') != expected
                    or saved_schedule.get('total_steps') != sum(expected)):
                raise ValueError('Saved schedule differs from explicit global-batch schedule')
        schedule = dict(saved_schedule) if saved_schedule is not None else {
            'source': 'epochs', 'epochs': config.runtime.epochs,
            'local_batches_by_epoch': expected, 'total_steps': sum(expected)}
        schedule['balanced_global_batch_size'] = gbs
        schedule['global_samples_per_epoch'] = sample_count
        schedule['dropped_incomplete_global_samples'] = sample_count % gbs
        return distributed.broadcast_from_primary(schedule if distributed.is_primary else None)

    schedule: dict[str, Any] | None = None
    if distributed.is_primary:
        if saved_schedule is not None:
            schedule = dict(saved_schedule)
        else:
            state_dict = getattr(train_sampler, "state_dict", None)
            load_state_dict = getattr(train_sampler, "load_state_dict", None)
            set_epoch = getattr(train_sampler, "set_epoch", None)
            if not all(callable(value) for value in (state_dict, load_state_dict, set_epoch)):
                raise TypeError("epoch schedules require a stateful epoch-aware sampler")
            original_state = state_dict()
            try:
                microbatches_by_epoch = []
                for epoch in range(config.runtime.epochs):
                    set_epoch(epoch)
                    microbatches_by_epoch.append(len(train_sampler))
            finally:
                load_state_dict(original_state)
            accumulation = config.runtime.gradient_accumulation_steps
            batches_by_epoch = [
                microbatches // accumulation
                for microbatches in microbatches_by_epoch
            ]
            schedule = {
                "source": "epochs",
                "epochs": config.runtime.epochs,
                "local_batches_by_epoch": batches_by_epoch,
                "local_microbatches_by_epoch": microbatches_by_epoch,
                "gradient_accumulation_steps": accumulation,
                "dropped_incomplete_microbatches_by_epoch": [
                    microbatches % accumulation
                    for microbatches in microbatches_by_epoch
                ],
                "total_steps": sum(batches_by_epoch),
            }
            if accumulation == 1:
                for key in (
                    "local_microbatches_by_epoch", "gradient_accumulation_steps",
                    "dropped_incomplete_microbatches_by_epoch",
                ):
                    schedule.pop(key)
    schedule = distributed.broadcast_from_primary(schedule)
    if not isinstance(schedule, dict) or schedule.get("source") != "epochs":
        raise ValueError("invalid saved or computed epoch schedule")
    batches = schedule.get("local_batches_by_epoch")
    if (
        schedule.get("epochs") != config.runtime.epochs
        or not isinstance(batches, list)
        or len(batches) != config.runtime.epochs
        or any(not isinstance(value, int) or value <= 0 for value in batches)
        or schedule.get("total_steps") != sum(batches)
        or schedule.get("gradient_accumulation_steps", 1)
        != config.runtime.gradient_accumulation_steps
    ):
        raise ValueError("epoch schedule does not match the current configuration")
    return schedule


def _seed_everything(seed: int, rank: int, deterministic: bool) -> None:
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)
    if deterministic:
        torch.use_deterministic_algorithms(True)


def _prepare_run_directory(path: Path, resume_from: str, primary: bool) -> None:
    if path.exists() and any(path.iterdir()) and not resume_from:
        raise FileExistsError(
            f"output directory is not empty: {path}; choose a new directory or resume"
        )
    if primary:
        path.mkdir(parents=True, exist_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.stop_after_steps < 0:
        raise ValueError("--stop-after-steps cannot be negative")
    if args.backbone_checkpoint and args.stage not in {"supervised", "finetune"}:
        raise ValueError("--backbone-checkpoint is only valid for supervised training")
    config_path = Path(args.config).expanduser().resolve()
    config = _apply_overrides(
        load_config(
            config_path,
            backbone_checkpoint_override=args.backbone_checkpoint,
        ),
        args,
    )
    if args.stage == "finetune" and not is_inherit_finetune(config.model.initialization):
        raise ValueError("finetune stage requires the inherit-v1 conservative checkpoint initialization")
    if args.stage == "denoising" and config.runtime.optimizer_attribution_every_steps:
        raise ValueError("optimizer attribution requires the supervised E/F stage")
    if is_inherit_finetune(config.model.initialization) and args.stage == "denoising":
        raise ValueError("inherit-v1 is supervised fine-tuning, not denoising")
    if is_inherit_finetune(config.model.initialization) and not args.checkpoint_dir:
        raise ValueError("inherit-v1 requires an explicit physical --checkpoint-dir")
    precision = configure_training_precision(config.runtime.amp_dtype)
    distributed = initialize_distributed(config.distributed, config.runtime.device)
    precision = verify_precision_across_ranks(
        distributed,
        config.runtime.amp_dtype,
        precision,
    )
    logger: CompositeLogger | None = None
    exit_code = 1
    try:
        _seed_everything(
            config.runtime.seed,
            distributed.rank,
            config.runtime.deterministic_algorithms,
        )
        run_dir = Path(config.runtime.output_dir).expanduser().resolve()
        checkpoint_dir = checkpoint_directory(
            run_dir, args.checkpoint_dir, resume=bool(config.runtime.resume_from)
        )
        _prepare_run_directory(
            run_dir, config.runtime.resume_from, distributed.is_primary
        )
        distributed.barrier()

        jsonl_logger = JsonlLogger(
            run_dir / "metrics.jsonl", enabled=distributed.is_primary
        )
        wandb_logger: WandbLogger | None = None
        tracking_error: str | None = None
        if distributed.is_primary:
            try:
                wandb_logger = WandbLogger(
                    config=config.tracking,
                    run_dir=run_dir,
                    experiment_config=config.as_dict(),
                    enabled=True,
                )
            except Exception as exc:
                tracking_error = f"{type(exc).__name__}: {exc}"
        tracking_error = distributed.broadcast_from_primary(tracking_error)
        if tracking_error is not None:
            raise RuntimeError(
                f"primary-process experiment tracking initialization failed: "
                f"{tracking_error}"
            )
        sinks = [jsonl_logger]
        if wandb_logger is not None:
            sinks.append(wandb_logger)
            if distributed.is_primary and wandb_logger.record["enabled"]:
                atomic_write_json(run_dir / "tracking.json", wandb_logger.record)
                print(
                    f"W&B initialized: project={wandb_logger.record['project']} "
                    f"run_id={wandb_logger.record['run_id']} "
                    f"mode={wandb_logger.record['mode']}",
                    flush=True,
                )
        logger = CompositeLogger(sinks)

        if args.stage == "denoising":
            if not config.denoising.enabled:
                raise ValueError("--stage denoising requires [denoising] enabled=true")
            model = build_scratch_denoiser(
                config.model,
                distributed.device,
                config.denoising,
            )
            model_initialization = denoising_initialization_record(
                config.model,
                model,
                config.denoising,
            )
        else:
            model = build_supervised_model(config.model, distributed.device)
            model_initialization = initialization_record(config.model, model)
        if config.runtime.amp_dtype == "none":
            precision["initial_model_tensor_gate"] = verify_fp32_tensors_across_ranks(
                {
                    "parameters": dict(model.named_parameters()),
                    "buffers": dict(model.named_buffers()),
                },
                label="initial model",
                distributed=distributed,
            )
        if config.runtime.compile_model:
            model.compile(mode="default", dynamic=True)
        data = build_data_bundle(
            config.data,
            model.system_config,
            seed=config.runtime.seed,
            rank=distributed.rank,
            world_size=distributed.world_size,
            balance_policy=config.distributed.batch_balance_policy,
            task="supervised" if args.stage == "finetune" else args.stage,
            denoising_config=config.denoising,
        )
        saved_schedule = None
        if config.runtime.resume_from and distributed.is_primary:
            repro_path = run_dir / "repro.json"
            if repro_path.is_file():
                saved_schedule = json.loads(
                    repro_path.read_text(encoding="utf-8")
                ).get("provenance", {}).get("schedule")
        schedule = _resolve_training_schedule(
            config,
            data.train_sampler,
            distributed,
            saved_schedule=saved_schedule,
        )
        total_steps = int(schedule["total_steps"])

        wrapped_model = wrap_for_training(
            model,
            distributed,
            config.distributed.find_unused_parameters,
        )
        optimizer = build_optimizer(config.optimizer, wrapped_model)
        scheduler = build_scheduler(config.optimizer, optimizer, total_steps)
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                distributed.device.type == "cuda"
                and config.runtime.amp_dtype == "float16"
            ),
        )
        if config.runtime.amp_dtype == "none" and scaler.is_enabled():
            raise RuntimeError("strict FP32 training cannot enable GradScaler")
        precision["grad_scaler_enabled"] = scaler.is_enabled()
        precision["compile_model"] = config.runtime.compile_model
        config_hash = _resume_config_hash(config)
        project_root = Path(__file__).resolve().parents[2]
        provenance = {
            "environment": environment_record(),
            "precision": precision,
            "command": [sys.executable, *sys.argv],
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
            "resume_config_hash": config_hash,
            "output_paths": {"run_dir": str(run_dir), "checkpoint_dir": str(checkpoint_dir)},
            "project_source": git_record(project_root),
            "official_source": git_record(project_root / "orb-models"),
            "stage": args.stage,
            "initialization": model_initialization,
            "distributed": {
                "enabled": distributed.enabled,
                "world_size": distributed.world_size,
                "batch_balance_policy": config.distributed.batch_balance_policy,
            },
            "data": data.manifest,
            "schedule": schedule,
        }
        if distributed.is_primary:
            if precision["strict_fp32"]:
                print(
                    "Strict FP32 precision contract passed on "
                    f"{precision['rank_verification']['world_size']} rank(s)",
                    flush=True,
                )
            print(
                f"Starting {args.stage} {config.model.architecture} training: "
                f"steps={total_steps}, device={distributed.device}, "
                f"parameters={provenance['initialization']['parameter_count']}",
                flush=True,
            )
            if not config.runtime.resume_from:
                atomic_write_json(
                    run_dir / "repro.json",
                    {
                        "schema_version": 1,
                        "config": config.as_dict(),
                        "provenance": provenance,
                    },
                )
            atomic_write_json(run_dir / "data-manifest.json", data.manifest)
            if data.train_indices is not None and data.validation_indices is not None:
                np.savez_compressed(
                    run_dir / "split-indices.npz",
                    train=np.asarray(data.train_indices, dtype=np.int64),
                    validation=np.asarray(data.validation_indices, dtype=np.int64),
                )
            else:
                atomic_write_json(
                    run_dir / "split-selection.json",
                    {
                        "schema_version": 1,
                        "selection": data.manifest["selection"],
                        "train_sample_count": data.manifest["train_sample_count"],
                        "validation_sample_count": data.manifest[
                            "validation_sample_count"
                        ],
                        "data_fingerprint": data.manifest["fingerprint"],
                    },
                )

        checkpoints = CheckpointManager(
            checkpoint_dir, enabled=distributed.is_primary
        )
        trainer = Trainer(
            model=wrapped_model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            data=data,
            runtime=config.runtime,
            distributed=distributed,
            checkpoint_manager=checkpoints,
            logger=logger,
            config=config.as_dict(),
            config_hash=config_hash,
            provenance=provenance,
        )

        if config.runtime.resume_from:
            payload = load_checkpoint(
                config.runtime.resume_from,
                model=wrapped_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                expected_config_hash=config_hash,
                expected_data_fingerprint=data.manifest["fingerprint"],
                strict=config.runtime.strict_resume,
                map_location=distributed.device,
                ema_model=trainer.ema_model,
                compatible_observability_config=(
                    config.as_dict()
                    if config.runtime.allow_observability_change_on_resume
                    else None
                ),
            )
            trainer.restore(payload)
            logger.log(
                "resume",
                trainer.state.global_step,
                {"checkpoint": payload["checkpoint_path"],
                 "observation_policy_transition": trainer.provenance.get("observation_policy_transition")},
            )
            if distributed.is_primary:
                atomic_write_json(
                    run_dir / f"resume-step-{trainer.state.global_step:08d}.json",
                    {
                        "schema_version": 1,
                        "config": config.as_dict(),
                        "provenance": trainer.provenance,
                        "checkpoint": payload["checkpoint_path"],
                    },
                )

        state = trainer.fit(
            total_steps,
            stop_after_steps=args.stop_after_steps,
            epoch_batch_counts=(
                schedule["local_batches_by_epoch"]
                if schedule["source"] == "epochs"
                else None
            ),
        )
        if distributed.is_primary:
            state_record = {
                "global_step": state.global_step,
                "epoch": state.epoch,
                "batch_in_epoch": state.batch_in_epoch,
                "best_validation_loss": state.best_validation_loss,
                "schedule": schedule,
            }
            if state.global_step >= total_steps:
                atomic_write_json(run_dir / "completed.json", state_record)
                print(
                    f"Training completed at step={state.global_step}; output={run_dir}",
                    flush=True,
                )
            else:
                atomic_write_json(run_dir / "interrupted.json", state_record)
                print(
                    f"Training stopped cleanly at step={state.global_step}; "
                    f"resume from {checkpoint_dir}",
                    flush=True,
                )
        exit_code = 0
        return 0
    finally:
        try:
            if logger is not None:
                logger.finish(exit_code=exit_code)
        finally:
            distributed.close()


if __name__ == "__main__":
    raise SystemExit(main())
