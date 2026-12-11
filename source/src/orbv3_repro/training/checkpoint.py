"""Atomic full-state checkpoints with strict resume validation."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping
import copy
import json
import os
import random

import numpy as np
import torch

from orbv3_repro.provenance import atomic_write_json
from orbv3_repro.pair_repulsion import (
    checkpoint_pair_repulsion_record,
    pair_repulsion_record,
    validate_checkpoint_pair_repulsion,
)


SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = frozenset({1, 2})


def validate_checkpoint_schema(payload: Mapping[str, Any]) -> None:
    version = payload.get("schema_version")
    if type(version) is not int or version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"unsupported checkpoint schema: {version!r}")
    # Version 2 prevents old readers from silently treating corrected sum-ZBL
    # conservative weights as legacy mean-ZBL. It must be self-describing.
    checkpoint_pair_repulsion_record(payload)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    # ``torch.load(map_location=<cuda device>)`` also moves serialized RNG
    # ByteTensors. PyTorch's CPU and CUDA generator setters both expect their
    # state payloads on CPU, so normalize them before restoring.
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state["torch_cuda"]:
        torch.cuda.set_rng_state_all(
            [generator_state.cpu() for generator_state in state["torch_cuda"]]
        )


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module.model if hasattr(model, "module") else model.model


class CheckpointManager:
    def __init__(self, directory: Path, enabled: bool = True):
        self.directory = directory
        self.enabled = enabled
        if enabled:
            directory.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        *,
        label: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        scaler: torch.amp.GradScaler,
        trainer_state: Any,
        rank_states: list[Mapping[str, Any]],
        config: Mapping[str, Any],
        config_hash: str,
        data_fingerprint: str,
        provenance: Mapping[str, Any],
        ema_model: torch.optim.swa_utils.AveragedModel | None = None,
    ) -> Path | None:
        if not self.enabled:
            return None
        pair_record = pair_repulsion_record(unwrap_model(model))
        if ema_model is not None and pair_repulsion_record(ema_model.module) != pair_record:
            raise ValueError("raw/EMA pair_repulsion mismatch; refusing checkpoint save")
        destination = self.directory / f"{label}.pt"
        temporary = destination.with_suffix(".pt.tmp")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "trainer_state": asdict(trainer_state),
            "rank_states": [dict(state) for state in rank_states],
            "config": dict(config),
            "config_hash": config_hash,
            "data_fingerprint": data_fingerprint,
            "provenance": dict(provenance),
            "ema_model": (
                ema_model.module.state_dict() if ema_model is not None else None
            ),
            "ema_updates": (
                int(ema_model.n_averaged.item()) - 1
                if ema_model is not None
                else 0
            ),
        }
        if pair_record is not None:
            payload["pair_repulsion"] = pair_record
            legacy_record = checkpoint_pair_repulsion_record({"config": dict(config)})
            if pair_record != legacy_record:
                payload["schema_version"] = 2
        torch.save(payload, temporary)
        os.replace(temporary, destination)
        atomic_write_json(
            self.directory / "last.json",
            {"checkpoint": destination.name, "step": trainer_state.global_step},
        )
        if config.get("model", {}).get("loss_recipe") == "pet_efs_v1" and ema_model is not None:
            # Each epoch keeps a small current-EMA snapshot; recoveries keep last3+best.
            folder = self.directory / "ema"
            folder.mkdir(exist_ok=True)
            snapshot = {k: payload[k] for k in ("schema_version", "config", "config_hash", "data_fingerprint", "provenance", "trainer_state", "ema_updates")}
            snapshot.update(model=payload["ema_model"], ema_model=payload["ema_model"], evaluation_only=True)
            if "pair_repulsion" in payload:
                snapshot["pair_repulsion"] = payload["pair_repulsion"]
            tmp = folder / (label + ".tmp")
            torch.save(snapshot, tmp)
            os.replace(tmp, folder / (label + ".pt"))
            best = self.directory / "best.json"
            protected = {json.loads(best.read_text())["checkpoint"]} if best.exists() else set()
            for old in sorted(self.directory.glob("step-*.pt"))[:-3]:
                if old.name not in protected:
                    old.unlink()
        return destination

    def mark_best(
        self, checkpoint: Path, step: int, metric: float, *,
        weights_source: str | None = None,
    ) -> None:
        if self.enabled:
            record = {"checkpoint": checkpoint.name, "step": step, "metric": metric}
            if weights_source is not None:
                if weights_source not in {"raw", "ema"}:
                    raise ValueError("best checkpoint weights_source must be raw or ema")
                record["weights_source"] = weights_source
            atomic_write_json(
                self.directory / "best.json",
                record,
            )


def resolve_checkpoint(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    if candidate.is_dir():
        import json

        pointer = candidate / "last.json"
        if not pointer.is_file():
            raise FileNotFoundError(f"checkpoint pointer not found: {pointer}")
        name = json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"]
        candidate = candidate / name
    if not candidate.is_file():
        raise FileNotFoundError(f"checkpoint not found: {candidate}")
    return candidate


_OBSERVABILITY_RUNTIME_FIELDS = {
    "output_dir",
    "resume_from",
    "training_metric_window_steps",
    "log_instant_metrics",
    "log_gradient_percent_at_validation_steps",
    "optimizer_attribution_every_steps",
        "kappa_validation_contract", "kappa_validation_every_epochs",
    "validation_weights_source",
    "log_raw_validation",
    "allow_observability_change_on_resume",
    "explicit_validation_steps",
    "log_every_steps",
    "validation_every_steps",
}


def _observability_compatible_config(
    source: Mapping[str, Any], target: Mapping[str, Any]
) -> bool:
    """Return true only when two configs differ in reporting/tracking fields."""
    normalized = []
    for value in (source, target):
        payload = copy.deepcopy(dict(value))
        payload.pop("tracking", None)
        runtime = payload.get("runtime")
        if not isinstance(runtime, dict):
            return False
        for field in _OBSERVABILITY_RUNTIME_FIELDS:
            runtime.pop(field, None)
        normalized.append(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=list)
        )
    return normalized[0] == normalized[1]


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: torch.amp.GradScaler,
    expected_config_hash: str,
    expected_data_fingerprint: str,
    strict: bool,
    map_location: torch.device,
    ema_model: torch.optim.swa_utils.AveragedModel | None = None,
    compatible_observability_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_path = resolve_checkpoint(path)
    payload = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint payload must be a mapping")
    validate_checkpoint_schema(payload)
    mismatches = []
    if payload.get("config_hash") != expected_config_hash:
        source_config = payload.get("config")
        if not (
            compatible_observability_config is not None
            and isinstance(source_config, Mapping)
            and _observability_compatible_config(
                source_config, compatible_observability_config
            )
        ):
            mismatches.append("configuration")
    if payload.get("data_fingerprint") != expected_data_fingerprint:
        mismatches.append("data fingerprint")
    if strict and mismatches:
        raise ValueError("resume mismatch: " + ", ".join(mismatches))
    # Non-tensor energy semantics must match even for non-strict config resume.
    # Check raw AND EMA before mutating any parameter, optimizer or EMA state.
    validate_checkpoint_pair_repulsion(unwrap_model(model), payload)
    if ema_model is not None:
        validate_checkpoint_pair_repulsion(ema_model.module, payload)
    unwrap_model(model).load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        if payload["scheduler"] is None:
            raise ValueError("current run has a scheduler but checkpoint does not")
        scheduler.load_state_dict(payload["scheduler"])
    elif payload["scheduler"] is not None:
        raise ValueError("checkpoint has a scheduler but current run does not")
    scaler.load_state_dict(payload["scaler"])
    saved_ema = payload.get("ema_model")
    if ema_model is not None:
        if not isinstance(saved_ema, Mapping):
            raise ValueError("current run enables EMA but checkpoint has no EMA state")
        ema_updates = payload.get("ema_updates")
        if not isinstance(ema_updates, int) or ema_updates < 0:
            raise ValueError("checkpoint EMA update count is invalid")
        ema_model.module.load_state_dict(saved_ema, strict=True)
        ema_model.n_averaged.fill_(ema_updates + 1)
    elif saved_ema is not None:
        raise ValueError("checkpoint contains EMA state but current run disables EMA")
    payload["checkpoint_path"] = str(checkpoint_path)
    return payload
