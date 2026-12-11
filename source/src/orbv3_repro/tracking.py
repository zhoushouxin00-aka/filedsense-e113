"""Optional rank-zero experiment tracking without changing training numerics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import hashlib
import importlib
import math
import numbers
import os
import re

from orbv3_repro.config import TrackingConfig


_RUN_ID_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")

_CONSERVATIVE_WANDB_EXACT_ALIASES = {
    "grad-grad_forces_loss": "forces_loss",
    "grad-grad_stress_loss": "stress_loss",
    "grad-forces_loss": "forces_loss_raw",
    "grad-stress_loss": "stress_loss_raw",
}
_CONSERVATIVE_WANDB_PREFIX_ALIASES = (
    ("grad-forces_", "forces_"),
    ("grad-stress_", "stress_"),
)


def _stable_run_id(config: TrackingConfig, run_dir: Path) -> str:
    requested = config.run_id or os.environ.get("WANDB_RUN_ID", "")
    if requested:
        candidate = requested
    else:
        candidate = run_dir.name
    normalized = _RUN_ID_PATTERN.sub("-", candidate).strip("-")
    if not normalized:
        normalized = "orbv3-run"
    if normalized != candidate or len(normalized) > 96:
        digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:12]
        normalized = f"{normalized[:80].rstrip('-')}-{digest}"
    return normalized


def _finite_scalar(value: Any) -> float | int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real):
        converted = float(value)
        if math.isfinite(converted):
            return value
    return None


def _canonical_wandb_metric_name(name: str) -> str:
    """Align conservative-force display keys with direct-force W&B keys."""
    for prefix in ("instant/", "window/", "raw/", "ema/"):
        if name.startswith(prefix):
            return prefix + _canonical_wandb_metric_name(name[len(prefix):])
    exact_alias = _CONSERVATIVE_WANDB_EXACT_ALIASES.get(name)
    if exact_alias is not None:
        return exact_alias
    for legacy_prefix, canonical_prefix in _CONSERVATIVE_WANDB_PREFIX_ALIASES:
        if name.startswith(legacy_prefix):
            return canonical_prefix + name[len(legacy_prefix) :]
    return name


class WandbLogger:
    """W&B sink initialized only by the primary DDP process."""

    def __init__(
        self,
        *,
        config: TrackingConfig,
        run_dir: Path,
        experiment_config: Mapping[str, Any],
        enabled: bool,
        wandb_module: Any | None = None,
    ) -> None:
        self.run = None
        self.pet_contract = experiment_config.get("model", {}).get("loss_recipe") == "pet_efs_v1"
        self.conservative = experiment_config.get("model", {}).get("architecture") == "conservative"
        optimizer_layout = None
        self.record: dict[str, Any] = {
            "backend": config.backend,
            "enabled": False,
        }
        if not enabled or config.backend == "none":
            return

        mode = os.environ.get("WANDB_MODE", config.mode)
        if mode not in {"online", "offline", "disabled"}:
            raise ValueError(
                "WANDB_MODE must be online, offline, or disabled when set"
            )
        if mode == "online" and not os.environ.get("WANDB_API_KEY"):
            raise RuntimeError(
                "online W&B requires WANDB_API_KEY in the runtime environment; "
                "do not store the key in TOML, source, or launch arguments"
            )

        if wandb_module is None:
            try:
                wandb_module = importlib.import_module("wandb")
            except ImportError as exc:
                raise RuntimeError(
                    "W&B tracking is enabled but the wandb package is absent; "
                    "sync the locked environment and rebuild the ACP image"
                ) from exc

        kappa_contract = experiment_config.get("runtime", {}).get("kappa_validation_contract")
        if kappa_contract:
            from orbv3_repro.kappa_contract import read_contract
            _, selection = read_contract(kappa_contract)
            self.kappa_groups = {row["material_id"]: ("easy" if row["selection_group"] == "baseline_relative_low_error" else "hard") for row in selection["rows"]}
        tracking_dir = run_dir / "wandb"
        tracking_dir.mkdir(parents=True, exist_ok=True)
        run_id = _stable_run_id(config, run_dir)
        run_name = (
            config.run_name
            or os.environ.get("WANDB_NAME", "")
            or run_dir.name
        )
        entity = config.entity or os.environ.get("WANDB_ENTITY", "") or None
        group = config.group or os.environ.get("WANDB_RUN_GROUP", "") or None
        resume = os.environ.get("WANDB_RESUME", config.resume)
        if resume not in {"allow", "must", "never", "auto"}:
            raise ValueError(
                "WANDB_RESUME must be allow, must, never, or auto when set"
            )

        settings = wandb_module.Settings(
            init_timeout=config.init_timeout_seconds,
            disable_code=True,
            disable_git=True,
            disable_job_creation=True,
        )
        try:
            self.run = wandb_module.init(
                project=config.project,
                entity=entity,
                id=run_id,
                name=run_name,
                group=group,
                resume=resume,
                mode=mode,
                dir=str(tracking_dir),
                config=dict(experiment_config),
                save_code=False,
                force=mode == "online",
                settings=settings,
            )
            if self.run is None:
                raise RuntimeError("wandb.init returned no run")
            self.run.define_metric("global_step")
            self.run.define_metric("epoch")
            if self.pet_contract:
                for split in ("train", "val"):
                    self.run.define_metric(f"{split}/epoch", hidden=True)
                    self.run.define_metric(f"{split}/step", hidden=True)
                    self.run.define_metric(f"{split}/*", step_metric=f"{split}/epoch", step_sync=False)
            for namespace in ("online_train/*", "validation_raw/*", "native_*", "kappa/*", "schedule/*"):
                if not self.pet_contract:
                    self.run.define_metric(namespace, step_metric="epoch", step_sync=False)
            for namespace in ("train/*", "validation/*"):
                if not self.pet_contract:
                    self.run.define_metric(namespace, step_metric="global_step")
            if mode == "online" and experiment_config.get("runtime", {}).get(
                "optimizer_attribution_every_steps", 0
            ) > 0 and not experiment_config.get("runtime", {}).get("kappa_validation_contract"):
                from orbv3_repro.wandb_layout import ensure_optimizer_attribution_layout
                optimizer_layout = ensure_optimizer_attribution_layout(
                    entity=getattr(self.run, "entity", None) or entity,
                    project=getattr(self.run, "project", None) or config.project,
                    receipt_dir=run_dir / "wandb-layout",
                    wandb_module=wandb_module,
                )
        except Exception:
            if self.run is not None:
                self.run.finish(exit_code=1)
                self.run = None
            raise
        self.record = {
            "backend": "wandb",
            "enabled": True,
            "mode": mode,
            "project": config.project,
            "entity": entity,
            "run_id": run_id,
            "run_name": run_name,
            "group": group,
            "resume": resume,
            "url": getattr(self.run, "url", None),
            "code_capture_disabled": True,
            "git_capture_disabled": True,
            "available_x_axes": ["global_step", "epoch"],
        }
        if optimizer_layout is not None:
            self.record["optimizer_attribution_layout"] = optimizer_layout

    def log(self, event: str, step: int, values: Mapping[str, Any]) -> None:
        if self.run is None or event not in {"train", "validation"}:
            return
        if self.pet_contract:
            from orbv3_repro.tracking_contract import standard_payload
            # Native diagnostics remain in JSONL; no duplicate online/plot namespaces.
            if event == "validation" and not any(k.endswith("primary_energy_mae") for k in values):
                return
            self.run.log(standard_payload(event, step, values, conservative=self.conservative))
            return
        payload: dict[str, float | int] = {"global_step": step}
        epoch = _finite_scalar(values.get("epoch"))
        if epoch is not None:
            # Keep an unnamespaced epoch coordinate so W&B panels can select it
            # directly as their X axis while global_step remains the default.
            payload["epoch"] = epoch
        # Prefer architecture-neutral keys already emitted by the trainer, then
        # fill any missing direct-force display keys from conservative aliases.
        # This keeps internal grad_forces/grad_stress semantics out of W&B only;
        # JSONL provenance, loss routing, model state, and checkpoints are unchanged.
        canonical_scalars: dict[str, float | int] = {}
        for name, value in values.items():
            if _canonical_wandb_metric_name(name) != name:
                continue
            scalar = _finite_scalar(value)
            if scalar is not None:
                canonical_scalars[name] = scalar
        for name, value in values.items():
            canonical_name = _canonical_wandb_metric_name(name)
            if canonical_name == name or canonical_name in canonical_scalars:
                continue
            scalar = _finite_scalar(value)
            if scalar is not None:
                canonical_scalars[canonical_name] = scalar
        for name, scalar in canonical_scalars.items():
            payload[f"{event}/{name}"] = scalar
        # Shared display contract with 100epoch-1Momat-compare. Native keys are
        # retained; aliases only change units/names, never averaging or smoothing.
        if event == "train":
            for native, alias, factor in (
                ("energy_mae_per_atom_raw", "online_train/energy_mae_meV_atom", 1000),
                ("forces_mae_component_avg_raw", "online_train/force_mae_meV_A", 1000),
                ("stress_mae_raw", "online_train/stress_mae_meV_A3", 1000),
                ("forces_cosine_sim", "online_train/force_cosine", 1),
                ("learning_rate", "schedule/learning_rate", 1),
            ):
                if native in canonical_scalars: payload[alias] = canonical_scalars[native] * factor
            for term in ("energy", "forces", "stress"):
                for native, alias in (
                    (f"gradient_percent/{term}", f"native_gradient/{term}_percent"),
                    (f"optimizer_update/{term}_efs_norm_percent", f"native_optimizer/{term}_percent"),
                    (f"optimizer_update/{term}_efs_signed_percent", f"native_optimizer_signed/{term}_percent"),
                    (f"optimizer_shapley_efs/{term}_efs_norm_percent", f"native_shapley/{term}_percent"),
                ):
                    defined = ("optimizer_update/efs_signed_defined" if "efs_signed" in native else
                        "optimizer_update/efs_norm_defined" if native.startswith("optimizer_update/") else
                        "optimizer_shapley_efs/efs_norm_defined" if native.startswith("optimizer_shapley_efs/") else None)
                    if native in canonical_scalars and (defined is None or canonical_scalars.get(defined) == 1):
                        payload[alias] = canonical_scalars[native]
                for native, shared in (
                    (f"optimizer_update/{term}_efs_norm_percent", f"train/optimizer_joint_percent/{term}"),
                    (f"optimizer_shapley_efs/{term}_efs_norm_percent", f"train/optimizer_shapley_percent/{term}"),
                ):
                    defined = native.split("/")[0] + "/efs_norm_defined"
                    if native in canonical_scalars and canonical_scalars.get(defined) == 1: payload[shared] = canonical_scalars[native]
        if event == "validation":
            for source, destination in (("ema/", "validation/"), ("raw/", "validation_raw/")):
                for native, alias, factor in (
                    ("energy_mae_per_atom_raw", "energy_mae_meV_atom", 1000),
                    ("forces_mae_component_avg_raw", "force_mae_meV_A", 1000),
                    ("stress_mae_raw", "stress_mae_meV_A3", 1000),
                    ("forces_cosine_sim", "force_cosine", 1),
                ):
                    if source+native in canonical_scalars:
                        payload[destination+alias] = canonical_scalars[source+native] * factor
            for key, value in canonical_scalars.items():
                if key.startswith("kappa/"): payload[key] = value
                if key.startswith("kappa/srme/"):
                    mid = key.rsplit("/", 1)[-1]
                    group = self.kappa_groups.get(mid)
                    if group: payload[f"kappa/{group}/{mid}/srme"] = value
        for key, value in list(payload.items()):
            if key.startswith(("online_train/", "native_", "schedule/")) or key in {
                f"{prefix}/{metric}" for prefix in ("validation", "validation_raw")
                for metric in ("energy_mae_meV_atom", "force_mae_meV_A", "stress_mae_meV_A3", "force_cosine")
            }:
                payload["plot/" + key] = value
        if len(payload) > 1:
            self.run.log(payload)

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
            self.run = None
