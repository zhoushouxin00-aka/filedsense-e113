"""Reconstruct an ORB ASE calculator from a full training checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping

import torch
from orb_models.forcefield.calculator import ORBCalculator

from orbv3_repro.config import ModelConfig
from orbv3_repro.models import build_supervised_model
from orbv3_repro.pair_repulsion import apply_checkpoint_pair_repulsion, pair_repulsion_record
from orbv3_repro.provenance import sha256_file
from orbv3_repro.training.checkpoint import resolve_checkpoint, validate_checkpoint_schema


# These fields describe how a fine-tuning checkpoint was initialized, but they
# do not participate in reconstructing the final model from its complete state
# dictionary.  Keep the normal unknown-key failure for every other field so a
# genuinely different architecture cannot be loaded silently.
_INITIALIZATION_ONLY_MODEL_CONFIG_KEYS = frozenset(
    {"reset_energy_head_on_finetune"}
)


@dataclass(frozen=True)
class LoadedEvaluationModel:
    """A checkpoint-backed model and its ASE calculator."""

    checkpoint_path: Path
    checkpoint_sha256: str
    checkpoint_step: int | None
    config_hash: str | None
    data_fingerprint: str | None
    model_config: ModelConfig
    model: torch.nn.Module
    calculator: ORBCalculator
    device: str
    matmul_precision: str
    pair_repulsion_zero_edge_stress_fix: bool
    weights_source: str

    def stable_record(self) -> dict[str, Any]:
        """Return resume-critical model provenance without volatile timestamps."""
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_step": self.checkpoint_step,
            "config_hash": self.config_hash,
            "data_fingerprint": self.data_fingerprint,
            "architecture": self.model_config.architecture,
            "device": self.device,
            "dtype": str(next(self.model.parameters()).dtype),
            "matmul_precision": self.matmul_precision,
            "pair_repulsion_zero_edge_stress_fix": (
                self.pair_repulsion_zero_edge_stress_fix
            ),
            "weights_source": self.weights_source,
            "pair_repulsion": pair_repulsion_record(self.model),
            "parameter_count": sum(
                parameter.numel() for parameter in self.model.parameters()
            ),
        }


class _ZeroEdgeStressSafePairRepulsion(torch.nn.Module):
    """Restore the zero ZBL stress row omitted for trailing zero-edge graphs.

    orb-models 0.5.4 aggregates pair-repulsion stress over ``batch.n_edge``
    without an explicit output size.  Scatter therefore omits trailing graphs
    that have zero edges; for a single zero-edge graph its stress has shape
    ``(0, 6)``.  Broadcasting that empty tensor with the learned ``(1, 6)``
    stress produces another empty tensor, which violates ASE's ``(6,)``
    calculator contract.

    A graph with no pair edges has exactly zero pair-repulsion virial.  Only
    rows proven missing *and* paired with zero edge counts are restored here.
    Every other shape/count mismatch remains an error instead of being
    reshaped or silently accepted.
    """

    def __init__(self, pair_repulsion: torch.nn.Module):
        super().__init__()
        self.pair_repulsion = pair_repulsion

    def forward(self, batch: Any) -> Mapping[str, torch.Tensor]:
        output = self.pair_repulsion(batch)
        if not isinstance(output, Mapping):
            raise TypeError("pair-repulsion output must be a mapping")
        stress = output.get("stress")
        if stress is None:
            return output
        if not isinstance(stress, torch.Tensor):
            raise TypeError("pair-repulsion stress must be a tensor")

        n_node = getattr(batch, "n_node", None)
        n_edge = getattr(batch, "n_edge", None)
        if not isinstance(n_node, torch.Tensor) or not isinstance(
            n_edge, torch.Tensor
        ):
            raise TypeError("pair-repulsion batch must expose tensor n_node/n_edge")
        if n_node.ndim != 1 or n_edge.ndim != 1 or n_node.numel() != n_edge.numel():
            raise ValueError("pair-repulsion batch graph counts are inconsistent")
        if stress.ndim != 2 or stress.shape[1] != 6:
            raise ValueError(
                "pair-repulsion stress must have shape (n_graphs, 6); "
                f"got {tuple(stress.shape)}"
            )

        expected_graphs = int(n_node.numel())
        actual_graphs = int(stress.shape[0])
        if actual_graphs > expected_graphs:
            raise ValueError(
                "pair-repulsion stress has more graph rows than the batch: "
                f"{actual_graphs} > {expected_graphs}"
            )
        if actual_graphs == expected_graphs:
            return output

        missing_edge_counts = n_edge[actual_graphs:]
        if bool(torch.any(missing_edge_counts != 0).item()):
            raise ValueError(
                "pair-repulsion stress is missing graph rows with nonzero edges"
            )
        repaired = dict(output)
        repaired["stress"] = torch.cat(
            [
                stress,
                stress.new_zeros((expected_graphs - actual_graphs, 6)),
            ],
            dim=0,
        )
        return repaired


def _install_zero_edge_pair_repulsion_stress_fix(model: torch.nn.Module) -> bool:
    pair_repulsion = getattr(model, "pair_repulsion_fn", None)
    if pair_repulsion is None:
        return False
    if isinstance(pair_repulsion, _ZeroEdgeStressSafePairRepulsion):
        return True
    if not isinstance(pair_repulsion, torch.nn.Module):
        raise TypeError("model pair_repulsion_fn must be a torch module")
    model.pair_repulsion_fn = _ZeroEdgeStressSafePairRepulsion(pair_repulsion)
    return True


def _model_config_from_payload(payload: Mapping[str, Any]) -> ModelConfig:
    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint has no configuration mapping")
    raw_model = config.get("model")
    if not isinstance(raw_model, Mapping):
        raise ValueError("checkpoint configuration has no model section")
    allowed = {field.name for field in fields(ModelConfig)}
    unknown = sorted(
        set(raw_model) - allowed - _INITIALIZATION_ONLY_MODEL_CONFIG_KEYS
    )
    if unknown:
        raise ValueError(
            "checkpoint model configuration has unknown keys: " + ", ".join(unknown)
        )
    construction_fields = {
        key: value for key, value in raw_model.items() if key in allowed
    }
    return ModelConfig(**construction_fields)


def _checkpoint_step(payload: Mapping[str, Any]) -> int | None:
    trainer_state = payload.get("trainer_state")
    if not isinstance(trainer_state, Mapping):
        return None
    step = trainer_state.get("global_step")
    return int(step) if isinstance(step, int) else None


def load_evaluation_model(
    checkpoint: str | Path,
    *,
    device: str | torch.device = "cpu",
    matmul_precision: str = "highest",
    enable_zero_edge_pair_repulsion_stress_fix: bool = False,
) -> LoadedEvaluationModel:
    """Load our full-state supervised checkpoint for ASE inference.

    Training checkpoints store the complete supervised regressor state.  The
    architecture is reconstructed from the embedded model configuration while
    deliberately suppressing any historical denoising-checkpoint path: loading
    the final full state must not depend on the old initialization file still
    being present.  The zero-edge pair-stress adapter is diagnostic-only and
    remains disabled unless the caller explicitly opts in, so formal
    relaxations preserve zero-edge failures as model/trajectory warnings.
    """
    checkpoint_path = resolve_checkpoint(checkpoint)
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but CUDA is unavailable")
    if matmul_precision not in {"highest", "high", "medium"}:
        raise ValueError("matmul_precision must be highest, high, or medium")

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("checkpoint payload must be a mapping")
    validate_checkpoint_schema(payload)
    ema_state = payload.get("ema_model")
    weights_source = "ema" if isinstance(ema_state, Mapping) else "raw"
    state_dict = ema_state if weights_source == "ema" else payload.get("model")
    if not isinstance(state_dict, Mapping):
        raise ValueError("checkpoint has no model state dictionary")

    saved_config = _model_config_from_payload(payload)
    if saved_config.architecture not in {"direct", "conservative"}:
        raise ValueError(
            f"unsupported supervised architecture: {saved_config.architecture!r}"
        )
    construction_config = replace(
        saved_config,
        initialization="scratch",
        backbone_checkpoint="",
    )
    torch.set_float32_matmul_precision(matmul_precision)
    # This training-batch repair must not silently change the established
    # scoring contract. Keep evaluation's existing explicit diagnostic opt-in.
    model = build_supervised_model(
        construction_config, resolved_device, enable_batch_safe_pair_repulsion=False,
        checkpoint_reconstruction=True
    )
    apply_checkpoint_pair_repulsion(model, payload)
    model.load_state_dict(state_dict, strict=True)
    pair_repulsion_zero_edge_stress_fix = False
    if enable_zero_edge_pair_repulsion_stress_fix:
        pair_repulsion_zero_edge_stress_fix = (
            _install_zero_edge_pair_repulsion_stress_fix(model)
        )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    calculator = ORBCalculator(
        model=model,
        device=resolved_device,
        conservative=(saved_config.architecture == "conservative"),
    )
    return LoadedEvaluationModel(
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=sha256_file(checkpoint_path),
        checkpoint_step=_checkpoint_step(payload),
        config_hash=(
            str(payload["config_hash"])
            if payload.get("config_hash") is not None
            else None
        ),
        data_fingerprint=(
            str(payload["data_fingerprint"])
            if payload.get("data_fingerprint") is not None
            else None
        ),
        model_config=saved_config,
        model=model,
        calculator=calculator,
        device=str(resolved_device),
        matmul_precision=matmul_precision,
        pair_repulsion_zero_edge_stress_fix=(
            pair_repulsion_zero_edge_stress_fix
        ),
        weights_source=weights_source,
    )
