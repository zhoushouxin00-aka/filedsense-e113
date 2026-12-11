"""Scratch-only construction of official ORB-v3 architectures."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping
from typing import Any
import math
import numpy as np
import torch

from orb_models.forcefield import base, pretrained
from orb_models.forcefield.atomic_system import SystemConfig
from orb_models.forcefield.nn_util import get_cutoff

from orbv3_repro.config import (
    CONSERVATIVE_CHECKPOINT_FINETUNE,
    DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART,
    DenoisingConfig,
    ModelConfig,
    OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE,
    ORB_V2_DENOISING_HYPOTHESIS,
    denoising_config_record,
    validate_processor_config,
)
from orbv3_repro.provenance import sha256_file
from orbv3_repro.pair_repulsion import (
    apply_checkpoint_pair_repulsion,
    install_batch_safe_pair_repulsion,
    pair_repulsion_record,
)
from orbv3_repro.reference_energies import load_reference_artifact
from orbv3_repro.training.checkpoint import resolve_checkpoint, validate_checkpoint_schema
from orbv3_repro.training.confidence import (
    distributed_safe_confidence_record,
    install_distributed_safe_confidence_heads,
)
from orbv3_repro.training.normalizer import (
    install_synchronized_normalizers,
    synchronized_normalizer_record,
)
from orbv3_repro.training.losses import (
    install_equigrad_loss_contract,
    install_raw_supervised_head_loss_metrics,
    supervised_loss_mapping_record,
)


MPTRJ_EQV3_REFERENCE_PATH = (
    Path(__file__).resolve().parents[2]
    / "tasks/train/input-records/references/mptrj/equiformer_v2_mptrj_energy_element_references.npz"
)
MPTRJ_EQV3_REFERENCE_SHA256 = (
    "c4288a8a7bc5cd843e5f9bb309dc706b1427a11799cd452e08dbc989306d49bc"
)


def _reference_initialization(
    config: ModelConfig, energy_head: torch.nn.Module
) -> dict[str, Any]:
    """Install the explicitly selected reference and return its provenance."""
    if config.reference_init == "pet-fixed":
        from orbv3_repro.training.pet_recipe import statistics
        stats = statistics(config)
        with torch.no_grad():
            energy_head.reference.linear.weight.zero_()
            ref = stats['allscaip_per_atom']['element_references']
            energy_head.reference.linear.weight.reshape(-1)[:len(ref)] = energy_head.reference.linear.weight.new_tensor(ref)
        return dict(mode='pet-fixed', source_sha256=config.reference_sha256, fit_split='train', fit_sample_count=stats['train_count'])
    if config.reference_init == "official":
        return {
            "mode": "orb-models-default",
            "name": "vasp-shifted",
            "source": "orb-models-0.5.4-forcefield.reference_energies",
        }
    if config.reference_init == "zero":
        energy_head.reference.linear.weight.data.zero_()
        return {"mode": "zero", "orb_coefficient_count": 118}
    if config.reference_init == "dataset-fitted":
        path = Path(config.reference_path).expanduser().resolve()
        actual_sha256 = sha256_file(path)
        if actual_sha256 != config.reference_sha256:
            raise ValueError(
                "dataset-fitted reference SHA-256 mismatch: "
                f"expected {config.reference_sha256}, found {actual_sha256}"
            )
        source, metadata = load_reference_artifact(path, require_complete=True)
        coefficients = torch.as_tensor(
            source,
            dtype=energy_head.reference.linear.weight.dtype,
            device=energy_head.reference.linear.weight.device,
        ).reshape_as(energy_head.reference.linear.weight)
        energy_head.reference.linear.weight.data.copy_(coefficients)
        return {
            "mode": "dataset-fitted",
            "source_path": str(path),
            "source_sha256": actual_sha256,
            "orb_coefficient_count": 118,
            "artifact_schema_version": metadata["schema_version"],
            "fit_complete": metadata["fit_complete"],
            "dataset": metadata["dataset"],
            "dataset_scope": metadata["scope"],
            "fit_split": metadata["split"],
            "fit_objective": metadata["objective"],
            "fit_sample_count": metadata["sample_count"],
            "fit_atom_count": metadata["atom_count"],
            "manifest_sha256": metadata["manifest_sha256"],
            "manifest_fingerprint": metadata["manifest_fingerprint"],
            "fit_contract_sha256": metadata["fit_contract_sha256"],
            "runner_sha256": metadata["runner_sha256"],
            "solver": metadata["solver"],
        }

    path = MPTRJ_EQV3_REFERENCE_PATH.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"MPTrj eqV3 reference not found: {path}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != MPTRJ_EQV3_REFERENCE_SHA256:
        raise ValueError(
            "MPTrj eqV3 reference SHA-256 mismatch: "
            f"expected {MPTRJ_EQV3_REFERENCE_SHA256}, found {actual_sha256}"
        )
    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != {"coeff"}:
            raise ValueError(
                f"MPTrj eqV3 reference must contain only coeff, found {values.files}"
            )
        source = np.asarray(values["coeff"])
    if source.shape != (119,) or not np.issubdtype(source.dtype, np.floating):
        raise ValueError(
            "MPTrj eqV3 coeff must be a floating-point array with shape (119,)"
        )
    if not np.isfinite(source).all() or source[0] != 0.0 or source[118] != 0.0:
        raise ValueError(
            "MPTrj eqV3 coeff must be finite with zero padding at indices 0 and 118"
        )
    # FairChem indexes its 119 coefficients directly by atomic number. ORB
    # 0.5.4 uses a 118-wide one-hot indexed by the same values 0..117, so the
    # exact compatible mapping is the prefix coeff[0:118]. The omitted source
    # index 118 is verified above to be zero and is outside ORB's representation.
    coefficients = torch.as_tensor(
        source[:118],
        dtype=energy_head.reference.linear.weight.dtype,
        device=energy_head.reference.linear.weight.device,
    ).reshape_as(energy_head.reference.linear.weight)
    energy_head.reference.linear.weight.data.copy_(coefficients)
    return {
        "mode": "mptrj-eqv3",
        "source_path": str(path.relative_to(Path(__file__).resolve().parents[2])),
        "source_sha256": actual_sha256,
        "source_key": "coeff",
        "source_shape": [119],
        "orb_coefficient_count": 118,
        "mapping": "source-coeff[0:118]-to-orb-indices[0:118]",
        "omitted_source_index": 118,
        "omitted_source_value": float(source[118]),
    }


def build_scratch_model(config: ModelConfig, device: torch.device) -> torch.nn.Module:
    """Construct ORB-v3 without reading any checkpoint.

    The official architecture factory initializes neural-network parameters randomly.
    Reference-energy coefficients and normalizer statistics are controlled separately,
    because using the official constants is a prior even though it is not a model
    checkpoint.
    """
    if config.initialization != "scratch":
        raise ValueError("build_scratch_model refuses checkpoint initialization")
    return build_supervised_model(config, device)


def _load_direct_checkpoint_conservative_warmstart(
    model: torch.nn.Module,
    config: ModelConfig,
) -> None:
    """Strictly transfer a direct checkpoint into a conservative regressor.

    The compatible backbone, energy head, confidence head, and target
    normalization statistics are retained. Direct force/stress MLP parameters
    are intentionally excluded because the target model obtains both quantities
    from energy derivatives.
    """
    checkpoint_path = resolve_checkpoint(config.backbone_checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != config.warmstart_checkpoint_sha256:
        raise ValueError(
            "direct checkpoint warm-start SHA-256 mismatch: expected "
            f"{config.warmstart_checkpoint_sha256}, found {checkpoint_sha256}"
        )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("direct checkpoint warm-start requires a checkpoint mapping")
    validate_checkpoint_schema(payload)
    saved_config = payload.get("config")
    if not isinstance(saved_config, Mapping):
        raise ValueError("direct checkpoint warm-start has no configuration")
    source_model_config = saved_config.get("model")
    if not isinstance(source_model_config, Mapping):
        raise ValueError("direct checkpoint warm-start has no model configuration")
    if source_model_config.get("architecture") != "direct":
        raise ValueError("direct checkpoint warm-start source is not a direct model")

    architecture_fields = (
        "latent_dim",
        "base_mlp_hidden_dim",
        "base_mlp_depth",
        "head_mlp_hidden_dim",
        "head_mlp_depth",
        "num_message_passing_steps",
        "radius",
        "max_num_neighbors",
        "activation",
        "processor", "processor_heads", "processor_ffn_hidden_dim",
        "processor_global_attention", "loss_recipe", "foundation_ablation", "orb_encoder_envelope",
        "pet_num_neighbors_adaptive",
        "pet_independent_reencoding", "pet_remove_d184", "pet_readout_variant",
        "initial_edge_encoding", "pet_node_width", "pet_edge_width", "pet_attention_layers",
        "pet_sandwich_norm", "pet_terminal_global", "pet_local_sequence", "pet_block_recipe",
    )
    mismatches = {
        name: (source_model_config.get(name, getattr(ModelConfig(), name)), getattr(config, name))
        for name in architecture_fields
        if source_model_config.get(name, getattr(ModelConfig(), name)) != getattr(config, name)
    }
    if mismatches:
        raise ValueError(
            "direct checkpoint warm-start architecture mismatch: "
            f"{mismatches}"
        )
    if source_model_config.get("reference_init") not in {"dataset-fitted", "pet-fixed"}:
        raise ValueError(
            "direct checkpoint warm-start source lacks a dataset-fitted reference"
        )
    if source_model_config.get("reference_sha256") != config.reference_sha256:
        raise ValueError("direct checkpoint warm-start reference SHA-256 differs")
    if source_model_config.get("reference_trainable") is not False:
        raise ValueError("direct checkpoint warm-start source reference is trainable")

    state_name = "ema_model" if config.warmstart_weights_source == "ema" else "model"
    source_state = payload.get(state_name)
    if not isinstance(source_state, Mapping):
        raise ValueError(
            f"direct checkpoint warm-start has no {config.warmstart_weights_source} state"
        )
    if config.warmstart_weights_source == "ema":
        ema_updates = payload.get("ema_updates")
        if ema_updates is None and payload.get("evaluation_only") is True:
            # A verified evaluation snapshot supplies EMA weights only. Its
            # absent EMA age is unknown, not zero; never imply full resume.
            pass
        elif not isinstance(ema_updates, int) or ema_updates <= 0:
            raise ValueError("direct checkpoint warm-start EMA update count is invalid")
    else:
        ema_updates = 0
    target_metadata = model.state_dict()
    for name, value in source_state.items():
        if isinstance(value, torch.Tensor):
            continue
        if (name != "model._token_processor._extra_state"
                or not isinstance(value, Mapping)
                or dict(value) != target_metadata.get(name)):
            raise TypeError("direct checkpoint warm-start has unknown or mismatched metadata: " + name)

    nonfinite = [
        name
        for name, value in source_state.items()
        if isinstance(value, torch.Tensor) and torch.is_floating_point(value) and not bool(torch.isfinite(value).all())
    ]
    if nonfinite:
        raise ValueError(
            "direct checkpoint warm-start contains non-finite tensors: "
            + ", ".join(sorted(nonfinite))
        )
    trainer_state = payload.get("trainer_state")
    if not isinstance(trainer_state, Mapping):
        raise ValueError("direct checkpoint warm-start has no trainer state")
    source_global_step = trainer_state.get("global_step")
    if not isinstance(source_global_step, int) or source_global_step < 0:
        raise ValueError(
            "direct checkpoint warm-start source global step is invalid"
        )

    target_state = model.state_dict()
    reference_key = "heads.energy.reference.linear.weight"
    configured_reference = target_state[reference_key].detach().cpu().clone()
    force_targets = {
        f"grad_forces_normalizer.bn.{suffix}": (
            f"heads.forces.normalizer.bn.{suffix}"
        )
        for suffix in ("running_mean", "running_var", "num_batches_tracked")
    }
    stress_targets = {
        f"grad_stress_normalizer.bn.{suffix}"
        for suffix in ("running_mean", "running_var", "num_batches_tracked")
    }
    target_only_normalizers = set(force_targets) | stress_targets
    direct_shared = set(target_state) - target_only_normalizers
    missing_shared = sorted(direct_shared - set(source_state))
    if missing_shared:
        raise ValueError(
            "direct checkpoint warm-start lacks compatible target tensors: "
            + ", ".join(missing_shared)
        )
    transferred = {name: source_state[name] for name in direct_shared}
    for target_name, source_name in force_targets.items():
        if source_name not in source_state:
            raise ValueError(
                "direct checkpoint warm-start lacks force normalizer tensor: "
                f"{source_name}"
            )
        transferred[target_name] = source_state[source_name]

    def stress_buffer(group: str, suffix: str) -> torch.Tensor:
        name = f"heads.stress.{group}_normalizer.bn.{suffix}"
        value = source_state.get(name)
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                "direct checkpoint warm-start lacks stress normalizer tensor: "
                f"{name}"
            )
        return value

    diag_mean = stress_buffer("diag", "running_mean")
    offdiag_mean = stress_buffer("offdiag", "running_mean")
    diag_var = stress_buffer("diag", "running_var")
    offdiag_var = stress_buffer("offdiag", "running_var")
    diag_batches = stress_buffer("diag", "num_batches_tracked")
    offdiag_batches = stress_buffer("offdiag", "num_batches_tracked")
    if not torch.equal(diag_batches, offdiag_batches):
        raise ValueError(
            "direct checkpoint warm-start stress normalizer update counts differ"
        )
    pooled_mean = (diag_mean + offdiag_mean) / 2.0
    pooled_variance = (
        (diag_var + offdiag_var) / 2.0
        + torch.square(diag_mean - offdiag_mean) / 4.0
    )
    transferred["grad_stress_normalizer.bn.running_mean"] = pooled_mean
    transferred["grad_stress_normalizer.bn.running_var"] = pooled_variance
    transferred["grad_stress_normalizer.bn.num_batches_tracked"] = diag_batches

    shape_mismatches = {
        name: (tuple(value.shape), tuple(target_state[name].shape))
        for name, value in transferred.items()
        if isinstance(value, torch.Tensor) and tuple(value.shape) != tuple(target_state[name].shape)
    }
    if shape_mismatches:
        raise ValueError(
            "direct checkpoint warm-start tensor shape mismatch: "
            f"{shape_mismatches}"
        )
    if set(transferred) != set(target_state):
        raise ValueError("direct checkpoint warm-start did not close the target state")
    # Retain the source's physical total-energy function, not the conservative
    # vendor factory's mean-per-atom ZBL default. No vendor file is modified.
    apply_checkpoint_pair_repulsion(model, payload)
    model.load_state_dict(transferred, strict=True)

    target_reference = model.heads["energy"].reference.linear.weight.detach().cpu()
    source_reference = source_state[reference_key].detach().cpu()
    if not torch.equal(source_reference, configured_reference) or not torch.equal(
        target_reference, configured_reference
    ):
        raise ValueError(
            "direct checkpoint warm-start energy reference differs from the "
            "configured fitted artifact"
        )
    excluded_direct_keys = sorted(set(source_state) - direct_shared)
    if (config.loss_recipe == "pet_efs_v1" and excluded_direct_keys) or (
        config.loss_recipe != "pet_efs_v1" and (not excluded_direct_keys or any(
            not name.startswith(("heads.forces.", "heads.stress.")) for name in excluded_direct_keys
        ))
    ):
        raise ValueError(
            "direct checkpoint warm-start source-only tensors are not exactly "
            "direct force/stress head state"
        )
    model._orbv3_warmstart_record = {
        "mode": DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_global_step": source_global_step,
        "source_weights": config.warmstart_weights_source,
        "source_ema_updates": int(ema_updates) if ema_updates is not None else None,
        "source_evaluation_only": payload.get("evaluation_only") is True,
        "source_optimizer_restored": False,
        "source_architecture": "direct",
        "target_architecture": "conservative",
        "reference_sha256": config.reference_sha256,
        "retained_policy": "backbone-all-heads" if config.loss_recipe == "pet_efs_v1" else "backbone-energy-confidence",
        "force_normalizer_policy": "exact-direct-target-statistics",
        "stress_normalizer_policy": "equal-component-pooled-direct-running-moments",
        "direct_force_stress_heads_removed": config.loss_recipe != "pet_efs_v1",
        "transferred_key_count": len(transferred),
        "excluded_direct_key_count": len(excluded_direct_keys),
        "excluded_direct_keys": excluded_direct_keys,
        "optimizer_scheduler_sampler_reset": True,
        "target_ema_reset": True,
        "pair_repulsion": pair_repulsion_record(model),
        "pair_repulsion_policy": "inherit-source-physical-energy-v1",
    }


def _load_conservative_checkpoint_finetune(
    model: torch.nn.Module,
    config: ModelConfig,
) -> None:
    """Load conservative EMA/raw weights for a new dataset fine-tune.

    The neural backbone, energy MLP, and confidence head are retained. Element
    references and all target normalizer buffers come from the new fine-tune
    configuration, while optimizer, scheduler, sampler, and EMA state are reset
    by starting a new run.
    """
    checkpoint_path = resolve_checkpoint(config.backbone_checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != config.warmstart_checkpoint_sha256:
        raise ValueError(
            "conservative checkpoint fine-tune SHA-256 mismatch: expected "
            f"{config.warmstart_checkpoint_sha256}, found {checkpoint_sha256}"
        )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("conservative checkpoint fine-tune requires a checkpoint mapping")
    validate_checkpoint_schema(payload)
    saved_config = payload.get("config")
    source_model_config = (
        saved_config.get("model") if isinstance(saved_config, Mapping) else None
    )
    if not isinstance(source_model_config, Mapping):
        raise ValueError("conservative checkpoint has no model configuration")
    if source_model_config.get("architecture") != "conservative":
        raise ValueError("fine-tune source is not a conservative model")

    architecture_fields = (
        "latent_dim",
        "base_mlp_hidden_dim",
        "base_mlp_depth",
        "head_mlp_hidden_dim",
        "head_mlp_depth",
        "num_message_passing_steps",
        "radius",
        "max_num_neighbors",
        "activation",
    )
    mismatches = {
        name: (source_model_config.get(name), getattr(config, name))
        for name in architecture_fields
        if source_model_config.get(name) != getattr(config, name)
    }
    if mismatches:
        raise ValueError(
            "conservative checkpoint fine-tune architecture mismatch: "
            f"{mismatches}"
        )
    if source_model_config.get("reference_init") not in {"dataset-fitted", "pet-fixed"}:
        raise ValueError("fine-tune source lacks a dataset-fitted reference")
    if source_model_config.get("reference_trainable") is not False:
        raise ValueError("fine-tune source reference is trainable")

    state_name = "ema_model" if config.warmstart_weights_source == "ema" else "model"
    source_state = payload.get(state_name)
    if not isinstance(source_state, Mapping):
        raise ValueError(
            f"conservative checkpoint has no {config.warmstart_weights_source} state"
        )
    if not all(isinstance(value, torch.Tensor) for value in source_state.values()):
        raise TypeError("conservative checkpoint state must contain only tensors")
    nonfinite = [
        name
        for name, value in source_state.items()
        if torch.is_floating_point(value) and not bool(torch.isfinite(value).all())
    ]
    if nonfinite:
        raise ValueError(
            "conservative checkpoint contains non-finite tensors: "
            + ", ".join(sorted(nonfinite))
        )
    trainer_state = payload.get("trainer_state")
    source_global_step = (
        trainer_state.get("global_step") if isinstance(trainer_state, Mapping) else None
    )
    if not isinstance(source_global_step, int) or source_global_step < 0:
        raise ValueError("conservative checkpoint global step is invalid")
    ema_updates = payload.get("ema_updates", 0)
    if config.warmstart_weights_source == "ema" and (
        not isinstance(ema_updates, int) or ema_updates <= 0
    ):
        raise ValueError("conservative checkpoint EMA update count is invalid")

    target_state = model.state_dict()
    if set(source_state) != set(target_state):
        missing = sorted(set(target_state) - set(source_state))
        extra = sorted(set(source_state) - set(target_state))
        raise ValueError(
            "conservative checkpoint state keys differ: "
            f"missing={missing}, extra={extra}"
        )
    shape_mismatches = {
        name: (tuple(source_state[name].shape), tuple(target.shape))
        for name, target in target_state.items()
        if tuple(source_state[name].shape) != tuple(target.shape)
    }
    if shape_mismatches:
        raise ValueError(
            "conservative checkpoint tensor shape mismatch: "
            f"{shape_mismatches}"
        )

    reference_key = "heads.energy.reference.linear.weight"
    reset_keys = {
        reference_key,
        *(
            name
            for name in target_state
            if "normalizer.bn." in name
        ),
    }
    transferred = {
        name: (target_state[name] if name in reset_keys else source_state[name])
        for name in target_state
    }
    apply_checkpoint_pair_repulsion(model, payload)
    model.load_state_dict(transferred, strict=True)
    configured_reference = target_state[reference_key].detach().cpu()
    observed_reference = (
        model.state_dict()[reference_key].detach().cpu()
    )
    if not torch.equal(observed_reference, configured_reference):
        raise ValueError("fine-tune target reference was overwritten by checkpoint")
    source_reference = source_state[reference_key].detach().cpu()
    reference_delta = torch.max(
        torch.abs(source_reference.to(torch.float64) - configured_reference.to(torch.float64))
    ).item()
    model._orbv3_warmstart_record = {
        "mode": CONSERVATIVE_CHECKPOINT_FINETUNE,
        "pair_repulsion": pair_repulsion_record(model),
        "pair_repulsion_policy": "inherit-source-physical-energy-v1",
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_global_step": source_global_step,
        "source_weights": config.warmstart_weights_source,
        "source_ema_updates": int(ema_updates) if isinstance(ema_updates, int) else 0,
        "source_architecture": "conservative",
        "target_architecture": "conservative",
        "source_reference_sha256": source_model_config.get("reference_sha256"),
        "target_reference_sha256": config.reference_sha256,
        "reference_max_abs_delta_ev": float(reference_delta),
        "retained_policy": "backbone-energy-mlp-confidence",
        "reset_policy": "dataset-reference-and-all-target-normalizers",
        "energy_head_reset": False,
        "finetune_recipe": "inherit-v1",
        "reset_keys": sorted(reset_keys),
        "optimizer_scheduler_sampler_reset": True,
        "target_ema_reset": True,
    }


def _load_official_conservative_checkpoint_finetune(
    model: torch.nn.Module,
    config: ModelConfig,
) -> None:
    """Load an official bare conservative state dict for a new fine-tune.

    Official inference checkpoints do not contain our schema-1 trainer state.
    This path therefore verifies the exact bare state dict and transfers only
    tensors whose target semantics are retained, including the energy MLP. Only
    the dataset elemental reference and target normalizers are freshly initialized.
    """
    checkpoint_path = resolve_checkpoint(config.backbone_checkpoint)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    if checkpoint_sha256 != config.warmstart_checkpoint_sha256:
        raise ValueError(
            "official conservative checkpoint fine-tune SHA-256 mismatch: expected "
            f"{config.warmstart_checkpoint_sha256}, found {checkpoint_sha256}"
        )
    source_state = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if not isinstance(source_state, Mapping) or not source_state:
        raise ValueError(
            "official conservative checkpoint must be a non-empty bare state dict"
        )
    if not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in source_state.items()
    ):
        raise TypeError(
            "official conservative checkpoint must contain only named tensors"
        )
    nonfinite = [
        name
        for name, value in source_state.items()
        if torch.is_floating_point(value) and not bool(torch.isfinite(value).all())
    ]
    if nonfinite:
        raise ValueError(
            "official conservative checkpoint contains non-finite tensors: "
            + ", ".join(sorted(nonfinite))
        )

    target_state = model.state_dict()
    if set(source_state) != set(target_state):
        missing = sorted(set(target_state) - set(source_state))
        extra = sorted(set(source_state) - set(target_state))
        raise ValueError(
            "official conservative checkpoint state keys differ: "
            f"missing={missing}, extra={extra}"
        )

    reference_key = "heads.energy.reference.linear.weight"
    reset_keys = {
        reference_key,
        *(name for name in target_state if "normalizer.bn." in name),
    }
    retained_shape_mismatches = {
        name: (tuple(source_state[name].shape), tuple(target.shape))
        for name, target in target_state.items()
        if name not in reset_keys
        and tuple(source_state[name].shape) != tuple(target.shape)
    }
    if retained_shape_mismatches:
        raise ValueError(
            "official conservative retained tensor shape mismatch: "
            f"{retained_shape_mismatches}"
        )
    transferred = {
        name: (target_state[name] if name in reset_keys else source_state[name])
        for name in target_state
    }
    model.load_state_dict(transferred, strict=True)
    configured_reference = target_state[reference_key].detach().cpu()
    observed_reference = model.state_dict()[reference_key].detach().cpu()
    if not torch.equal(observed_reference, configured_reference):
        raise ValueError(
            "official fine-tune target reference was overwritten by checkpoint"
        )
    source_reference = source_state[reference_key].detach().cpu()
    reference_delta = torch.max(
        torch.abs(
            source_reference.to(torch.float64)
            - configured_reference.to(torch.float64)
        )
    ).item()
    model._orbv3_warmstart_record = {
        "mode": OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": checkpoint_sha256,
        "source_checkpoint_schema": "official-bare-state-dict",
        "source_trainer_state_available": False,
        "source_global_step": None,
        "source_weights": "official-inference",
        "source_ema_updates": None,
        "source_architecture": "conservative",
        "target_architecture": "conservative",
        "source_reference_sha256": None,
        "target_reference_sha256": config.reference_sha256,
        "reference_max_abs_delta_ev": float(reference_delta),
        "retained_policy": "backbone-energy-mlp-confidence",
        "reset_policy": "dataset-reference-and-all-target-normalizers",
        "energy_head_reset": False,
        "finetune_recipe": "inherit-v1",
        "reset_keys": sorted(reset_keys),
        "optimizer_scheduler_sampler_reset": True,
        "target_ema_reset": True,
    }


def build_supervised_model(
    config: ModelConfig,
    device: torch.device,
    *,
    enable_batch_safe_pair_repulsion: bool = True,
    checkpoint_reconstruction: bool = False,
) -> torch.nn.Module:
    """Build a supervised regressor from scratch or our own denoising backbone."""
    if not config.freeze_denoising_decoder:
        raise ValueError(
            "supervised training requires freeze_denoising_decoder=true because "
            "the decoder is not connected to supervised losses"
        )

    validate_processor_config(config, checkpoint_reconstruction=checkpoint_reconstruction)
    system_config = SystemConfig(
        radius=config.radius,
        max_num_neighbors=config.max_num_neighbors,
    )
    architecture = {
        "direct": pretrained.orb_v3_direct_architecture,
        "conservative": pretrained.orb_v3_conservative_architecture,
    }[config.architecture]
    model = architecture(
        latent_dim=config.latent_dim,
        base_mlp_hidden_dim=config.base_mlp_hidden_dim,
        base_mlp_depth=config.base_mlp_depth,
        head_mlp_hidden_dim=config.head_mlp_hidden_dim,
        head_mlp_depth=config.head_mlp_depth,
        num_message_passing_steps=config.num_message_passing_steps,
        activation=config.activation,
        device=device,
        system_config=system_config,
    )
    if config.loss_recipe == "pet_efs_v1" and config.architecture == "conservative":
        from orb_models.forcefield.forcefield_heads import ForceHead, StressHead
        model.heads['forces'] = ForceHead(latent_dim=config.latent_dim,num_mlp_layers=config.head_mlp_depth,mlp_hidden_dim=config.head_mlp_hidden_dim,remove_mean=True,remove_torque_for_nonpbc_systems=True,activation=config.activation).to(device)
        model.heads['stress'] = StressHead(latent_dim=config.latent_dim,num_mlp_layers=config.head_mlp_depth,mlp_hidden_dim=config.head_mlp_hidden_dim,node_aggregation='mean',activation=config.activation).to(device)
        model.extra_properties += ['forces','stress']
        model.pair_repulsion_fn.compute_gradients = True
        model.pair_repulsion_fn.node_aggregation = "sum"
    if config.processor == "local_tokens_v1":
        from orb_models.forcefield.token_processor import LocalTokenProcessor
        # Keep the original encoder, decoder and supervised heads. Remove the
        # unused baseline stack so DDP/optimizer do not see orphan parameters.
        model.model.gnn_stacks = torch.nn.ModuleList()
        model.model._token_processor = LocalTokenProcessor(
            dim=config.latent_dim, hidden=config.processor_ffn_hidden_dim or config.base_mlp_hidden_dim,
            blocks=config.num_message_passing_steps, heads=config.processor_heads,
            global_attention=config.processor_global_attention,
        ).to(device)
        if config.architecture == "conservative":
            # Force/stress losses differentiate through an energy gradient.
            # Fused SDPA backward need not support this second derivative.
            for module in model.model._token_processor.modules():
                if hasattr(module, "attention_kernel"):
                    module.attention_kernel = "math"
            model._orbv3_conservative_attention_backend = "math"
    if config.processor == "pet_local_v1":
        from orb_models.forcefield.pet_processor import PETLocalProcessor
        model.model.gnn_stacks = torch.nn.ModuleList()
        from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
        processor_class = LocalRecipeProcessor if config.pet_local_sequence else PETLocalProcessor
        recipe_options = dict(sequence=config.pet_local_sequence, recipe=config.pet_block_recipe) if config.pet_local_sequence else {}
        model.model._token_processor = processor_class(config.latent_dim, config.num_message_passing_steps, config.processor_heads, attention_layout=config.pet_attention_layout,
            broadcast_bias=config.pet_broadcast_bias, cache_bucket_indices=config.pet_cache_bucket_indices,
            flat_ffn=config.pet_flat_ffn, attention_kernel=config.pet_attention_kernel,
            node_width=config.pet_node_width, edge_width=config.pet_edge_width,
            sandwich_norm=config.pet_sandwich_norm, terminal_global=config.pet_terminal_global,
            attention_layers=config.pet_attention_layers, **recipe_options).to(device)
    if config.zbl_atomic_number_mode not in {"legacy-argmax-plus-one-v1", "physical-z-v1"}:
        raise ValueError("unsupported ZBL atomic-number mode")
    model._orbv3_zbl_atomic_number_mode = config.zbl_atomic_number_mode
    model._orbv3_zbl_volume_mode = config.zbl_volume_mode
    model._orbv3_pair_repulsion_batch_fix = (
        install_batch_safe_pair_repulsion(model) if enable_batch_safe_pair_repulsion or config.zbl_atomic_number_mode == "physical-z-v1" or config.zbl_volume_mode == "absolute-v1" else False
    )
    from orbv3_repro.foundation import install_foundation_ablation
    install_foundation_ablation(model, config)
    from orbv3_repro.pet_readout import install_readout
    install_readout(model, config)
    install_distributed_safe_confidence_heads(model)
    install_raw_supervised_head_loss_metrics(model)
    if config.architecture == "conservative":
        from orbv3_repro.training.logical_conservative import install_logical_conservative_force_reduction
        install_logical_conservative_force_reduction()

    if config.architecture == "direct":
        model.loss_weights = {
            "energy": config.energy_loss_weight,
            "forces": config.forces_loss_weight,
            "stress": config.stress_loss_weight,
            "confidence": config.confidence_loss_weight,
        }
    else:
        model.loss_weights = {
            "energy": config.energy_loss_weight,
            "grad_forces": config.forces_loss_weight,
            "grad_stress": config.stress_loss_weight,
            "confidence": config.confidence_loss_weight,
        }

    energy_head = model.heads["energy"]
    reference_record = _reference_initialization(config, energy_head)
    energy_head.reference.linear.weight.requires_grad_(config.reference_trainable)
    reference_record["trainable"] = bool(config.reference_trainable)
    model._orbv3_reference_record = reference_record

    if config.normalizer_init == "identity":
        _reset_normalizers_to_identity(model)
    _set_normalizer_mode(model, online=config.normalizer_online)
    install_synchronized_normalizers(model)
    install_equigrad_loss_contract(
        model,
        mode=config.equigrad_loss_mode,
        weight=config.equigrad_loss_weight,
    )

    for parameter in model.parameters():
        if parameter is not energy_head.reference.linear.weight:
            parameter.requires_grad_(True)
    if config.freeze_denoising_decoder:
        for parameter in model.model._decoder.parameters():
            parameter.requires_grad_(False)
    if config.processor == "local_tokens_v1":
        # ORB heads read only final nodes. The final edge FFN still computes
        # the returned edge table, but has no supervised path (like decoder).
        for parameter in model.model._token_processor.blocks[-1].edge_ffn.parameters():
            parameter.requires_grad_(False)
    if config.processor == "pet_local_v1" and config.pet_readout_variant in ("e61", "node-stress"):
        processor = model.model._token_processor
        if config.pet_local_sequence:
            processor.freeze_unread_edges()
        else:
            for module in [processor.edge_out, processor.blocks[-1].norm_mlp, processor.blocks[-1].mlp,
                           processor.blocks[-1].norm_edge_attention_out, processor.blocks[-1].norm_edge_ffn_out]:
                module.requires_grad_(False)
    if config.initialization == "denoising_checkpoint":
        checkpoint_path = resolve_checkpoint(config.backbone_checkpoint)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = payload.get("model", payload)
        model.load_state_dict(state_dict, strict=True)
    elif config.initialization == DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART:
        _load_direct_checkpoint_conservative_warmstart(model, config)
    elif config.initialization == CONSERVATIVE_CHECKPOINT_FINETUNE:
        _load_conservative_checkpoint_finetune(model, config)
    elif config.initialization == OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE:
        _load_official_conservative_checkpoint_finetune(model, config)
    if config.loss_recipe == "pet_efs_v1":
        from orbv3_repro.training.pet_recipe import install_fixed_statistics
        install_fixed_statistics(model,config)
        model._loss_recipe = "pet_efs_v1"
    return model


class ScratchDenoiser(torch.nn.Module):
    """Headless MoleculeGNS with legacy or Orb-v2-style denoising loss."""

    def __init__(
        self,
        backbone: torch.nn.Module,
        system_config: SystemConfig,
        denoising_config: DenoisingConfig,
    ):
        super().__init__()
        self.model = backbone
        self._system_config = system_config
        self.denoising_config = denoising_config

    @property
    def system_config(self) -> SystemConfig:
        return self._system_config

    def loss(self, batch: Any):
        if self.denoising_config.hypothesis_id == ORB_V2_DENOISING_HYPOTHESIS:
            return self._orb_v2_loss(batch)
        return self.model.loss(batch)

    def _orb_v2_loss(self, batch: Any) -> base.ModelOutput:
        targets = batch.node_targets or {}
        required = {"noise_target", "noise_sigma", "noise_mask"}
        missing = sorted(required - set(targets))
        if missing:
            raise KeyError(f"Orb-v2 denoising batch is missing targets: {missing}")

        out = _orb_v2_conditioned_forward(
            self.model,
            batch,
            config=self.denoising_config,
        )
        target = targets["noise_target"]
        sigma = targets["noise_sigma"]
        mask = targets["noise_mask"].reshape(-1) > 0.5
        if not bool(mask.any()):
            raise ValueError("Orb-v2 denoising batch has no movable atoms")
        if not bool(torch.isfinite(sigma).all()) or not bool((sigma > 0).all()):
            raise ValueError("Orb-v2 denoising sigma must be finite and positive")

        residual = out["pred"] - target
        epsilon_residual = residual / sigma
        position_loss = torch.mean(epsilon_residual[mask] ** 2)
        displacement_mse = torch.mean(residual[mask] ** 2)
        timestep = batch.node_features["denoising_timestep"][mask]
        active_sigma = sigma[mask]
        return base.ModelOutput(
            loss=position_loss,
            log={
                "loss": position_loss,
                "position_loss": position_loss,
                "epsilon_prediction_mse": position_loss,
                "displacement_mse": displacement_mse,
                "noise_sigma_min": active_sigma.min(),
                "noise_sigma_mean": active_sigma.mean(),
                "noise_sigma_max": active_sigma.max(),
                "noise_timestep_min": timestep.min(),
                "noise_timestep_mean": timestep.mean(),
                "noise_timestep_max": timestep.max(),
            },
        )


def build_scratch_denoiser(
    config: ModelConfig,
    device: torch.device,
    denoising_config: DenoisingConfig | None = None,
) -> ScratchDenoiser:
    """Build a headless ORB-v3 backbone without loading any checkpoint."""
    if config.initialization != "scratch" or config.backbone_checkpoint:
        raise ValueError("the denoising stage must start from scratch")
    system_config = SystemConfig(config.radius, config.max_num_neighbors)
    regressor = pretrained.orb_v3_direct_architecture(
        latent_dim=config.latent_dim,
        base_mlp_hidden_dim=config.base_mlp_hidden_dim,
        base_mlp_depth=config.base_mlp_depth,
        head_mlp_hidden_dim=config.head_mlp_hidden_dim,
        head_mlp_depth=config.head_mlp_depth,
        num_message_passing_steps=config.num_message_passing_steps,
        activation=config.activation,
        device=device,
        system_config=system_config,
    )
    backbone = regressor.model
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    return ScratchDenoiser(
        backbone,
        system_config,
        denoising_config or DenoisingConfig(enabled=True),
    )


def _orb_v2_conditioned_forward(
    backbone: torch.nn.Module,
    batch: Any,
    *,
    config: DenoisingConfig,
) -> dict[str, torch.Tensor]:
    """Run the official backbone with parameter-free timestep conditioning.

    The sinusoidal signal introduces no checkpoint tensors, so every official
    backbone tensor still transfers exactly into the supervised regressor.
    """
    if "denoising_timestep" not in batch.node_features:
        raise KeyError("Orb-v2 denoising batch lacks denoising_timestep")
    edge_features = backbone.featurize_edges(batch)
    node_features = backbone.featurize_nodes(batch)
    nodes, edges = backbone._encoder(node_features, edge_features)
    time_embedding = _sinusoidal_timestep_embedding(
        batch.node_features["denoising_timestep"].reshape(-1),
        nodes.shape[-1],
        max_period=config.time_embedding_max_period,
    ).to(dtype=nodes.dtype, device=nodes.device)
    time_embedding = time_embedding * config.time_conditioning_scale
    nodes = nodes + time_embedding
    edges = edges + 0.5 * (
        time_embedding[batch.senders] + time_embedding[batch.receivers]
    )

    cutoff = get_cutoff(batch.edge_features["vectors"].norm(dim=-1))
    for gnn in backbone.gnn_stacks:
        nodes, edges = gnn(
            nodes,
            edges,
            batch.senders,
            batch.receivers,
            cutoff,
            cond_nodes=None,
            cond_edges=None,
        )
    return {
        "node_features": nodes,
        "edge_features": edges,
        "pred": backbone._decoder(nodes),
    }


def _sinusoidal_timestep_embedding(
    timesteps: torch.Tensor,
    dimension: int,
    *,
    max_period: float,
) -> torch.Tensor:
    if dimension < 1:
        raise ValueError("time embedding dimension must be positive")
    half = dimension // 2
    if half == 0:
        return timesteps.reshape(-1, 1).new_zeros((timesteps.numel(), 1))
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    angles = timesteps.to(torch.float32).reshape(-1, 1) * frequencies.reshape(1, -1)
    embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    if dimension % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding


def _reset_normalizers_to_identity(model: torch.nn.Module) -> None:
    for module in model.modules():
        batch_norm = getattr(module, "bn", None)
        if isinstance(batch_norm, torch.nn.BatchNorm1d):
            batch_norm.running_mean.zero_()
            batch_norm.running_var.fill_(1.0)
            batch_norm.num_batches_tracked.zero_()


def _set_normalizer_mode(model: torch.nn.Module, *, online: bool) -> None:
    for module in model.modules():
        if hasattr(module, "online") and hasattr(module, "bn"):
            module.online = online


def initialization_record(config: ModelConfig, model: torch.nn.Module) -> dict[str, Any]:
    """Return an auditable record proving which construction path was used."""
    record = {
        "processor": (dict(model.model._token_processor.signature)
                      if hasattr(model.model, "_token_processor") else "baseline"),
        "initialization": config.initialization,
        "checkpoint_loaded": config.initialization != "scratch",
        "architecture_factory": f"orb_v3_{config.architecture}_architecture",
        "reference_init": config.reference_init,
        "reference_trainable": config.reference_trainable,
        "reference": dict(model._orbv3_reference_record),
        "normalizer_init": config.normalizer_init,
        "normalizer_online": config.normalizer_online,
        "normalizer_distributed": synchronized_normalizer_record(model),
        "confidence_loss_distributed": distributed_safe_confidence_record(model),
        "supervised_loss_mapping": supervised_loss_mapping_record(model),
        "pair_repulsion_stress_reduction": (
            "explicit-graph-count-v1"
            if getattr(model, "_orbv3_pair_repulsion_batch_fix", False)
            else "official"
        ),
        "pair_repulsion": pair_repulsion_record(model),
        "denoising_decoder_frozen": config.freeze_denoising_decoder,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
    if config.backbone_checkpoint:
        checkpoint_path = resolve_checkpoint(config.backbone_checkpoint)
        record["backbone_checkpoint"] = str(checkpoint_path)
        record["backbone_checkpoint_sha256"] = sha256_file(checkpoint_path)
    warmstart = getattr(model, "_orbv3_warmstart_record", None)
    if isinstance(warmstart, Mapping):
        record["warmstart"] = dict(warmstart)
    return record


def denoising_initialization_record(
    config: ModelConfig,
    model: torch.nn.Module,
    denoising_config: DenoisingConfig | None = None,
) -> dict[str, Any]:
    active_denoising = denoising_config or getattr(
        model, "denoising_config", DenoisingConfig(enabled=True)
    )
    return {
        "initialization": "scratch",
        "checkpoint_loaded": False,
        "architecture_factory": "orb_v3_direct_architecture.model",
        "objective": (
            "time_conditioned_inverse_sigma_squared_displacement_mse"
            if active_denoising.hypothesis_id == ORB_V2_DENOISING_HYPOTHESIS
            else "MoleculeGNS.loss(noise_target)"
        ),
        "denoising": denoising_config_record(active_denoising),
        "time_conditioning_has_trainable_parameters": False,
        "denoising_decoder_frozen": False,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
