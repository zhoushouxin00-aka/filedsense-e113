"""Typed TOML configuration for reproducible ORB-v3 training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence, TypeVar
import json
import math
import re
import tomllib


LEGACY_DENOISING_HYPOTHESIS = "gaussian-added-noise-v1"
ORB_V2_DENOISING_HYPOTHESIS = "orb-v2-public-math-v1"
EQUIGRAD_MODES = {
    "off",
    "official_raw",
    "normalized_per_atom_energy",
}
DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART = (
    "direct_checkpoint_conservative_warmstart"
)
CONSERVATIVE_CHECKPOINT_FINETUNE = "conservative_checkpoint_finetune"
OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE = (
    "official_conservative_checkpoint_finetune"
)
WARMSTART_WEIGHTS_SOURCES = {"raw", "ema"}


def is_inherit_finetune(initialization: str) -> bool:
    """Two checkpoint formats, one supported fine-tuning recipe."""
    return initialization in {
        CONSERVATIVE_CHECKPOINT_FINETUNE,
        OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE,
    }


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "direct"
    loss_recipe: str = "native"
    foundation_ablation: str = "none"
    initial_edge_encoding: str = "orb-original"
    pet_independent_reencoding: bool = False
    pet_remove_d184: bool = False
    pet_readout_variant: str = "e61"
    pet_node_width: int = 384
    pet_edge_width: int = 96
    pet_local_sequence: str = ""
    pet_block_recipe: str = "pet"
    pet_attention_layers: int = 1
    pet_sandwich_norm: bool = False
    pet_terminal_global: bool = False
    orb_encoder_envelope: bool = True
    pet_num_neighbors_adaptive: float = 24.0
    pet_candidate_backend: str = "ase"
    pet_attention_layout: str = "dense"
    pet_broadcast_bias: bool = False
    pet_cache_bucket_indices: bool = False
    pet_flat_ffn: bool = False
    pet_attention_kernel: str = "math"
    zbl_atomic_number_mode: str = "legacy-argmax-plus-one-v1"
    zbl_volume_mode: str = "signed-legacy-v1"
    initialization: str = "scratch"
    backbone_checkpoint: str = ""
    warmstart_checkpoint_sha256: str = ""
    warmstart_weights_source: str = "ema"
    latent_dim: int = 32
    base_mlp_hidden_dim: int = 128
    base_mlp_depth: int = 2
    head_mlp_hidden_dim: int = 64
    head_mlp_depth: int = 1
    num_message_passing_steps: int = 2
    processor: str = "baseline"
    processor_heads: int = 8
    processor_ffn_hidden_dim: int = 0  # 0 inherits base_mlp_hidden_dim; set D for source-style FFN
    processor_global_attention: bool = False
    radius: float = 6.0
    max_num_neighbors: int = 20
    activation: str = "silu"
    reference_init: str = "official"
    reference_path: str = ""
    reference_sha256: str = ""
    reference_trainable: bool = False
    normalizer_init: str = "official"
    normalizer_online: bool = True
    freeze_denoising_decoder: bool = True
    energy_loss_weight: float = 1.0
    forces_loss_weight: float = 1.0
    stress_loss_weight: float = 1.0
    confidence_loss_weight: float = 1.0
    equigrad_loss_mode: str = "off"
    equigrad_loss_weight: float = 0.0


@dataclass(frozen=True)
class DataConfig:
    train_path: str = "data/train.db"
    validation_path: str = ""
    dataset_name: str = "omat24"
    dataset_scope: str = "explicit-paths"
    manifest_path: str = ""
    validation_fraction: float = 0.05
    split_seed: int = 20250810
    num_workers: int = 0
    prefetch_factor: int = 2
    max_structures_per_batch: int = 4
    max_atoms_per_batch: int = 256
    max_edges_per_batch: int = 0
    train_augmentation: bool = True
    augmentation_group: str = "so3"
    require_full_train_batches: bool = False
    fingerprint_mode: str = "metadata"
    train_sample_limit: int = 0
    validation_sample_limit: int = 0
    train_shard_limit: int = 0
    validation_shard_limit: int = 0
    train_samples_per_shard_limit: int = 0
    validation_samples_per_shard_limit: int = 0
    # ``global_permutation`` matches PET-style full-training-set shuffling while
    # retaining ORB's atom/edge-budget batch packing.  The legacy default keeps
    # whole shards contiguous for existing contracts and checkpoints.
    train_sampling_mode: str = "shard_sequential"
    # Preserve logical microbatch means on a different physical DDP topology.
    logical_batch_world_size: int = 0


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adam"
    learning_rate: float = 3.0e-4
    max_learning_rate: float = 0.0
    min_learning_rate: float = 0.0
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1.0e-8
    scheduler: str = "one_cycle"
    one_cycle_div_factor: float = 10.0
    one_cycle_final_div_factor: float = 10.0
    warmup_fraction: float = 0.05


@dataclass(frozen=True)
class DistributedConfig:
    enabled: bool = False
    backend: str = "auto"
    batch_balance_policy: str = "error"
    find_unused_parameters: bool = False


@dataclass(frozen=True)
class DenoisingConfig:
    enabled: bool = False
    hypothesis_id: str = LEGACY_DENOISING_HYPOTHESIS
    noise_std: float = 0.1
    target: str = "added_noise"
    remove_mean: bool = True
    recompute_neighbors: bool = True
    neighbor_rebuild_mode: str = "worker_cpu"
    clean_structure_distribution: str = "unspecified"
    num_diffusion_timesteps: int = 1000
    sigma_min: float = 0.01
    sigma_max: float = 1.0
    sigma_schedule: str = "log_linear"
    timestep_sampler: str = "batch_stratified_low_discrepancy"
    time_conditioning: str = "sinusoidal_timestep"
    time_embedding_max_period: float = 10000.0
    time_conditioning_scale: float = 1.0
    loss_weighting: str = "inverse_sigma_squared"
    timestep_loss_weighting: str = "uniform"


@dataclass(frozen=True)
class TrackingConfig:
    backend: str = "none"
    mode: str = "disabled"
    project: str = ""
    entity: str = ""
    run_id: str = ""
    run_name: str = ""
    group: str = ""
    resume: str = "allow"
    init_timeout_seconds: int = 300


@dataclass(frozen=True)
class RuntimeConfig:
    output_dir: str = "runs/supervised-smoke"
    seed: int = 1234
    epochs: int = 2
    max_steps: int = 20
    initial_validation_step: int = 0
    validation_every_steps: int = 10
    # Reporting-only exact triggers. These are merged with the legacy initial,
    # periodic, and final-step settings without changing numerical train state.
    explicit_validation_steps: tuple[int, ...] = ()
    validate_final_step: bool = False
    checkpoint_every_steps: int = 10
    log_every_steps: int = 1
    # Zero preserves legacy logging. Positive values keep a true overlapping
    # window of optimizer-step sums/counts, independent of log_every_steps.
    training_metric_window_steps: int = 0
    log_instant_metrics: bool = False
    # When enabled, record the weighted E/F/S gradient-vector norm shares on
    # the exact training accumulation batch that reaches each validation step.
    # This is reporting-only: gradients are obtained with autograd.grad before
    # clipping/Adam and never written into parameter.grad.
    log_gradient_percent_at_validation_steps: bool = False
    # Zero preserves frozen legacy jobs. New task templates explicitly use 100.
    optimizer_attribution_every_steps: int = 0
    kappa_validation_contract: str = ""
    kappa_validation_every_epochs: float = 0.5
    validation_weights_source: str = "auto"
    log_raw_validation: bool = False
    allow_observability_change_on_resume: bool = False
    max_validation_batches: int = 0
    logical_force_group_size: int = 0
    # Opt-in packing: explicit GBS overrides legacy world * micro * GA.
    # Zero retains legacy serialization and scheduling.
    balanced_batching: bool = False
    balanced_global_batch_size: int = 0
    balanced_max_atoms: int = 1000
    balanced_max_edges: int = 120000
    balanced_max_attention: int = 250000
    balanced_max_structures: int = 16
    gradient_accumulation_steps: int = 1
    # Merge already augmented logical batches within each rank/update window.
    pet_physical_merge_factor: int = 1
    pet_loss_normalization: str = "rank-local-v1"
    gradient_clip_norm: float = 1.0
    ema_decay: float = 0.0
    amp_dtype: str = "none"
    device: str = "auto"
    compile_model: bool = False
    deterministic_algorithms: bool = False
    resume_from: str = ""
    strict_resume: bool = True
    verify_distributed_invariants: bool = False
    verify_sample_ids: bool = True
    profile_performance: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    data: DataConfig
    optimizer: OptimizerConfig
    distributed: DistributedConfig
    denoising: DenoisingConfig
    tracking: TrackingConfig
    runtime: RuntimeConfig

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.data.augmentation_group == "so3":
            payload["data"].pop("augmentation_group")
        if not self.data.require_full_train_batches:
            payload["data"].pop("require_full_train_batches")
        if self.runtime.pet_loss_normalization == "rank-local-v1":
            payload["runtime"].pop("pet_loss_normalization")
        if self.data.prefetch_factor == 2:
            payload["data"].pop("prefetch_factor")
        if self.runtime.pet_physical_merge_factor == 1:
            payload["runtime"].pop("pet_physical_merge_factor")
        if self.runtime.balanced_global_batch_size == 0:
            payload['runtime'].pop('balanced_global_batch_size')
        defaults = dict(balanced_batching=False, balanced_max_atoms=1000,
                        balanced_max_edges=120000, balanced_max_attention=250000,
                        balanced_max_structures=16)
        if all(payload['runtime'][key] == value for key, value in defaults.items()):
            for key in defaults:
                payload['runtime'].pop(key)
        if self.runtime.logical_force_group_size == 0:
            payload["runtime"].pop("logical_force_group_size")
        payload["model"] = model_config_record(self.model)
        if not self.data.logical_batch_world_size:
            payload["data"].pop("logical_batch_world_size")
        if self.runtime.optimizer_attribution_every_steps == 0:
            payload["runtime"].pop("optimizer_attribution_every_steps")
        if not self.runtime.kappa_validation_contract:
            payload["runtime"].pop("kappa_validation_contract")
            payload["runtime"].pop("kappa_validation_every_epochs")
        payload["denoising"] = denoising_config_record(self.denoising)
        return payload

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))


def validation_steps_for_schedule(
    total_steps: int,
    *,
    initial_validation_step: int = 0,
    validation_every_steps: int = 0,
    explicit_validation_steps: Sequence[int] = (),
    validate_final_step: bool = False,
) -> list[int]:
    """Return sorted, deduplicated validation steps for an exact schedule."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    if initial_validation_step < 0:
        raise ValueError("initial_validation_step cannot be negative")
    if initial_validation_step > total_steps:
        raise ValueError("initial_validation_step cannot exceed total_steps")
    if validation_every_steps < 0:
        raise ValueError("validation_every_steps cannot be negative")
    explicit_steps = tuple(explicit_validation_steps)
    if any(
        isinstance(step, bool) or not isinstance(step, int)
        for step in explicit_steps
    ):
        raise TypeError("explicit_validation_steps must contain integers")
    if any(step < 1 or step > total_steps for step in explicit_steps):
        raise ValueError(
            "explicit_validation_steps must be within [1, total_steps]"
        )
    if not isinstance(validate_final_step, bool):
        raise TypeError("validate_final_step must be a boolean")

    steps: set[int] = set()
    if initial_validation_step > 0:
        steps.add(initial_validation_step)
    if validation_every_steps > 0:
        steps.update(
            range(validation_every_steps, total_steps + 1, validation_every_steps)
        )
    steps.update(explicit_steps)
    if validate_final_step:
        steps.add(total_steps)
    return sorted(steps)


T = TypeVar("T")


_ORB_V2_DENOISING_FIELDS = {
    "clean_structure_distribution",
    "num_diffusion_timesteps",
    "sigma_min",
    "sigma_max",
    "sigma_schedule",
    "timestep_sampler",
    "time_conditioning",
    "time_embedding_max_period",
    "time_conditioning_scale",
    "loss_weighting",
    "timestep_loss_weighting",
}


def model_config_record(config: ModelConfig) -> dict[str, Any]:
    """Return model semantics without changing hashes for EquiGrad-off runs."""
    payload = asdict(config)
    for key, default in (("pet_local_sequence", ""), ("pet_block_recipe", "pet"), ("pet_readout_variant", "e61"), ("pet_independent_reencoding", False), ("pet_remove_d184", False),
                         ("initial_edge_encoding", "orb-original"),
                          ("pet_node_width", 384), ("pet_edge_width", 96), ("pet_attention_layers", 1),
                         ("pet_sandwich_norm", False), ("pet_terminal_global", False)):
        if getattr(config, key) == default:
            payload.pop(key)
    # The graph target was hard-coded to 24 before p0073. Preserve archived
    # config hashes and processor checkpoint signatures at that default.
    if config.pet_num_neighbors_adaptive == 24.0:
        payload.pop("pet_num_neighbors_adaptive")
    else:
        payload["pet_num_neighbors_adaptive"] = float(config.pet_num_neighbors_adaptive)
    if config.orb_encoder_envelope:
        payload.pop("orb_encoder_envelope")
    if config.pet_candidate_backend == "ase":
        payload.pop("pet_candidate_backend")
    if config.pet_attention_layout == "dense":
        payload.pop("pet_attention_layout")
    for key in ("pet_broadcast_bias", "pet_cache_bucket_indices", "pet_flat_ffn"):
        if not getattr(config, key):
            payload.pop(key)
    if config.pet_attention_kernel == "math":
        payload.pop("pet_attention_kernel")
    if config.foundation_ablation == "none":
        payload.pop("foundation_ablation")
    if config.loss_recipe == "native":
        payload.pop("loss_recipe")
    if config.zbl_volume_mode == "signed-legacy-v1":
        payload.pop("zbl_volume_mode")
    if config.zbl_atomic_number_mode == "legacy-argmax-plus-one-v1":
        payload.pop("zbl_atomic_number_mode")
    if config.processor == "baseline":
        # Preserve hashes/contracts of archived baseline runs.
        for key in ("processor", "processor_heads", "processor_global_attention", "processor_ffn_hidden_dim"):
            payload.pop(key)
    if config.equigrad_loss_mode == "off" and config.equigrad_loss_weight == 0.0:
        payload.pop("equigrad_loss_mode")
        payload.pop("equigrad_loss_weight")
    if config.initialization not in {
        DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART,
        CONSERVATIVE_CHECKPOINT_FINETUNE,
        OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE,
    }:
        payload.pop("warmstart_checkpoint_sha256")
        payload.pop("warmstart_weights_source")
    return payload


def denoising_config_record(config: DenoisingConfig) -> dict[str, Any]:
    """Return the active denoising contract without changing legacy hashes."""
    payload = asdict(config)
    if config.hypothesis_id == LEGACY_DENOISING_HYPOTHESIS:
        for name in _ORB_V2_DENOISING_FIELDS:
            payload.pop(name, None)
    else:
        # ``noise_std`` belongs only to the historical fixed-scale route.
        payload.pop("noise_std", None)
    return payload


def _strict_dataclass(cls: type[T], values: Mapping[str, Any], section: str) -> T:
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in [{section}]: {', '.join(unknown)}")
    return cls(**values)


def load_config(
    path: str | Path,
    *,
    backbone_checkpoint_override: str | Path | None = None,
) -> ExperimentConfig:
    """Load and validate an experiment TOML file."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    allowed_sections = {
        "model",
        "data",
        "optimizer",
        "distributed",
        "denoising",
        "tracking",
        "runtime",
    }
    unknown_sections = sorted(set(raw) - allowed_sections)
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {', '.join(unknown_sections)}")
    runtime_values = dict(raw.get("runtime", {}))
    if "explicit_validation_steps" in runtime_values:
        explicit_steps = runtime_values["explicit_validation_steps"]
        if not isinstance(explicit_steps, list):
            raise ValueError(
                "runtime.explicit_validation_steps must be a TOML array"
            )
        runtime_values["explicit_validation_steps"] = tuple(explicit_steps)
    config = ExperimentConfig(
        model=_strict_dataclass(ModelConfig, raw.get("model", {}), "model"),
        data=_strict_dataclass(DataConfig, raw.get("data", {}), "data"),
        optimizer=_strict_dataclass(
            OptimizerConfig, raw.get("optimizer", {}), "optimizer"
        ),
        distributed=_strict_dataclass(
            DistributedConfig, raw.get("distributed", {}), "distributed"
        ),
        denoising=_strict_dataclass(
            DenoisingConfig, raw.get("denoising", {}), "denoising"
        ),
        tracking=_strict_dataclass(
            TrackingConfig, raw.get("tracking", {}), "tracking"
        ),
        runtime=_strict_dataclass(RuntimeConfig, runtime_values, "runtime"),
    )
    if backbone_checkpoint_override is not None:
        checkpoint = str(Path(backbone_checkpoint_override).expanduser().resolve())
        config = replace(
            config,
            model=replace(
                config.model,
                initialization="denoising_checkpoint",
                backbone_checkpoint=checkpoint,
            ),
        )
    validate_config(config)
    return config




def validate_processor_config(config: ModelConfig, *, checkpoint_reconstruction: bool = False) -> None:
    if config.pet_block_recipe not in {"pet", "all"}:
        raise ValueError("Unknown block recipe")
    if config.pet_local_sequence:
        if config.pet_local_sequence not in {"SFR", "SFSFR", "SDF", "SDFR", "SFDFR", "SSFR", "SFRDFR", "SFRSFR", "SFR-DFR"}:
            raise ValueError("Unknown local sequence")
        if config.pet_local_sequence == "SFR-DFR" and config.num_message_passing_steps % 2:
            raise ValueError("Alternating SFR-DFR requires even small-block depth")
        if (config.processor != "pet_local_v1" or config.foundation_ablation != "encoding-readout-zbl-off"
                or config.initial_edge_encoding != "orb-original" or config.pet_readout_variant != "e61"
                or config.pet_attention_layers != 1 or config.pet_terminal_global or config.pet_sandwich_norm
                or config.pet_independent_reencoding or config.pet_remove_d184 or config.latent_dim != 184
                or config.processor_heads != 8):
            raise ValueError("p0117 requires the uncombined e61 host")
        if config.pet_block_recipe == "all" and config.pet_local_sequence != "SDF":
            raise ValueError("Whole All recipe requires SDF")
    elif config.pet_block_recipe != "pet":
        raise ValueError("Block recipe requires explicit local sequence")
    if type(config.pet_attention_layers) is not int or config.pet_attention_layers not in (1, 2):
        raise ValueError("pet_attention_layers must be one or two")
    if config.pet_attention_layers != 1:
        if (config.processor != "pet_local_v1" or config.foundation_ablation != "encoding-readout-zbl-off"
                or config.initial_edge_encoding != "orb-original" or config.pet_readout_variant != "e61"
                or config.pet_terminal_global or config.pet_sandwich_norm
                or config.pet_independent_reencoding or config.pet_remove_d184):
            raise ValueError("p0114 inner attention requires the uncombined e61 host")
    if config.pet_readout_variant not in {"e61", "node-stress", "node-edge", "pet-native"}:
        raise ValueError("Unknown PET readout variant")
    if config.pet_readout_variant != "e61":
        if (config.processor != "pet_local_v1" or config.foundation_ablation != "encoding-readout-zbl-off"
                or config.initial_edge_encoding != "orb-original" or config.pet_terminal_global
                or config.pet_sandwich_norm or config.pet_independent_reencoding or config.pet_remove_d184
                or config.num_message_passing_steps != 4 or config.pet_node_width != 384
                or config.pet_edge_width != 96 or config.latent_dim != 184 or config.radius != 6.0
                or config.max_num_neighbors != 120 or config.head_mlp_hidden_dim != 128
                or config.head_mlp_depth != 1 or config.loss_recipe != "pet_efs_v1"):
            raise ValueError("p0113 readouts require the unchanged four-block e61 host")
    for name in ("pet_independent_reencoding", "pet_remove_d184"):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f"{name} must be boolean")
    if config.pet_independent_reencoding or config.pet_remove_d184:
        if (config.processor != "pet_local_v1" or config.foundation_ablation != "encoding-readout-zbl-off"
                or config.initial_edge_encoding != "orb-original" or config.pet_terminal_global
                or config.pet_sandwich_norm or config.num_message_passing_steps != 4
                or config.pet_node_width != 384 or config.pet_edge_width != 96):
            raise ValueError("p0107 requires unchanged four-block e61 host")
        if config.pet_independent_reencoding and config.pet_remove_d184:
            raise ValueError("p0107 conditions are independent, not combined")
        if config.latent_dim != (384 if config.pet_remove_d184 else 184):
            raise ValueError("p0107 latent dimension must match the selected interface")
    if config.initial_edge_encoding not in {"orb-original", "radial-neighbor-center", "pet-orb-geometry", "pet-center-element"}:
        raise ValueError("Unsupported initial edge encoding")
    if config.initial_edge_encoding in ("pet-orb-geometry", "pet-center-element"):
        if config.processor != "pet_local_v1" or config.foundation_ablation != "encoding-readout-zbl-off":
            raise ValueError("Input splits require the unchanged e61 host")
    extended_input = config.initial_edge_encoding == "radial-neighbor-center"
    if extended_input and (config.processor != "pet_local_v1" or
                          config.foundation_ablation != "readout-zbl-off" or config.orb_encoder_envelope):
        raise ValueError("Complete e48 encoding requires envelope-off readout-zbl-off PET host")
    for key in ("pet_sandwich_norm", "pet_terminal_global"):
        if type(getattr(config, key)) is not bool:
            raise ValueError(f"{key} must be boolean")
    if (type(config.pet_edge_width) is not int or type(config.pet_node_width) is not int or
            config.pet_edge_width <= 0 or config.pet_edge_width % 8 or
            config.pet_node_width != 4 * config.pet_edge_width):
        raise ValueError("PET widths require positive edge multiple8 and node:edge4:1")
    if (config.pet_node_width != 384 or config.pet_edge_width != 96 or
            config.pet_sandwich_norm or config.pet_terminal_global) and config.processor != "pet_local_v1":
        raise ValueError("Extended PET options require pet_local_v1")
    if (type(config.pet_num_neighbors_adaptive) not in (int, float)
            or not math.isfinite(config.pet_num_neighbors_adaptive)
            or config.pet_num_neighbors_adaptive <= 0):
        raise ValueError("pet_num_neighbors_adaptive must be a finite positive number")
    if config.pet_num_neighbors_adaptive != 24.0 and (
            config.foundation_ablation not in {"graph", "encoding-graph", "encoding-graph-readout", "encoding-graph-readout-zbl-off"}
            or config.processor != "pet_local_v1"):
        raise ValueError("Nondefault adaptive neighbor target requires a PET graph condition")
    if type(config.orb_encoder_envelope) is not bool:
        raise ValueError("orb_encoder_envelope must be boolean")
    if not config.orb_encoder_envelope and not extended_input and (config.foundation_ablation not in {"graph", "encoding-graph", "encoding-graph-readout", "encoding-graph-readout-zbl-off"} or config.processor != "pet_local_v1"):
        raise ValueError("Envelope-off requires the approved e28 graph background")
    for key in ("pet_broadcast_bias", "pet_cache_bucket_indices", "pet_flat_ffn"):
        if type(getattr(config, key)) is not bool:
            raise ValueError(f"{key} must be boolean")
    if config.pet_attention_kernel not in {"math", "sdpa"}:
        raise ValueError("pet_attention_kernel must be math or sdpa")
    if any((config.pet_broadcast_bias, config.pet_cache_bucket_indices, config.pet_flat_ffn,
            config.pet_attention_kernel != "math")) and config.processor != "pet_local_v1":
        raise ValueError("PET execution options require pet_local_v1")
    if (config.pet_cache_bucket_indices or config.pet_flat_ffn) and config.pet_attention_layout != "bucket32":
        raise ValueError("PET index reuse and flat FFN require bucket32")
    if config.architecture == "conservative" and config.pet_attention_kernel != "math":
        raise ValueError("Conservative PET requires qualified double-backward math attention")
    if config.pet_candidate_backend not in {"ase", "vesin"}:
        raise ValueError("pet_candidate_backend must be ase or vesin")
    if config.pet_attention_layout not in {"dense", "bucket32"}:
        raise ValueError("pet_attention_layout must be dense or bucket32")
    if config.pet_candidate_backend != "ase" and config.foundation_ablation not in {"graph", "encoding-graph", "encoding-graph-readout", "encoding-graph-readout-zbl-off"}:
        raise ValueError("Vesin candidates require a PET graph condition")
    if config.pet_attention_layout != "dense" and config.processor != "pet_local_v1":
        raise ValueError("PET bucketing requires pet_local_v1")
    if config.processor not in {"baseline", "local_tokens_v1", "pet_local_v1"}:
        raise ValueError("processor must be baseline, local_tokens_v1 or pet_local_v1")
    if config.processor == "pet_local_v1" and (config.processor_global_attention or
            type(config.num_message_passing_steps) is not int or config.num_message_passing_steps <= 0):
        raise ValueError("pet_local_v1 requires positive depth and no per-block global")
    if type(config.processor_global_attention) is not bool:
        raise ValueError("processor_global_attention must be boolean")
    if type(config.processor_heads) is not int or config.processor_heads <= 0:
        raise ValueError("processor_heads must be a positive integer")
    if type(config.processor_ffn_hidden_dim) is not int or config.processor_ffn_hidden_dim < 0:
        raise ValueError("processor_ffn_hidden_dim must be a nonnegative integer")
    if config.processor == "baseline":
        if config.processor_ffn_hidden_dim != 0 or config.processor_global_attention or config.processor_heads != 8:
            raise ValueError("baseline requires inactive processor option defaults")
    else:
        direct_scratch = config.architecture == "direct" and config.initialization == "scratch"
        conservative_transfer = (config.architecture == "conservative" and
                                 config.initialization == DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART)
        conservative_reconstruction = (checkpoint_reconstruction and config.architecture == "conservative" and config.initialization == "scratch")
        if not (direct_scratch or conservative_transfer or conservative_reconstruction):
            raise ValueError("local_tokens_v1 requires direct scratch or explicit conservative weight transfer")
        if config.radius != 6.0:
            raise ValueError("stage-1 uses the ORB 6A cutoff")
        if config.latent_dim % config.processor_heads:
            raise ValueError("latent_dim must be divisible by processor_heads")
        if config.activation != "silu":
            raise ValueError("stage-1 ORB encoder/heads require silu")


def validate_config(config: ExperimentConfig) -> None:
    validate_processor_config(config.model)
    if config.model.loss_recipe not in {"native","pet_efs_v1"}:
        raise ValueError("Unsupported loss recipe")
    if config.model.loss_recipe == "pet_efs_v1" and (config.model.normalizer_online or config.model.reference_init != "pet-fixed"):
        raise ValueError("PET recipe requires fixed PET statistics/reference")
    if config.model.processor != "baseline" and (config.denoising.enabled or config.runtime.compile_model):
        raise ValueError("stage-1 processor supports supervised eager execution only")
    if config.runtime.kappa_validation_contract:
        if config.runtime.max_steps:
            raise ValueError("kappa needs an epoch schedule; use max_steps=0 and --stop-after-steps for bounded tests")
        interval = config.runtime.kappa_validation_every_epochs
        if isinstance(interval, bool) or not math.isfinite(interval) or interval <= 0:
            raise ValueError("kappa interval must be positive and finite")
        if config.runtime.ema_decay <= 0 or config.denoising.enabled:
            raise ValueError("kappa validation requires supervised EMA training")
        if config.runtime.amp_dtype != "none":
            raise ValueError("kappa research training requires FP32")
    cadence = config.runtime.optimizer_attribution_every_steps
    if isinstance(cadence, bool) or not isinstance(cadence, int) or cadence < 0:
        raise ValueError("runtime.optimizer_attribution_every_steps must be a nonnegative integer")
    if cadence:
        if config.runtime.amp_dtype != "none":
            raise ValueError("optimizer attribution requires unscaled FP32 (amp_dtype=none)")
        if config.runtime.compile_model:
            raise ValueError("optimizer attribution currently requires eager execution (runtime.compile_model=false)")
        if config.optimizer.name not in {"adam", "adamw"}:
            raise ValueError("optimizer attribution supports Adam/AdamW only")
        if config.denoising.enabled:
            raise ValueError("optimizer attribution requires supervised E/F losses, not denoising")
    if is_inherit_finetune(config.model.initialization):
        if config.model.normalizer_init != "identity" or not config.model.normalizer_online:
            raise ValueError("inherit-v1 requires identity + online target normalizers")
        if config.runtime.ema_decay <= 0.0:
            raise ValueError("inherit-v1 requires EMA validation and selection")
        if config.runtime.amp_dtype != "none":
            raise ValueError("inherit-v1 requires strict FP32")
    """Reject ambiguous or unsupported training configurations early."""
    if config.model.architecture not in {"direct", "conservative"}:
        raise ValueError("model.architecture must be 'direct' or 'conservative'")
    if config.model.equigrad_loss_mode not in EQUIGRAD_MODES:
        raise ValueError(
            "model.equigrad_loss_mode must be off, official_raw, or "
            "normalized_per_atom_energy"
        )
    if not math.isfinite(config.model.equigrad_loss_weight):
        raise ValueError("model.equigrad_loss_weight must be finite")
    if config.model.equigrad_loss_mode == "off":
        if config.model.equigrad_loss_weight != 0.0:
            raise ValueError(
                "equigrad_loss_mode=off requires equigrad_loss_weight=0"
            )
    else:
        if config.model.architecture != "conservative":
            raise ValueError("EquiGrad is only available for conservative models")
        if config.model.equigrad_loss_weight <= 0.0:
            raise ValueError("active EquiGrad requires a positive loss weight")
        if config.runtime.compile_model:
            raise ValueError(
                "active EquiGrad currently requires runtime.compile_model=false"
            )
    if config.model.initialization not in {
        "scratch",
        "denoising_checkpoint",
        DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART,
        CONSERVATIVE_CHECKPOINT_FINETUNE,
        OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE,
    }:
        raise ValueError(
            "model.initialization must be scratch, denoising_checkpoint, or "
            "one of the conservative checkpoint warm-start modes"
        )
    if (
        config.model.initialization == "denoising_checkpoint"
        and not config.model.backbone_checkpoint
    ):
        raise ValueError(
            "model.backbone_checkpoint is required for denoising_checkpoint initialization"
        )
    if config.model.initialization == "scratch" and config.model.backbone_checkpoint:
        raise ValueError("scratch initialization cannot name a backbone checkpoint")
    if config.model.initialization == DIRECT_CHECKPOINT_CONSERVATIVE_WARMSTART:
        if config.model.architecture != "conservative":
            raise ValueError(
                "direct checkpoint conservative warm-start requires "
                "model.architecture=conservative"
            )
        if not config.model.backbone_checkpoint:
            raise ValueError(
                "direct checkpoint conservative warm-start requires "
                "model.backbone_checkpoint"
            )
        if (
            re.fullmatch(
                r"[0-9a-f]{64}", config.model.warmstart_checkpoint_sha256
            )
            is None
        ):
            raise ValueError(
                "direct checkpoint conservative warm-start requires a lowercase "
                "SHA-256 in model.warmstart_checkpoint_sha256"
            )
        if config.model.warmstart_weights_source not in WARMSTART_WEIGHTS_SOURCES:
            raise ValueError("model.warmstart_weights_source must be raw or ema")
        if config.model.reference_init not in {"dataset-fitted","pet-fixed"}:
            raise ValueError(
                "direct checkpoint conservative warm-start requires a "
                "dataset-fitted reference"
            )
        if config.model.reference_trainable:
            raise ValueError(
                "direct checkpoint conservative warm-start requires a frozen "
                "reference"
            )
    elif config.model.initialization == CONSERVATIVE_CHECKPOINT_FINETUNE:
        if config.model.architecture != "conservative":
            raise ValueError(
                "conservative checkpoint fine-tune requires "
                "model.architecture=conservative"
            )
        if not config.model.backbone_checkpoint:
            raise ValueError(
                "conservative checkpoint fine-tune requires "
                "model.backbone_checkpoint"
            )
        if (
            re.fullmatch(
                r"[0-9a-f]{64}", config.model.warmstart_checkpoint_sha256
            )
            is None
        ):
            raise ValueError(
                "conservative checkpoint fine-tune requires a lowercase "
                "SHA-256 in model.warmstart_checkpoint_sha256"
            )
        if config.model.warmstart_weights_source not in WARMSTART_WEIGHTS_SOURCES:
            raise ValueError("model.warmstart_weights_source must be raw or ema")
        if config.model.reference_init not in {"dataset-fitted","pet-fixed"}:
            raise ValueError(
                "conservative checkpoint fine-tune requires a dataset-fitted "
                "reference"
            )
        if config.model.reference_trainable:
            raise ValueError(
                "conservative checkpoint fine-tune requires a frozen reference"
            )
    elif config.model.initialization == OFFICIAL_CONSERVATIVE_CHECKPOINT_FINETUNE:
        if config.model.architecture != "conservative":
            raise ValueError(
                "official conservative checkpoint fine-tune requires "
                "model.architecture=conservative"
            )
        if not config.model.backbone_checkpoint:
            raise ValueError(
                "official conservative checkpoint fine-tune requires "
                "model.backbone_checkpoint"
            )
        if (
            re.fullmatch(
                r"[0-9a-f]{64}", config.model.warmstart_checkpoint_sha256
            )
            is None
        ):
            raise ValueError(
                "official conservative checkpoint fine-tune requires a lowercase "
                "SHA-256 in model.warmstart_checkpoint_sha256"
            )
        if config.model.warmstart_weights_source != "official-inference":
            raise ValueError(
                "official conservative checkpoint fine-tune requires "
                "model.warmstart_weights_source=official-inference"
            )
        if config.model.reference_init not in {"dataset-fitted","pet-fixed"}:
            raise ValueError(
                "official conservative checkpoint fine-tune requires a "
                "dataset-fitted reference"
            )
        if config.model.reference_trainable:
            raise ValueError(
                "official conservative checkpoint fine-tune requires a frozen "
                "reference"
            )
    elif config.model.warmstart_checkpoint_sha256:
        raise ValueError(
            "model.warmstart_checkpoint_sha256 is only valid for direct checkpoint "
            "conservative warm-start"
        )
    elif config.model.warmstart_weights_source != "ema":
        raise ValueError(
            "model.warmstart_weights_source is only configurable for direct "
            "checkpoint conservative warm-start"
        )
    if config.model.reference_init not in {
        "official",
        "zero",
        "mptrj-eqv3",
        "dataset-fitted",
        "pet-fixed",
    }:
        raise ValueError(
            "model.reference_init must be official, zero, mptrj-eqv3, or "
            "dataset-fitted"
        )
    if config.model.reference_init in {"dataset-fitted","pet-fixed"}:
        if not config.model.reference_path:
            raise ValueError(
                "dataset-fitted reference_init requires model.reference_path"
            )
        if re.fullmatch(r"[0-9a-f]{64}", config.model.reference_sha256) is None:
            raise ValueError(
                "dataset-fitted reference_init requires a lowercase SHA-256 in "
                "model.reference_sha256"
            )
        if config.model.reference_trainable:
            raise ValueError("dataset-fitted reference energies must remain frozen")
    elif config.model.reference_path or config.model.reference_sha256:
        raise ValueError(
            "model.reference_path/reference_sha256 are only valid for "
            "reference_init=dataset-fitted"
        )
    if config.model.normalizer_init not in {"official", "identity"}:
        raise ValueError("model.normalizer_init must be 'official' or 'identity'")
    if config.denoising.enabled:
        if config.denoising.hypothesis_id not in {
            LEGACY_DENOISING_HYPOTHESIS,
            ORB_V2_DENOISING_HYPOTHESIS,
        }:
            raise ValueError("unsupported denoising.hypothesis_id")
        if config.denoising.target not in {"added_noise", "denoising_displacement"}:
            raise ValueError(
                "denoising.target must be added_noise or denoising_displacement"
            )
        if config.denoising.neighbor_rebuild_mode not in {
            "worker_cpu",
            "rank_device",
        }:
            raise ValueError(
                "denoising.neighbor_rebuild_mode must be worker_cpu or rank_device"
            )
        if config.denoising.hypothesis_id == LEGACY_DENOISING_HYPOTHESIS:
            if config.denoising.noise_std <= 0:
                raise ValueError("denoising.noise_std must be positive")
        else:
            if config.denoising.clean_structure_distribution not in {
                "ground_state_minimum_energy",
                "aimd",
                "synthetic_fixture",
            }:
                raise ValueError(
                    "orb-v2 denoising requires clean_structure_distribution to be "
                    "ground_state_minimum_energy, aimd, or synthetic_fixture"
                )
            if config.denoising.num_diffusion_timesteps < 2:
                raise ValueError(
                    "denoising.num_diffusion_timesteps must be at least 2"
                )
            if config.denoising.sigma_min <= 0:
                raise ValueError("denoising.sigma_min must be positive")
            if config.denoising.sigma_max <= config.denoising.sigma_min:
                raise ValueError(
                    "denoising.sigma_max must be greater than sigma_min"
                )
            if config.denoising.sigma_schedule != "log_linear":
                raise ValueError(
                    "orb-v2 denoising currently requires sigma_schedule=log_linear"
                )
            if (
                config.denoising.timestep_sampler
                != "batch_stratified_low_discrepancy"
            ):
                raise ValueError(
                    "orb-v2 denoising currently requires the batch-stratified "
                    "low-discrepancy timestep sampler"
                )
            if config.denoising.time_conditioning != "sinusoidal_timestep":
                raise ValueError(
                    "orb-v2 denoising currently requires sinusoidal_timestep "
                    "conditioning"
                )
            if config.denoising.time_embedding_max_period <= 1.0:
                raise ValueError(
                    "denoising.time_embedding_max_period must be greater than 1"
                )
            if config.denoising.time_conditioning_scale <= 0.0:
                raise ValueError(
                    "denoising.time_conditioning_scale must be positive"
                )
            if config.denoising.target != "denoising_displacement":
                raise ValueError(
                    "orb-v2 denoising requires target=denoising_displacement"
                )
            if config.denoising.remove_mean:
                raise ValueError(
                    "orb-v2 Gaussian corruption requires remove_mean=false"
                )
            if not config.denoising.recompute_neighbors:
                raise ValueError(
                    "orb-v2 coordinate corruption requires recompute_neighbors=true"
                )
            if config.denoising.loss_weighting != "inverse_sigma_squared":
                raise ValueError(
                    "orb-v2 denoising currently requires inverse_sigma_squared loss"
                )
            if config.denoising.timestep_loss_weighting != "uniform":
                raise ValueError(
                    "orb-v2 denoising currently uses the explicit project assumption "
                    "timestep_loss_weighting=uniform"
                )
    if config.data.fingerprint_mode not in {"metadata", "sha256"}:
        raise ValueError("data.fingerprint_mode must be 'metadata' or 'sha256'")
    if config.data.dataset_scope not in {
        "explicit-paths",
        "omat24-aimd",
        "omat24-local-full",
        "omat24-1m",
        "mptrj",
        "mptrj-salex-8to1",
    }:
        raise ValueError(
            "data.dataset_scope must be explicit-paths, omat24-aimd, omat24-1m, mptrj, "
            "or mptrj-salex-8to1"
        )
    if config.data.dataset_scope != "explicit-paths" and not config.data.manifest_path:
        raise ValueError(
            "data.manifest_path is required for a dataset manifest scope"
        )
    if not 0.0 <= config.data.validation_fraction < 1.0:
        raise ValueError("data.validation_fraction must be in [0, 1)")
    if config.data.max_structures_per_batch < 1:
        raise ValueError("data.max_structures_per_batch must be positive")
    if config.data.max_atoms_per_batch < 1:
        raise ValueError("data.max_atoms_per_batch must be positive")
    if config.data.max_edges_per_batch < 0:
        raise ValueError("data.max_edges_per_batch cannot be negative")
    if type(config.data.prefetch_factor) is not int or config.data.prefetch_factor < 1:
        raise ValueError("data.prefetch_factor must be a positive integer")
    if config.data.num_workers < 0:
        raise ValueError("data.num_workers cannot be negative")
    if config.data.train_sampling_mode not in {
        "shard_sequential",
        "global_permutation",
    }:
        raise ValueError(
            "data.train_sampling_mode must be shard_sequential or "
            "global_permutation"
        )
    if config.data.train_sample_limit < 0:
        raise ValueError("data.train_sample_limit cannot be negative")
    if config.data.validation_sample_limit < 0:
        raise ValueError("data.validation_sample_limit cannot be negative")
    for field_name in (
        "train_shard_limit",
        "validation_shard_limit",
        "train_samples_per_shard_limit",
        "validation_samples_per_shard_limit",
    ):
        if getattr(config.data, field_name) < 0:
            raise ValueError(f"data.{field_name} cannot be negative")
    if config.optimizer.name not in {"adam", "adamw"}:
        raise ValueError("optimizer.name must be 'adam' or 'adamw'")
    if config.optimizer.scheduler not in {
        "none",
        "one_cycle",
        "cosine",
        "warmup_cosine",
        "warmup_constant",
        "pet_warmup_cosine",
    }:
        raise ValueError(
            "optimizer.scheduler must be none, one_cycle, cosine, "
            "warmup_cosine, or warmup_constant"
        )
    if config.optimizer.learning_rate <= 0.0:
        raise ValueError("optimizer.learning_rate must be positive")
    if config.optimizer.weight_decay < 0.0:
        raise ValueError("optimizer.weight_decay cannot be negative")
    if not 0.0 <= config.optimizer.beta1 < 1.0:
        raise ValueError("optimizer.beta1 must be in [0, 1)")
    if not 0.0 <= config.optimizer.beta2 < 1.0:
        raise ValueError("optimizer.beta2 must be in [0, 1)")
    if config.optimizer.epsilon <= 0.0:
        raise ValueError("optimizer.epsilon must be positive")
    if config.optimizer.scheduler in {"warmup_cosine", "warmup_constant"}:
        if config.optimizer.max_learning_rate <= config.optimizer.learning_rate:
            raise ValueError(
                f"{config.optimizer.scheduler} requires "
                "optimizer.max_learning_rate above optimizer.learning_rate"
            )
    if config.optimizer.scheduler == "warmup_cosine":
        if not (
            0.0
            <= config.optimizer.min_learning_rate
            <= config.optimizer.learning_rate
        ):
            raise ValueError(
                "warmup_cosine requires optimizer.min_learning_rate in "
                "[0, optimizer.learning_rate]"
            )
    if not 0.0 < config.optimizer.warmup_fraction < 1.0:
        raise ValueError("optimizer.warmup_fraction must be in (0, 1)")
    if config.distributed.batch_balance_policy not in {
        "error",
        "drop",
        "pad",
        "rebalance",
    }:
        raise ValueError(
            "distributed.batch_balance_policy must be error, drop, pad, or rebalance"
        )
    if config.tracking.backend not in {"none", "wandb"}:
        raise ValueError("tracking.backend must be none or wandb")
    if config.tracking.mode not in {"online", "offline", "disabled"}:
        raise ValueError("tracking.mode must be online, offline, or disabled")
    if config.tracking.resume not in {"allow", "must", "never", "auto"}:
        raise ValueError("tracking.resume must be allow, must, never, or auto")
    if config.tracking.init_timeout_seconds < 1:
        raise ValueError("tracking.init_timeout_seconds must be positive")
    if config.tracking.backend == "wandb" and not config.tracking.project:
        raise ValueError("tracking.project is required for the wandb backend")
    if config.runtime.amp_dtype not in {"none", "float16", "bfloat16"}:
        raise ValueError("runtime.amp_dtype must be none, float16, or bfloat16")
    if config.runtime.epochs < 1:
        raise ValueError("runtime.epochs must be positive")
    if config.runtime.max_steps < 0:
        raise ValueError("runtime.max_steps cannot be negative")
    if config.model.zbl_volume_mode not in {"signed-legacy-v1", "absolute-v1"}:
        raise ValueError("unsupported ZBL volume mode")
    if config.data.augmentation_group not in {"so3", "o3"}:
        raise ValueError("augmentation_group must be so3 or o3")
    if config.data.require_full_train_batches and (config.distributed.batch_balance_policy != "drop" or config.data.train_sampling_mode != "global_permutation"):
        raise ValueError("full training batches require global permutation and drop balance policy")
    if config.data.augmentation_group == "o3" and (config.model.zbl_volume_mode != "absolute-v1" or config.denoising.enabled):
        raise ValueError("O(3) requires absolute ZBL volume and supervised training")
    if config.runtime.pet_loss_normalization not in {"rank-local-v1", "global-valid-v1"}:
        raise ValueError("unsupported PET loss normalization")
    if config.runtime.pet_loss_normalization == "global-valid-v1" and (config.model.loss_recipe != "pet_efs_v1" or config.runtime.balanced_batching or config.data.logical_batch_world_size):
        raise ValueError("global valid-label normalization requires native PET EFS updates")
    merge = config.runtime.pet_physical_merge_factor
    if type(merge) is not int or merge < 1:
        raise ValueError("pet_physical_merge_factor must be a positive integer")
    if merge != 1 and (config.model.loss_recipe != "pet_efs_v1" or config.runtime.balanced_batching or config.data.logical_batch_world_size or config.denoising.enabled):
        raise ValueError("PET physical merge requires fixed PET loss, native rank assignment, no balancing or denoising")
    if config.runtime.gradient_accumulation_steps < 1:
        raise ValueError("runtime.gradient_accumulation_steps must be positive")
    if config.runtime.initial_validation_step < 0:
        raise ValueError("runtime.initial_validation_step cannot be negative")
    if config.runtime.validation_every_steps < 0:
        raise ValueError("runtime.validation_every_steps cannot be negative")
    explicit_steps = config.runtime.explicit_validation_steps
    if not isinstance(explicit_steps, tuple) or any(
        isinstance(step, bool) or not isinstance(step, int) for step in explicit_steps
    ):
        raise ValueError(
            "runtime.explicit_validation_steps must be a tuple of integers"
        )
    if any(step < 1 for step in explicit_steps):
        raise ValueError(
            "runtime.explicit_validation_steps must contain positive steps"
        )
    if tuple(sorted(set(explicit_steps))) != explicit_steps:
        raise ValueError(
            "runtime.explicit_validation_steps must be strictly increasing"
        )
    if not isinstance(config.runtime.validate_final_step, bool):
        raise ValueError("runtime.validate_final_step must be a boolean")
    if not 0.0 <= config.runtime.ema_decay < 1.0:
        raise ValueError("runtime.ema_decay must be in [0, 1)")
    if config.runtime.log_every_steps < 1:
        raise ValueError("runtime.log_every_steps must be positive")
    if config.runtime.training_metric_window_steps < 0:
        raise ValueError("runtime.training_metric_window_steps cannot be negative")
    if config.runtime.validation_weights_source not in {"auto", "raw", "ema"}:
        raise ValueError("runtime.validation_weights_source must be auto, raw, or ema")
    if config.runtime.validation_weights_source == "ema" and config.runtime.ema_decay <= 0:
        raise ValueError("EMA validation requires runtime.ema_decay > 0")
    for name in (
        "log_instant_metrics",
        "log_gradient_percent_at_validation_steps",
        "log_raw_validation",
        "allow_observability_change_on_resume",
    ):
        if not isinstance(getattr(config.runtime, name), bool):
            raise ValueError(f"runtime.{name} must be a boolean")
