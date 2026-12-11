"""Canonical supervised-loss mapping and observability for ORB regressors."""

from __future__ import annotations
from contextvars import ContextVar
LOGICAL_FORCE_GROUP_SIZE = ContextVar("logical_force_group_size", default=0)


import math
from typing import Any

import torch

from orb_models.forcefield import base
from orb_models.forcefield import segment_ops
from orb_models.forcefield.forcefield_utils import remove_fixed_atoms

from orbv3_repro.training.metric_reduction import metric_count_key


EQUIGRAD_OFF = "off"
EQUIGRAD_OFFICIAL_RAW = "official_raw"
EQUIGRAD_NORMALIZED = "normalized_per_atom_energy"
_GENERATOR_FROBENIUS_TO_COMPONENT_RMS = math.sqrt(6.0)


def install_equigrad_loss_contract(
    model: torch.nn.Module,
    *,
    mode: str,
    weight: float,
) -> None:
    """Install a state-dict-neutral EquiGrad objective contract.

    ``official_raw`` preserves ORB 0.5.4 exactly. The normalized route divides
    each structure's generator-gradient Frobenius norm by ``sqrt(6) * N *
    sigma_E``. ``sqrt(6)`` converts the antisymmetric 3x3 representation to
    RMS over the three independent infinitesimal rotation components.
    """
    if mode not in {EQUIGRAD_OFF, EQUIGRAD_OFFICIAL_RAW, EQUIGRAD_NORMALIZED}:
        raise ValueError(f"unsupported EquiGrad mode: {mode}")
    if mode == EQUIGRAD_OFF:
        if weight != 0.0:
            raise ValueError("EquiGrad-off requires zero weight")
        model._orbv3_equigrad_mode = mode
        model._orbv3_equigrad_weight = 0.0
        model._orbv3_equigrad_record = {
            "mode": mode,
            "weight": 0.0,
        }
        return

    rotation_name = getattr(model, "grad_rotation_name", None)
    if not isinstance(rotation_name, str):
        raise TypeError("EquiGrad requires an ORB conservative regressor")
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError("active EquiGrad requires a positive finite weight")
    weights = getattr(model, "loss_weights", None)
    if not isinstance(weights, dict):
        raise TypeError("EquiGrad requires model.loss_weights")
    weights[rotation_name] = float(weight)
    model._orbv3_equigrad_mode = mode
    model._orbv3_equigrad_weight = float(weight)
    model._orbv3_equigrad_record = {
        "mode": mode,
        "weight": float(weight),
        "official_raw_definition": "mean(||dE/dG||_F)",
        "normalized_definition": "mean(||dE/dG||_F/(sqrt(6)*N*sigma_E))",
        "energy_scale": "heads.energy.normalizer.running_std_per_atom",
        "atom_count_normalized": True,
        "rotation_component_count": 3,
        "state_dict_neutral": True,
    }


def _energy_std_per_atom(model: torch.nn.Module, reference: torch.Tensor) -> torch.Tensor:
    heads = getattr(model, "heads", None)
    energy_name = str(getattr(model, "energy_name", "energy"))
    if not isinstance(heads, torch.nn.ModuleDict) or energy_name not in heads:
        raise TypeError("normalized EquiGrad requires an ORB energy head")
    normalizer = getattr(heads[energy_name], "normalizer", None)
    batch_norm = getattr(normalizer, "bn", None)
    running_var = getattr(batch_norm, "running_var", None)
    if not isinstance(running_var, torch.Tensor) or running_var.numel() != 1:
        raise TypeError("normalized EquiGrad requires one energy running variance")
    sigma = torch.sqrt(running_var.detach()).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    if not bool(torch.isfinite(sigma).all()) or bool(sigma <= 1.0e-6):
        raise ValueError("normalized EquiGrad requires a finite nonzero energy std")
    return sigma.reshape(())


def _capture_loss_predictions(
    model: torch.nn.Module,
    batch: Any,
) -> tuple[base.ModelOutput, dict[str, Any] | None]:
    """Capture the single regressor forward already performed by ``model.loss``."""
    captured: list[dict[str, Any]] = []

    def capture(
        _module: torch.nn.Module,
        _args: tuple[Any, ...],
        forward_output: Any,
    ) -> None:
        if isinstance(forward_output, dict):
            captured.append(forward_output)

    handle = model.register_forward_hook(capture)
    try:
        output = model.loss(batch)
    finally:
        handle.remove()
    if len(captured) > 1:
        raise RuntimeError(
            "supervised loss expected at most one regressor forward, captured "
            f"{len(captured)}"
        )
    return output, captured[0] if captured else None


def _force_metric_inputs(
    model: torch.nn.Module,
    batch: Any,
    predictions: dict[str, Any] | None,
) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return the physical force tensors and graph sizes for metric logging."""
    if predictions is None:
        return None
    heads = getattr(model, "heads", None)
    if not isinstance(heads, torch.nn.ModuleDict):
        return None

    if hasattr(model, "grad_forces_name"):
        prediction_key = str(model.grad_forces_name)
        target_name = str(getattr(model, "forces_name", "forces"))
        metric_prefix = f"{getattr(model, 'grad_prefix', 'grad')}-{target_name}"
        raw_prediction = predictions.get(prediction_key)
    else:
        if "forces" not in heads:
            return None
        force_head = heads["forces"]
        target = getattr(force_head, "target", None)
        target_name = str(getattr(target, "fullname", "forces"))
        metric_prefix = target_name
        normalized_prediction = predictions.get("forces")
        raw_prediction = (
            force_head.denormalize(normalized_prediction, batch)
            if isinstance(normalized_prediction, torch.Tensor)
            and hasattr(force_head, "denormalize")
            else None
        )

    raw_target = getattr(batch, "node_targets", {}).get(target_name)
    n_node = getattr(batch, "n_node", None)
    if not all(
        isinstance(value, torch.Tensor)
        for value in (raw_prediction, raw_target, n_node)
    ):
        return None
    raw_prediction, raw_target, n_node = remove_fixed_atoms(
        raw_prediction,
        raw_target,
        n_node,
        getattr(batch, "fix_atoms", None),
        bool(model.training),
    )
    return metric_prefix, raw_prediction, raw_target, n_node


def _add_force_bucket_metrics(
    prefix: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    n_node: torch.Tensor,
) -> dict[str, Any]:
    """Return exact structure- and component-averaged force bucket metrics."""
    magnitudes = torch.linalg.vector_norm(target, dim=-1)
    component_errors = torch.abs(prediction - target)
    atom_errors = component_errors.mean(dim=-1)
    edges = (-float("inf"), 0.1, 1.0, float("inf"))
    metrics: dict[str, Any] = {}
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (magnitudes >= lower) & (magnitudes < upper)
        per_structure_count = segment_ops.aggregate_nodes(
            mask.to(torch.int64), n_node, reduction="sum"
        )
        nonempty = per_structure_count > 0
        per_structure_sum = segment_ops.aggregate_nodes(
            torch.where(mask, atom_errors, torch.zeros_like(atom_errors)),
            n_node,
            reduction="sum",
        )
        structure_values = (
            per_structure_sum[nonempty]
            / per_structure_count[nonempty].to(per_structure_sum.dtype)
        )
        name = f"bucket_{lower:.2f}-{upper:.2f}"
        structure_key = f"{prefix}_mae_structure_avg_raw_{name}"
        component_key = f"{prefix}_mae_component_avg_raw_{name}"
        metrics[structure_key] = structure_values.mean()
        metrics[component_key] = component_errors[mask].mean()
        metrics[metric_count_key(structure_key)] = nonempty.sum()
        metrics[metric_count_key(component_key)] = mask.sum() * prediction.shape[-1]
    return metrics


def _add_force_mae_metrics(
    model: torch.nn.Module,
    batch: Any,
    predictions: dict[str, Any] | None,
    metrics: dict[str, Any],
) -> None:
    """Keep ORB structure MAE and add the flat EqV3 force-component MAE."""
    inputs = _force_metric_inputs(model, batch, predictions)
    if inputs is None:
        return
    prefix, raw_prediction, raw_target, n_node = inputs
    official_key = f"{prefix}_mae_raw"
    if official_key not in metrics:
        return

    structure_key = f"{prefix}_mae_structure_avg_raw"
    component_key = f"{prefix}_mae_component_avg_raw"
    metrics[structure_key] = metrics[official_key]
    metrics[component_key] = torch.abs(raw_prediction - raw_target).mean()

    structure_count = (n_node > 0).sum()
    component_count = torch.tensor(
        raw_prediction.numel(),
        dtype=torch.int64,
        device=raw_prediction.device,
    )
    for key in (
        official_key,
        structure_key,
        f"{prefix}_mse_raw",
        f"{prefix}_wt_0.03",
    ):
        if key in metrics:
            metrics[metric_count_key(key)] = structure_count
    metrics[metric_count_key(component_key)] = component_count
    cosine_key = f"{prefix}_cosine_sim"
    if cosine_key in metrics:
        metrics[metric_count_key(cosine_key)] = n_node.sum()

    metrics.update(
        _add_force_bucket_metrics(
            prefix,
            raw_prediction,
            raw_target,
            n_node,
        )
    )


def _add_structure_metric_counts(
    batch: Any,
    metrics: dict[str, Any],
) -> None:
    """Attach exact denominators for graph-level physical diagnostics."""
    n_node = getattr(batch, "n_node", None)
    if not isinstance(n_node, torch.Tensor):
        return
    structure_count = torch.tensor(
        len(n_node), dtype=torch.int64, device=n_node.device
    )
    for key in tuple(metrics):
        if key.startswith("__metric_count__/"):
            continue
        is_energy = key in {
            "energy_mae_raw",
            "energy_mse_raw",
            "energy_reference_mae",
            "energy_mae_per_atom_raw",
        }
        is_stress = "stress" in key and any(
            token in key for token in ("_mae_raw", "_mse_raw")
        )
        is_equigrad = key in {
            "equigrad_official_raw",
            "equigrad_normalized_per_atom_energy",
            "equigrad_normalization_valid",
            "equigrad_atom_count_mean",
            "equigrad_loss_raw",
            "equigrad_loss_weighted",
            "equigrad_loss",
        }
        if is_energy or is_stress or is_equigrad:
            metrics.setdefault(metric_count_key(key), structure_count)

    valid_atoms = metrics.get("confidence_valid_atoms")
    ignored_atoms = metrics.get("confidence_ignored_atoms")
    if isinstance(valid_atoms, torch.Tensor) and isinstance(
        ignored_atoms, torch.Tensor
    ):
        total_atoms = valid_atoms + ignored_atoms
        confidence_loss_count = torch.clamp(valid_atoms, min=1)
        for key in ("confidence_loss_raw", "confidence_loss"):
            if key in metrics:
                metrics[metric_count_key(key)] = confidence_loss_count
        for key in ("confidence_accuracy", "confidence_ignored_fraction"):
            if key in metrics:
                metrics[metric_count_key(key)] = total_atoms


def _add_unpenalized_rotation_metrics(
    model: torch.nn.Module,
    batch: Any,
    predictions: dict[str, Any] | None,
    metrics: dict[str, Any],
) -> None:
    """Observe conservative rotation residuals without adding an objective.

    Reuse the existing conservative forward; detach before any reductions so
    an off objective acquires neither a gradient term nor an extra graph.
    Direct models without this derivative have no measurement, not zero error.
    """
    rotation_name = getattr(model, "grad_rotation_name", None)
    if not isinstance(rotation_name, str) or predictions is None:
        return
    rotational_grad = predictions.get(rotation_name)
    if not isinstance(rotational_grad, torch.Tensor):
        return
    n_node = getattr(batch, "n_node", None)
    if not isinstance(n_node, torch.Tensor):
        return
    with torch.no_grad():
        rotation = rotational_grad.detach()
        if rotation.ndim != 3 or rotation.shape[-2:] != (3, 3):
            raise ValueError("rotational_grad must have shape (batch, 3, 3)")
        counts = n_node.detach().to(device=rotation.device, dtype=rotation.dtype)
        counts = counts.reshape(-1)
        if counts.numel() != rotation.shape[0] or bool(torch.any(counts <= 0)):
            raise ValueError("rotation diagnostics require positive atom counts")
        norms = torch.linalg.norm(rotation, dim=(1, 2))
        official_raw = norms.mean()
        metrics["equigrad_official_raw"] = official_raw
        metrics["equigrad_atom_count_mean"] = counts.mean()
        try:
            sigma = _energy_std_per_atom(model, official_raw)
        except (TypeError, ValueError):
            # Observation-only mode must not introduce a new training failure
            # for an unavailable/degenerate normalizer, or fabricate a zero.
            metrics["equigrad_normalization_valid"] = official_raw.new_zeros(())
            return
        metrics["equigrad_normalization_valid"] = official_raw.new_ones(())
        metrics["equigrad_energy_std_per_atom"] = sigma
        metrics["equigrad_normalized_per_atom_energy"] = (
            norms / (_GENERATOR_FROBENIUS_TO_COMPONENT_RMS * counts * sigma)
        ).mean()


def supervised_model_loss(
    model: torch.nn.Module,
    batch: Any,
) -> base.ModelOutput:
    """Evaluate the selected EquiGrad route while preserving official inference."""
    if getattr(model, '_loss_recipe', 'native') == 'pet_efs_v1':
        from .pet_recipe import loss
        return loss(model,batch)
    mode = str(getattr(model, "_orbv3_equigrad_mode", EQUIGRAD_OFF))
    output, predictions = _capture_loss_predictions(model, batch)
    _add_force_mae_metrics(model, batch, predictions, output.log)
    if mode == EQUIGRAD_OFF:
        _add_unpenalized_rotation_metrics(model, batch, predictions, output.log)
        _add_structure_metric_counts(batch, output.log)
        return output

    rotation_name = str(getattr(model, "grad_rotation_name"))
    if predictions is None or rotation_name not in predictions:
        raise RuntimeError("conservative forward did not expose rotational_grad")
    rotational_grad = predictions[rotation_name]
    if not isinstance(rotational_grad, torch.Tensor):
        raise TypeError("rotational_grad must be a tensor")
    if rotational_grad.ndim != 3 or rotational_grad.shape[-2:] != (3, 3):
        raise ValueError(
            "rotational_grad must have shape (batch, 3, 3), found "
            f"{tuple(rotational_grad.shape)}"
        )
    atom_counts = batch.n_node.to(
        device=rotational_grad.device,
        dtype=rotational_grad.dtype,
    ).reshape(-1)
    if atom_counts.shape[0] != rotational_grad.shape[0] or bool(
        torch.any(atom_counts <= 0)
    ):
        raise ValueError("EquiGrad requires one positive atom count per structure")

    official_per_structure = torch.linalg.norm(rotational_grad, dim=(1, 2))
    official_raw = official_per_structure.mean()
    energy_std = _energy_std_per_atom(model, official_raw)
    normalized_per_structure = official_per_structure / (
        _GENERATOR_FROBENIUS_TO_COMPONENT_RMS * atom_counts * energy_std
    )
    normalized_raw = normalized_per_structure.mean()

    metrics = dict(output.log)
    official_weighted = metrics.get("equigrad_loss")
    if not isinstance(official_weighted, torch.Tensor):
        raise RuntimeError("ORB loss did not return its weighted EquiGrad term")
    weight = float(getattr(model, "_orbv3_equigrad_weight"))
    if mode == EQUIGRAD_OFFICIAL_RAW:
        active_raw = official_raw
        active_weighted = official_weighted
        total_loss = output.loss
    elif mode == EQUIGRAD_NORMALIZED:
        active_raw = normalized_raw
        active_weighted = normalized_raw * weight
        total_loss = output.loss - official_weighted + active_weighted
    else:
        raise ValueError(f"unsupported installed EquiGrad mode: {mode}")

    metrics.update(
        {
            "equigrad_official_raw": official_raw,
            "equigrad_normalized_per_atom_energy": normalized_raw,
            "equigrad_energy_std_per_atom": energy_std,
            "equigrad_atom_count_mean": atom_counts.mean(),
            "equigrad_loss_raw": active_raw,
            "equigrad_loss_weighted": active_weighted,
            "equigrad_loss": active_weighted,
            "loss": total_loss,
        }
    )
    _add_structure_metric_counts(batch, metrics)
    return base.ModelOutput(loss=total_loss, log=metrics)


def install_raw_supervised_head_loss_metrics(model: torch.nn.Module) -> None:
    """Add unweighted loss and physical-unit energy observability metrics.

    ORB 0.5.4 overwrites ``<head>_loss`` with the weighted contribution in the
    direct regressor.  Keeping a separate raw value makes zero task weights
    observable without division by zero and does not change the state dict.
    The energy head also logs total-energy absolute error divided by each
    structure's atom count before averaging across structures.
    """
    heads = getattr(model, "heads", None)
    if not isinstance(heads, torch.nn.ModuleDict):
        return
    for name in ("energy", "forces", "stress"):
        if name not in heads:
            continue
        head = heads[name]
        if bool(getattr(head, "_orbv3_raw_loss_metric_installed", False)):
            continue
        original_loss = head.loss

        def loss_with_raw_metric(
            *args: Any,
            _name: str = name,
            _head: torch.nn.Module = head,
            _original_loss: Any = original_loss,
            **kwargs: Any,
        ) -> base.ModelOutput:
            output = _original_loss(*args, **kwargs)
            group_size = LOGICAL_FORCE_GROUP_SIZE.get()
            if _name == "forces" and group_size and _head.training:
                # Forward/target normalization ran once on the entire physical
                # batch. Recompute only the reduction, retaining equal means of
                # the original logical batches (including unequal atom counts).
                from orb_models.forcefield.loss import _conditional_huber_force_loss
                pred = args[0] if args else kwargs["pred"]
                batch = args[1] if len(args) > 1 else kwargs["batch"]
                if batch.fix_atoms is not None and bool(batch.fix_atoms.any()):
                    raise ValueError("logical batching does not support fixed atoms")
                if not _head.loss_type.startswith("condhuber_"):
                    raise ValueError("logical batching requires direct conditional Huber force loss")
                if len(batch.n_node) % group_size:
                    raise ValueError("incomplete logical force group")
                raw = batch.node_targets[_head.target.fullname]
                normalized = _head.normalizer(raw.squeeze(-1), online=False)
                counts = batch.n_node.reshape(-1, group_size).sum(dim=1).tolist()
                delta = float(_head.loss_type.split("_")[1])
                terms = [_conditional_huber_force_loss(a, b, delta)
                         for a, b in zip(pred.squeeze(-1).split(counts), normalized.split(counts), strict=True)]
                loss = torch.stack(terms).mean()
                output = base.ModelOutput(loss=loss, log={**output.log, "forces_loss": loss})

            output.log[f"{_name}_loss_raw"] = output.loss
            if _name == "energy" and hasattr(_head, "denormalize"):
                pred = args[0] if args else kwargs.get("pred")
                batch = args[1] if len(args) > 1 else kwargs.get("batch")
                alternative_target = (
                    args[2]
                    if len(args) > 2
                    else kwargs.get("alternative_target")
                )
                target = getattr(_head, "target", None)
                if pred is not None and batch is not None and target is not None:
                    raw_target = (
                        alternative_target
                        if alternative_target is not None
                        else batch.system_targets[target.fullname]
                    )
                    raw_pred = _head.denormalize(pred.reshape(-1), batch)
                    raw_pred = raw_pred.reshape(-1)
                    raw_target = raw_target.reshape(-1)
                    atom_counts = batch.n_node.to(
                        device=raw_pred.device, dtype=raw_pred.dtype
                    ).reshape(-1)
                    if not (
                        raw_pred.shape == raw_target.shape == atom_counts.shape
                    ):
                        raise ValueError(
                            "energy per-atom MAE expects one prediction, target, "
                            "and atom count per structure"
                        )
                    if bool(torch.any(atom_counts <= 0)):
                        raise ValueError(
                            "energy per-atom MAE requires positive atom counts"
                        )
                    output.log["energy_mae_per_atom_raw"] = (
                        torch.abs(raw_pred - raw_target) / atom_counts
                    ).mean()
            return output

        head.loss = loss_with_raw_metric  # type: ignore[method-assign]
        head._orbv3_raw_loss_metric_installed = True


def _divide_weighted(
    metrics: dict[str, Any], *, key: str, weight: float
) -> torch.Tensor:
    raw_key = f"{key}_raw"
    raw_value = metrics.get(raw_key)
    if raw_value is not None:
        if not isinstance(raw_value, torch.Tensor):
            raise TypeError(
                f"expected tensor metric {raw_key}, found {type(raw_value).__name__}"
            )
        return raw_value
    if weight == 0.0:
        raise ValueError(f"cannot recover raw {key} from a zero-weighted metric")
    value = metrics[key]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected tensor metric {key}, found {type(value).__name__}")
    return value / float(weight)


def add_canonical_supervised_loss_metrics(
    model: torch.nn.Module, output: base.ModelOutput
) -> base.ModelOutput:
    """Add raw/weighted E/F/S/confidence terms without changing optimization."""
    if getattr(model, "_loss_recipe", "native") == "pet_efs_v1":
        return output
    weights = getattr(model, "loss_weights", None)
    if not isinstance(weights, dict) or "energy" not in weights:
        return output
    metrics = output.log
    energy_weight = float(weights["energy"])
    conservative = hasattr(model, "grad_forces_name")
    if conservative:
        force_key = str(model.grad_forces_name)
        stress_key = str(model.grad_stress_name)
        forces_weight = float(weights[force_key])
        stress_weight = float(weights[stress_key])
        raw_forces = metrics[f"{model.grad_prefix}-forces_loss"]
        raw_stress = metrics[f"{model.grad_prefix}-stress_loss"]
    else:
        force_key = "forces"
        stress_key = "stress"
        forces_weight = float(weights[force_key])
        stress_weight = float(weights[stress_key])
        raw_forces = _divide_weighted(
            metrics, key="forces_loss", weight=forces_weight
        )
        raw_stress = _divide_weighted(
            metrics, key="stress_loss", weight=stress_weight
        )

    raw_energy = _divide_weighted(
        metrics, key="energy_loss", weight=energy_weight
    )
    raw_confidence = metrics.get("confidence_loss_raw")
    if not isinstance(raw_confidence, torch.Tensor):
        confidence_weight = float(weights.get("confidence", 1.0))
        raw_confidence = _divide_weighted(
            metrics, key="confidence_loss", weight=confidence_weight
        )
    confidence_weight = float(weights.get("confidence", 1.0))
    equigrad_weighted = metrics.get("equigrad_loss_weighted")
    if equigrad_weighted is None:
        equigrad_weighted = torch.zeros_like(output.loss)
    if not isinstance(equigrad_weighted, torch.Tensor):
        raise TypeError("expected tensor metric equigrad_loss_weighted")

    raw_terms = {
        "energy": raw_energy,
        "forces": raw_forces,
        "stress": raw_stress,
        "confidence": raw_confidence,
    }
    weighted_terms = {
        "energy": raw_energy * energy_weight,
        "forces": raw_forces * forces_weight,
        "stress": raw_stress * stress_weight,
        "confidence": raw_confidence * confidence_weight,
    }
    physics_loss = (
        weighted_terms["energy"]
        + weighted_terms["forces"]
        + weighted_terms["stress"]
    )
    reconstructed_total = (
        physics_loss + equigrad_weighted + weighted_terms["confidence"]
    )
    if not torch.allclose(
        reconstructed_total,
        output.loss,
        rtol=1.0e-6,
        atol=1.0e-7,
    ):
        raise RuntimeError(
            "canonical supervised loss terms do not reconstruct model total_loss"
        )
    for name, value in raw_terms.items():
        metrics[f"{name}_loss_raw"] = value
    for name, value in weighted_terms.items():
        metrics[f"{name}_loss_weighted"] = value
    metrics["physics_loss"] = physics_loss
    metrics["regularization_loss"] = equigrad_weighted
    # Keep the public regressor meaning of confidence_loss: its weighted
    # contribution to the optimization objective. The unweighted CE is exposed
    # separately as confidence_loss_raw.
    metrics["confidence_loss"] = weighted_terms["confidence"]
    metrics["total_loss"] = output.loss
    metrics["loss"] = output.loss
    return output


def supervised_loss_mapping_record(model: torch.nn.Module) -> dict[str, Any]:
    weights = getattr(model, "loss_weights", {})
    conservative = hasattr(model, "grad_forces_name")
    force_metric_prefix = (
        f"{getattr(model, 'grad_prefix', 'grad')}-forces"
        if conservative
        else "forces"
    )
    return {
        "architecture": "conservative" if conservative else "direct",
        "energy_model_key": "energy",
        "forces_model_key": (
            str(model.grad_forces_name) if conservative else "forces"
        ),
        "stress_model_key": (
            str(model.grad_stress_name) if conservative else "stress"
        ),
        "confidence_model_key": "confidence",
        "equigrad": dict(
            getattr(
                model,
                "_orbv3_equigrad_record",
                {"mode": EQUIGRAD_OFF, "weight": 0.0},
            )
        ),
        "weights": {str(key): float(value) for key, value in weights.items()},
        "logged_terms": {
            "raw": [
                "energy_loss_raw",
                "forces_loss_raw",
                "stress_loss_raw",
                "confidence_loss_raw",
            ],
            "weighted": [
                "energy_loss_weighted",
                "forces_loss_weighted",
                "stress_loss_weighted",
                "confidence_loss_weighted",
            ],
            "aggregates": [
                "physics_loss",
                "regularization_loss",
                "confidence_loss",
                "total_loss",
            ],
            "equigrad": [
                "equigrad_official_raw",
                "equigrad_normalized_per_atom_energy",
                "equigrad_loss_raw",
                "equigrad_loss_weighted",
            ],
            "physical_mae": [
                "energy_mae_raw",
                "energy_mae_per_atom_raw",
                f"{force_metric_prefix}_mae_structure_avg_raw",
                f"{force_metric_prefix}_mae_component_avg_raw",
            ],
        },
    }
