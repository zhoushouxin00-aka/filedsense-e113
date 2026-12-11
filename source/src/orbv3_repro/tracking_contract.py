"""PET-recipe display contract; physical units and primary EMA validation only."""
import math
import numbers


def standard_payload(event, step, values, *, conservative):
    if event not in {"train", "validation"}:
        return {}
    split = "val" if event == "validation" else "train"
    source = "ema/" if event == "validation" and any(k.startswith("ema/") for k in values) else ""
    if event == "validation" and values.get(source + "weights_source_ema") != 1:
        raise ValueError("PET val contract requires confirmed EMA weights")
    payload = {f"{split}/step": step}
    if "epoch" in values:
        payload[f"{split}/epoch"] = values["epoch"]
    force = "forces" if conservative else "non_conservative_forces_per_atom"
    stress = "virial_per_atom" if conservative else "non_conservative_stress"
    names = {"loss": "loss", "primary_energy_mae": "energy_per_atom_mae",
             "primary_force_mae": force + "_mae", "primary_stress_mae": stress + "_mae"}
    for key, target in names.items():
        value = values.get(source + key)
        if isinstance(value, numbers.Real) and math.isfinite(value):
            payload[f"{split}/{target}"] = value
    # Squared errors are globally reduced before sqrt, never averaged RMSEs.
    for key, target in (("primary_energy_mse", "energy_per_atom_rmse"),
                        ("primary_force_mse", force + "_rmse"),
                        ("primary_stress_mse", stress + "_rmse")):
        value = values.get(source + key)
        if isinstance(value, numbers.Real) and math.isfinite(value) and value >= 0:
            payload[f"{split}/{target}"] = math.sqrt(value)
    physical = ("rotational_grad_norm", "non_conservative_forces_per_atom_mae", "non_conservative_forces_per_atom_mse",
                "non_conservative_stress_mae", "non_conservative_stress_mse", "stress_mae", "stress_mse")
    for key in physical:
        if key.startswith('stress_') and not conservative:
            continue
        value = values.get(source + key)
        if isinstance(value, numbers.Real) and math.isfinite(value):
            target = key.replace("_mse", "_rmse")
            payload[f"{split}/{target}"] = math.sqrt(max(0, value)) if key.endswith("_mse") else value
    for name in ("forces", "non_conservative_forces"):
        for suffix in ("mae_x", "mae_y", "mae_z", "cosine_similarity"):
            key = f"{name}_{suffix}"
            value = values.get(source + key)
            if isinstance(value, numbers.Real) and math.isfinite(value):
                payload[f"{split}/{key}"] = value
    if event == "train":
        for key, target in (("learning_rate", "lr"), ("gradient_norm_before_clip", "grad_norm"),
                            ("clip_fraction", "clip_fraction"),
                            ("steps_per_second", "steps_per_second"),
                            ("structures_per_second", "structures_per_second")):
            value = values.get(key)
            if isinstance(value, numbers.Real) and math.isfinite(value):
                payload[f"train/{target}"] = value
        # Legacy ORB stores a window maximum, not a rate. Only max=0 determines
        # the fraction exactly; max=1 cannot be converted without step records.
        if "train/clip_fraction" not in payload and values.get("gradient_clip_triggered") == 0:
            payload["train/clip_fraction"] = 0
    # Match the existing runtime panels, without emitting native duplicate groups.
    aliases = {"structures_per_second": f"perf/{split}/structures_per_second",
               "atoms_per_second": f"perf/{split}/atoms_per_second"}
    if event == "train":
        aliases["max_memory_allocated_bytes"] = "memory/peak_allocated_bytes"
        aliases["max_memory_reserved_bytes"] = "memory/peak_reserved_bytes"
        aliases["steps_per_second"] = "perf/train/optimizer_steps_per_second"
    for key, target in aliases.items():
        value = values.get(key)
        if isinstance(value, numbers.Real) and math.isfinite(value):
            payload[target] = value
    return payload
