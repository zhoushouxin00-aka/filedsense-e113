"""Verify exact FieldSense inputs, optimizer-step losses, and training state."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
from struct import pack
import sys
import tomllib

import torch


STATE_SECTIONS = ("model", "optimizer", "ema_model", "ema_updates", "scheduler", "scaler")
PROVENANCE_FIELDS = (
    "data", "distributed", "initialization", "official_source", "precision",
    "project_source", "schedule", "stage",
)
AUDIT_SCHEMA = 1


def append_bytes(digest, data):
    digest.update(pack("!Q", len(data)))
    digest.update(data)


def hash_value(digest, value):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_quantized:
            raise ValueError(f"unsupported state tensor {value.layout}, quantized={value.is_quantized}")
        tensor = value.detach().resolve_conj().resolve_neg().cpu().contiguous()
        digest.update(b"T")
        hash_value(digest, str(tensor.dtype))
        hash_value(digest, tuple(tensor.shape))
        append_bytes(digest, memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
    elif isinstance(value, Mapping):
        digest.update(b"M")
        digest.update(pack("!Q", len(value)))
        if any(type(k) not in (str, int) for k in value):
            raise ValueError("state mappings require str or int keys")
        for key in sorted(value, key=lambda k: (type(k).__name__, k)):
            hash_value(digest, key)
            hash_value(digest, value[key])
    elif isinstance(value, (tuple, list)):
        digest.update(b"R" if isinstance(value, tuple) else b"L")
        digest.update(pack("!Q", len(value)))
        for item in value:
            hash_value(digest, item)
    elif value is None:
        digest.update(b"N")
    elif type(value) is bool:
        digest.update(b"B1" if value else b"B0")
    elif type(value) is int:
        digest.update(b"I")
        append_bytes(digest, str(value).encode("ascii"))
    elif type(value) is float:
        digest.update(b"F")
        digest.update(pack("!d", value))
    elif isinstance(value, str):
        digest.update(b"S")
        append_bytes(digest, value.encode("utf8"))
    else:
        raise ValueError(f"unsupported state value {type(value).__qualname__}")


def fingerprint(value):
    digest = sha256()
    hash_value(digest, value)
    return digest.hexdigest()


def state_fingerprints(state):
    if any(key not in state for key in STATE_SECTIONS):
        raise ValueError("incomplete training state. A full checkpoint or audit is required")
    if not isinstance(state["model"], Mapping) or not state["model"]:
        raise ValueError("missing raw model parameters")
    if not isinstance(state["optimizer"], Mapping) or not state["optimizer"].get("param_groups"):
        raise ValueError("missing optimizer state or parameter groups")
    ema = state["ema_model"]
    if (ema is not None and (not isinstance(ema, Mapping) or not ema)
            or type(state["ema_updates"]) is not int or state["ema_updates"] < 0
            or ema is None and state["ema_updates"] != 0):
        raise ValueError("invalid EMA model or update count")
    return {key: fingerprint(state[key]) for key in STATE_SECTIONS}


def losses_from_metrics(metrics):
    losses = {}
    for key, value in metrics.items():
        if key != "loss" and not key.endswith("_loss"):
            continue
        if isinstance(value, torch.Tensor):
            value = value.detach().item()
        if type(value) not in (float, int) or not isfinite(value):
            raise ValueError(f"invalid scalar loss {key}")
        losses[key] = float(value)
    if "loss" not in losses:
        raise ValueError("missing total loss")
    return losses


def parse_steps(text):
    try:
        start, end = map(int, text.split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected FIRST:LAST inclusive") from error
    if not 1 <= start <= end:
        raise argparse.ArgumentTypeError("require 1 <= FIRST <= LAST")
    return range(start, end + 1)


def parse_state_steps(text):
    try:
        result = [int(value) for value in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated positive step numbers") from error
    if not result or min(result) < 1 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("state steps must be positive and distinct")
    return frozenset(result)


def by_step(path, steps, *, require_complete=True):
    result = {}
    if not require_complete and not path.is_file():
        return result
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            step = row.get("step")
            if type(step) is not int or step < 1:
                raise ValueError(f"{path}:{line_number}: invalid optimizer step")
            if step in steps:
                if step in result:
                    raise ValueError(f"{path}:{line_number}: duplicate optimizer step {step}")
                result[step] = row
    if require_complete and (missing := set(steps) - result.keys()):
        raise ValueError(f"{path}: missing optimizer steps {', '.join(map(str, sorted(missing)[:12]))}")
    return result


def normalized_config(config):
    result = deepcopy(dict(config))
    result["runtime"].pop("output_dir", None)

    def normalize(value):
        if isinstance(value, Mapping):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        return value

    return normalize(result)


def profile(capture, phase, world):
    config = normalized_config(tomllib.loads((capture / "profile.toml").read_text()))
    payload = json.loads((capture / phase / "repro.json").read_text())
    provenance = payload["provenance"]
    precision = provenance["precision"]
    rank_states = precision["rank_verification"]["states"]
    if (precision.get("contract") != "strict-fp32-v1"
            or precision["rank_verification"]["world_size"] != world
            or sorted(state["rank"] for state in rank_states) != list(range(world))):
        raise ValueError(f"{capture}: missing verified strict FP32 for all {world} ranks")
    for state in rank_states:
        if (state["default_dtype"] != "torch.float32" or state["nvidia_tf32_override"] != "0"
                or any(state[key] for key in ("cuda_autocast_enabled", "cuda_matmul_allow_tf32", "cudnn_allow_tf32"))):
            raise ValueError(f"{capture}: strict FP32 state does not match on rank {state['rank']}")
    return config, {key: provenance[key] for key in PROVENANCE_FIELDS}


def consumed(row, config):
    waves = row["consumed"]
    count = config["runtime"]["gradient_accumulation_steps"]
    structures = config["data"]["max_structures_per_batch"]
    if len(waves) != count:
        raise ValueError(f"step {row['step']}: expected {count} accumulation microbatches")
    ids = [wave["system_ids"] for wave in waves]
    if any(not isinstance(wave, list) or len(wave) != structures or any(type(x) is not int for x in wave)
           for wave in ids):
        raise ValueError(f"step {row['step']}: invalid ordered microbatch membership")
    return input_fingerprints(ids)


def input_fingerprints(ordered_ids):
    return [{"structures": len(wave), "sha256": fingerprint(wave)} for wave in ordered_ids]


def valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(x in "0123456789abcdef" for x in value)


def validate_audit(row, rank, state_steps, config):
    if row.get("schema") != AUDIT_SCHEMA or row.get("rank") != rank:
        raise ValueError(f"step {row['step']}: invalid audit schema or rank {rank}")
    loss = losses_from_metrics(row["losses"])
    if row["losses"].keys() != loss.keys():
        raise ValueError(f"step {row['step']}: non-loss values in audit loss record")
    inputs = row.get("inputs")
    if inputs is not None and (not isinstance(inputs, list)
                               or len(inputs) != config["runtime"]["gradient_accumulation_steps"]
                               or any(not isinstance(v, dict) or set(v) != {"structures", "sha256"}
                                      or v["structures"] != config["data"]["max_structures_per_batch"]
                                      or not valid_digest(v["sha256"]) for v in inputs)):
        raise ValueError(f"step {row['step']}: invalid input fingerprints on rank {rank}")
    state = row.get("state")
    expected_state = rank == 0 and row["step"] in state_steps
    if expected_state and (not isinstance(state, dict) or set(state) != set(STATE_SECTIONS)
                           or any(not valid_digest(v) for v in state.values())):
        raise ValueError(f"step {row['step']}: missing or invalid rank 0 state fingerprints")
    return loss, state, inputs


def load_checkpoint(path):
    # The native rank RNG metadata includes NumPy's uint32 generator state.
    # Permit its concrete data types without falling back to arbitrary pickle.
    import numpy as np

    core = getattr(np, "_core", None) or np.core
    allowed = [np.ndarray, np.dtype, type(np.dtype("uint32")), torch.torch_version.TorchVersion]
    reconstruct = core.multiarray._reconstruct
    allowed += [(reconstruct, "numpy.core.multiarray._reconstruct"),
                (reconstruct, "numpy._core.multiarray._reconstruct")]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def checkpoint_fingerprints(directory, step, config):
    path = directory / f"step-{step:08d}.pt"
    state = load_checkpoint(path)
    if not isinstance(state, Mapping) or state.get("evaluation_only"):
        raise ValueError(f"{path}: expected a full training checkpoint")
    if state.get("schema_version") not in (1, 2) or state["trainer_state"]["global_step"] != step:
        raise ValueError(f"{path}: incompatible checkpoint schema or step")
    saved_config = normalized_config(state["config"])

    def matches_saved(saved, expected):
        if isinstance(saved, Mapping):
            return isinstance(expected, Mapping) and all(k in expected and matches_saved(v, expected[k])
                                                         for k, v in saved.items())
        return fingerprint(saved) == fingerprint(expected)

    # Native checkpoints store a projection of the TOML (e.g. older saves omit
    # several default fields). Check every stored field against the complete
    # profile and compare the saved projections between arms explicitly.
    saved_runtime, saved_data = saved_config["runtime"], saved_config["data"]
    if ("gradient_accumulation_steps" not in saved_runtime or "max_structures_per_batch" not in saved_data
            or not matches_saved(saved_config, config)):
        raise ValueError(f"{path}: checkpoint config differs from capture profile")
    identity = {"config": saved_config, "data": state["data_fingerprint"],
                "pair_repulsion": state.get("pair_repulsion")}
    return path, fingerprint(identity), state_fingerprints(state)


def compare(args):
    if not args.checkpoint_only and not args.state_steps <= set(args.steps):
        raise ValueError("state steps must lie in the requested input and loss interval")
    if args.baseline.resolve() == args.candidate.resolve():
        raise ValueError("baseline and candidate must be distinct capture directories")
    captures = args.baseline, args.candidate
    config_a, prov_a = profile(captures[0], args.phase, args.world)
    config_b, prov_b = profile(captures[1], args.phase, args.world)
    if fingerprint(config_a) != fingerprint(config_b):
        raise ValueError("training profiles differ beyond runtime.output_dir")
    if mismatch := [key for key in PROVENANCE_FIELDS if fingerprint(prov_a[key]) != fingerprint(prov_b[key])]:
        raise ValueError(f"training provenance differs: {', '.join(mismatch)}")
    audit_dirs = args.baseline_audit or captures[0] / "audit", args.candidate_audit or captures[1] / "audit"
    state_changes = {step: {} for step in args.state_steps}
    sample_matches = loss_matches = audit_only_input_matches = 0
    mismatch_count = 0
    differences = []

    def record(**entry):
        nonlocal mismatch_count
        mismatch_count += 1
        if len(differences) < 40:
            differences.append(entry)

    for rank in range(args.world):
        sample_rows = [by_step(cap / f"steps-rank-{rank}.jsonl", args.steps, require_complete=args.checkpoint_only)
                       for cap in captures]
        audit_rows = [by_step(p / f"audit-rank-{rank}.jsonl", args.steps) for p in audit_dirs] if not args.checkpoint_only else None
        for step in args.steps:
            lab = [validate_audit(table[step], rank, args.state_steps, config_a) for table in audit_rows] if audit_rows else None
            current_inputs = []
            audit_only = False
            for index, rows in enumerate(sample_rows):
                timing_inputs = consumed(rows[step], config_a) if step in rows else None
                audit_inputs = lab[index][2] if lab is not None else None
                if timing_inputs is None and audit_inputs is None:
                    raise ValueError(f"{captures[index]}: missing ordered input evidence at rank {rank}, step {step}")
                if timing_inputs is None:
                    audit_only = True
                if timing_inputs is not None and audit_inputs is not None and timing_inputs != audit_inputs:
                    record(kind="audit_telemetry_input_disagreement", side=index, rank=rank, step=step)
                current_inputs.append(timing_inputs or audit_inputs)
            a, b = current_inputs
            for wave, (x, y) in enumerate(zip(a, b, strict=True), 1):
                if x == y:
                    sample_matches += 1
                    audit_only_input_matches += audit_only
                else:
                    record(kind="ordered_samples", rank=rank, step=step, microbatch=wave)
            if lab is None:
                continue
            (loss_a, state_a, _), (loss_b, state_b, _) = lab
            mismatched_losses = [k for k in sorted(loss_a.keys() | loss_b.keys())
                                 if k not in loss_a or k not in loss_b or fingerprint(loss_a[k]) != fingerprint(loss_b[k])]
            if mismatched_losses:
                for key in mismatched_losses:
                    record(kind="loss", step=step, rank=rank, key=key, baseline=loss_a.get(key), candidate=loss_b.get(key))
            else:
                loss_matches += 1
            if rank == 0 and step in args.state_steps:
                state_changes[step]["audit"] = [k for k in STATE_SECTIONS if state_a[k] != state_b[k]]
                for key in state_changes[step]["audit"]:
                    record(kind="audit_state", rank=rank, step=step, section=key)
    checkpoint_paths = {}
    if args.checkpoints or args.checkpoint_only:
        checkpoint_dirs = (args.baseline_checkpoint_dir or captures[0] / args.phase / "checkpoints",
                           args.candidate_checkpoint_dir or captures[1] / args.phase / "checkpoints")
        for step in sorted(args.state_steps):
            (a, identity_a, digest_a), (b, identity_b, digest_b) = [checkpoint_fingerprints(d, step, config_a) for d in checkpoint_dirs]
            checkpoint_paths[step] = {"baseline": str(a), "candidate": str(b)}
            if identity_a != identity_b:
                record(kind="checkpoint_identity", step=step)
            state_changes[step]["checkpoint"] = [k for k in STATE_SECTIONS if digest_a[k] != digest_b[k]]
            for key in state_changes[step]["checkpoint"]:
                record(kind="checkpoint_state", step=step, section=key)
            if not args.checkpoint_only:
                for directory, fingerprints in zip(audit_dirs, (digest_a, digest_b), strict=True):
                    row = by_step(directory / "audit-rank-0.jsonl", {step})[step]
                    for key in STATE_SECTIONS:
                        if fingerprints[key] != row["state"][key]:
                            record(kind="checkpoint_audit_disagreement", step=step, section=key, audit_dir=str(directory))
    return {
        "status": "different" if mismatch_count else ("checkpoint_equal" if args.checkpoint_only else "equivalent_on_audited_steps"),
        "phase": args.phase, "world": args.world, "first_step": args.steps.start, "last_step": args.steps.stop - 1,
        "baseline": str(captures[0].resolve()), "candidate": str(captures[1].resolve()),
        "ordered_rank_microbatches_matched": sample_matches,
        "ordered_rank_microbatches_expected": len(args.steps) * args.world * config_a["runtime"]["gradient_accumulation_steps"],
        "ordered_rank_microbatches_matched_with_audit_input_on_at_least_one_side": audit_only_input_matches,
        "rank_step_losses_matched": loss_matches,
        "rank_step_losses_expected": 0 if args.checkpoint_only else len(args.steps) * args.world,
        "state_rank": 0, "state_sections_checked": list(STATE_SECTIONS), "state_mismatches_by_step": state_changes,
        "checkpoint_paths": checkpoint_paths, "mismatch_count": mismatch_count, "first_mismatches": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--phase", choices=("nc", "c"), required=True)
    parser.add_argument("--world", type=int, default=8)
    parser.add_argument("--steps", type=parse_steps, required=True)
    parser.add_argument("--state-steps", type=parse_state_steps, required=True)
    parser.add_argument("--baseline-audit", type=Path)
    parser.add_argument("--candidate-audit", type=Path)
    parser.add_argument("--checkpoints", action="store_true", help="also compare full native checkpoint files")
    parser.add_argument("--checkpoint-only", action="store_true", help="check inputs and saved state without per-step loss evidence")
    parser.add_argument("--baseline-checkpoint-dir", type=Path)
    parser.add_argument("--candidate-checkpoint-dir", type=Path)
    args = parser.parse_args()
    if args.world < 1:
        parser.error("--world must be positive")
    try:
        result = compare(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, UnpicklingError) as error:
        print(json.dumps({"status": "invalid_evidence", "reason": str(error)}))
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["mismatch_count"] != 0)


if __name__ == "__main__":
    sys.exit(main())
