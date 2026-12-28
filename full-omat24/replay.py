"""Replay the checked-out E113 variant for one full OMat24 epoch per phase."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

from manifest import TRAIN_COUNT, VALIDATION_COUNT, build_manifest


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HARNESS = ROOT / "matrix20261202" / "harness"
PLANS = ROOT / "long-balance" / "plans"
WORLD = 8
PRESETS = {
    "nc": "typed-norm-parallel-buckets",
    "c": "layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm",
}
COLD_BUCKET_DISPATCH = "E113_BUCKET_COLD_DISPATCH_TRIAL"
TRIAL_FLAGS = {
    "nc-bucket-cold-dispatch": ("nc", COLD_BUCKET_DISPATCH),
    "nc-cached-bias": ("nc", "E113_NC_TRY_CACHED_BIAS"),
    "nc-shared-adjoint": ("nc", "E113_NC_TRY_SHARED_ADJOINT"),
    "nc-center-all-widths": ("nc", "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS"),
    "nc-joint-center-view": ("nc", "E113_NC_TRY_JOINT_CENTER_VIEW"),
    "nc-cache-physical-bias": ("nc", "E113_NC_TRY_PHYSICAL_BIAS_CACHE"),
    "nc-reverse-pair-strict": ("nc", "E113_NC_TRY_REVERSE_PAIR_EXACT"),
    "nc-reverse-pair-strict-fast-vjp": ("nc", "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP"),
    "nc-edge-residual-all-rows": ("nc", "E113_TRY_EDGE_RESIDUAL_ALL_ROWS"),
    "nc-center-1q-all-widths": ("nc", "E113_NC_TRY_FINAL_CENTER_1Q_ALL"),
    "nc-self-adjoint-ghost": ("nc", "E113_NC_TRY_SELF_ADJOINT_GHOST"),
    "nc-compact-ghost-norm": ("nc", "E113_NC_TRY_COMPACT_GHOST_NORM"),
    "nc-ghost-tile32": ("nc", "E113_NC_TRY_GHOST_TILE32"),
    "nc-live-output-all": ("nc", "E113_NC_TRY_LIVE_OUTPUT_ALL"),
    "nc-geometry-group": ("nc", "E113_NC_TRY_GEOMETRY_GROUP"),
    "nc-ffn-rms-residual": ("nc", "E113_NC_TRY_FFN_RMS_RESIDUAL"),
    "nc-rms-norm-columns": ("nc", "E113_NC_TRY_RMS_NORM_COLUMNS"),
    "nc-edge-gate-bias-exact": ("nc", "E113_NC_TRY_EDGE_GATE_BIAS_EXACT"),
    "nc-reverse-silu-bias": ("nc", "E113_NC_TRY_REVERSE_SILU_BIAS"),
    "nc-unpadded-attention": ("nc", "E113_NC_TRY_UNPADDED_ATTENTION"),
    "nc-fast-runtime-preset": ("nc", "E113_NC_FAST_RUNTIME_PRESET"),
    "c-bucket-cold-dispatch": ("c", COLD_BUCKET_DISPATCH),
    "c-w32-native-prefix": ("c", "E113_TRY_C_W32_NATIVE_PREFIX"),
    "c-w32-strict-bmm": ("c", "E113_TRY_C_W32_STRICT_BMM"),
    "c-softmax-general-rows": ("c", "E113_TRY_C_SOFTMAX_GENERAL_ROWS"),
    "c-softmax-tiled-rows": ("c", "E113_TRY_C_SOFTMAX_TILED_ROWS"),
    "c-wide-attention": ("c", "E113_TRY_C_WIDE_ATTENTION"),
    "c-packed-attention-all-widths": ("c", "E113_TRY_C_PACKED_ATTENTION_ALL_WIDTHS"),
    "c-runtime-width-pack": ("c", "E113_TRY_C_RUNTIME_WIDTH_PACK"),
    "c-fused-attention-score-bias": ("c", "E113_TRY_C_FUSED_ATTENTION_SCORE_BIAS"),
    "c-deep-reference-graph": ("c", "E113_TRY_C_DEEP_REFERENCE_GRAPH"),
    "c-deep-cached-output": ("c", "E113_TRY_C_DEEP_CACHED_OUTPUT"),
    "c-deep-cached-fused-vjp": ("c", "E113_TRY_C_DEEP_CACHED_FUSED_VJP"),
    "c-deep-tuned-forward": ("c", "E113_TRY_C_DEEP_TUNED_FORWARD"),
    "c-deep-packed-operands": ("c", "E113_TRY_C_DEEP_PACKED_OPERANDS"),
    "c-deep-score-vjp-token-major": ("c", "E113_TRY_C_DEEP_SCORE_VJP_TOKEN_MAJOR"),
    "c-rms-exact-terminal": ("c", "E113_TRY_C_RMS_EXACT_TERMINAL"),
    "c-rms-input-vjp": ("c", "E113_TRY_C_RMS_INPUT_VJP"),
    "c-reverse-affine-small-tail": ("c", "E113_TRY_C_REVERSE_AFFINE_SMALL_TAIL"),
    "c-edge-readout": ("c", "E113_TRY_C_EDGE_READOUT"),
    "c-final-edge-center": ("c", "E113_TRY_C_FINAL_EDGE_CENTER"),
    "c-fast-bucket-pack": ("c", "E113_TRY_C_FAST_BUCKET_PACK"),
    "c-cuda-attention-all": ("c", "E113_TRY_C_CUDA_ATTENTION_ALL"),
    "c-unpadded-attention": ("c", "E113_TRY_C_UNPADDED_ATTENTION"),
    "c-fast-runtime-preset": ("c", "E113_C_FAST_RUNTIME_PRESET"),
}
FAST_NC_PRESET = (
    "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts-"
    "worker-layout-fused-update-worker-topology-reverse-single-metric-nc-async-checks-gc-freeze"
)
FAST_C_PRESET = (
    "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts-"
    "worker-layout-fused-update-worker-topology-reverse-single-metric-nc-async-checks-"
    "exact-reverse-norm-batch-normalizer-readback-gc-freeze"
)
STABLE_700MS_C_TRIALS = (
    "c-bucket-cold-dispatch",
    "c-reverse-affine-small-tail",
    "c-rms-input-vjp",
    "c-rms-exact-terminal",
    "c-edge-readout",
    "c-final-edge-center",
    "c-fast-bucket-pack",
    "c-cuda-attention-all",
    "c-fast-runtime-preset",
)
STABLE_1P5X_NC_TRIALS = (
    "nc-bucket-cold-dispatch",
    "nc-center-all-widths",
    "nc-center-1q-all-widths",
    "nc-cache-physical-bias",
    "nc-reverse-pair-strict-fast-vjp",
    "nc-edge-residual-all-rows",
    "nc-self-adjoint-ghost",
    "nc-compact-ghost-norm",
    "nc-ghost-tile32",
    "nc-live-output-all",
    "nc-geometry-group",
    "nc-ffn-rms-residual",
    "nc-rms-norm-columns",
    "nc-edge-gate-bias-exact",
    "nc-reverse-silu-bias",
    "nc-fast-runtime-preset",
)
UNPADDED_NC_TRIALS = (*STABLE_1P5X_NC_TRIALS, "nc-unpadded-attention")
UNPADDED_C_TRIALS = (*STABLE_700MS_C_TRIALS, "c-unpadded-attention")
MEGAKERNEL2_MODES = ("none", "tier1", "tier2", "tier2_bf16", "flashffn")

sys.path[:0] = [str(HARNESS), str(PLANS)]
from full_epoch import validate_pilot_window, wave_layout
from t16_t17_layout import read_layout
from train_precision import load_handoff, stage_frozen_source
from train_worker import worker_environment


def config_for_phase(phase, output, manifest_path, parent=None):
    with (ROOT / "configs" / f"{phase}.toml").open("rb") as handle:
        config = tomllib.load(handle)
    with (HERE / "one-epoch.toml").open("rb") as handle:
        for table, overrides in tomllib.load(handle).items():
            config[table].update(overrides)
    config["data"]["manifest_path"] = str(manifest_path)
    config["runtime"]["output_dir"] = str(output)
    if phase == "c":
        config["optimizer"]["learning_rate"] = 0.0001
    if parent is not None:
        config["model"].update(
            backbone_checkpoint=parent["checkpoint"],
            warmstart_checkpoint_sha256=parent["sha256"],
        )
    return config


def publish_metadata(path, value, writer):
    """Publish a complete record without replacing an existing run's metadata."""
    with TemporaryDirectory(prefix=".replay-metadata-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        writer(staged, value)
        with staged.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(staged, path)


def prepare_output(output, identity, manifest, handoff, *, resume):
    if not resume:
        output.mkdir(parents=True)
    records = {output / "replay.json": identity, output / "data.json": manifest}
    missing = []
    for path, value in records.items():
        if not path.is_file():
            missing.append(path)
        elif json.loads(path.read_text()) != value:
            raise ValueError(f"Cannot resume with different replay metadata: {path}")
    phase_paths = ("nc.toml", "c.toml", "nc", "c", "c-parent.json")
    if missing and any((output / name).exists() for name in phase_paths):
        raise ValueError(f"Cannot recreate missing metadata after starting a phase: {output}")
    for path in missing:
        publish_metadata(path, records[path], handoff.write_json)


def validate_config(path, config, handoff, *, reuse=False):
    from orbv3_repro.config import load_config

    if reuse and path.is_file():
        with path.open("rb") as handle:
            if tomllib.load(handle) != config:
                raise ValueError(f"Cannot resume a different phase recipe: {path}")
    else:
        publish_metadata(path, config, handoff.write_config)
    parsed = load_config(path)
    data, runtime = parsed.data, parsed.runtime
    if any((
        data.train_sample_limit, data.train_shard_limit, data.train_samples_per_shard_limit,
        data.validation_sample_limit, data.validation_shard_limit, data.validation_samples_per_shard_limit,
        runtime.resume_from, runtime.max_steps, runtime.epochs != 1, runtime.amp_dtype != "none",
    )):
        raise ValueError("Expected a fresh, unrestricted full-data epoch in strict FP32")
    if parsed.model.architecture == "conservative" and parsed.model.warmstart_weights_source != "ema":
        raise ValueError("C must use the same replay's final NC EMA")
    accumulation = runtime.gradient_accumulation_steps
    regular, tail = wave_layout(TRAIN_COUNT, WORLD, data.max_structures_per_batch, accumulation)
    return {
        "optimizer_steps": (regular + len(tail)) // accumulation,
        "tail_wave_sizes": list(tail),
        "structures_per_rank": data.max_structures_per_batch,
        "accumulation": accumulation,
    }


def environment(phase, source, output, layout=None, *, atoms_control=False, fast_nc_preset=False, fast_c_preset=False, precision="fp32", before=False):
    clean = {key: value for key, value in os.environ.items() if not key.startswith(
        ("E113_", "FIELDSENSE_", "LONG_BALANCE_", "NCCL_", "TORCH_NCCL_")
    )}
    result = subprocess.check_output(
        ["bash", "-c", 'set -e; source "$1" 8 "$2" other-comm; env -0',
         "factors", str(ROOT / "matrix20261202" / "factors.sh"), phase],
        env=clean,
    )
    env = dict(entry.decode().split("=", 1) for entry in result.split(b"\0") if entry)
    mode = ROOT / "configs" / f"kernels-{phase}.mode"
    if phase == "nc" and fast_nc_preset:
        preset = FAST_NC_PRESET
    elif phase == "c" and fast_c_preset:
        preset = FAST_C_PRESET
    else:
        preset = PRESETS[phase]
    if before:
        env.pop("FIELDSENSE_E113_KERNEL_MODE", None)
    elif mode.is_file():
        kernel_mode = mode.read_text().strip()
        if phase == "nc":
            kernel_mode = kernel_mode.removesuffix("+edge-gate-bias-exact-nc")
        env["FIELDSENSE_E113_KERNEL_MODE"] = kernel_mode
        if env["FIELDSENSE_E113_KERNEL_MODE"] and not env.get("TRITON_CACHE_DIR"):
            env["TRITON_CACHE_DIR"] = f"/tmp/e113-triton-{os.geteuid()}"
        if phase == "c" and not fast_c_preset:
            preset += "-gc-freeze-gc-trace"
    balance_mode = "atoms-full-epoch" if atoms_control else "t16-t17-full-epoch"
    if not atoms_control and layout is not None and (Path(layout) / "receipt.json").is_file():
        if json.loads((Path(layout) / "receipt.json").read_text()).get("layout", {}).get("schema") == "e113-full-epoch-unpadded-lineage-v1":
            balance_mode = "unpadded-full-epoch"
    env["NCCL_DEBUG"] = "WARN"
    env.update(
        E113_OTHER_EXPERIMENT=preset,
        E113_FIXED_BALANCE=balance_mode,
        LONG_BALANCE_LOADER=str(PLANS),
        FIELDSENSE_TRAINING_SOURCE=str(source),
        FIELDSENSE_PROFILE_PATH=str(output),
    )
    if layout is not None:
        env["E113_FULL_EPOCH_LAYOUT"] = str(layout)
    # The committed helper takes its input from os.environ.
    previous = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(env)
        out_env = worker_environment(precision)
        if before:
            out_env.pop("FIELDSENSE_E113_KERNEL_MODE", None)
        return out_env
    finally:
        os.environ.clear()
        os.environ.update(previous)


def check_training_host(manifest):
    import torch

    if torch.cuda.device_count() != WORLD:
        raise RuntimeError("Full OMat24 replay needs eight visible GPUs")
    if not set(range(256)).issubset(os.sched_getaffinity(0)):
        raise RuntimeError("The committed rank binding requires available CPU indices 0–255")
    if (ROOT / "build-kernels.py").is_file():
        subprocess.run([sys.executable, "-B", str(ROOT / "build-kernels.py"), "all", "--check"], check=True)
    elif not (ROOT / "other-optimization/build-reverse-norm-v211/e113_reverse_norm_exact.so").is_file():
        raise FileNotFoundError("Build the C LayerNorm extension as described in docs/reproduce.md")
    # Each DataLoader worker caches a read-only handle per visited LMDB shard.
    required = 2 * len(manifest["shards"]) + 256
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < required:
        if hard != resource.RLIM_INFINITY and hard < required:
            raise RuntimeError(f"Full OMat24 needs a file descriptor limit of at least {required}")
        resource.setrlimit(resource.RLIMIT_NOFILE, (required, hard))


def timed_prefix(output, layout):
    """Return the last consecutive optimizer step recorded by every rank."""
    from step_timing import FORMAT, STEP

    layout_hash = json.loads((layout / "receipt.json").read_text())["ranks_sha256"]
    prefixes = []
    for rank in range(WORLD):
        stem = output / f"steps-rank-{rank}"
        sidecar, binary = stem.with_suffix(".json"), stem.with_suffix(".bin")
        if not sidecar.is_file() or not binary.is_file():
            return 0
        info = json.loads(sidecar.read_text())
        if (info.get("format"), info.get("record_bytes"), info.get("rank"),
                info.get("world_size"), info.get("layout_sha256"), info.get("source_first_step")) != (
                FORMAT, STEP.size, rank, WORLD, layout_hash, None):
            raise ValueError(f"Not a timing stream for this full replay: {sidecar}")
        data = memoryview(binary.read_bytes())
        prefix = previous = 0
        for index, start, end, samples, waves, *_ in STEP.iter_unpack(data[:len(data) // STEP.size * STEP.size]):
            if index <= previous or end < start or not samples or waves != info["accumulation"]:
                raise ValueError(f"Invalid timing record at step {index}: {binary}")
            if index == prefix + 1:
                prefix = index
            previous = index
        prefixes.append(prefix)
    return min(prefixes)


def resume_checkpoint(output, layout, expected):
    directory = output / "checkpoints"
    last = json.loads((directory / "last.json").read_text())
    latest = last["step"]
    name = f"step-{latest:08d}.pt"
    if not 0 < latest <= expected or last["checkpoint"] != name or not (directory / name).is_file():
        raise ValueError(f"Invalid latest checkpoint at {directory}")
    recorded = timed_prefix(output, layout)
    # Native fit rejects a checkpoint already at total_steps. An interruption
    # can leave that checkpoint without the completion marker.
    limit = min(latest, recorded, expected - 1)
    for path in sorted(directory.glob("step-????????.pt"), reverse=True):
        text = path.stem.removeprefix("step-")
        if text.isascii() and text.isdigit() and 0 < int(text) <= limit and path.is_file():
            if path.name != name:
                print(f"Resuming {output.name} from {path.name} with timings through step {recorded}", flush=True)
            return path
    raise ValueError(f"No retained checkpoint below step {expected} with every rank timed through it at {output}")


def run_phase(phase, path, source, expected, output, *,
              layout=None, atoms_control=False, pilot_steps=None, pilot_source_first_step=1, resume=False,
              route_audit=None, pilot_include_tail=False, trial_env=None, precision="fp32", before=False):
    status = output / "completed.json"
    if resume and status.is_file():
        completed = json.loads(status.read_text())
        if (completed["epoch"], completed["global_step"]) != (1, expected):
            raise RuntimeError(f"{phase} did not complete the expected epoch: {completed}")
        if timed_prefix(output, layout) != expected:
            raise ValueError(f"Completed {phase} has incomplete rank timing evidence at {output}")
        return
    command = [
        sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node=8", "--max-restarts=0", "--no-python", "/bin/bash", str(HERE / "rank-exec.sh"),
        sys.executable, "-B", str(HERE / "timed_worker.py"), "--precision", precision, "--config", str(path),
    ]
    if pilot_steps is not None:
        command += ["--stop-after-steps", str(pilot_steps)]
    if resume and output.is_dir():
        checkpoint_dir = output / "checkpoints"
        last_path = checkpoint_dir / "last.json"
        if not last_path.is_file():
            # Preserve logs from a launch that died before its first checkpoint.
            from time import time_ns
            output.rename(output.with_name(f"{output.name}-incomplete-{time_ns()}"))
        else:
            command += ["--resume-from", str(resume_checkpoint(output, layout, expected))]
    fast_nc = bool(trial_env and trial_env.get("E113_NC_FAST_RUNTIME_PRESET") == "1")
    fast_c = bool(trial_env and trial_env.get("E113_C_FAST_RUNTIME_PRESET") == "1")
    env = environment(phase, source, output, layout, atoms_control=atoms_control,
                      fast_nc_preset=fast_nc, fast_c_preset=fast_c, precision=precision, before=before)
    if trial_env:
        env.update(trial_env)
    if pilot_steps is not None:
        env["E113_PILOT_SOURCE_FIRST_STEP"] = str(pilot_source_first_step)
        if pilot_include_tail:
            env["E113_PILOT_INCLUDE_TAIL"] = "1"
    if route_audit is not None:
        env["E113_SHAPE_ROUTE_DIR"] = str(route_audit)
        if pilot_steps is not None:
            env["E113_SHAPE_ROUTE_FLUSH_STEPS"] = "1"
        for option in ("COMPACT", "MAX_CASES", "SOURCE_RANGE", "FLUSH_STEPS"):
            key = f"E113_SHAPE_ROUTE_{option}"
            if key in os.environ:
                env[key] = os.environ[key]
    subprocess.run(command, env=env, cwd=ROOT, check=True)
    if pilot_steps is not None:
        stopped = json.loads((output / "interrupted.json").read_text())
        if stopped["global_step"] != pilot_steps:
            raise RuntimeError(f"{phase} pilot did not reach its requested step: {stopped}")
        return
    completed = json.loads(status.read_text())
    if (completed["epoch"], completed["global_step"]) != (1, expected):
        raise RuntimeError(f"{phase} did not complete the full-data epoch: {completed}")
    if timed_prefix(output, layout) != expected:
        raise ValueError(f"Completed {phase} has incomplete rank timing evidence at {output}")


def final_nc_parent(output, expected, handoff):
    last = json.loads((output / "checkpoints" / "last.json").read_text())
    name = f"step-{expected:08d}.pt"
    if (last["step"], last["checkpoint"]) != (expected, name):
        raise RuntimeError(f"NC did not save the final step-{expected} EMA")
    checkpoint = output / "checkpoints" / name
    return {"checkpoint": str(checkpoint), "sha256": handoff.sha256(checkpoint), "weights_source": "ema"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_mode = parser.add_mutually_exclusive_group(required=True)
    run_mode.add_argument("--check-only", action="store_true", help="validate data and both configs on CPU")
    run_mode.add_argument("--output", type=Path, help="new output directory for the NC → C replay")
    parser.add_argument("--layout", type=Path, help="Directory containing the sealed nc and c rank layouts")
    parser.add_argument("--resume", action="store_true", help="Continue the same frozen layout from a checkpoint")
    parser.add_argument("--pilot-phase", choices=tuple(PRESETS))
    parser.add_argument("--pilot-steps", type=int)
    parser.add_argument("--pilot-source-first-step", type=int,
                        help="first regular epoch-zero optimizer window for a fresh pilot (default: 1)")
    parser.add_argument("--pilot-include-tail", action="store_true",
                        help="Allow the pilot to reach the sealed epoch tail.")
    parser.add_argument("--atoms-control", action="store_true", help="Intentional atom-balanced control for a short pilot")
    parser.add_argument("--route-audit", type=Path, help="Write per-rank actual training operator routes.")
    parser.add_argument("--stable-1p5x", action="store_true",
                        help="Enable the verified drift-free >=1.50x strict-FP32 NC recipe.")
    parser.add_argument("--unpadded", action="store_true",
                        help="Enable the strict-FP32 SM120 unpadded NC and C attention recipe.")
    parser.add_argument("--precision", choices=("fp32", "tf32"), default="fp32",
                        help="CUDA precision policy ('fp32' strict IEEE FP32 or 'tf32' TensorFloat-32).")
    parser.add_argument("--before", action="store_true",
                        help="Disable custom kernels (Before Kernel baseline).")
    parser.add_argument("--megakernel2", choices=MEGAKERNEL2_MODES, default="none",
                        help="Optional Megakernel #2 strategy ('none', 'tier1', 'tier2_bf16', 'flashffn').")
    parser.add_argument("--kernel-trial", action="append", choices=tuple(TRIAL_FLAGS), default=[])
    args = parser.parse_args()
    if args.megakernel2 != "none" and (args.before or not args.unpadded or args.precision != "tf32"):
        parser.error("--megakernel2 requires --unpadded --precision tf32 (and not --before)")
    if (args.pilot_phase is None) != (args.pilot_steps is None) or (
        args.pilot_steps is not None and args.pilot_steps < 1
    ):
        parser.error("--pilot-phase and a positive --pilot-steps must be supplied together")
    if args.atoms_control and args.pilot_phase is None:
        parser.error("--atoms-control requires a short pilot")
    if args.pilot_include_tail and args.pilot_phase is None:
        parser.error("--pilot-include-tail requires a short pilot")
    if args.pilot_source_first_step is not None and (
        args.pilot_phase is None or args.pilot_source_first_step < 1
    ):
        parser.error("--pilot-source-first-step requires a pilot and a positive source step")
    if args.resume and (args.output is None or args.pilot_phase is not None):
        parser.error("--resume is only for the full replay")
    if args.output is not None and not args.atoms_control and args.layout is None:
        parser.error("--output requires the completed --layout")
    if args.route_audit is not None and args.output is None:
        parser.error("--route-audit requires --output")
    phases = (args.pilot_phase,) if args.pilot_phase else tuple(PRESETS)
    selected_trials = list(args.kernel_trial)
    if args.unpadded:
        if "nc" in phases:
            for name in UNPADDED_NC_TRIALS:
                if name not in selected_trials:
                    selected_trials.append(name)
        if "c" in phases:
            for name in UNPADDED_C_TRIALS:
                if name not in selected_trials:
                    selected_trials.append(name)
    elif args.stable_1p5x:
        if "nc" in phases:
            for name in STABLE_1P5X_NC_TRIALS:
                if name not in selected_trials:
                    selected_trials.append(name)
        if "c" in phases:
            for name in STABLE_700MS_C_TRIALS:
                if name not in selected_trials:
                    selected_trials.append(name)
    trial_env = {phase: {} for phase in phases}
    for trial in selected_trials:
        phase, key = TRIAL_FLAGS[trial]
        if phase not in trial_env:
            parser.error(f"{trial} requires the {phase} phase")
        trial_env[phase][key] = phase if key == COLD_BUCKET_DISPATCH else "1"
    if args.megakernel2 != "none":
        for phase in phases:
            trial_env[phase]["E113_MEGAKERNEL2_MODE"] = args.megakernel2
            hp_val = os.environ.get("TORCH_NCCL_HIGH_PRIORITY", "1")
            if hp_val != "0":
                trial_env[phase]["TORCH_NCCL_HIGH_PRIORITY"] = hp_val
            trial_env[phase]["E113_DDP_GRAD_VIEWS"] = "1"
            trial_env[phase]["NCCL_MIN_NCHANNELS"] = os.environ.get("NCCL_MIN_NCHANNELS", "8")
            trial_env[phase]["E113_3CTA_BM_MODE"] = os.environ.get("E113_3CTA_BM_MODE", "2")
            bkt_list = os.environ.get("E113_DDP_BUCKET_LIST_MB", "")
            if bkt_list and bkt_list != "default":
                trial_env[phase]["E113_DDP_BUCKET_LIST_MB"] = bkt_list
            for opt_k in (
                "E113_DDP_BUCKET_MB",
                "E113_DDP_NCCL_AVG",
                "E113_DDP_NO_COMM_HOOK",
                "E113_DISABLE_FAST_COUNTS",
                "E113_DISABLE_STEP_PREFETCH",
                "E113_3CTA_BM_MODE",
                "E113_W256_BM_MODE",
                "NCCL_MAX_NCHANNELS",
                "NCCL_ALGO",
                "NCCL_PROTO",
            ):
                if opt_k in os.environ:
                    trial_env[phase][opt_k] = os.environ[opt_k]
    if any(trial_env.values()) and args.output is None and not (args.stable_1p5x or args.unpadded):
        parser.error("Kernel trials require --output")
    source_first_step = args.pilot_source_first_step or 1
    layout = args.layout.resolve() if args.layout is not None else None

    handoff = load_handoff()
    source = stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]
    manifest = build_manifest()
    with TemporaryDirectory(prefix="e113-full-check-") as directory:
        temp = Path(directory)
        manifest_path = temp / "data.json"
        handoff.write_json(manifest_path, manifest)
        from orbv3_repro.data.omat24_manifest import select_shards

        for split, expected in (("train", TRAIN_COUNT), ("validation", VALIDATION_COUNT)):
            shards = select_shards(manifest, scope="omat24-local-full", split=split)
            if sum(shard["sample_count"] for shard in shards) != expected:
                raise ValueError(f"The configured {split} split does not cover the official row count")
        schedules = {}
        for phase in phases:
            config = config_for_phase(phase, temp / phase, manifest_path)
            schedules[phase] = validate_config(temp / f"{phase}.toml", config, handoff)
            if args.pilot_steps is not None:
                schedule = schedules[phase]
                tail_updates = len(schedule["tail_wave_sizes"]) // schedule["accumulation"]
                regular_steps = schedule["optimizer_steps"] - tail_updates
                try:
                    validate_pilot_window(regular_steps * schedule["accumulation"], schedule["tail_wave_sizes"],
                                          schedule["accumulation"], source_first_step, args.pilot_steps,
                                          include_tail=args.pilot_include_tail)
                except ValueError as error:
                    parser.error(f"{phase}: {error}")
            phase_layout = layout / phase if layout is not None else None
            fast_nc = bool(trial_env.get(phase, {}).get("E113_NC_FAST_RUNTIME_PRESET") == "1")
            fast_c = bool(trial_env.get(phase, {}).get("E113_C_FAST_RUNTIME_PRESET") == "1")
            presets = environment(phase, source, temp / phase, phase_layout,
                                  atoms_control=args.atoms_control, fast_nc_preset=fast_nc, fast_c_preset=fast_c,
                                  precision=args.precision, before=args.before)
            schedules[phase]["preset"] = presets["E113_OTHER_EXPERIMENT"]
            schedules[phase]["kernel_mode"] = presets.get("FIELDSENSE_E113_KERNEL_MODE")
            if phase_layout is not None:
                read_layout(phase_layout, config, WORLD, verify_file=True)
                receipt = json.loads((phase_layout / "receipt.json").read_text())
                schedules[phase]["ranks_sha256"] = receipt["ranks_sha256"]
        identity = {
            "training_samples": TRAIN_COUNT, "validation_samples": VALIDATION_COUNT,
            "epochs_per_phase": 1, "manifest": manifest["fingerprint"],
            "precision": args.precision, "before": bool(args.before),
            "balance": presets["E113_FIXED_BALANCE"], "schedules": schedules,
        }
        if args.pilot_steps is not None:
            identity["pilot"] = {"source_first_step": source_first_step, "optimizer_steps": args.pilot_steps}
            if args.pilot_include_tail:
                identity["pilot"]["include_tail"] = True
        if any(trial_env.values()):
            identity["kernel_trials"] = trial_env
        print(json.dumps(identity, indent=2), flush=True)
    if args.check_only:
        return

    check_training_host(manifest)
    output = args.output.resolve()
    manifest_path = output / "data.json"
    prepare_output(output, identity, manifest, handoff, resume=args.resume)
    parent = None
    for phase in phases:
        directory = output / phase
        config = config_for_phase(phase, directory, manifest_path, parent)
        if args.pilot_phase is None:
            config["runtime"]["checkpoint_every_steps"] = 5000
        path = output / f"{phase}.toml"
        expected = validate_config(path, config, handoff, reuse=args.resume)["optimizer_steps"]
        run_phase(phase, path, source, expected, directory,
                  layout=layout / phase if layout is not None else None,
                  atoms_control=args.atoms_control, pilot_steps=args.pilot_steps,
                  pilot_source_first_step=source_first_step, resume=args.resume,
                  route_audit=args.route_audit.resolve() if args.route_audit is not None else None,
                  pilot_include_tail=args.pilot_include_tail, trial_env=trial_env[phase],
                  precision=args.precision, before=args.before)
        if phase == "nc" and args.pilot_phase is None:
            parent = final_nc_parent(directory, expected, handoff)
            parent_path = output / "c-parent.json"
            if args.resume and parent_path.is_file():
                if json.loads(parent_path.read_text()) != parent:
                    raise ValueError("Cannot resume with a different NC warmstart")
            else:
                publish_metadata(parent_path, parent, handoff.write_json)


if __name__ == "__main__":
    main()
