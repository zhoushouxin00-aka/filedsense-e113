"""Launch full-OMat24 strict-FP32 C (conservative) training from an NC EMA checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HARNESS = ROOT / "matrix20261202" / "harness"
PLANS = ROOT / "long-balance" / "plans"
WORLD = 8

DEFAULT_EXP_ROOT = Path(
    "runs/e113-full-t16-t17"
)
DEFAULT_LAYOUT = DEFAULT_EXP_ROOT / "layouts-formal-orb-t16-guarded-c"
DEFAULT_MANIFEST_SRC = DEFAULT_EXP_ROOT / "runs-formal-orb-t16-guarded" / "before" / "data.json"

QUALIFIED_C_TRIALS = (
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

sys.path[:0] = [str(HERE), str(HARNESS), str(PLANS)]
import replay


def validate_nc_parent_checkpoint(ckpt_path: Path, handoff) -> dict[str, object]:
    import torch

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"NC parent checkpoint not found: {ckpt_path}")
    digest = handoff.sha256(ckpt_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected checkpoint dict at {ckpt_path}")
    model_cfg = (payload.get("config") or {}).get("model") or {}
    if model_cfg.get("architecture") != "direct":
        raise ValueError(f"Expected direct NC parent checkpoint, got architecture={model_cfg.get('architecture')!r}")
    if "ema_model" not in payload or not isinstance(payload["ema_model"], dict):
        raise ValueError(f"NC parent checkpoint lacks ema_model state_dict: {ckpt_path}")
    trainer_state = payload.get("trainer_state") or {}
    return {
        "checkpoint": str(ckpt_path),
        "sha256": digest,
        "weights_source": "ema",
        "nc_global_step": trainer_state.get("global_step"),
        "ema_updates": payload.get("ema_updates"),
    }


def build_c_environment(mode: str, source: Path, phase_dir: Path, layout_c: Path, *, legacy_kernels: bool, precision: str = "fp32") -> tuple[dict[str, str], dict[str, str]]:
    clean = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("E113_", "FIELDSENSE_", "LONG_BALANCE_", "NCCL_", "TORCH_NCCL_"))
    }
    result = subprocess.check_output(
        [
            "bash",
            "-c",
            'set -e; source "$1" 8 c other-comm; env -0',
            "factors",
            str(ROOT / "matrix20261202" / "factors.sh"),
        ],
        env=clean,
    )
    raw_env = dict(entry.decode().split("=", 1) for entry in result.split(b"\0") if entry)
    preset = replay.PRESETS["c"]
    trial_env: dict[str, str] = {}

    if mode == "before":
        raw_env.pop("FIELDSENSE_E113_KERNEL_MODE", None)
    elif mode in ("kernels", "unpadded"):
        kernel_mode = (ROOT / "configs" / "kernels-c.mode").read_text().strip()
        raw_env["FIELDSENSE_E113_KERNEL_MODE"] = kernel_mode
        if not raw_env.get("TRITON_CACHE_DIR"):
            raw_env["TRITON_CACHE_DIR"] = f"/tmp/e113-triton-{os.geteuid()}"
        if legacy_kernels and mode == "kernels":
            preset += "-gc-freeze-gc-trace"
        else:
            preset = replay.FAST_C_PRESET
            trials = replay.UNPADDED_C_TRIALS if mode == "unpadded" else QUALIFIED_C_TRIALS
            for trial in trials:
                phase, key = replay.TRIAL_FLAGS[trial]
                if phase != "c":
                    raise ValueError(f"Unexpected non-C trial {trial}")
                trial_env[key] = "c" if key == replay.COLD_BUCKET_DISPATCH else "1"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    raw_env["NCCL_DEBUG"] = "WARN"

    balance_mode = "unpadded-full-epoch" if mode == "unpadded" else "t16-t17-full-epoch"
    raw_env.update(
        E113_OTHER_EXPERIMENT=preset,
        E113_FIXED_BALANCE=balance_mode,
        LONG_BALANCE_LOADER=str(PLANS),
        FIELDSENSE_TRAINING_SOURCE=str(source),
        FIELDSENSE_PROFILE_PATH=str(phase_dir),
        E113_FULL_EPOCH_LAYOUT=str(layout_c),
    )

    previous = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(raw_env)
        env = replay.worker_environment(precision)
    finally:
        os.environ.clear()
        os.environ.update(previous)

    if mode == "before":
        env.pop("FIELDSENSE_E113_KERNEL_MODE", None)
    env.update(trial_env)
    return env, trial_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "kernels", "unpadded"), required=True,
                        help="'before' disables custom C kernels (04ffe2f baseline); 'kernels' enables c8cf2d6 C operators; 'unpadded' enables unpadded SM120 C operators.")
    parser.add_argument("--precision", choices=("fp32", "tf32"), default="fp32",
                        help="CUDA precision policy ('fp32' strict IEEE FP32 or 'tf32' TensorFloat-32).")
    parser.add_argument("--megakernel2", choices=replay.MEGAKERNEL2_MODES, default="none",
                        help="Optional Megakernel #2 strategy ('none', 'tier1', 'tier2_bf16', 'flashffn').")
    parser.add_argument("--nc-checkpoint", type=Path, required=True,
                        help="Path to the parent NC checkpoint (ema/step-*.pt or checkpoints/step-*.pt).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for this C-stage run.")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT,
                        help="Directory containing the sealed nc and c rank layouts.")
    parser.add_argument("--manifest-source", type=Path, default=DEFAULT_MANIFEST_SRC,
                        help="Existing full-OMat24 data.json manifest (falls back to build_manifest() if absent).")
    parser.add_argument("--checkpoint-every-steps", type=int, default=5000)
    parser.add_argument("--stop-step", type=int, default=0,
                        help="Optional optimizer step cap (0 runs the full 196,924-step epoch).")
    parser.add_argument("--legacy-kernels", action="store_true",
                        help="Use only configs/kernels-c.mode without the 25b25fe <1e-6 qualified C trials.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an existing C run in --output from its last fully timed checkpoint.")
    parser.add_argument("--peak-window", type=str, default=None,
                        help="Optional step window (e.g. '50:160') for FIELDSENSE_E113_PEAK_WINDOW VRAM recording.")
    parser.add_argument("--rank-compute-telemetry", action="store_true",
                        help="Record barrier-free per-rank pure-GPU compute telemetry into <output>/c/rank-compute.")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate parent checkpoint, layout, and C config on CPU without launching GPUs.")
    args = parser.parse_args()
    if args.megakernel2 != "none" and (args.mode != "unpadded" or args.precision != "tf32"):
        parser.error("--megakernel2 requires --mode unpadded --precision tf32")

    output = args.output.resolve()
    layout_root = args.layout.resolve()
    layout_c = layout_root / "c"
    ckpt_path = args.nc_checkpoint.resolve()

    handoff = replay.load_handoff()
    source = replay.stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]

    parent = validate_nc_parent_checkpoint(ckpt_path, handoff)
    if args.manifest_source.is_file():
        manifest = json.loads(args.manifest_source.read_text())
    else:
        manifest = replay.build_manifest()
    local_inv_root = os.environ.get("E113_LOCAL_INVENTORY_ROOT", "").strip()
    if local_inv_root:
        manifest = {
            **manifest,
            "canonical_inventory_root": manifest.get(
                "canonical_inventory_root", manifest["inventory_root"]
            ),
            "inventory_root": str(Path(local_inv_root).resolve(strict=True)),
        }

    phase_dir = output / "c"
    target_manifest = output / "data.json"
    with replay.TemporaryDirectory(prefix="e113-c-preflight-") as tmp_dir:
        tmp = Path(tmp_dir)
        tmp_manifest = tmp / "data.json"
        handoff.write_json(tmp_manifest, manifest)
        config_check = replay.config_for_phase("c", phase_dir, tmp_manifest, parent)
        config_check["runtime"]["checkpoint_every_steps"] = int(args.checkpoint_every_steps)
        schedule = replay.validate_config(tmp / "c.toml", config_check, handoff)
        replay.read_layout(layout_c, config_check, WORLD, verify_file=True)

    expected = int(schedule["optimizer_steps"])
    if args.stop_step < 0 or args.stop_step > expected:
        parser.error(f"--stop-step must be in 0..{expected}")

    receipt = json.loads((layout_c / "receipt.json").read_text())
    env, trial_env = build_c_environment(
        args.mode, source, phase_dir, layout_c, legacy_kernels=args.legacy_kernels, precision=args.precision
    )
    if args.megakernel2 != "none":
        env["E113_MEGAKERNEL2_MODE"] = args.megakernel2
        hp_val = os.environ.get("TORCH_NCCL_HIGH_PRIORITY", "1")
        if hp_val == "0":
            env.pop("TORCH_NCCL_HIGH_PRIORITY", None)
        else:
            env["TORCH_NCCL_HIGH_PRIORITY"] = hp_val
        env["E113_DDP_GRAD_VIEWS"] = "1"
        env["NCCL_MIN_NCHANNELS"] = os.environ.get("NCCL_MIN_NCHANNELS", "8")
        env["E113_3CTA_BM_MODE"] = os.environ.get("E113_3CTA_BM_MODE", "2")
        bkt_list = os.environ.get("E113_DDP_BUCKET_LIST_MB", "")
        if bkt_list and bkt_list != "default":
            env["E113_DDP_BUCKET_LIST_MB"] = bkt_list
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
                env[opt_k] = os.environ[opt_k]
        trial_env["E113_MEGAKERNEL2_MODE"] = args.megakernel2
    if args.peak_window:
        env["FIELDSENSE_E113_PEAK_WINDOW"] = args.peak_window
    if args.rank_compute_telemetry:
        env["E113_RANK_COMPUTE_TELEMETRY_DIR"] = str(output / "rank-compute")

    config = replay.config_for_phase("c", phase_dir, target_manifest, parent)
    config["runtime"]["checkpoint_every_steps"] = int(args.checkpoint_every_steps)

    proof = {
        "schema": "e113-c-from-nc-checkpoint-v1",
        "mode": args.mode,
        "precision": args.precision,
        "megakernel2": args.megakernel2,
        "legacy_kernels": bool(args.legacy_kernels),
        "output": str(output),
        "layout_c": str(layout_c),
        "ranks_sha256": receipt["ranks_sha256"],
        "manifest_fingerprint": manifest["fingerprint"],
        "expected_epoch_steps": expected,
        "stop_step": args.stop_step or expected,
        "checkpoint_every_steps": int(args.checkpoint_every_steps),
        "preset": env["E113_OTHER_EXPERIMENT"],
        "kernel_mode": env.get("FIELDSENSE_E113_KERNEL_MODE"),
        "kernel_trials": trial_env,
        "nc_parent": parent,
        "schedule": schedule,
    }

    if args.check_only:
        print(json.dumps(proof, indent=2), flush=True)
        return

    replay.check_training_host(manifest)

    config_path = output / "c.toml"
    if args.resume:
        if not output.is_dir():
            raise FileNotFoundError(f"--resume requested, but {output} does not exist")
        saved_proof = json.loads((output / "c-launch.json").read_text())
        for key in ("mode", "precision", "ranks_sha256", "manifest_fingerprint", "preset", "kernel_mode", "kernel_trials", "nc_parent"):
            if key == "precision" and key not in saved_proof and proof.get(key) == "fp32":
                continue
            if saved_proof.get(key) != proof.get(key):
                raise ValueError(f"Cannot resume with modified {key}: {saved_proof.get(key)!r} != {proof.get(key)!r}")
        replay.validate_config(config_path, config, handoff, reuse=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
        phase_dir.mkdir(parents=True, exist_ok=False)
        replay.publish_metadata(target_manifest, manifest, handoff.write_json)
        replay.publish_metadata(output / "c-parent.json", parent, handoff.write_json)
        replay.publish_metadata(output / "c-launch.json", proof, handoff.write_json)
        replay.validate_config(config_path, config, handoff, reuse=False)

    command = [
        sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node=8", "--max-restarts=0", "--no-python",
        "/bin/bash", str(HERE / "rank-exec.sh"),
        sys.executable, "-B", str(HERE / "timed_worker.py"),
        "--precision", args.precision,
        "--config", str(config_path),
    ]
    if args.stop_step > 0:
        command += ["--stop-after-steps", str(args.stop_step)]
    if args.resume and (phase_dir / "checkpoints" / "last.json").is_file():
        resume_ckpt = replay.resume_checkpoint(phase_dir, layout_c, expected)
        command += ["--resume-from", str(resume_ckpt)]
        print(f"Resuming C ({args.mode}) from {resume_ckpt}", flush=True)

    target_steps = args.stop_step or expected
    print(
        f"Launching 8-GPU C ({args.mode}) from NC step {parent['nc_global_step']} -> {output} (target {target_steps} steps)",
        flush=True,
    )
    subprocess.run(command, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
