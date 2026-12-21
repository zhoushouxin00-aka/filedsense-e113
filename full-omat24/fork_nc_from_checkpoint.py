"""Run or fork-resume strict-FP32 full-OMat24 NC training with verified timing and sample parity."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HARNESS = ROOT / "matrix20261202" / "harness"
PLANS = ROOT / "long-balance" / "plans"
WORLD = 8
BATCH = 128

DEFAULT_EXP_ROOT = Path(
    "runs/e113-full-t16-t17"
)
DEFAULT_REFERENCE_RUN = DEFAULT_EXP_ROOT / "runs-formal-orb-t16-guarded" / "before"
DEFAULT_LAYOUT = DEFAULT_EXP_ROOT / "layouts-formal-orb-t16-guarded-c"
DEFAULT_CHECKPOINT_20K = DEFAULT_EXP_ROOT / "preserved-nc-instability-22772" / "before" / "step-00020000.pt"

sys.path[:0] = [str(HERE), str(HARNESS), str(PLANS)]
import replay
from step_timing import FORMAT, STEP


def read_timeline(phase_dir: Path, rank: int, first: int, last: int):
    path = phase_dir / f"steps-rank-{rank}.bin"
    with path.open("rb") as handle:
        handle.seek((first - 1) * STEP.size)
        content = handle.read((last - first + 1) * STEP.size)
    expected_bytes = (last - first + 1) * STEP.size
    if len(content) != expected_bytes:
        raise ValueError(f"Incomplete {first}..{last} timing stream at {path} ({len(content)} != {expected_bytes})")
    rows = list(STEP.iter_unpack(content))
    for index, (step, start, end, samples, waves, _, _, _, loss) in enumerate(rows, first):
        if (step, samples, waves) != (index, BATCH, 1) or end < start or not isfinite(loss):
            raise ValueError(f"Invalid NC timing or loss record at step {index} in {path}")
    return content, rows


def seed_prefix_telemetry(
    reference_nc: Path,
    target_nc: Path,
    start_step: int,
    dataset_fingerprint: str,
    target_layout_sha256: str | None = None,
) -> dict[str, dict[str, str]]:
    proof: dict[str, dict[str, str]] = {}
    for rank in range(WORLD):
        stem = f"steps-rank-{rank}"
        info = json.loads((reference_nc / f"{stem}.json").read_text())
        info["dataset"] = dataset_fingerprint
        if target_layout_sha256 is not None:
            info["layout_sha256"] = target_layout_sha256
        sidecar_bytes = (json.dumps(info, sort_keys=True) + "\n").encode()
        content, _ = read_timeline(reference_nc, rank, 1, start_step)
        (target_nc / f"{stem}.bin").write_bytes(content)
        (target_nc / f"{stem}.json").write_bytes(sidecar_bytes)
        proof[str(rank)] = {
            "prefix_sha256": sha256(content).hexdigest(),
            "sidecar_sha256": sha256(sidecar_bytes).hexdigest(),
        }
    return proof


def compute_target_data_fingerprint(config_path: Path, source_root: Path) -> str:
    sys.path[:0] = [str(source_root / "src"), str(source_root / "orb-models")]
    from orb_models.forcefield.atomic_system import SystemConfig
    from orbv3_repro.config import load_config
    from orbv3_repro.data.ase_data import build_data_bundle

    cfg = load_config(config_path)
    sys_cfg = SystemConfig(
        radius=cfg.model.radius,
        max_num_neighbors=cfg.model.max_num_neighbors,
    )
    bundle = build_data_bundle(
        cfg.data,
        sys_cfg,
        seed=cfg.runtime.seed,
        rank=0,
        world_size=WORLD,
        balance_policy=cfg.distributed.batch_balance_policy,
        task="supervised",
        denoising_config=cfg.denoising,
    )
    return str(bundle.manifest["fingerprint"])


def validate_checkpoint_for_fork(checkpoint_path: Path, start_step: int, source_root: Path) -> dict[str, object]:
    sys.path[:0] = [str(source_root / "src"), str(source_root / "orb-models")]
    import torch
    from orbv3_repro.training.checkpoint import validate_checkpoint_schema

    payload = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    validate_checkpoint_schema(payload)
    state = payload["trainer_state"]
    ranks = payload["rank_states"]
    if (state["epoch"], state["global_step"], state["batch_in_epoch"], payload["ema_updates"]) != (
        0, start_step, start_step, start_step
    ):
        raise ValueError(f"Checkpoint trainer_state mismatch for step {start_step}: {state}")
    if sorted(item["rank"] for item in ranks) != list(range(WORLD)):
        raise ValueError("Checkpoint missing 8-rank state")
    expected_cursor = start_step * WORLD * BATCH
    for item in ranks:
        s = item["sampler"]
        if (
            s["epoch"], s["shard_cursor"], s["sample_cursor"],
            s["world_size"], s["sampling_mode"], s["balance_policy"], s["seed"],
        ) != (0, 0, expected_cursor, WORLD, "global_permutation", "rebalance", 42):
            raise ValueError(f"Unexpected sampler state on rank {item['rank']}: {s}")
        if not item["rng"] or item["train_generator"] is None:
            raise ValueError(f"Missing RNG state on rank {item['rank']}")
    return {
        "path": str(checkpoint_path),
        "bytes": checkpoint_path.stat().st_size,
        "step": start_step,
        "global_sample_cursor": expected_cursor,
        "ema_updates": int(payload["ema_updates"]),
        "source_config_hash": str(payload["config_hash"]),
        "source_data_fingerprint": str(payload["data_fingerprint"]),
    }


def verify_and_summarize(reference_nc: Path, target_nc: Path, start_step: int, stop_step: int, steady_skip: int = 120) -> dict[str, object]:
    first = start_step + 1
    ref_max_step = (reference_nc / "steps-rank-0.bin").stat().st_size // STEP.size
    compare_last = min(stop_step, ref_max_step)

    target_ranks = [read_timeline(target_nc, r, first, stop_step)[1] for r in range(WORLD)]
    ref_ranks = [read_timeline(reference_nc, r, first, compare_last)[1] for r in range(WORLD)] if compare_last >= first else None
    t_layout_sha = json.loads((target_nc / "steps-rank-0.json").read_text()).get("layout_sha256")
    r_layout_sha = json.loads((reference_nc / "steps-rank-0.json").read_text()).get("layout_sha256")
    same_rank_layout = (t_layout_sha == r_layout_sha)
    mask64 = (1 << 64) - 1

    digest_mismatches = 0
    global_wave_mismatches = 0
    loss_rel_diffs: list[float] = []
    loss_abs_diffs: list[float] = []
    max_loss_step = first
    max_loss_rel = 0.0

    target_walls: list[float] = []
    ref_walls: list[float] = []
    steady_target_walls: list[float] = []
    steady_ref_walls: list[float] = []

    num_steps = stop_step - start_step
    eff_skip = steady_skip if num_steps > steady_skip + 20 else min(20, max(0, num_steps // 4))

    for idx in range(num_steps):
        step_num = first + idx
        t_rows = [target_ranks[r][idx] for r in range(WORLD)]
        t_wall = (max(row[2] for row in t_rows) - min(row[1] for row in t_rows)) / 1e6
        target_walls.append(t_wall)
        if idx >= eff_skip:
            steady_target_walls.append(t_wall)

        if ref_ranks is not None and step_num <= compare_last:
            r_rows = [ref_ranks[r][idx] for r in range(WORLD)]
            if same_rank_layout:
                for r in range(WORLD):
                    if t_rows[r][3:8] != r_rows[r][3:8]:
                        digest_mismatches += 1
            t_glob = (
                sum(t_rows[r][3] for r in range(WORLD)),
                sum(t_rows[r][6] for r in range(WORLD)) & mask64,
                sum(t_rows[r][7] for r in range(WORLD)) & mask64,
            )
            r_glob = (
                sum(r_rows[r][3] for r in range(WORLD)),
                sum(r_rows[r][6] for r in range(WORLD)) & mask64,
                sum(r_rows[r][7] for r in range(WORLD)) & mask64,
            )
            if t_glob != r_glob:
                global_wave_mismatches += 1
            r_wall = (max(row[2] for row in r_rows) - min(row[1] for row in r_rows)) / 1e6
            ref_walls.append(r_wall)
            if idx >= eff_skip:
                steady_ref_walls.append(r_wall)
            bl = r_rows[0][8]
            cl = t_rows[0][8]
            ad = abs(cl - bl)
            rd = ad / max(abs(bl), 1e-12)
            loss_abs_diffs.append(ad)
            loss_rel_diffs.append(rd)
            if rd > max_loss_rel:
                max_loss_rel = rd
                max_loss_step = step_num

    if same_rank_layout and digest_mismatches != 0:
        raise RuntimeError(f"Detected {digest_mismatches} ordered sample digest mismatches against Before reference!")
    if global_wave_mismatches != 0:
        raise RuntimeError(f"Detected {global_wave_mismatches} global 8-rank wave sample-set mismatches against Before reference!")

    def pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        pos = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
        return s[pos]

    summary: dict[str, object] = {
        "start_step": start_step,
        "stop_step": stop_step,
        "replayed_steps": num_steps,
        "compared_steps_vs_before": len(loss_rel_diffs),
        "same_rank_layout": same_rank_layout,
        "sample_digest_mismatches": digest_mismatches,
        "global_wave_sample_set_mismatches": global_wave_mismatches,
        "loss_alignment": {
            "mean_rel_diff": statistics.mean(loss_rel_diffs) if loss_rel_diffs else None,
            "median_rel_diff": statistics.median(loss_rel_diffs) if loss_rel_diffs else None,
            "p95_rel_diff": pct(loss_rel_diffs, 0.95) if loss_rel_diffs else None,
            "max_rel_diff": max_loss_rel if loss_rel_diffs else None,
            "max_rel_diff_step": max_loss_step if loss_rel_diffs else None,
            "mean_abs_diff": statistics.mean(loss_abs_diffs) if loss_abs_diffs else None,
            "final_step_cand_loss": target_ranks[0][-1][8],
            "final_step_before_loss": ref_ranks[0][-1][8] if (ref_ranks and len(ref_ranks[0]) == num_steps) else None,
        },
        "all_steps_timing_ms": {
            "cand_p50": statistics.median(target_walls),
            "cand_mean": statistics.mean(target_walls),
            "cand_min": min(target_walls),
            "cand_p10": pct(target_walls, 0.10),
            "cand_p90": pct(target_walls, 0.90),
            "before_p50": statistics.median(ref_walls) if ref_walls else None,
            "before_mean": statistics.mean(ref_walls) if ref_walls else None,
            "speedup_p50": (statistics.median(ref_walls) / statistics.median(target_walls)) if ref_walls else None,
            "speedup_mean": (statistics.mean(ref_walls) / statistics.mean(target_walls)) if ref_walls else None,
        },
        "steady_state_timing_ms": {
            "window_first_step": first + eff_skip,
            "window_last_step": stop_step,
            "window_steps": len(steady_target_walls),
            "cand_p50": statistics.median(steady_target_walls),
            "cand_mean": statistics.mean(steady_target_walls),
            "cand_min": min(steady_target_walls),
            "cand_p10": pct(steady_target_walls, 0.10),
            "cand_p90": pct(steady_target_walls, 0.90),
            "before_p50": statistics.median(steady_ref_walls) if steady_ref_walls else None,
            "before_mean": statistics.mean(steady_ref_walls) if steady_ref_walls else None,
            "speedup_p50": (statistics.median(steady_ref_walls) / statistics.median(steady_target_walls)) if steady_ref_walls else None,
            "speedup_mean": (statistics.mean(steady_ref_walls) / statistics.mean(steady_target_walls)) if steady_ref_walls else None,
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, default=DEFAULT_REFERENCE_RUN)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_20K)
    parser.add_argument("--start-step", type=int, default=20000, help="0 for fresh run from step 1, or checkpoint step (e.g. 20000)")
    parser.add_argument("--stop-step", type=int, required=True, help="Target global_step to stop cleanly at (e.g. 45000 or 20000)")
    parser.add_argument("--checkpoint-every-steps", type=int, default=5000)
    parser.add_argument("--steady-skip", type=int, default=120)
    parser.add_argument("--resume-existing", action="store_true", help="Resume an interrupted run in --output")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "tf32"), default="fp32",
                        help="CUDA precision policy ('fp32' strict IEEE FP32 or 'tf32' TensorFloat-32).")
    parser.add_argument("--before", action="store_true",
                        help="Disable custom kernels (Before Kernel baseline).")
    parser.add_argument("--stable-1p5x", action="store_true",
                        help="Enable the verified drift-free >=1.50x strict-FP32 NC recipe.")
    parser.add_argument("--unpadded", action="store_true",
                        help="Enable the SM120 unpadded NC recipe.")
    parser.add_argument("--megakernel2", choices=replay.MEGAKERNEL2_MODES, default="none",
                        help="Optional Megakernel #2 strategy ('none', 'tier1', 'tier2_bf16', 'flashffn').")
    parser.add_argument("--peak-window", type=str, default=None,
                        help="Optional step window (e.g. '50:160') for FIELDSENSE_E113_PEAK_WINDOW VRAM recording.")
    parser.add_argument("--rank-compute-telemetry", action="store_true",
                        help="Record barrier-free per-rank pure-GPU compute telemetry into <output>/nc/rank-compute.")
    parser.add_argument("--kernel-trial", action="append", choices=tuple(replay.TRIAL_FLAGS), default=[])
    args = parser.parse_args()

    if args.start_step < 0 or args.stop_step <= args.start_step:
        parser.error("Require 0 <= --start-step < --stop-step")

    output = args.output.resolve()
    ref_run = args.reference_run.resolve()
    ref_nc = ref_run / "nc"
    layout_nc = args.layout.resolve() / "nc"

    if not args.resume_existing and not args.check_only and output.exists():
        parser.error(f"Output directory already exists: {output}")

    if args.before and (args.unpadded or args.stable_1p5x or args.kernel_trial):
        parser.error("--before cannot be combined with --unpadded, --stable-1p5x, or --kernel-trial")
    if args.megakernel2 != "none" and (args.before or not args.unpadded or args.precision != "tf32"):
        parser.error("--megakernel2 requires --unpadded --precision tf32 (and not --before)")

    selected_trials = list(args.kernel_trial)
    if args.unpadded:
        for name in replay.UNPADDED_NC_TRIALS:
            if name not in selected_trials:
                selected_trials.append(name)
    elif args.stable_1p5x:
        for name in replay.STABLE_1P5X_NC_TRIALS:
            if name not in selected_trials:
                selected_trials.append(name)

    trial_env: dict[str, str] = {}
    for trial in selected_trials:
        phase, key = replay.TRIAL_FLAGS[trial]
        if phase != "nc":
            parser.error(f"Expected nc trial, got {trial}")
        trial_env[key] = "nc" if key == replay.COLD_BUCKET_DISPATCH else "1"

    handoff = replay.load_handoff()
    source = replay.stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]

    raw_manifest_src = ref_run / "data.json"
    manifest_data = json.loads(raw_manifest_src.read_text())
    local_inv_root = os.environ.get("E113_LOCAL_INVENTORY_ROOT", "").strip()
    if local_inv_root:
        manifest_data = {
            **manifest_data,
            "canonical_inventory_root": manifest_data.get(
                "canonical_inventory_root", manifest_data["inventory_root"]
            ),
            "inventory_root": str(Path(local_inv_root).resolve(strict=True)),
        }

    phase_dir = output / "nc"
    target_manifest = output / "data.json"
    config = replay.config_for_phase("nc", phase_dir, raw_manifest_src)
    config["runtime"]["checkpoint_every_steps"] = int(args.checkpoint_every_steps)
    if args.start_step > 0:
        config["runtime"]["allow_observability_change_on_resume"] = True
        config["runtime"]["strict_resume"] = False

    ckpt_info = None
    if args.start_step > 0:
        ckpt_path = args.checkpoint.resolve()
        ckpt_info = validate_checkpoint_for_fork(ckpt_path, args.start_step, source)

    replay.read_layout(layout_nc, config, WORLD, verify_file=True)
    config["data"]["manifest_path"] = str(target_manifest)
    receipt = json.loads((layout_nc / "receipt.json").read_text())

    fast_nc = trial_env.get("E113_NC_FAST_RUNTIME_PRESET") == "1"
    env = replay.environment(
        "nc", source, phase_dir, layout_nc,
        fast_nc_preset=fast_nc, precision=args.precision, before=args.before,
    )
    env.update(trial_env)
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
        for opt_k in (
            "E113_DDP_BUCKET_MB",
            "E113_DDP_BUCKET_LIST_MB",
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
    if args.peak_window:
        env["FIELDSENSE_E113_PEAK_WINDOW"] = args.peak_window
    if args.rank_compute_telemetry:
        env["E113_RANK_COMPUTE_TELEMETRY_DIR"] = str(output / "rank-compute")

    proof = {
        "schema": "e113-nc-verified-long-run-v1",
        "precision": args.precision,
        "megakernel2": args.megakernel2,
        "before": bool(args.before),
        "output": str(output),
        "reference_run": str(ref_run),
        "layout_nc": str(layout_nc),
        "ranks_sha256": receipt["ranks_sha256"],
        "start_step": args.start_step,
        "stop_step": args.stop_step,
        "checkpoint_every_steps": args.checkpoint_every_steps,
        "preset": env["E113_OTHER_EXPERIMENT"],
        "kernel_mode": env.get("FIELDSENSE_E113_KERNEL_MODE"),
        "kernel_trials": trial_env,
        "fork_checkpoint": ckpt_info,
    }

    if args.check_only:
        print(json.dumps(proof, indent=2), flush=True)
        return

    replay.check_training_host(manifest_data)

    resume_ckpt_arg: str | None = None
    if args.resume_existing and phase_dir.is_dir():
        last_json = phase_dir / "checkpoints" / "last.json"
        if not last_json.is_file():
            raise ValueError(f"--resume-existing requested, but {last_json} not found")
        last_rec = json.loads(last_json.read_text())
        resume_ckpt_arg = str(phase_dir / "checkpoints" / last_rec["checkpoint"])
        print(f"Resuming existing run from {resume_ckpt_arg} (step {last_rec['step']})", flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
        phase_dir.mkdir(parents=True, exist_ok=False)
        if local_inv_root:
            handoff.write_json(target_manifest, manifest_data)
        else:
            shutil.copy2(raw_manifest_src, target_manifest)
        handoff.write_config(output / "nc.toml", config)
        if args.start_step > 0:
            target_fp = compute_target_data_fingerprint(output / "nc.toml", source)
            prefix_proof = seed_prefix_telemetry(
                ref_nc, phase_dir, args.start_step, target_fp, receipt["ranks_sha256"]
            )
            proof["target_data_fingerprint"] = target_fp
            proof["seeded_prefix"] = prefix_proof
            resume_ckpt_arg = str(args.checkpoint.resolve())
        handoff.write_json(output / "fork-launch.json", proof)

    command = [
        sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node=8", "--max-restarts=0", "--no-python",
        "/bin/bash", str(HERE / "rank-exec.sh"),
        sys.executable, "-B", str(HERE / "timed_worker.py"),
        "--precision", args.precision,
        "--config", str(output / "nc.toml"),
        "--stop-after-steps", str(args.stop_step),
    ]
    if resume_ckpt_arg is not None:
        command += ["--resume-from", resume_ckpt_arg]

    print(f"Launching 8-GPU NC run: steps {args.start_step + 1}..{args.stop_step} -> {output}", flush=True)
    subprocess.run(command, env=env, cwd=ROOT, check=True)

    interrupted_path = phase_dir / "interrupted.json"
    completed_path = phase_dir / "completed.json"
    status_path = completed_path if completed_path.is_file() else interrupted_path
    stopped = json.loads(status_path.read_text())
    if stopped["global_step"] != args.stop_step:
        raise RuntimeError(f"Expected stop at step {args.stop_step}, got {stopped}")

    if args.checkpoint_every_steps > 0 and args.stop_step % args.checkpoint_every_steps == 0:
        expected_ckpt = phase_dir / "checkpoints" / f"step-{args.stop_step:08d}.pt"
        if not expected_ckpt.is_file():
            raise RuntimeError(f"Expected saved checkpoint {expected_ckpt} is missing")

    summary = verify_and_summarize(ref_nc, phase_dir, args.start_step, args.stop_step, steady_skip=args.steady_skip)
    handoff.write_json(output / "verified-summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
