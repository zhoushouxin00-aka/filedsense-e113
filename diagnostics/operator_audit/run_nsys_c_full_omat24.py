"""Capture an 8-GPU full-OMat24 C-stage Nsight Systems trace on Rank 0 and analyze SQLite bottlenecks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
FULL_OMAT = REPO_ROOT / "full-omat24"
DIAG_DIR = Path(__file__).resolve().parent
EXP_ROOT = Path(
    "runs/e113-full-t16-t17"
)
DEFAULT_LAYOUT = EXP_ROOT / "layouts-formal-orb-t16-guarded-c"
DEFAULT_DATA_JSON = EXP_ROOT / "runs-formal-orb-t16-guarded" / "before" / "data.json"
DEFAULT_NC_CKPT = EXP_ROOT / "runs-formal-orb-t16-guarded" / "before" / "nc" / "checkpoints" / "ema" / "step-00050000.pt"

sys.path[:0] = [str(DIAG_DIR), str(FULL_OMAT)]
import launch_c_from_nc_checkpoint as launch_c
import replay
from run_nsys_full_omat24 import analyze_sqlite, find_nsys, worker_entry


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker-entry":
        worker_entry()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="/dev/shm/e113_nsys_c")
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--nc-checkpoint", type=Path, default=DEFAULT_NC_CKPT)
    parser.add_argument("--mode", choices=("before", "kernels"), default="kernels")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--other-experiment", default="")
    parser.add_argument("--kernel-mode", default="")
    parser.add_argument("--legacy-kernels", action="store_true")
    parser.add_argument("--extra-env-json", default="")
    parser.add_argument("--unset-env", action="append", default=[])
    parser.add_argument("--set-env", action="append", default=[])
    parser.add_argument("--keep-work-dir", action="store_true")
    args = parser.parse_args()

    nsys = find_nsys()
    handoff = replay.load_handoff()
    source = replay.stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]

    work_dir = Path(args.work_dir).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = work_dir / "data.json"
    shutil.copy2(DEFAULT_DATA_JSON, manifest_path)
    manifest = json.loads(manifest_path.read_text())
    replay.check_training_host(manifest)

    parent = launch_c.validate_nc_parent_checkpoint(args.nc_checkpoint.resolve(), handoff)
    phase_out = work_dir / "c"
    phase_out.mkdir(parents=True, exist_ok=True)
    config = replay.config_for_phase("c", phase_out, manifest_path, parent)
    config["optimizer"]["learning_rate"] = float(args.learning_rate)
    cfg_path = work_dir / "c.toml"
    replay.validate_config(cfg_path, config, handoff)

    layout_c = args.layout.resolve() / "c"
    env, trial_env = launch_c.build_c_environment(
        args.mode, source, work_dir / "profile", layout_c, legacy_kernels=args.legacy_kernels
    )
    if args.other_experiment:
        env["E113_OTHER_EXPERIMENT"] = args.other_experiment
    if args.kernel_mode:
        env["FIELDSENSE_E113_KERNEL_MODE"] = args.kernel_mode
    if args.extra_env_json:
        for k, v in json.loads(args.extra_env_json).items():
            if v is None:
                env.pop(str(k), None)
                trial_env.pop(str(k), None)
            else:
                env[str(k)] = str(v)
                trial_env[str(k)] = str(v)
    for k in args.unset_env:
        env.pop(str(k), None)
        trial_env.pop(str(k), None)
    for kv in args.set_env:
        k, v = kv.split("=", 1)
        env[k] = v
        trial_env[k] = v

    nsys_dir = work_dir / "nsys"
    nsys_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "profile").mkdir(parents=True, exist_ok=True)
    env.update(
        FIELDSENSE_NSYS=nsys,
        FIELDSENSE_NSYS_OUT=str(nsys_dir),
        FIELDSENSE_PROFILE_WARMUP=str(args.warmup),
        FIELDSENSE_PROFILE_STEPS=str(args.steps),
    )

    total_stop = args.warmup + args.steps + 1
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        "--max-restarts=0",
        "--no-python",
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--worker-entry",
        "--precision",
        "fp32",
        "--config",
        str(cfg_path),
        "--stop-after-steps",
        str(total_stop),
    ]
    subprocess.run(cmd, env=env, cwd=REPO_ROOT, check=True)

    rep_path = nsys_dir / "rank0.nsys-rep"
    sqlite_path = nsys_dir / "rank0.sqlite"
    subprocess.run(
        [nsys, "export", "--type=sqlite", "--force-overwrite=true", f"--output={sqlite_path}", str(rep_path)],
        check=True,
    )

    report = analyze_sqlite(sqlite_path, work_dir / "profile", args.warmup, args.steps)
    report["other_experiment"] = env.get("E113_OTHER_EXPERIMENT")
    report["kernel_mode"] = env.get("FIELDSENSE_E113_KERNEL_MODE")
    report["kernel_trials"] = trial_env

    report_out = Path(args.report_out).resolve()
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"\n=== Nsight Systems 8-GPU C Breakdown ({report['captured_steps']} steady-state steps) ===\n"
        f"  Rank-0 Step Wall   : {report['rank0_step_wall_ms']:6.2f} ms/step\n"
        f"  Any GPU Busy Union : {report['any_gpu_kernel_union_ms']:6.2f} ms/step ({report['gpu_active_pct']:.1f}%)\n"
        f"  Compute Busy Union : {report['compute_kernel_union_ms']:6.2f} ms/step ({report['compute_active_pct']:.1f}%)\n"
        f"  NCCL Busy Union    : {report['nccl_kernel_union_ms']:6.2f} ms/step "
        f"(Exposed non-overlapped: {report['exposed_nccl_non_overlapped_ms']:5.2f} ms)\n"
        f"  GPU Idle / Sync Gap: {report['gpu_idle_host_or_sync_gap_ms']:6.2f} ms/step\n"
        f"  Memcpy / Memset    : {report['memcpy_sum_ms']:5.2f} / {report['memset_sum_ms']:5.2f} ms/step\n",
        flush=True,
    )
    print("  --- Top NVTX Host Phases ---", flush=True)
    for item in report["nvtx_host_phases"][:15]:
        print(f"    {item['nvtx_range']:36s} : {item['host_wall_ms_per_step']:6.2f} ms/step", flush=True)
    print("\n  --- Top 25 GPU Kernels ---", flush=True)
    for item in report["top_35_kernels"][:25]:
        print(
            f"    {item['kernel']:48s} : {item['ms_per_step']:6.2f} ms/step "
            f"({item['calls_per_step']:5.1f} calls, p50={item['p50_us']:6.1f} us)",
            flush=True,
        )

    if not args.keep_work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
