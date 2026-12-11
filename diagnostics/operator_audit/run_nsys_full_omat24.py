"""Capture an 8-GPU full-OMat24 Nsight Systems trace on Rank 0 and analyze SQLite bottlenecks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tomllib

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
FULL_OMAT = REPO_ROOT / "full-omat24"
HARNESS = REPO_ROOT / "matrix20261202" / "harness"
DEFAULT_LAYOUT = Path(
    "runs/e113-full-t16-t17/layouts-formal-orb-t16-guarded-c"
)
DEFAULT_DATA_JSON = Path(
    "runs/e113-full-t16-t17/runs-formal-orb-t16-guarded/before/data.json"
)


def find_nsys() -> str:
    for candidate in (
        os.environ.get("FIELDSENSE_NSYS"),
        "/opt/nvidia/nsight-systems/2025.5.1/bin/nsys",
        shutil.which("nsys"),
    ):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
    raise FileNotFoundError("nsys binary not found on host")


def union_duration_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    total = 0
    cur_s, cur_e = ordered[0]
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def analyze_sqlite(sqlite_path: Path, profile_dir: Path, warmup: int, steps: int) -> dict[str, object]:
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    cur = conn.cursor()

    tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = {}
    if "StringIds" in tables:
        strings = {row[0]: row[1] for row in cur.execute("SELECT id, value FROM StringIds")}

    # Extract step NVTX intervals from steps-rank-0.jsonl (monotonic_ns) AND NVTX_EVENTS (nsys clock)
    nvtx_steps: list[tuple[str, int, int]] = []
    nvtx_subranges: dict[str, list[int]] = defaultdict(list)
    if "NVTX_EVENTS" in tables:
        for start, end, text, text_id in cur.execute(
            "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end > start ORDER BY start"
        ):
            label = text if text is not None else strings.get(text_id, "")
            if not label.startswith("fieldsense/"):
                continue
            parts = label.split("/")
            if len(parts) == 2 and parts[1].startswith("step-"):
                nvtx_steps.append((parts[1], int(start), int(end)))
            elif len(parts) >= 3 and parts[1].startswith("step-"):
                sub = "/".join(parts[2:])
                nvtx_subranges[sub].append(int(end) - int(start))

    if nvtx_steps:
        win_start = nvtx_steps[0][1]
        win_end = nvtx_steps[-1][2]
        num_steps = len(nvtx_steps)
    else:
        row = cur.execute("SELECT MIN(start), MAX(end) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
        win_start, win_end = int(row[0]), int(row[1])
        num_steps = steps

    win_wall_ms = (win_end - win_start) / 1e6 / num_steps

    # Kernel analysis inside [win_start, win_end]
    compute_intervals: list[tuple[int, int]] = []
    nccl_intervals: list[tuple[int, int]] = []
    all_intervals: list[tuple[int, int]] = []
    kernel_stats: dict[str, list[int]] = defaultdict(list)
    stream_stats: dict[int, int] = defaultdict(int)

    for start, end, short_id, demangled_id, stream_id in cur.execute(
        "SELECT start, end, shortName, demangledName, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL "
        "WHERE end > ? AND start < ?",
        (win_start, win_end),
    ):
        s = max(int(start), win_start)
        e = min(int(end), win_end)
        if e <= s:
            continue
        dur = e - s
        short_name = strings.get(short_id, str(short_id))
        demangled = strings.get(demangled_id, short_name)
        all_intervals.append((s, e))
        stream_stats[int(stream_id)] += dur
        if "nccl" in short_name.lower() or "nccl" in demangled.lower():
            nccl_intervals.append((s, e))
            key = f"[NCCL] {short_name}"
        else:
            compute_intervals.append((s, e))
            # Distinguish important ATen template functors
            if "silu_backward_kernel" in demangled:
                key = "at::silu_backward_kernel"
            elif "silu_kernel" in demangled:
                key = "at::silu_kernel"
            elif "CUDAFunctor_add" in demangled or "CUDAFunctorOnSelf_add" in demangled:
                key = f"{short_name}<CUDAFunctor_add>"
            elif "GammaBetaBackward" in demangled:
                key = "at::GammaBetaBackward (RMSNorm dgamma)"
            elif "layer_norm_grad_input" in demangled:
                key = "at::layer_norm_grad_input (RMSNorm dx)"
            elif "vectorized_layer_norm_kernel" in demangled:
                key = "at::vectorized_layer_norm (RMSNorm/LN F)"
            elif "multi_tensor_apply_kernel" in demangled:
                if "LerpFunctor" in demangled:
                    key = "multi_tensor_apply<LerpFunctor> (AdamW/EMA)"
                elif "LpNormFunctor" in demangled:
                    key = "multi_tensor_apply<LpNormFunctor> (grad_norm)"
                elif "Sqrt" in demangled:
                    key = "multi_tensor_apply<Sqrt> (AdamW)"
                else:
                    key = f"multi_tensor_apply ({demangled[:80]}...)"
            else:
                key = short_name
        kernel_stats[key].append(dur)

    any_gpu_union_ms = union_duration_ns(all_intervals) / 1e6 / num_steps
    compute_union_ms = union_duration_ns(compute_intervals) / 1e6 / num_steps
    nccl_union_ms = union_duration_ns(nccl_intervals) / 1e6 / num_steps
    exposed_nccl_ms = any_gpu_union_ms - compute_union_ms
    gpu_idle_gap_ms = win_wall_ms - any_gpu_union_ms

    # Memcpy / Memset
    memcpy_ms = 0.0
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        row = cur.execute(
            "SELECT SUM(MIN(end, ?) - MAX(start, ?)) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ?",
            (win_end, win_start, win_start, win_end),
        ).fetchone()
        if row and row[0]:
            memcpy_ms = float(row[0]) / 1e6 / num_steps
    memset_ms = 0.0
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        row = cur.execute(
            "SELECT SUM(MIN(end, ?) - MAX(start, ?)) FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE end > ? AND start < ?",
            (win_end, win_start, win_start, win_end),
        ).fetchone()
        if row and row[0]:
            memset_ms = float(row[0]) / 1e6 / num_steps

    top_kernels = []
    for name, durs in sorted(kernel_stats.items(), key=lambda kv: sum(kv[1]), reverse=True)[:35]:
        arr = np.asarray(durs, dtype=np.float64) / 1e3  # us
        top_kernels.append(
            {
                "kernel": name,
                "calls_per_step": len(durs) / num_steps,
                "ms_per_step": float(arr.sum() / 1e3 / num_steps),
                "p50_us": float(np.median(arr)),
                "p95_us": float(np.percentile(arr, 95)),
            }
        )

    # Top-level NVTX phases (depth 1 and depth 2)
    phase_breakdown = []
    for sub, durs in sorted(nvtx_subranges.items(), key=lambda kv: sum(kv[1]), reverse=True):
        if sub.count("/") <= 1:
            phase_breakdown.append(
                {
                    "nvtx_range": sub,
                    "calls_per_step": len(durs) / num_steps,
                    "host_wall_ms_per_step": sum(durs) / 1e6 / num_steps,
                }
            )

    conn.close()
    return {
        "sqlite": str(sqlite_path),
        "captured_steps": num_steps,
        "rank0_step_wall_ms": win_wall_ms,
        "any_gpu_kernel_union_ms": any_gpu_union_ms,
        "compute_kernel_union_ms": compute_union_ms,
        "nccl_kernel_union_ms": nccl_union_ms,
        "exposed_nccl_non_overlapped_ms": exposed_nccl_ms,
        "gpu_idle_host_or_sync_gap_ms": gpu_idle_gap_ms,
        "memcpy_sum_ms": memcpy_ms,
        "memset_sum_ms": memset_ms,
        "gpu_active_pct": 100.0 * any_gpu_union_ms / win_wall_ms if win_wall_ms > 0 else 0.0,
        "compute_active_pct": 100.0 * compute_union_ms / win_wall_ms if win_wall_ms > 0 else 0.0,
        "nvtx_host_phases": phase_breakdown[:25],
        "top_35_kernels": top_kernels,
    }


def worker_entry() -> None:
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    cpu_ranges = os.environ["E113_CPUSETS"].split(",")
    start_cpu, end_cpu = map(int, cpu_ranges[local_rank].split("-"))
    os.sched_setaffinity(0, set(range(start_cpu, end_cpu + 1)))

    env = dict(os.environ)
    cmd = [sys.executable, "-B", str(HARNESS / "train_worker.py"), *sys.argv[2:]]
    if rank == 0:
        env["FIELDSENSE_PROFILE"] = "nsys"
        env["TMPDIR"] = str(Path(env["FIELDSENSE_NSYS_OUT"]))
        nsys = env["FIELDSENSE_NSYS"]
        out_prefix = Path(env["FIELDSENSE_NSYS_OUT"]) / "rank0"
        cmd = [
            nsys,
            "profile",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            "--wait=primary",
            f"--output={out_prefix}",
            *cmd,
        ]
    else:
        env["FIELDSENSE_PROFILE"] = "wall"
    os.execve(cmd[0], cmd, env)


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker-entry":
        worker_entry()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", default="/dev/shm/e113_nsys_nc_r8")
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--other-experiment", default="")
    parser.add_argument("--kernel-mode", default="")
    parser.add_argument("--stable-1p5x", action="store_true",
                        help="Enable the verified drift-free >=1.50x strict-FP32 NC recipe.")
    parser.add_argument("--kernel-trial", action="append", default=[])
    parser.add_argument("--extra-env-json", default="")
    parser.add_argument("--keep-work-dir", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(FULL_OMAT))
    import replay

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
    replay.check_training_host(json.loads(manifest_path.read_text()))
    phase_out = work_dir / "nc"
    config = replay.config_for_phase("nc", phase_out, manifest_path)
    cfg_path = work_dir / "nc.toml"
    replay.validate_config(cfg_path, config, handoff)

    selected_trials = list(args.kernel_trial)
    if args.stable_1p5x:
        for name in replay.STABLE_1P5X_NC_TRIALS:
            if name not in selected_trials:
                selected_trials.append(name)

    env = replay.environment(
        "nc",
        source,
        work_dir / "profile",
        args.layout.resolve() / "nc",
        fast_nc_preset=("nc-fast-runtime-preset" in selected_trials),
    )
    if args.other_experiment:
        env["E113_OTHER_EXPERIMENT"] = args.other_experiment
    if args.kernel_mode:
        env["FIELDSENSE_E113_KERNEL_MODE"] = args.kernel_mode
    for trial in selected_trials:
        phase, key = replay.TRIAL_FLAGS[trial]
        if phase != "nc":
            raise ValueError(f"Expected nc trial, got {trial}")
        env[key] = "nc" if key == replay.COLD_BUCKET_DISPATCH else "1"
    if args.extra_env_json:
        for k, v in json.loads(args.extra_env_json).items():
            env[str(k)] = str(v)

    nsys_dir = work_dir / "nsys"
    nsys_dir.mkdir(parents=True, exist_ok=True)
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
    report["kernel_trials"] = selected_trials

    report_out = Path(args.report_out).resolve()
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"\n=== Nsight Systems 8-GPU NC Breakdown ({report['captured_steps']} steady-state steps) ===\n"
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
    print("\n  --- Top 20 GPU Kernels ---", flush=True)
    for item in report["top_35_kernels"][:20]:
        print(
            f"    {item['kernel']:48s} : {item['ms_per_step']:6.2f} ms/step "
            f"({item['calls_per_step']:5.1f} calls, p50={item['p50_us']:6.1f} us)",
            flush=True,
        )

    if not args.keep_work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
