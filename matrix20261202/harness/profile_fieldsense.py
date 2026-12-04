"""Profile the original FieldSense batch shape and loader pipeline on 8 DDP ranks."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from train_precision import load_handoff, resolved_config, stage_frozen_source
from train_worker import HANDOFF_ROOT, PRECISIONS, worker_environment


ROOT = Path(__file__).resolve().parent


def nsys_path():
    configured = os.environ.get("FIELDSENSE_NSYS")
    candidates = [configured, "/opt/nvidia/nsight-systems/2025.5.1/bin/nsys", shutil.which("nsys")]
    for path in candidates:
        if path and Path(path).is_file() and os.access(path, os.X_OK):
            return str(Path(path).resolve())
    return None


def worker():
    env = os.environ.copy()
    rank = int(env.get("RANK", "0"))
    if cpusets := env.get("E113_CPUSETS"):
        local_rank = int(env["LOCAL_RANK"])
        start, end = map(int, cpusets.split(",")[local_rank].split("-"))
        cpus = set(range(start, end + 1))
        if not cpus or not cpus.issubset(os.sched_getaffinity(0)):
            raise ValueError(f"E113 rank {rank} CPU range {start}-{end} is unavailable")
        os.sched_setaffinity(0, cpus)
        print(f"E113 rank {rank} bound to CPUs {start}-{end}", flush=True)
    backend = env["FIELDSENSE_PROFILE_BACKEND"]
    env["FIELDSENSE_PROFILE"] = "wall"
    worker_command = [sys.executable, "-B", str(ROOT / "train_worker.py"), *sys.argv[2:]]
    if rank == int(env.get("FIELDSENSE_TRACE_RANK", "0")):
        env["FIELDSENSE_PROFILE"] = backend
        if backend == "nsys":
            nsys = env["FIELDSENSE_NSYS"]
            work = Path(env["FIELDSENSE_PROFILE_PATH"])
            worker_command = [
                nsys, "profile", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                "--force-overwrite=true", "--wait=primary", f"--output={work / f'rank{rank}'}",
                *worker_command,
            ]
    os.execve(worker_command[0], worker_command, env)


def archived_parent():
    record = json.loads((HANDOFF_ROOT / "handoff" / "inputs" / "c-parent.json").read_text())
    return Path(record["parent"]), record["sha256"]


def read_rank_inputs(path, first_step, last_step):
    with path.open() as stream:
        rows = (json.loads(line) for line in stream)
        return {
            row["step"]: [batch["system_ids"] for batch in row["consumed"]]
            for row in rows if first_step <= row["step"] <= last_step
        }


def verify_capture(output, args, batch_size, accumulation):
    start = args.warmup + 2
    end = args.warmup + args.steps
    steps = set(range(start, end + 1))
    expected_counts = [batch_size] * accumulation
    comparison = None if not args.baseline_inputs else True
    compared = 0
    for rank in range(args.gpus):
        name = f"steps-rank-{rank}.jsonl"
        measured = read_rank_inputs(output / name, start, end)
        if set(measured) != steps or any(
            [len(batch) for batch in batches] != expected_counts for batches in measured.values()
        ):
            raise RuntimeError(f"Rank {rank} has unexpected step coverage or measured microbatch sizes")
        if args.baseline_inputs:
            target = read_rank_inputs(args.baseline_inputs / name, start, end)
            comparison = comparison and target == measured
            compared += len(set(target) & set(measured))

    repro = json.loads((output / args.phase / "repro.json").read_text())
    init = repro["provenance"]["initialization"]
    precision = repro["provenance"]["precision"]
    if precision.get("contract") != "strict-fp32-v1":
        raise RuntimeError(f"Expected strict FP32, saw {precision.get('contract')}")
    if precision["rank_verification"]["world_size"] != args.gpus:
        raise RuntimeError(f"Incorrect precision verification rank count: {precision['rank_verification']}")
    if args.expected_parameters is not None and init["parameter_count"] != args.expected_parameters:
        raise RuntimeError(f"Expected {args.expected_parameters:,} parameters, measured {init['parameter_count']:,}")
    report = {
        "phase": args.phase,
        "parameter_count": init["parameter_count"],
        "trainable_parameter_count": init["trainable_parameter_count"],
        "processor": init["processor"],
        "profiled_steps": sorted(steps),
        "microbatch_structure_count_by_rank": expected_counts,
        "effective_global_batch": batch_size * accumulation * args.gpus,
        "baseline_rank_steps_compared": compared,
        "same_rank_local_sample_ids_as_baseline": comparison,
        "warmstart": init.get("warmstart"),
        "precision_contract": precision["contract"],
    }
    path = output / "profile-model.json"
    with path.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--phase", choices=("nc", "c"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--backend", choices=("auto", "nsys", "events", "wall", "cupti", "cupti-minimal"), default="auto")
    parser.add_argument("--c-parent", type=Path, help="Same-size NC EMA checkpoint for C")
    parser.add_argument("--c-parent-sha256", help="Expected SHA-256 for the explicit C checkpoint")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--edge-width", type=int, default=96)
    parser.add_argument("--microbatch-size", type=int, help="Explicit OOM fallback; default NC 128, C 64")
    parser.add_argument("--detail", action="store_true", help="Emit autograd and per-block NVTX for a separate run")
    parser.add_argument("--expected-parameters", type=int, help="Check the measured size against a planned parameter count")
    parser.add_argument("--baseline-inputs", type=Path, help="Validate rank-local sample IDs against a baseline capture")
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 2 or not 1 <= args.gpus <= 8:
        parser.error("Need at least one warmup, two profiled steps, and 1 to 8 GPUs")
    if args.depth < 2 or args.depth % 2 or args.edge_width < 8 or args.edge_width % 8:
        parser.error("E113 uses positive even depth and edge width divisible by 8")
    if args.microbatch_size is not None and args.microbatch_size <= 0:
        parser.error("A microbatch must contain at least one structure")
    if args.phase == "c" and (args.depth, args.edge_width) != (4, 96) and not args.c_parent:
        parser.error("C for a scaled variant requires a same-size --c-parent")
    if args.c_parent_sha256 and (args.phase != "c" or not args.c_parent):
        parser.error("--c-parent-sha256 requires C with an explicit --c-parent")
    nsys = nsys_path()
    if args.backend == "nsys" and not nsys:
        parser.error("No executable Nsight Systems binary was located")
    backend = ("nsys" if nsys else "events") if args.backend == "auto" else args.backend
    trace_rank = int(os.environ.get("FIELDSENSE_TRACE_RANK", "0"))
    if not 0 <= trace_rank < args.gpus or (trace_rank and backend != "nsys"):
        parser.error("Nonzero trace rank is available only for Nsight diagnostics on a configured rank")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    handoff = load_handoff()
    source = stage_frozen_source(handoff)
    parent = None
    if args.phase == "c":
        checkpoint, expected = (args.c_parent, args.c_parent_sha256) if args.c_parent else archived_parent()
        checkpoint = checkpoint.resolve(strict=True)
        digest = handoff.sha256(checkpoint)
        if expected is not None and expected != digest:
            raise ValueError("The NC parent does not match the expected SHA-256")
        parent = {"checkpoint": str(checkpoint), "sha256": digest}
    # Keep the full input distribution, per-rank microbatch, accumulation, data
    # augmentation, sampler, and workers. Disable only validation and checkpoint
    # intervals within the timing window, leaving the planned LR horizon intact.
    recipe = SimpleNamespace(mode="full", precision=args.precision, gpus=args.gpus)
    config = resolved_config(handoff, args.phase, recipe, output, parent)
    model = config["model"]
    model.update(
        num_message_passing_steps=args.depth,
        pet_edge_width=args.edge_width,
        pet_node_width=4 * args.edge_width,
    )
    data = config["data"]
    if args.microbatch_size is not None:
        data["max_structures_per_batch"] = args.microbatch_size
    runtime = config["runtime"]
    runtime.update(
        explicit_validation_steps=[], validate_final_step=False,
        checkpoint_every_steps=0, log_every_steps=50,
    )
    if os.environ.get("E113_OTHER_AUDIT_DETERMINISTIC") == "1":
        if not os.environ.get("E113_OTHER_AUDIT_DIR"):
            raise ValueError("Determinism is reserved for the separate numerical audit")
        runtime["deterministic_algorithms"] = True
    config_path = output / "profile.toml"
    handoff.write_config(config_path, config)
    handoff.write_json(output / "capture.json", {
        "precision": args.precision, "phase": args.phase, "ranks": args.gpus,
        "warmup": args.warmup, "steps": args.steps, "backend": backend, "c_parent": parent,
        "nsys_executable": nsys if backend == "nsys" else None,
        "profiled_rank": trace_rank,
        "local_optimization": os.environ.get("E113_OTHER_EXPERIMENT"),
        "custom_kernels": os.environ.get("FIELDSENSE_E113_KERNEL_MODE"),
        "peak_memory_window": os.environ.get("FIELDSENSE_E113_PEAK_WINDOW"),
        "profile_markers": ("step-and-sample-ids" if backend == "cupti-minimal"
                            else "detailed" if args.detail else "baseline-light"),
        "model": {"depth": args.depth, "edge_width": args.edge_width,
                  "node_width": 4 * args.edge_width,
                  "expected_parameters": args.expected_parameters,
                  "sequence": model["pet_local_sequence"], "block_recipe": model["pet_block_recipe"]},
        "microbatch_size": data["max_structures_per_batch"],
        "gradient_accumulation_steps": runtime["gradient_accumulation_steps"],
        "baseline_inputs": str(args.baseline_inputs.resolve()) if args.baseline_inputs else None,
        "frozen_source_sha256": handoff.SOURCE_SHA,
        "hostname": os.uname().nodename,

    })
    env = worker_environment(args.precision)
    env.update(
        FIELDSENSE_PROFILE_BACKEND=backend,
        FIELDSENSE_PROFILE_DETAIL=str(int(args.detail)),
        FIELDSENSE_TRAINING_SOURCE=str(source),

        FIELDSENSE_PROFILE_WARMUP=str(args.warmup),
        FIELDSENSE_PROFILE_STEPS=str(args.steps),
        FIELDSENSE_NSYS=nsys or "",
    )
    command = [sys.executable, "-B"]
    if args.gpus > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--max_restarts=0",
                    f"--nproc_per_node={args.gpus}"]
    command += [
        str(Path(__file__).resolve()), "worker",
        "--precision", args.precision, "--config", str(config_path),
        "--stop-after-steps", str(args.warmup + args.steps + 1),
    ]
    print(shlex.join(command), flush=True)
    # Keep per-window worker writes and CUPTI buffers on the node-local disk.
    # Preserve partial traces on failure as well as the successful capture.
    with TemporaryDirectory(prefix="fieldsense-profile-", dir="/tmp") as work:
        env["FIELDSENSE_PROFILE_PATH"] = work
        scratch = Path(work)
        if env.get("FIELDSENSE_LOCAL_NCCL_LOGS") == "1":
            env["NCCL_DEBUG_FILE"] = str(scratch / "nccl-%h-%p.log")
        try:
            with (output / "profile-console.log").open("x") as log:
                subprocess.run(command, cwd=HANDOFF_ROOT, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if backend == "nsys":
                subprocess.run([nsys, "export", "--type=sqlite", "--force-overwrite=true",
                                f"--output=rank{trace_rank}.sqlite", f"rank{trace_rank}.nsys-rep"],
                               cwd=scratch, check=True)
        finally:
            for item in scratch.iterdir():
                if item.is_file():
                    shutil.copy2(item, output / item.name)
    if backend != "cupti-minimal" and trace_rank == 0:
        subprocess.run([sys.executable, "-B", str(ROOT / "summarize_profile.py"), str(output)], check=True)
    verify_capture(output, args, data["max_structures_per_batch"], runtime["gradient_accumulation_steps"])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker()
    else:
        main()
