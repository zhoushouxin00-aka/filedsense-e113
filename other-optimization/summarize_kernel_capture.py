"""Print the eight-rank E113 CUPTI capture summary as JSON."""

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import mmap
from pathlib import Path
from statistics import fmean
from struct import Struct
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "matrix20261202" / "harness"))
from summarize_profile import width


KERNEL_RECORD = Struct("<QQQ")
NS_PER_MS = 1_000_000


def read_json(path):
    return json.loads(path.read_text())


def read_window(path, steps):
    records = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["step"]
            if step in steps:
                if step in records:
                    raise ValueError(f"Duplicate optimizer step {step} in {path}")
                records[step] = row
    if records.keys() != set(steps):
        raise ValueError(f"Incomplete optimizer step coverage in {path}")
    return records


def read_steps(capture, scope, reference, phase, manifest, proof):
    ranks = scope["gpu_count"]
    first, last = reference["sample_steps"]
    steps = range(first, last + 1)
    batch_counts = reference["microbatches_per_rank"]
    parent = manifest.get("c_parent") or {}
    warmstart = proof.get("warmstart") or {}
    if (
        manifest.get("ranks") != ranks
        or manifest.get("precision") != "fp32"
        or manifest.get("backend") != scope["capture_backend"]
        or manifest.get("profiled_rank") != 0
        or manifest.get("frozen_source_sha256") != scope["frozen_source_sha256"]
        or [manifest.get("microbatch_size")] * manifest["gradient_accumulation_steps"] != batch_counts
        or manifest.get("peak_memory_window") != ":".join(map(str, scope["main_steps"]))
        or parent.get("sha256") != reference["c_parent_sha256"]
        or warmstart.get("source_checkpoint_sha256") != reference["c_parent_sha256"]
        or proof.get("phase") != phase
        or proof.get("precision_contract") != "strict-fp32-v1"
        or proof.get("parameter_count") != scope["parameter_count"]
        or proof.get("profiled_steps") != list(steps)
        or proof.get("microbatch_structure_count_by_rank") != batch_counts
        or proof.get("baseline_rank_steps_compared") != len(steps) * ranks
        or proof.get("same_rank_local_sample_ids_as_baseline") is not True
        or proof.get("local_optimization") != manifest.get("local_optimization")
    ):
        raise ValueError("Capture metadata does not prove the eight-rank strict FP32 E113 protocol")

    digest = sha256()
    telemetry = []
    for rank in range(ranks):
        records = read_window(capture / f"steps-rank-{rank}.jsonl", steps)
        for step in steps:
            row = records[step]
            batches = [batch["system_ids"] for batch in row["consumed"]]
            if list(map(len, batches)) != batch_counts:
                raise ValueError(f"Incorrect batch dimensions for rank {rank}, step {step}")
            if not 0 < row["start_ns"] < row["end_ns"]:
                raise ValueError(f"Invalid wall interval for rank {rank}, step {step}")
            content = json.dumps([rank, step, batches], ensure_ascii=True, separators=(",", ":"))
            digest.update(content.encode("ascii") + b"\n")
        telemetry.append(records)
    if digest.hexdigest() != reference["ordered_rank_samples_sha256"]:
        raise ValueError("Rank-local ordered samples differ from the fixed E113 workload")
    return telemetry


def step_ranges(telemetry, steps):
    ranges = []
    wall = {}
    for step in steps:
        marker = f"step-{step:06d}"
        rank_zero = telemetry[0][step]
        spans = [(start, end) for name, start, end, _ in rank_zero["ranges"] if name == marker]
        if len(spans) != 1 or not 0 < spans[0][0] < spans[0][1]:
            raise ValueError(f"Expected a single rank-0 range for optimizer step {step}")
        if ranges and spans[0][0] < ranges[-1][1]:
            raise ValueError(f"Overlapping rank-0 ranges at optimizer step {step}")
        ranges.append(spans[0])
        start = min(rank[step]["start_ns"] for rank in telemetry)
        end = max(rank[step]["end_ns"] for rank in telemetry)
        wall[step] = end - start
    return ranges, wall


def gpu_compute(capture, steps, ranges):
    metadata = read_json(capture / "rank0.kernels.json")
    binary = capture / "rank0.kernels.bin"
    count = metadata["records"]
    if (
        metadata.get("clock") != "CLOCK_MONOTONIC"
        or metadata.get("format") != "uint64 triples: start ns, end ns, NCCL flag"
        or metadata.get("dropped") != 0
        or metadata.get("invalid") != 0
        or count <= 0
        or binary.stat().st_size != count * KERNEL_RECORD.size
    ):
        raise ValueError("Invalid or incomplete rank-0 CUPTI activity file")

    endings = [end for _, end in ranges]
    intervals = [[] for _ in steps]
    seen_nccl = [False for _ in steps]
    with binary.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for begin, finish, nccl in KERNEL_RECORD.iter_unpack(data):
            if not 0 < begin <= finish or nccl not in (0, 1):
                raise ValueError("Invalid kernel activity record in rank0.kernels.bin")
            index = bisect_right(endings, begin)
            while index < len(ranges):
                start, end = ranges[index]
                if finish <= start:
                    break
                if nccl:
                    seen_nccl[index] = True
                else:
                    intervals[index].append((max(start, begin), min(end, finish)))
                index += 1

    compute = {}
    for step, spans, has_nccl in zip(steps, intervals, seen_nccl, strict=True):
        if len(spans) < 1000 or not has_nccl:
            raise ValueError(f"Too few kernel activities aligned to optimizer step {step}")
        compute[step] = width(spans)
    return compute


def peak_memory(capture, steps, ranks):
    allocated = reserved = 0
    for rank in range(ranks):
        records = read_window(capture / f"peak-memory-rank-{rank}.jsonl", steps)
        for row in records.values():
            current_allocated = row["allocated_bytes"]
            current_reserved = row["reserved_bytes"]
            if not 0 < current_allocated <= current_reserved:
                raise ValueError(f"Invalid peak memory for rank {rank}, step {row['step']}")
            allocated = max(allocated, current_allocated)
            reserved = max(reserved, current_reserved)
    return {"peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved}


def summarize(capture):
    evidence = read_json(ROOT / "evidence" / "kernel-selection.json")
    scope = evidence["scope"]
    manifest = read_json(capture / "capture.json")
    proof = read_json(capture / "profile-model.json")
    phase = manifest["phase"]
    reference = evidence["mfu_reference"][phase]
    telemetry = read_steps(capture, scope, reference, phase, manifest, proof)
    windows = {key: range(scope[f"{key}_steps"][0], scope[f"{key}_steps"][1] + 1)
               for key in ("main", "holdout")}
    steps = sorted(set().union(*windows.values()))
    ranges, wall = step_ranges(telemetry, steps)
    compute = gpu_compute(capture, steps, ranges)
    if any(compute[step] > wall[step] for step in steps):
        raise ValueError("Non-NCCL GPU time exceeds the synchronized wall interval")

    summary = {}
    for key, window in windows.items():
        wall_ns = fmean(wall[step] for step in window)
        compute_ns = fmean(compute[step] for step in window)
        summary[key] = {
            "steps": [window.start, window.stop - 1],
            "wall_ms": wall_ns / NS_PER_MS,
            "compute_ms": compute_ns / NS_PER_MS,
            "compute_share_pct": 100 * compute_ns / wall_ns,
        }

    main = windows["main"]
    main_seconds = sum(wall[step] for step in main) / 1_000_000_000
    flops = reference["logical_model_flops"]
    peak = reference["distributed_fp32_peak_flops_per_second"]
    summary["main"]["model_mfu_pct"] = 100 * flops / (peak * main_seconds)
    summary["main"].update(peak_memory(capture, main, scope["gpu_count"]))
    return {
        "capture": str(capture),
        "phase": phase,
        "local_optimization": manifest["local_optimization"],
        "custom_kernels": manifest["custom_kernels"],
        "ordered_rank_samples_sha256": reference["ordered_rank_samples_sha256"],
        "logical_model_flops": flops,
        "distributed_fp32_peak_flops_per_second": peak,
        "windows": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="directory from run-kernels.sh")
    args = parser.parse_args()
    try:
        result = summarize(args.capture.resolve(strict=True))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
