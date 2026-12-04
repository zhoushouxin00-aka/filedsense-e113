#!/usr/bin/env python3
"""Compare E113 Nsight Systems captures using one rank-0 event partition."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import heapq
import json
from pathlib import Path
import re
import sqlite3
from statistics import correlation, fmean, median
import tomllib

STEP = re.compile(r"^fieldsense/step-(\d+)(?=/|$)")
BLOCK = re.compile(r"/pet_processor/block-(\d+)(?=/|$)")
LAUNCH = {"cudaLaunchKernel", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC"}
SYNC = {"cudaMemcpy", "cuMemcpy", "cudaFree"}
MS = 1_000_000
PARTITION = (
    "compute", "ddp_grad", "nccl_fp64_outside_loss", "nccl_fp64_other", "nccl_other",
    "gpu_copy_or_memset", "cpu_launch_exposed", "cpu_sync_exposed", "graph_wait_exposed",
    "loader_wait_exposed", "cuda_load_exposed", "cuda_lazy_or_jit_exposed", "remaining_host_or_idle",
)
SCOPE_TAGS = (
    "data_wait", "h2d", "input_checks", "gradient_checks", "gradient_metrics", "gradient_clip",
    "adamw", "ema", "logging",
)
BLOCK_TAGS = (
    ("edge_geometry_reinjection", "geometry_reinjection"), ("edge_token_pack", "token_pack"),
    ("ffn", "ffn"), ("reverse_fusion", "reverse_fusion"),
    ("block_output_mask", "output_mask"), ("edge_attention", "edge_attention"),
)
GRAPH_TAGS = {"gpu_bucket_metadata", "gpu_reverse_edge_index", "gpu_reverse_edge_index_and_check"}


def rows(path):
    with path.open() as source:
        yield from map(json.loads, source)


def merge(spans):
    bounds = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if bounds and start <= bounds[-1][1]:
            bounds[-1][1] = max(bounds[-1][1], end)
        else:
            bounds.append([start, end])
    return bounds


def clip(spans, start, end):
    return [(max(a, start), min(b, end)) for a, b in spans if a < end and b > start]


def width(spans):
    return sum(b - a for a, b in merge(spans))


def intersect(left, right):
    left, right = merge(left), merge(right)
    i = j = 0
    result = []
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) < min(b, d):
            result.append((max(a, c), min(b, d)))
        if b < d:
            i += 1
        else:
            j += 1
    return result


def split(spans, begin, end, priority=PARTITION):
    """Partition the step without double-counting concurrent activities."""
    endpoints = defaultdict(Counter)
    endpoints[begin]
    endpoints[end]
    for kind, ranges in spans.items():
        for start, finish in merge(clip(ranges, begin, end)):
            endpoints[start][kind] += 1
            endpoints[finish][kind] -= 1
    active = Counter()
    output = defaultdict(list)
    previous = begin
    for timestamp, changes in sorted(endpoints.items()):
        if timestamp > previous:
            kind = next((label for label in priority if active[label]), "remaining_host_or_idle")
            output[kind].append((previous, timestamp))
        active.update(changes)
        previous = timestamp
    return output


class RangeIndex:
    """Return the innermost active scope for the launch thread and time."""

    def __init__(self, entries):
        by_thread = defaultdict(list)
        for entry in entries:
            by_thread[entry[2]].append(entry)
        self.indices = {tid: self._index(items) for tid, items in by_thread.items()}
        self.fallback = self._index(entries)

    @staticmethod
    def _index(entries):
        events = defaultdict(list)
        for start, end, _, name in entries:
            events[start].append((-start, end, name))
            events[end]
        active = []
        timestamps = sorted(events)
        names = []
        for timestamp in timestamps:
            for item in events[timestamp]:
                heapq.heappush(active, item)
            while active and active[0][1] <= timestamp:
                heapq.heappop(active)
            names.append(active[0][2] if active else None)
        return timestamps, names

    @staticmethod
    def _at(index, timestamp):
        times, names = index
        i = bisect_right(times, timestamp) - 1
        return names[i] if i >= 0 else None

    def at(self, timestamp, tid):
        local = self.indices.get(tid)
        return (self._at(local, timestamp) if local else None) or self._at(self.fallback, timestamp)


def read_telemetry(capture, selected, rank_count):
    steps = defaultdict(dict)
    for path in sorted(capture.glob("steps-rank-*.jsonl")):
        rank = int(path.stem.rsplit("-", 1)[-1])
        worker_batches = defaultdict(list)
        for file in capture.glob(f"loader-rank-{rank}-pid-*.jsonl"):
            for batch in rows(file):
                worker_batches[tuple(batch["system_ids"])].append(batch)
        for step in rows(path):
            number = step["step"]
            if number not in selected:
                continue
            if rank in steps[number]:
                raise ValueError(f"Duplicate telemetry for step {number}, rank {rank}")
            worker_cpu = Counter()
            graph_wait = []
            batches_seen = []
            for batch in step["consumed"]:
                ids = tuple(batch["system_ids"])
                matches = [record for record in worker_batches[ids] if record["end_ns"] <= batch["end_ns"]]
                if not matches:
                    continue
                worker_record = max(matches, key=lambda record: record["end_ns"])
                graph = []
                for kind, a, b, cpu in worker_record["spans"]:
                    worker_cpu[kind] += cpu
                    if kind == "graph":
                        graph.append((a, b))
                exposed = clip(graph, batch["start_ns"], batch["end_ns"])
                graph_wait.extend(exposed)
                batches_seen.append({
                    "graph_wait_ns": width(exposed),
                    "ready_margin_ns": batch["start_ns"] - worker_record["end_ns"],
                })
            step.update(worker_cpu_ns=worker_cpu, graph_wait_spans=graph_wait, worker_matches=batches_seen)
            steps[number][rank] = step
    for number in sorted(selected):
        if sorted(steps[number]) != list(range(rank_count)):
            raise ValueError(f"Missing configured ranks for optimizer step {number}: {sorted(steps[number])}")
    return steps


def labels(path):
    parts = path.split("/")
    if "autograd_grad" in parts and "forward_and_loss" in parts:
        return "backward1"
    if "loss_backward" in parts:
        return "backward2"
    if "forward_and_loss" in parts:
        return "forward_and_loss"
    for key in SCOPE_TAGS:
        if key in parts:
            return key
    return "other_training"


def is_nccl(name):
    return "nccl" in name.lower()


def nccl_group(path, name):
    if "loss_backward" in path and re.search(r"allreduce[^()]*_f32", name, re.I):
        return "ddp_grad"
    if re.search(r"allreduce[^()]*_f64", name, re.I):
        if "forward_and_loss" in path or "logging" in path:
            return "nccl_fp64_other"
        return "nccl_fp64_outside_loss"
    return "nccl_other"


def percentile(values, percent):
    sorted_values = sorted(values)
    at = (len(sorted_values) - 1) * percent
    floor = int(at)
    return sorted_values[floor] + (at - floor) * (sorted_values[min(floor + 1, len(values) - 1)] - sorted_values[floor])


def api_name(name):
    return re.sub(r"_v\d+$", "", name)


def sqlite_events(path):
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        strings = dict(db.execute("SELECT id, value FROM StringIds"))
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ranges = []
        found_autograd = False
        for a, b, tid, text, text_id in db.execute(
            "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end > start ORDER BY start"
        ):
            name = text or strings.get(text_id, "")
            if STEP.match(name):
                ranges.append((a, b, tid, name))
            elif name.startswith("autograd::engine::evaluate_function"):
                found_autograd = True
        apis = {}
        for part in ("RUNTIME", "DRIVER"):
            table = f"CUPTI_ACTIVITY_KIND_{part}"
            if table in tables:
                for a, b, tid, correlation, name in db.execute(
                    f"SELECT start,end,globalTid,correlationId,nameId FROM {table}"
                ):
                    record = (a, b, tid, api_name(strings[name]))
                    # Nsight may export both runtime wrapper and driver entry. Use
                    # the outer call for the correlation and time-union for API spans.
                    apis.setdefault(correlation, []).append(record)
        kernels = []
        for a, b, corr, sid, name, stream, gx, gy, gz, bx, by, bz, reg, static, dynamic in db.execute(
            "SELECT start,end,correlationId,shortName,demangledName,streamId,gridX,gridY,gridZ,"
            "blockX,blockY,blockZ,registersPerThread,staticSharedMemory,dynamicSharedMemory "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ):
            kernels.append((a, b, corr, strings[sid], strings[name], stream, gx * gy * gz, bx * by * bz,
                            reg, (static or 0) + (dynamic or 0)))
        gpu_memory = [
            (a, b, corr, "gpu_copy" if part == "MEMCPY" else "gpu_memset")
            for part in ("MEMCPY", "MEMSET") if f"CUPTI_ACTIVITY_KIND_{part}" in tables
            for a, b, corr in db.execute(f"SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_{part}")
        ]
        loading = []
        if "CUPTI_ACTIVITY_KIND_OVERHEAD" in tables:
            loading = [(a, b, kind) for a, b, kind in db.execute(
                "SELECT start,end,overheadType FROM CUPTI_ACTIVITY_KIND_OVERHEAD WHERE overheadType IN (2,6,7)"
            )]
        hardware = {
            field: next(iter(values)) if len(values) == 1 else sorted(values)
            for field, i in (("gpu_name", 0), ("sm_count", 1), ("architecture_major", 2), ("architecture_minor", 3),
                             ("threads_per_warp", 4), ("max_warps_per_sm", 5), ("max_registers_per_sm", 6),
                             ("max_shmem_per_sm", 7), ("max_blocks_per_sm", 8))
            if (values := {row[i] for row in db.execute(
                "SELECT name,smCount,computeMajor,computeMinor,threadsPerWarp,maxWarpsPerSm,"
                "maxRegistersPerSm,maxShmemPerSm,maxBlocksPerSm FROM TARGET_INFO_GPU"
            ) if row[i] is not None})
        }
        return ranges, found_autograd, apis, kernels, gpu_memory, loading, hardware


def format_kernel(name):
    # Display naming matches the earlier paired GPU-kernel / CPU-API pies.
    if name.startswith("ncclDevKernel_"):
        return "NCCL " + name.split("(")[0].removeprefix("ncclDevKernel_").removesuffix("_RING_LL")
    if match := re.search(r"cutlass::Kernel\d*<([^>]+)>", name):
        return match[1].removeprefix("cutlass_80_")
    if name.startswith("sm") and ("gemm" in name or "xmma" in name):
        return name.split("(")[0][:55]
    head = re.split(r"<|\(", name, maxsplit=1)[0].split("::")[-1].removeprefix("void ")
    if any(x in name for x in ("BFloat16", "bfloat16", "__nv_bfloat16")):
        suffix = " [BF16]"
    elif re.search(r"(?:<|, )float(?:,|>)", name):
        suffix = " [FP32]"
    elif re.search(r"(?:<|, )double(?:,|>)", name):
        suffix = " [FP64]"
    else:
        suffix = ""
    entry = head.replace("_kernel", "").replace("KernelTemplate", "").replace("BackwardCUDA", " backward")
    if match := re.search(r"reduce_kernel<\(int\)(\d+)", name):
        suffix += f" / {match[1]}"
    if "elementwise" in head:
        for symbol, alias in (("MulFunctor", "mul"), ("CUDAFunctor_add", "add"), ("AbsFunctor", "abs")):
            if f"::{symbol}<" in name:
                entry += " " + alias
                break
    return entry[:49] + suffix


def sha_ordered(ids):
    data = json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def mean_maps(records, name):
    keys = sorted({key for record in records for key in record[name]})
    return {key: fmean(record[name].get(key, 0) for record in records) for key in keys}


def summarize(capture, model, phase, selected):
    meta = json.loads((capture / "capture.json").read_text())
    if meta["phase"] != phase or meta["ranks"] != 8 or meta["precision"] != "fp32":
        raise ValueError(f"Unexpected phase/ranks/precision in {capture}: {meta}")
    steps = read_telemetry(capture, selected, meta["ranks"])
    ranges, autograd, apis, kernels, gpu_memory, loading, hw = sqlite_events(capture / "rank0.sqlite")
    nvtx = defaultdict(list)
    for a, b, tid, name in ranges:
        n = int(STEP.match(name)[1])
        if n in selected:
            nvtx[n].append((a, b, tid, name))
    boundaries = {}
    for n in sorted(selected):
        boundary = [(a, b) for a, b, _, path in nvtx[n] if STEP.fullmatch(path)]
        if len(boundary) != 1:
            raise ValueError(f"Expected one step NVTX range for {n}. Found {boundary}")
        boundaries[n] = boundary[0]
    scope_index = RangeIndex(ranges)
    origin = {k: min(items) for k, items in apis.items()}
    kernel_class = []
    for a, b, corr, name, demangled, stream, grid, threads, reg, shared in kernels:
        launch = origin.get(corr)
        path = scope_index.at(launch[0], launch[2]) if launch else ""
        path = path or ""
        kind = nccl_group(path, name) if is_nccl(name) else "compute"
        kernel_class.append((a, b, path, kind, demangled, launch[0] if launch else None, grid, threads, reg, shared))
    api_events = set(item for records in apis.values() for item in records)
    by_step = []
    gantt = {}
    for n in sorted(selected):
        begin, end = boundaries[n]
        ranks = steps[n]
        offset = begin - ranks[0]["start_ns"]
        wall_ns = max(r["end_ns"] for r in ranks.values()) - min(r["start_ns"] for r in ranks.values())
        step_spans = defaultdict(list)
        collective = defaultdict(list)
        stage_gpu, block_gpu, block_counts, kernel_pie, api_pie, kernel_stats = (
            defaultdict(list), defaultdict(list), Counter(), Counter(), Counter(), Counter()
        )
        launches_by_stage = Counter()
        graph_gpu = []
        model_gpu = []
        memory_input = []
        c_forward_windows = [(a, b) for a, b, _, path in nvtx[n] if path.endswith("/forward_and_loss")]
        c_force_windows = [(a, b) for a, b, _, path in nvtx[n]
                           if path.endswith("/autograd_grad") and labels(path) == "backward1"]
        c_loss_windows = [(max(y for x, y in c_force_windows if a <= x < y <= b), b)
                          for a, b in c_forward_windows if any(a <= x < y <= b for x, y in c_force_windows)]
        for a, b, path, kind, demangled, launch_at, grid, threads, reg, shared in kernel_class:
            if launch_at is not None and begin <= launch_at < end:
                kernel_pie[demangled] += (b - a) / MS
            if a >= end or b <= begin:
                continue
            event = (max(a, begin), min(b, end))
            duration = event[1] - event[0]
            step_spans[kind].append(event)
            if kind != "compute":
                collective[kind].append(event)
                continue
            stage = labels(path)
            if stage == "forward_and_loss" and launch_at is not None and any(x <= launch_at < y for x, y in c_loss_windows):
                stage = "loss_tail"
            stage_gpu[stage].append(event)
            if stage in {"forward_and_loss", "loss_tail", "backward1", "backward2"}:
                model_gpu.append(event)
            if set(path.split("/")) & GRAPH_TAGS:
                graph_gpu.append(event)
            if block := BLOCK.search(path):
                number = f"block_{block[1]}"
                block_gpu[(number, "total")].append(event)
                part = next((value for tag, value in BLOCK_TAGS if tag in path.split("/")), "other")
                block_gpu[(number, part)].append(event)
            kernel_stats["compute_kernels"] += 1
            kernel_stats["compute_kernel_ms"] += duration / MS
            sm_count = hw.get("sm_count", 0)
            if isinstance(sm_count, int) and 0 < grid < sm_count:
                kernel_stats["grid_lt_sm_count"] += 1
                kernel_stats["grid_lt_sm_count_ms"] += duration / MS
            if isinstance(sm_count, int) and sm_count and isinstance(hw.get("max_warps_per_sm"), int):
                warp_size = hw["threads_per_warp"]
                warps = (threads + warp_size - 1) // warp_size
                by_register = hw["max_registers_per_sm"] // (threads * reg) if reg else hw["max_blocks_per_sm"]
                by_shared = hw["max_shmem_per_sm"] // shared if shared else hw["max_blocks_per_sm"]
                resident = min(hw["max_blocks_per_sm"], hw["max_warps_per_sm"] // warps, by_register, by_shared)
                warp_upper = min(grid, resident * sm_count) * warps / (hw["max_warps_per_sm"] * sm_count)
                if warp_upper < .5:
                    kernel_stats["warp_upper_lt_half"] += 1
                    kernel_stats["warp_upper_lt_half_ms"] += duration / MS
        for a, b, corr, kind in gpu_memory:
            if a >= end or b <= begin:
                continue
            step_spans["gpu_copy_or_memset"].append((a, b))
            launch = origin.get(corr)
            if kind == "gpu_copy" and launch and labels(scope_index.at(launch[0], launch[2]) or "") == "h2d":
                memory_input.append((a, b))
        for a, b, tid, name in api_events:
            if a >= end or b <= begin:
                continue
            item = (max(a, begin), min(b, end))
            if begin <= a < end:
                api_pie[name] += (b - a) / MS
            if name in LAUNCH:
                step_spans["cpu_launch_exposed"].append(item)
                launches_by_stage[labels(scope_index.at(a, tid) or "")] += 1
            elif "Synchronize" in name or name in SYNC:
                step_spans["cpu_sync_exposed"].append(item)
        step_spans["cuda_load_exposed"].extend((a, b) for a, b, k in loading if k == 6 and a < end and b > begin)
        step_spans["cuda_lazy_or_jit_exposed"].extend((a, b) for a, b, k in loading if k in (2, 7) and a < end and b > begin)
        stage_cpu = defaultdict(list)
        diagnostic_cpu = []
        for a, b, tid, path in nvtx[n]:
            tail = path.rsplit("/", 1)[-1]
            if tail in SCOPE_TAGS or tail in {"forward_and_loss", "loss_backward", "autograd_grad"}:
                stage_cpu[labels(path)].append((a, b))
            if tail == "data_wait":
                step_spans["loader_wait_exposed"].append((a, b))
            if tail in {"gradient_checks", "gradient_metrics", "gradient_clip"}:
                diagnostic_cpu.append((a, b))
            if block := BLOCK.search(path):
                if path.endswith(f"/block-{block[1]}"):
                    block_counts[f"block_{block[1]}"] += 1
        if c_loss_windows:
            stage_cpu["loss_tail"] = c_loss_windows
            stage_cpu["forward_and_loss"] = [(a, min((x for x, y in c_force_windows if a <= x < y <= b), default=b))
                                             for a, b in c_forward_windows]
        stage_cpu_ms = {name: width(spans) / MS for name, spans in stage_cpu.items()}
        stage_cpu_ms["other_training"] = max(0, (end - begin) / MS - sum(stage_cpu_ms.values()))
        step_spans["graph_wait_exposed"] = [(a + offset, b + offset) for a, b in ranks[0]["graph_wait_spans"]]
        pieces = split(step_spans, begin, end)
        part_ms = {name: width(pieces[name]) / MS for name in PARTITION}
        part_ms["rank_boundary"] = (wall_ns - (end - begin)) / MS
        if abs(sum(part_ms.values()) * MS - wall_ns) > 1:
            raise AssertionError(f"Step intervals fail to add up to step {n}")
        if part_ms["rank_boundary"] < -0.1:
            raise ValueError(f"NVTX was longer than all-rank wall time by >100 us for step {n}")
        compute_spans = step_spans["compute"]
        ddp_buckets = []
        for a, b in sorted(collective["ddp_grad"]):
            ddp_buckets.append({"total_ms": (b - a) / MS,
                                "compute_overlap_ms": width(intersect([(a, b)], compute_spans)) / MS,
                                "exposed_ms": width(intersect([(a, b)], pieces["ddp_grad"])) / MS})
        batch_sizes = [[len(batch["system_ids"]) for batch in ranks[rank]["consumed"]] for rank in sorted(ranks)]
        ancillary = {
            "rank0_step_ms": (end - begin) / MS,
            "cpu_launch_inclusive_ms": width(step_spans["cpu_launch_exposed"]) / MS,
            "cpu_sync_inclusive_ms": width(step_spans["cpu_sync_exposed"]) / MS,
            "gpu_input_copy_ms": width(memory_input) / MS,
            "gpu_shared_graph_ms": width(graph_gpu) / MS,
            "gpu_model_stage_ms": width(model_gpu) / MS,
            "gradient_diagnostic_exposed_ms": width(intersect(
                diagnostic_cpu, [x for tag in ("cpu_launch_exposed", "cpu_sync_exposed", "remaining_host_or_idle")
                                 for x in pieces[tag]])) / MS,
            "gpu_comms_inclusive_ms": width(span for spans in collective.values() for span in spans) / MS,
            "gpu_comms_overlap_ms": width(intersect(
                [span for spans in collective.values() for span in spans], compute_spans)) / MS,
            "runtime_module_load_inclusive_ms": width(clip(step_spans["cuda_load_exposed"], begin, end)) / MS,
            "lazy_or_jit_inclusive_ms": width(clip(step_spans["cuda_lazy_or_jit_exposed"], begin, end)) / MS,
            "orb_graph_cpu_rank0_ms": ranks[0]["worker_cpu_ns"]["graph"] / MS,
            "orb_neighbor_cpu_rank0_ms": ranks[0]["worker_cpu_ns"]["orb_radius"] / MS,
            "loader_worker_matches": sum(len(rank["worker_matches"]) for rank in ranks.values()),
            "loader_worker_requests": sum(len(rank["consumed"]) for rank in ranks.values()),
            "loader_graph_overlap_all_ranks_ms": sum(width(rank["graph_wait_spans"]) for rank in ranks.values()) / MS,
            "cpu_launch_calls": sum(launches_by_stage.values()),
            "ddp_bucket_count": len(ddp_buckets),
            "ddp_last_bucket_exposed_ms": ddp_buckets[-1]["exposed_ms"] if ddp_buckets else 0,
            "all_rank_end_skew_ms": (max(rank["end_ns"] for rank in ranks.values()) - min(rank["end_ns"] for rank in ranks.values())) / MS,
        }
        # C microbatch 1 is executed under DDP no_sync. Use the first FP64
        # collectives before microbatch 2 as a proxy for normalizer checking.
        # Compare it to actual all-rank convergence at the same B2 boundary.
        if phase == "c":
            backward_ends = [[b for path, _, b, _ in rank["ranges"] if path.endswith("/loss_backward")]
                             for rank in ranks.values()]
            rank0_ends = [b for path, _, b, _ in ranks[0]["ranges"] if path.endswith("/loss_backward")]
            h2d_starts = [a for path, a, _, _ in ranks[0]["ranges"] if path.endswith("/h2d")]
            if all(len(ends) >= 2 for ends in backward_ends) and len(h2d_starts) >= 2:
                first_check = clip(collective["nccl_fp64_outside_loss"], rank0_ends[0] + offset, h2d_starts[1] + offset)
                nrank_delta = max(ends[0] for ends in backward_ends) - rank0_ends[0]
                ancillary.update(
                    first_microbatch_bwd_return_wait_ms=nrank_delta / MS,
                    first_microbatch_fp64_exclusive_ms=width(intersect(first_check, pieces["nccl_fp64_outside_loss"])) / MS,
                    first_microbatch_first_fp64_ms=min(first_check, default=(0, 0))[1] / MS - min(first_check, default=(0, 0))[0] / MS,
                )
        by_step.append({
            "step": n, "wall_ms": wall_ns / MS, "batch_sizes": batch_sizes,
            "structures": sum(map(sum, batch_sizes)), "exclusive_ms": part_ms, "ancillary": ancillary,
            "stage_cpu_ms": stage_cpu_ms, "stage_gpu_ms": {k: width(v) / MS for k, v in stage_gpu.items()},
            "block_gpu_ms": {"/".join(k): width(v) / MS for k, v in block_gpu.items()},
            "block_calls": dict(block_counts), "kernel_cumulative_ms": dict(kernel_pie),
            "api_cumulative_ms": dict(api_pie), "ddp_buckets": ddp_buckets, "kernel_stats": dict(kernel_stats),
        })
        if n == min(selected, key=lambda step: (abs(step - 12), step)):
            def normalized(spans):
                return [((a-begin) / MS, (b-begin) / MS) for a, b in clip(spans, begin, end)]
            lane = {}
            for key, spans in step_spans.items():
                lane[key] = normalized(merge(spans))
            for k, spans in stage_cpu.items():
                lane[f"cpu/{k}"] = normalized(merge(spans))
            for k, spans in stage_gpu.items():
                lane[f"gpu/{k}"] = normalized(merge(spans))
            gantt = {"step": n, "wall_ms": wall_ns / MS, "rank0_ms": (end-begin) / MS, "lanes": lane}
    wall = [item["wall_ms"] for item in by_step]
    agg = {key: mean_maps(by_step, key) for key in (
        "exclusive_ms", "ancillary", "stage_cpu_ms", "stage_gpu_ms", "block_gpu_ms", "block_calls",
        "kernel_cumulative_ms", "api_cumulative_ms", "kernel_stats",
    )}
    wall_mean = fmean(wall)
    by_workload = [item for item in by_step if item["ancillary"]["runtime_module_load_inclusive_ms"] < 5]
    agg.update(wall_mean_ms=wall_mean, wall_p50_ms=median(wall), wall_p95_ms=percentile(wall, .95),
               structures_per_second=1000 * fmean(x["structures"] for x in by_step) / wall_mean,
               structures_per_step=fmean(x["structures"] for x in by_step),
               noncompute_ms=wall_mean-agg["exclusive_ms"]["compute"],
               no_visible_module_load={"steps": [x["step"] for x in by_workload],
                                      "wall_mean_ms": fmean(x["wall_ms"] for x in by_workload),
                                      "compute_mean_ms": fmean(x["exclusive_ms"]["compute"] for x in by_workload)}
               if by_workload else None,
               )
    if phase == "c":
        waits = [step["ancillary"]["first_microbatch_bwd_return_wait_ms"] for step in by_step
                 if "first_microbatch_bwd_return_wait_ms" in step["ancillary"]]
        collectives = [step["ancillary"]["first_microbatch_first_fp64_ms"] for step in by_step
                       if "first_microbatch_first_fp64_ms" in step["ancillary"]]
        agg["first_fp64_bwd_return_wait_correlation"] = correlation(waits, collectives) if (len(set(waits)) > 1 and len(set(collectives)) > 1) else None
    agg["exclusive_pct"] = {key: value * 100 / wall_mean for key, value in agg["exclusive_ms"].items()}
    ordered_ids = [[[b["system_ids"] for b in steps[s][rank]["consumed"]] for rank in sorted(steps[s])] for s in sorted(steps)]
    flat_ids = [sorted(key for rank in step for batch in rank for key in batch) for step in ordered_ids]
    config = tomllib.loads((capture / "profile.toml").read_text()) if (capture / "profile.toml").is_file() else {}
    report_meta_file = capture / "profile-model.json"
    repro_file = capture / phase / "repro.json"
    repro = json.loads(repro_file.read_text()).get("provenance", {}) if repro_file.is_file() else {}
    if report_meta_file.is_file():
        verified_model = json.loads(report_meta_file.read_text())
    else:
        init = repro.get("initialization", {})
        verified_model = {key: init.get(key) for key in ("parameter_count", "trainable_parameter_count", "processor")}
        verified_model["precision_contract"] = repro.get("precision", {}).get("contract")
    return {
        "model": model, "phase": phase, "capture": str(capture.resolve()), "capture_metadata": meta,
        "trace": str((capture / "rank0.nsys-rep").resolve()), "hardware": hw,
        "profile_has_autograd_ranges": autograd, "selected_steps": sorted(selected),
        "ordered_samples_sha256": sha_ordered(ordered_ids), "sorted_per_step_samples_sha256": sha_ordered(flat_ids),
        "verified_model": verified_model, "model_config": config.get("model", {}), "data_config": config.get("data", {}),
        "runtime_config": config.get("runtime", {}), "summary": agg, "steps": by_step, "gantt": gantt,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--phase", choices=("nc", "c"), required=True)
    parser.add_argument("--steps", nargs=2, default=[8, 14], type=int, metavar=("FIRST", "LAST"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    selected = set(range(args.steps[0], args.steps[1] + 1))
    if not selected:
        parser.error("Invalid optimizer step bounds")
    result = summarize(args.capture, args.model, args.phase, selected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{args.model} {args.phase}: {result['summary']['wall_mean_ms']:.3f} ms, "
          f"{result['summary']['exclusive_pct']['compute']:.2f}% GPU compute; {args.out}")


if __name__ == "__main__":
    main()
