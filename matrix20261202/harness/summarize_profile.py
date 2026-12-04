"""Summarize rank/worker wall timings and rank-0 Nsight launch attribution."""

from bisect import bisect_right
from collections import defaultdict
import heapq
import json
from pathlib import Path
import re
import sqlite3
from statistics import median
import sys


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def width(intervals):
    return sum(end - start for start, end in merge(intervals))


def clipped(intervals, left, right):
    return [(max(start, left), min(end, right)) for start, end in intervals
            if start < right and left < end]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0


def wall_data(output, eligible):
    steps = {}
    per_rank = {}
    for path in sorted(output.glob("steps-rank-*.jsonl")):
        rank = int(path.stem.rsplit("-", 1)[-1])
        data = [item for item in rows(path) if item["step"] in eligible]
        batches = defaultdict(list)
        for worker in output.glob(f"loader-rank-{rank}-pid-*.jsonl"):
            for item in rows(worker):
                batches[tuple(item["system_ids"])].append(item)
        for item in data:
            step = item["step"]
            item["wall_ns"] = item["end_ns"] - item["start_ns"]
            work = defaultdict(int)
            exposed = defaultdict(int)
            matched = count = 0
            matches = []
            for consumed in item["consumed"]:
                count += 1
                ids = tuple(consumed["system_ids"])
                valid = [batch for batch in batches[ids] if batch["end_ns"] <= consumed["end_ns"]]
                if not valid:
                    continue
                batch = max(valid, key=lambda candidate: candidate["end_ns"])
                matched += 1
                work["total"] += batch["cpu_ns"]
                work["batch_wall_total"] += batch["end_ns"] - batch["start_ns"]
                by_kind = defaultdict(list)
                matches.append((consumed, batch))
                for name, start, end, cpu_ns in batch["spans"]:
                    work[name] += cpu_ns
                    by_kind[name].append((start, end))
                for name, spans in by_kind.items():
                    exposed[name] += width(clipped(spans, consumed["start_ns"], consumed["end_ns"]))
            item["data_ns"] = sum(end - start for path, start, end, _ in item["ranges"] if path.endswith("/data_wait"))
            item["worker_ns"] = dict(work)
            item["worker_exposed_ns"] = dict(exposed)
            item["matched_batches"] = matched
            item["requested_batches"] = count
            item["_matched_raw"] = matches
            steps.setdefault(step, {})[rank] = item
        per_rank[rank] = {
            "steps": len(data),
            "mean_step_ms": mean(row["wall_ns"] for row in data) / 1e6,
            "median_step_ms": median(row["wall_ns"] for row in data) / 1e6,
            "mean_main_thread_data_wait_ms": mean(row["data_ns"] for row in data) / 1e6,
            "mean_worker_graph_cpu_ms_per_step": mean(row["worker_ns"].get("graph", 0) for row in data) / 1e6,
            "mean_graph_run_time_overlapping_same_batch_main_wait_ms": mean(row["worker_exposed_ns"].get("graph", 0) for row in data) / 1e6,
            "loader_batches_matched": sum(row["matched_batches"] for row in data),
            "loader_batches_requested": sum(row["requested_batches"] for row in data),
        }
    return steps, per_rank


def attribution(path):
    if not path:
        return "unattributed"
    parts = path.split("/")
    if "autograd_grad" in parts and "forward_and_loss" in parts:
        return "c_force_stress_derivative"
    for label in ("h2d", "input_checks", "gradient_checks", "gradient_metrics",
                  "gradient_clip", "adamw", "ema", "loss_backward", "logging",
                  "gpu_bucket_metadata", "gpu_reverse_edge_index",
                  "edge_attention", "ffn", "reverse_fusion"):
        if label in parts:
            return label
    if "forward_and_loss" in parts:
        return "other_forward_and_loss"
    return "other_step_gpu"


def nvtx_ranges(db):
    query = """
        SELECT E.start, E.end, E.globalTid, COALESCE(E.text, S.value) AS name
        FROM NVTX_EVENTS E LEFT JOIN StringIds S ON S.id = E.textId
        WHERE E.end IS NOT NULL AND COALESCE(E.text, S.value) LIKE 'fieldsense/%'
        ORDER BY E.start
    """
    result = list(db.execute(query))
    if not result:
        raise ValueError("No FieldSense NVTX training ranges were found in the trace")
    return result


class RangeIndex:
    def __init__(self, ranges):
        by_thread = defaultdict(list)
        for row in ranges:
            by_thread[row[2]].append(row)
        self.indices = {thread: self._index(rows) for thread, rows in by_thread.items()}
        self.fallback = self._index(ranges)

    @staticmethod
    def _index(ranges):
        starts = defaultdict(list)
        for start, end, _tid, path in ranges:
            starts[start].append((-start, end, path))
            starts[end]
        active = []
        times = sorted(starts)
        names = []
        for time in times:
            for item in starts[time]:
                heapq.heappush(active, item)
            while active and active[0][1] <= time:
                heapq.heappop(active)
            names.append(active[0][2] if active else None)
        return times, names

    @staticmethod
    def _at(index, timestamp):
        times, names = index
        i = bisect_right(times, timestamp) - 1
        return names[i] if i >= 0 else None

    def at(self, timestamp, tid):
        # The device-side autograd worker may launch from a different CPU thread.
        local = self.indices.get(tid)
        return (self._at(local, timestamp) if local else None) or self._at(self.fallback, timestamp)


def timeline_partition(intervals, start, end):
    endpoints = defaultdict(lambda: defaultdict(int))
    for label, spans in intervals.items():
        for left, right in clipped(spans, start, end):
            endpoints[left][label] += 1
            endpoints[right][label] -= 1
    endpoints[start]
    endpoints[end]
    active = defaultdict(int)
    total = defaultdict(int)
    last = start
    for timestamp, changes in sorted(endpoints.items()):
        if timestamp > last:
            gpu = sorted(label[4:] for label, count in active.items() if label.startswith("gpu:") and count)
            compute = [label for label in gpu if label != "nccl"]
            if compute:
                assigned = compute[0] if len(compute) == 1 else "multi_compute_overlap"
            elif "nccl" in gpu:
                assigned = "nccl_exclusive"
            elif active["data"]:
                assigned = "exposed_online_graph" if active["graph"] else "exposed_other_data_wait"
            else:
                assigned = "remaining_host_or_gpu_idle"
            delta = timestamp - last
            total[assigned] += delta
            if "nccl" in gpu:
                total["nccl_total_inclusive"] += delta
                if compute:
                    total["nccl_compute_overlap_inclusive"] += delta
            if gpu:
                total["gpu_any_inclusive"] += delta
                if active["data"]:
                    total["data_gpu_overlap_inclusive"] += delta
        for label, delta in changes.items():
            active[label] += delta
        last = timestamp
    return dict(total)


def nsys_data(sqlite, eligible, rank_steps):
    with sqlite3.connect(sqlite) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ranges = nvtx_ranges(db)
        range_index = RangeIndex(ranges)
        step_expr = re.compile(r"fieldsense/step-(\d+)(/|$)")
        boundaries = {int(step_expr.fullmatch(name)[1]): (start, end)
                      for start, end, tid, name in ranges if step_expr.fullmatch(name)}
        details = defaultdict(lambda: defaultdict(list))
        regions = defaultdict(lambda: defaultdict(list))
        block_details = defaultdict(lambda: defaultdict(list))
        counts = defaultdict(lambda: defaultdict(int))
        kernel_durations = defaultdict(int)
        for start, end, _, name in ranges:
            step = int(step_expr.match(name)[1])
            if step not in eligible:
                continue
            tail = name.rsplit("/", 1)[-1]
            if tail == "data_wait":
                details[step]["data"].append((start, end))
            if tail in {"edge_attention", "ffn", "edge_ffn", "center_ffn", "attention_scores", "reverse_fusion"}:
                counts[step][tail] += 1
                matched = re.search(r"/(block-\d+)/", name)
                if matched:
                    counts[step][f"{matched[1]}/{tail}"] += 1
        for step in eligible & boundaries.keys():
            start, _ = boundaries[step]
            rank0 = rank_steps[step][0]
            offset = start - rank0["start_ns"]
            for consumption, fetch in rank0["_matched_raw"]:
                span = (consumption["start_ns"], consumption["end_ns"])
                graphs = [(left, right) for name, left, right, _ in fetch["spans"] if name == "graph"]
                details[step]["graph"].extend((left + offset, right + offset)
                                               for left, right in clipped(graphs, *span))
        activities = [
            ("CUPTI_ACTIVITY_KIND_KERNEL", "COALESCE(S.value, '')", " LEFT JOIN StringIds S ON S.id = A.demangledName"),
            ("CUPTI_ACTIVITY_KIND_MEMCPY", "'memcpy'", ""),
            ("CUPTI_ACTIVITY_KIND_MEMSET", "'memset'", ""),
        ]
        if not any(table == "CUPTI_ACTIVITY_KIND_KERNEL" and table in tables for table, _, _ in activities):
            raise ValueError("Nsight trace contains no CUDA kernel activities")
        launch_tables = [name for name in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")
                         if name in tables]
        launch_union = " UNION ALL ".join(
            f"SELECT correlationId, start, globalTid FROM {name}" for name in launch_tables)
        if not launch_union:
            raise ValueError("Nsight trace contains no correlated CUDA launch APIs")
        for table, names, extra in activities:
            if table not in tables:
                continue
            query = f"""
                SELECT A.start, A.end, A.correlationId, {names}, R.start, R.globalTid
                FROM {table} A
                LEFT JOIN ({launch_union}) R ON R.correlationId = A.correlationId
                {extra}
                ORDER BY A.start
            """
            seen = set()
            start_steps = sorted((start, step) for step, (start, _) in boundaries.items())
            time_starts = [x[0] for x in start_steps]
            for begin, end, correlation, kernel, launch, tid in db.execute(query):
                identity = (begin, end, correlation, kernel)
                if identity in seen:
                    continue
                seen.add(identity)
                path = range_index.at(launch, tid) if launch is not None else None
                label = "nccl" if "nccl" in kernel.lower() else attribution(path)
                timeline_step = bisect_right(time_starts, begin) - 1
                for _, index in start_steps[max(0, timeline_step): max(0, timeline_step) + 2]:
                    if index in eligible and boundaries[index][0] < end and begin < boundaries[index][1]:
                        details[index][f"gpu:{label}"].append((begin, end))
                if path:
                    launch_step = int(step_expr.match(path)[1])
                    if launch_step not in eligible:
                        continue
                    if table == "CUPTI_ACTIVITY_KIND_KERNEL":
                        kernel_durations[(label, kernel)] += end - begin
                    block = re.search(r"/(block-\d+)/", path)
                    for name in ("edge_attention", "attention_qkv_core_output", "attention_scores",
                                 "ffn", "edge_ffn", "center_ffn", "reverse_fusion"):
                        if name in path.split("/"):
                            regions[launch_step][name].append((begin, end))
                            if block:
                                block_details[launch_step][f"{block[1]}/{name}"].append((begin, end))
        output = {}
        for step in sorted(eligible & boundaries.keys()):
            begin, end = boundaries[step]
            output[step] = {
                "wall_ns": end - begin,
                "partition_ns": timeline_partition(details[step], begin, end),
                "forward_group_gpu_ns": {k: width(v) for k, v in regions[step].items()},
                "forward_block_gpu_ns": {k: width(v) for k, v in block_details[step].items()},
                "forward_calls": dict(counts[step]),
            }
        return output, kernel_durations


def field_means(step_items, name, denominator):
    sums = defaultdict(float)
    for item in step_items:
        for key, value in item[name].items():
            sums[key] += value
    return {key: {"mean_ms": value / len(step_items) / 1e6,
                  "share_of_step_percent": 100 * value / denominator}
            for key, value in sorted(sums.items())}


def gpu_event_fallback(step_items):
    spans = defaultdict(float)
    counts = defaultdict(int)
    allowed = {
        "edge_attention", "ffn", "edge_ffn", "center_ffn", "attention_scores",
        "loss_backward", "autograd_grad", "h2d", "gpu_bucket_metadata",
        "gpu_reverse_edge_index", "reverse_fusion", "adamw", "ema",
        "input_checks", "gradient_checks", "gradient_metrics", "gradient_clip", "forward_and_loss",
    }
    for item in step_items:
        for path, _, _, ms in item["ranges"]:
            if ms is None:
                continue
            name = path.rsplit("/", 1)[-1]
            if name not in allowed:
                continue
            if name == "autograd_grad" and "/forward_and_loss/" in path:
                name = "c_force_stress_derivative"
            spans[name] += ms
            counts[name] += 1
            block = re.search(r"/(block-\d+)/", path)
            if block:
                name = f"{block[1]}/{name}"
                spans[name] += ms
                counts[name] += 1
    rank0_wall_ms = sum(item["wall_ns"] for item in step_items) / 1e6
    return {
        name: {
            "mean_ms": duration / len(step_items),
            "share_of_rank0_step_percent": 100 * duration / rank0_wall_ms,
            "calls_per_step": counts[name] / len(step_items),
            "mean_ms_per_call": duration / counts[name],
            "mean_percent_of_rank0_step_per_call": 100 * duration / counts[name] / (rank0_wall_ms / len(step_items)),
        }
        for name, duration in sorted(spans.items())
    }


def main():
    root = Path(sys.argv[1]).resolve()
    capture = json.loads((root / "capture.json").read_text())
    # Rank 0 turns on CUPTI at the start of the first capture step. Discard
    # that boundary step when calculating steady-state statistics.
    eligible = set(range(capture["warmup"] + 2, capture["warmup"] + capture["steps"] + 1))
    rank_steps, ranks = wall_data(root, eligible)
    expected_ranks = set(range(capture["ranks"]))
    if set(rank_steps) != eligible or any(set(step) != expected_ranks for step in rank_steps.values()):
        raise ValueError(f"Incomplete rank/step coverage in {root}")
    if any(item["loader_batches_matched"] != item["loader_batches_requested"] for item in ranks.values()):
        raise ValueError(f"Some consumed loader batches did not match a worker record in {root}")

    ddp_durations = [max(row["end_ns"] for row in rank_rows.values()) -
                     min(row["start_ns"] for row in rank_rows.values())
                     for rank_rows in rank_steps.values()]
    for rank in ranks:
        ranks[rank]["last_to_finish_steps"] = sum(
            rank_rows[rank]["end_ns"] == max(row["end_ns"] for row in rank_rows.values())
            for rank_rows in rank_steps.values()
        )
    all_steps = [row for rank_rows in rank_steps.values() for row in rank_rows.values()]
    ranked_step_ns = sum(row["wall_ns"] for row in all_steps)
    global_mean_seconds = mean(ddp_durations) / 1e9
    summary = {
        "capture": capture,
        "analyzed_optimizer_steps": sorted(eligible),
        "ddp_mean_wall_ms": global_mean_seconds * 1e3,
        "ddp_median_wall_ms": median(ddp_durations) / 1e6,
        "ddp_min_wall_ms": min(ddp_durations) / 1e6,
        "ddp_max_wall_ms": max(ddp_durations) / 1e6,
        "mean_rank_end_skew_ms": mean(
            max(row["end_ns"] for row in rank_rows.values()) -
            min(row["end_ns"] for row in rank_rows.values())
            for rank_rows in rank_steps.values()
        ) / 1e6,
        "projection_training_only_hours": global_mean_seconds *
            (98_600 if capture["phase"] == "nc" else 49_300) / 3600,
        "main_thread_data_wait_share_percent": 100 * sum(row["data_ns"] for row in all_steps) / ranked_step_ns,
        "worker_cpu_work_per_rank_step": field_means(all_steps, "worker_ns", ranked_step_ns),
        "loader_component_wall_during_same_batch_wait": field_means(all_steps, "worker_exposed_ns", ranked_step_ns),
        "rank_details": ranks,
    }
    if capture["backend"] == "nsys":
        gpu, kernels = nsys_data(root / "rank0.sqlite", eligible, rank_steps)
        if set(gpu) != eligible:
            raise ValueError(f"Incomplete Nsight trace step coverage in {root}")
        gpu_steps = list(gpu.values())
        denominator = sum(step["wall_ns"] for step in gpu_steps)
        category = field_means(gpu_steps, "partition_ns", denominator)
        gpu_wall = category["gpu_any_inclusive"]["share_of_step_percent"]
        coverage = category.get("unattributed", {}).get("share_of_step_percent", 0)
        groups = field_means(gpu_steps, "forward_group_gpu_ns", denominator)
        blocks = field_means(gpu_steps, "forward_block_gpu_ns", denominator)
        calls = defaultdict(int)
        for row in gpu_steps:
            for key, value in row["forward_calls"].items():
                calls[key] += value
        for durations in (groups, blocks):
            for label, stat in durations.items():
                if calls[label]:
                    stat["calls_per_step"] = calls[label] / len(gpu_steps)
                    stat["mean_ms_per_call"] = stat["mean_ms"] / stat["calls_per_step"]
                    stat["mean_percent_of_step_per_call"] = stat["share_of_step_percent"] / stat["calls_per_step"]
        summary["rank0_nsys"] = {
            "mean_rank0_step_ms": denominator / len(gpu_steps) / 1e6,
            "unattributed_percent_of_gpu_active": 100 * coverage / gpu_wall,
            "timeline_partition_and_inclusive_overlaps": category,
            "forward_group_kernel_gpu_time": groups,
            "forward_block_kernel_gpu_time": blocks,
            "kernel_names_with_dtype_indications": [
                {"category": label, "kernel": name, "total_kernel_ms": elapsed / 1e6}
                for (label, name), elapsed in sorted(kernels.items(), key=lambda item: -item[1])
                if re.search(r"(^|[^a-z])(tf32|bf16|bfloat16|tfloat32)", name.lower())
            ][:25],
        }
    elif capture["backend"] == "events":
        summary["rank0_current_stream_event_spans"] = gpu_event_fallback(
            [rank_rows[0] for rank_rows in rank_steps.values()]
        )
    pending = root / ".summary-writing.json"
    with pending.open("w") as out:
        json.dump(summary, out, indent=2, sort_keys=True)
        out.write("\n")
    pending.replace(root / "summary.json")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
