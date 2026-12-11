"""Compare full-epoch rank wall times and losses on proven identical step inputs."""

import argparse
import csv
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from step_timing import FORMAT, STEP, global_fingerprint, sample_digest


RANKS = 8
WINDOWS = ((8, 14), (26, 45), (66, 85))
ROOT = Path(__file__).resolve().parents[1]
DTYPE = np.dtype([
    ("step", "<u8"), ("start", "<u8"), ("end", "<u8"),
    ("samples", "<u4"), ("waves", "<u4"), ("digest", "V16"),
    ("global1", "<u8"), ("global2", "<u8"), ("loss", "<f8"),
])
assert DTYPE.itemsize == STEP.size


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def json_fingerprint(document):
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_full_inventory(path, proof):
    """Validate native run provenance before comparing inventory locations."""
    selected = read_json(path / "data-manifest.json")
    native_fingerprint = selected.pop("fingerprint")
    if native_fingerprint != proof["dataset"] or json_fingerprint(selected) != native_fingerprint:
        raise ValueError(f"Rank timings and selected-data fingerprint differ in {path}")
    if selected["train_sample_count"] != proof["train_samples"]:
        raise ValueError(f"Rank timings and selected-data sample count differ in {path}")

    inventory_path = path.parent / "data.json"
    inventory_bytes = inventory_path.read_bytes()
    inventory = json.loads(inventory_bytes)
    fingerprint = inventory.pop("fingerprint")
    if json_fingerprint(inventory) != fingerprint or inventory["scope"] != proof["data_scope"]:
        raise ValueError(f"Invalid full inventory fingerprint or scope in {path}")
    if selected["train_source"]["inventory_manifest_sha256"] != sha256(inventory_bytes).hexdigest():
        raise ValueError(f"Inventory bytes differ from the trainer's manifest in {path}")
    for name in ("train_source", "validation_source"):
        source = selected[name]
        declared = Path(source.pop("inventory_manifest"))
        if (declared.resolve() != inventory_path.resolve() or source["inventory_fingerprint"] != fingerprint
                or source["scope"] != proof["data_scope"]):
            raise ValueError(f"Selected {name} references a different full inventory in {path}")

    # The trainer's own fingerprint also has the two absolute inventory
    # paths. Retain the validated inventory hashes and every selection field.
    return {
        "inventory_fingerprint": fingerprint,
        "canonical_dataset": json_fingerprint(selected),
    }


def file_records(path):
    with path.open("rb") as source:
        count = os.fstat(source.fileno()).st_size // DTYPE.itemsize
        return np.fromfile(source, dtype=DTYPE, count=count)


def aligned(records):
    for rows in records:
        if np.any(rows["step"][1:] <= rows["step"][:-1]):
            raise ValueError("Timing records are duplicated or out of optimizer-step order")
        if np.any(rows["end"] < rows["start"]):
            raise ValueError("A rank has a negative duration")
    steps = records[0]["step"]
    for rows in records[1:]:
        steps = np.intersect1d(steps, rows["step"], assume_unique=True)
    return np.column_stack([rows[np.searchsorted(rows["step"], steps)] for rows in records])


def clock_domains(metadata, steps):
    domains = {}
    result = []
    for rank in metadata:
        segments = rank["segments"]
        cutoffs = [segment["first_step"] for segment in segments]
        if not cutoffs or any(a >= b for a, b in zip(cutoffs, cutoffs[1:])):
            raise ValueError("Invalid timing restart boundaries")
        indexes = np.searchsorted(cutoffs, steps, side="right") - 1
        if np.any(indexes < 0):
            raise ValueError("A step lacks its host-clock metadata")
        rank_domains = [
            domains.setdefault((segment["hostname"], segment["boot_id"]), len(domains))
            for segment in segments
        ]
        result.append(np.asarray(rank_domains)[indexes])
    if any(np.any(assignment != result[0]) for assignment in result[1:]):
        raise ValueError("Cannot compare monotonic clocks across different hosts in one step")
    return result[0]


def current_phase(path):
    files = [path / f"steps-rank-{rank}" for rank in range(RANKS)]
    if not all(p.with_suffix(".json").is_file() and p.with_suffix(".bin").is_file() for p in files):
        return None, {"status": "waiting_for_rank_timings"}

    metadata = [read_json(p.with_suffix(".json")) for p in files]
    for row in metadata:
        row.setdefault("source_first_step", 1)
    identity = ("dataset", "data_scope", "seed", "train_samples", "layout_sha256", "batch_size", "accumulation",
                "source_first_step")
    if any(
        row["format"] != FORMAT or row["record_bytes"] != STEP.size
        or row["rank"] != rank or row["world_size"] != RANKS
        or type(row["source_first_step"]) is not int or row["source_first_step"] < 1
        or any(row[key] != metadata[0][key] for key in identity)
        for rank, row in enumerate(metadata)
    ):
        raise ValueError(f"Inconsistent timing metadata in {path}")
    streams = [file_records(p.with_suffix(".bin")) for p in files]
    rows = aligned(streams)
    steps = rows[:, 0]["step"]
    clocks = clock_domains(metadata, steps)
    if len(rows) and (
        np.any(rows["waves"] != metadata[0]["accumulation"])
        or np.any(rows["samples"] == 0)
        or np.any(~np.isfinite(rows["loss"]))
        or np.any(rows["loss"] != rows[:, :1]["loss"])
    ):
        raise ValueError(f"Invalid optimizer-input counts or reduced losses in {path}")
    proof = {key: metadata[0][key] for key in identity}
    if proof["data_scope"] == "omat24-local-full":
        proof.update(verify_full_inventory(path, proof))
    proof["per_rank_records"] = [len(rank) for rank in streams]
    proof["common_optimizer_steps"] = len(steps)
    proof["observed_samples"] = int(rows["samples"].sum())
    proof["clock_domains"] = len(set(clocks))
    proof["hosts"] = sorted({segment["hostname"] for item in metadata for segment in item["segments"]})
    completed = path / "completed.json"
    if completed.is_file():
        expected = read_json(completed)["global_step"]
        proof["training_completed_steps"] = expected
        proof["missing_timing_steps"] = expected - int(np.count_nonzero(steps <= expected))
        complete = (len(steps) == expected and steps[0] == 1 and steps[-1] == expected
                    and proof["observed_samples"] == proof["train_samples"])
        proof["status"] = "complete" if complete else "training_finished_timing_incomplete"
    else:
        proof["status"] = "in_progress"
    return rows, proof


def archive_phase(path, phase):
    files = [path / f"steps-rank-{rank}.jsonl" for rank in range(RANKS)]
    if not all(file.is_file() for file in files):
        return None, {"status": "archive_unavailable", "path": str(path)}
    repro = path / phase / "repro.json"
    provenance = read_json(repro) if repro.is_file() else {}
    data = provenance.get("provenance", {}).get("data", {})
    capture = read_json(path / "capture.json")
    if capture["ranks"] != RANKS:
        raise ValueError(f"Only archived single-node eight-rank wall clocks are supported: {path}")
    losses = {}
    metrics = path / phase / "metrics.jsonl"
    if metrics.is_file():
        with metrics.open() as source:
            for line in source:
                log = json.loads(line)
                if log["event"] == "train" and "loss" in log["values"]:
                    losses[log["step"]] = log["values"]["loss"]
    streams = []
    for file in files:
        records = []
        with file.open() as stream:
            for line in stream:
                row = json.loads(line)
                waves = [np.asarray(batch["system_ids"], dtype="<i8") for batch in row["consumed"]]
                count, digest = sample_digest(waves)
                step = row["step"]
                records.append((
                    step, row["start_ns"], row["end_ns"], count, len(waves),
                    digest, *global_fingerprint(waves), losses.get(step, np.nan),
                ))
        streams.append(np.asarray(records, dtype=DTYPE))
    return aligned(streams), {
        "status": "historical_capture",
        "path": str(path),
        "backend": capture["backend"],
        "host": capture["hostname"],
        "dataset": data.get("fingerprint"),
        "seed": provenance.get("config", {}).get("runtime", {}).get("seed"),
        "data_scope": data.get("train_source", {}).get("scope", "omat24-1m"),
        "train_samples": data.get("train_sample_count"),
    }


def wall(rows):
    return (rows["end"].max(axis=1) - rows["start"].min(axis=1)) / 1e6


def rank_wall(rows):
    return (rows["end"] - rows["start"]) / 1e6


def stats(values):
    if not len(values):
        return {"count": 0}
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "p50": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
    }


def summary(rows):
    result = {"steps": len(rows)}
    if len(rows):
        times = rank_wall(rows)
        peaks = times.max(axis=1)
        loss = rows[:, 0]["loss"]
        result.update(
            end_to_end_ms=stats(wall(rows)),
            rank_ms=[stats(column) for column in times.T],
            slowest_minus_median_rank_ms=stats(peaks - np.median(times, axis=1)),
            slowest_minus_mean_rank_ms=stats(peaks - times.mean(axis=1)),
            existing_reduced_train_loss=stats(loss[np.isfinite(loss)]),
        )
    return result


def input_contract(baseline, kernels):
    field = "canonical_dataset" if "canonical_dataset" in baseline or "canonical_dataset" in kernels else "dataset"
    if not baseline.get(field) or baseline[field] != kernels.get(field):
        return "different_or_unverified_dataset_domains"
    if baseline.get("seed") is None or baseline["seed"] != kernels.get("seed"):
        return "different_or_unverified_augmentation_seeds"
    if baseline.get("source_first_step", 1) != kernels.get("source_first_step", 1):
        return "different_source_optimizer_windows"
    return None


def same_rank_inputs(before, kernels):
    return (before["digest"] == kernels["digest"]) & (before["waves"] == kernels["waves"])


def compare(baseline, baseline_info, kernels, kernel_info):
    if baseline is None or kernels is None:
        return {"status": "waiting_for_both_runs"}
    steps, left, right = np.intersect1d(
        baseline[:, 0]["step"], kernels[:, 0]["step"], assume_unique=True, return_indices=True
    )
    blocker = input_contract(baseline_info, kernel_info)
    if blocker:
        return {"status": blocker, "overlapping_step_numbers": len(steps), "strict_same_input_steps": 0}
    baseline, kernels = baseline[left], kernels[right]
    rank_match = same_rank_inputs(baseline, kernels)
    paired = rank_match.all(axis=1)
    result = {
        "status": "compared",
        "overlapping_step_numbers": len(steps),
        "strict_same_input_steps": int(paired.sum()),
        "changed_input_steps": int((~paired).sum()),
        "mismatched_ranks_step_counts": (len(steps) - rank_match.sum(axis=0)).tolist(),
        "first_changed_step_numbers": steps[~paired][:20].tolist(),
        "same_frozen_layout": bool(
            baseline_info.get("layout_sha256")
            and baseline_info["layout_sha256"] == kernel_info.get("layout_sha256")
        ),
    }
    if (~paired).any():
        result["before_changed_inputs"] = summary(baseline[~paired])
        result["kernels_changed_inputs"] = summary(kernels[~paired])
    first, second = baseline[paired], kernels[paired]
    if len(first):
        loss_delta = second[:, 0]["loss"] - first[:, 0]["loss"]
        result.update(
            before_strict=summary(first),
            kernels_strict=summary(second),
            kernels_minus_before_end_to_end_ms=stats(wall(second) - wall(first)),
            kernels_minus_before_rank_ms=[stats(column) for column in (rank_wall(second) - rank_wall(first)).T],
            kernels_minus_before_loss=stats(loss_delta[np.isfinite(loss_delta)]),
        )
    return result


def compare_different_layouts(first, first_info, second, second_info):
    if first is None or second is None:
        return {"status": "waiting_for_both_runs"}
    blocker = input_contract(first_info, second_info)
    if blocker:
        return {"status": blocker}
    if first_info["hosts"] != second_info["hosts"] or len(first_info["hosts"]) != 1:
        return {"status": "different_physical_hosts"}
    steps, left, right = np.intersect1d(
        first[:, 0]["step"], second[:, 0]["step"], assume_unique=True, return_indices=True
    )
    first, second = first[left], second[right]
    matches = np.ones(len(steps), dtype=bool)
    for field in ("samples", "waves", "global1", "global2"):
        matches &= first[field].sum(axis=1, dtype=np.uint64) == second[field].sum(axis=1, dtype=np.uint64)
    rank_match = same_rank_inputs(first, second).all(axis=1)
    result = {
        "status": "compared_global_wave_fingerprints",
        "same_host": first_info["hosts"][0],
        "overlapping_step_numbers": len(steps),
        "same_global_wave_steps": int(matches.sum()),
        "same_global_wave_different_rank_steps": int((matches & ~rank_match).sum()),
        "first_changed_global_wave_step_numbers": steps[~matches][:20].tolist(),
    }
    if matches.any():
        first, second = first[matches], second[matches]
        result.update(
            first=summary(first),
            second=summary(second),
            second_minus_first_end_to_end_ms=stats(wall(second) - wall(first)),
        )
    return result


def windows(rows):
    if rows is None:
        return {}
    steps = rows[:, 0]["step"]
    return {f"{begin}-{end}": summary(rows[(steps >= begin) & (steps <= end)]) for begin, end in WINDOWS}


def verify_frozen_layout(directory, arms):
    """Replay ordered global IDs and compare every captured rank digest to the sealed owner array."""
    sys.path.insert(0, str(ROOT / "long-balance" / "plans"))
    from full_epoch import wave_layout

    receipt = read_json(directory / "receipt.json")
    contract = receipt["layout"]
    fingerprint = receipt["ranks_sha256"]
    if contract["world"] != RANKS or contract["epoch"] != 0:
        raise ValueError("Only the sealed eight-rank, epoch-zero layout can be replayed")
    path = directory / "ranks.npy"
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != fingerprint:
            raise ValueError(f"Rank layout digest differs from its receipt: {directory}")
    total, batch, accumulation = (contract[key] for key in ("train_samples", "structures", "accumulation"))
    owners = np.load(path, mmap_mode="r", allow_pickle=False)
    if owners.shape != (total,) or owners.dtype != np.uint8:
        raise ValueError("Malformed sealed rank layout")
    regular, tail = wave_layout(total, RANKS, batch, accumulation)
    ends = np.arange(regular + 1, dtype=np.int64) * (RANKS * batch)
    ends = np.concatenate((ends, ends[-1] + np.cumsum(tail, dtype=np.int64)))
    if ends[-1] != total or (len(ends) - 1) != receipt["optimizer_steps"] * accumulation:
        raise ValueError("Sealed rank layout has an inconsistent update schedule")

    ready = {}
    for name, rows, metadata in arms:
        if rows is None or not len(rows):
            continue
        if (
            metadata["layout_sha256"] != fingerprint
            or metadata["accumulation"] != accumulation
            or metadata["seed"] != contract["seed"]
            or metadata["batch_size"] != batch
            or metadata["train_samples"] != total
            or (metadata["data_scope"] == "omat24-local-full"
                and metadata["inventory_fingerprint"] != contract["manifest"])
        ):
            raise ValueError(f"{name} did not use the submitted frozen layout")
        source_steps = rows[:, 0]["step"] + (metadata.get("source_first_step", 1) - 1)
        ready[name] = (source_steps, rows)
    counts = {name: 0 for name, _, _ in arms}
    if ready:
        payload = f"{contract['seed']}:0:43".encode()
        seed = int.from_bytes(sha256(payload).digest()[:8], "little")
        order = np.random.default_rng(seed).permutation(total).astype("<i8", copy=False)
        observed = np.unique(np.concatenate([source_steps for source_steps, _ in ready.values()]))
        for step in observed:
            update = int(step)
            if not 0 < update <= receipt["optimizer_steps"]:
                raise ValueError(f"Timing references an invalid layout step {update}")
            waves = []
            for wave in range((update - 1) * accumulation, update * accumulation):
                start, end = ends[wave:wave + 2]
                waves.append((order[start:end], owners[start:end]))
            available = {}
            for name, (source_steps, rows) in ready.items():
                index = np.searchsorted(source_steps, step)
                if index < len(rows) and source_steps[index] == step:
                    available[name] = rows[index]
            for rank in range(RANKS):
                samples, digest = sample_digest([ids[assigned == rank] for ids, assigned in waves])
                for name, timed in available.items():
                    got = timed[rank]
                    if got["samples"] != samples or got["digest"].tobytes() != digest:
                        raise ValueError(f"{name} consumed a different input at step {update}, rank {rank}")
                    counts[name] += 1
    return {"layout_sha256": fingerprint, "verified_rank_steps": counts}


def historical(phase, baseline, baseline_info, kernels, kernel_info):
    evidence = ROOT / "evidence"
    controls = read_json(evidence / "baseline-results.json")
    before, before_info = archive_phase(Path(controls[phase]["recommended_baseline_nsys"]["capture"]), phase)
    result = {
        "historical_before": {"source": before_info, "windows": windows(before)},
        "full_data_before_same_step_windows": windows(baseline),
        "full_data_kernels_same_step_windows": windows(kernels),
        "full_data_vs_historical_before": compare(before, before_info, baseline, baseline_info),
    }
    selected_path = evidence / "kernel-selection.json"
    if selected_path.is_file():
        index = read_json(selected_path)
        for selection in index[phase]["selected"]:
            trial, arm = selection.split()
            capture = Path(index["origin"]) / index[phase]["pairs"][trial][arm]["manifest"]["path"]
            old, info = archive_phase(capture.parent, phase)
            result[selection] = {
                "source": info, "windows": windows(old),
                "historical_same_input_comparison": compare(before, before_info, old, info),
                "full_data_vs_selected_comparison": compare(old, info, kernels, kernel_info),
            }
    return result


def metrics_for_rows(rows):
    duration = rank_wall(rows)
    worst = duration.max(axis=1)
    return np.column_stack((
        wall(rows), worst - np.median(duration, axis=1), worst - duration.mean(axis=1),
        rows[:, 0]["loss"], duration,
    ))


def write_step_table(path, first, first_info, second, second_info):
    names = ("end_to_end_ms", "slowest_minus_median_rank_ms", "slowest_minus_mean_rank_ms", "loss")
    names += tuple(f"rank_{rank}_ms" for rank in range(RANKS))
    empty = np.empty((0, RANKS), dtype=DTYPE)
    first = empty if first is None else first
    second = empty if second is None else second
    first_steps, second_steps = first[:, 0]["step"], second[:, 0]["step"]
    joined = np.union1d(first_steps, second_steps)
    indexes = [np.searchsorted(steps, joined) for steps in (first_steps, second_steps)]
    columns = [metrics_for_rows(rows) if len(rows) else None for rows in (first, second)]
    comparable = not input_contract(first_info, second_info)
    temp = path.with_suffix(".tmp.gz")
    with gzip.open(temp, mode="wt", newline="", encoding="utf-8", compresslevel=3) as handle:
        writer = csv.writer(handle)
        writer.writerow(("optimizer_step", "strict_same_ordered_rank_inputs",
                         *(f"{arm}_{name}" for arm in ("before", "kernels") for name in names)))
        for i, step in enumerate(joined):
            left, right = (int(index[i]) for index in indexes)
            has_before = left < len(first) and first_steps[left] == step
            has_kernels = right < len(second) and second_steps[right] == step
            same = ""
            if comparable and has_before and has_kernels:
                same = int(same_rank_inputs(first[left], second[right]).all())
            data = []
            for available, values, index in ((has_before, columns[0], left), (has_kernels, columns[1], right)):
                data.extend(
                    (f"{value:.9g}" if np.isfinite(value) else "" for value in values[index])
                    if available else [""] * len(names)
                )
            writer.writerow([int(step), same, *data])
    temp.replace(path)


def plot_loss(path, phases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    for (phase, runs), axis in zip(phases.items(), axes, strict=True):
        has_loss = False
        for rows, label, color in zip(runs, ("Before kernels", "Kernel optimizations"), ("#176da3", "#d34f34"), strict=True):
            if rows is None or not len(rows):
                continue
            values = rows[:, 0]["loss"]
            valid = np.isfinite(values)
            if not valid.any():
                continue
            has_loss = True
            values, steps = values[valid], rows[:, 0]["step"][valid]
            axis.plot(steps, values, color=color, linewidth=0.38, alpha=0.20,
                      label=f"{label} · raw")
            width = max(1, (len(values) + 1199) // 1200)
            start = np.arange(0, len(values), width)
            size = np.minimum(width, len(values) - start)
            shown_steps = steps[start + (size - 1) // 2]
            averaged = np.add.reduceat(values, start) / size
            axis.plot(shown_steps, averaged, color=color, linewidth=1.12, label=f"{label} · mean of {width} steps")
        axis.set(title=phase.upper(), xlabel="Optimizer step", ylabel="Training loss")
        axis.grid(alpha=0.18)
        if has_loss:
            axis.legend(frameon=False, fontsize="small")
        else:
            axis.text(0.5, 0.5, "Waiting for captured losses", transform=axis.transAxes, ha="center", va="center")
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="root of the full-data before-kernels run")
    parser.add_argument("kernels", type=Path, help="root of the full-data kernels run")
    parser.add_argument("--history", action="store_true", help="read the repository's archived trace sources")
    parser.add_argument("--artifacts", type=Path, help="write each-step CSV.gz and a loss curve PNG")
    parser.add_argument("--different-rank-layout", action="store_true", help="compare same-host pilot inputs globally across changed rank allocation")
    parser.add_argument("--layout-nc", type=Path, help="replay the NC sealed layout against actual rank digests")
    parser.add_argument("--layout-c", type=Path, help="replay the C sealed layout against actual rank digests")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report, phase_rows = {}, {}
    if args.artifacts:
        args.artifacts.mkdir(parents=True, exist_ok=True)
    for phase in ("nc", "c"):
        before, left = current_phase(args.before / phase)
        kernels, right = current_phase(args.kernels / phase)
        result = {"before": left, "kernels": right, "comparison": compare(before, left, kernels, right)}
        for rows, key in ((before, "before"), (kernels, "kernels")):
            if rows is not None:
                result[key]["unpaired_summary"] = summary(rows)
        if args.history:
            result["historical_context"] = historical(phase, before, left, kernels, right)
        if args.different_rank_layout:
            result["different_rank_layout_comparison"] = compare_different_layouts(before, left, kernels, right)
        if args.artifacts and (before is not None or kernels is not None):
            table = args.artifacts / f"{phase}-optimizer-steps.csv.gz"
            write_step_table(table, before, left, kernels, right)
            result["per_step_csv"] = str(table.resolve())
        phase_rows[phase] = (before, kernels)
        if layout := getattr(args, f"layout_{phase}"):
            result["frozen_layout_replay"] = verify_frozen_layout(
                layout, (("before", before, left), ("kernels", kernels, right)),
            )
        report[phase] = result
    if args.artifacts and any(rows is not None and len(rows) for pair in phase_rows.values() for rows in pair):
        chart = args.artifacts / "loss-curves.png"
        plot_loss(chart, phase_rows)
        report["loss_curve_png"] = str(chart.resolve())
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
