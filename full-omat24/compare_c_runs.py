"""Live or post-hoc comparison of two full-OMat24 C-stage runs (sample parity, loss alignment, speedup)."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import statistics
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from step_timing import STEP

WORLD = 8
ACCUMULATION = 2
SAMPLES_PER_RANK_STEP = 64


def load_rank_prefix(phase_dir: Path, rank: int, limit: int | None = None):
    path = phase_dir / f"steps-rank-{rank}.bin"
    if not path.is_file():
        return []
    raw = path.read_bytes()
    count = len(raw) // STEP.size
    if limit is not None:
        count = min(count, limit)
    rows = list(STEP.iter_unpack(raw[: count * STEP.size]))
    for idx, row in enumerate(rows, 1):
        step, start, end, samples, waves, _, _, _, loss = row
        if step != idx or end < start or waves != ACCUMULATION or not samples or not isfinite(loss):
            raise ValueError(f"Corrupt C step record at rank={rank} step={idx} in {path}: {row}")
    return rows


def pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_wall_ms(walls: list[float]) -> dict[str, float]:
    s = sorted(walls)
    return {
        "count": len(s),
        "mean_ms": round(statistics.fmean(s), 3),
        "p50_ms": round(pct(s, 0.50), 3),
        "p10_ms": round(pct(s, 0.10), 3),
        "p90_ms": round(pct(s, 0.90), 3),
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-run", type=Path, required=True,
                        help="Run directory (or its c/ subdirectory) for Before (no custom kernels).")
    parser.add_argument("--kernels-run", type=Path, required=True,
                        help="Run directory (or its c/ subdirectory) for Kernels (25b25fe qualified C).")
    parser.add_argument("--steady-skip", type=int, default=25,
                        help="Warmup steps skipped for steady-state speedup statistics (default: 25).")
    parser.add_argument("--output", type=Path,
                        help="Optional JSON output file path.")
    args = parser.parse_args()

    before_c = args.before_run / "c" if (args.before_run / "c").is_dir() else args.before_run
    kernels_c = args.kernels_run / "c" if (args.kernels_run / "c").is_dir() else args.kernels_run

    before_ranks = [load_rank_prefix(before_c, r) for r in range(WORLD)]
    kernels_ranks = [load_rank_prefix(kernels_c, r) for r in range(WORLD)]

    before_steps = min(len(rows) for rows in before_ranks)
    kernels_steps = min(len(rows) for rows in kernels_ranks)
    common_steps = min(before_steps, kernels_steps)

    report: dict[str, object] = {
        "before_c": str(before_c.resolve()),
        "kernels_c": str(kernels_c.resolve()),
        "before_flushed_steps": before_steps,
        "kernels_flushed_steps": kernels_steps,
        "compared_common_steps": common_steps,
    }

    if common_steps == 0:
        print(json.dumps(report, indent=2), flush=True)
        return

    sample_mismatches = 0
    before_walls: list[float] = []
    kernels_walls: list[float] = []
    before_losses: list[float] = []
    kernels_losses: list[float] = []
    rel_diffs: list[float] = []
    max_ratio = 0.0
    max_ratio_step = 0

    for idx in range(common_steps):
        b_starts, b_ends = [], []
        k_starts, k_ends = [], []
        for r in range(WORLD):
            b_row = before_ranks[r][idx]
            k_row = kernels_ranks[r][idx]
            if b_row[3:8] != k_row[3:8]:
                sample_mismatches += 1
            b_starts.append(b_row[1])
            b_ends.append(b_row[2])
            k_starts.append(k_row[1])
            k_ends.append(k_row[2])
        before_walls.append((max(b_ends) - min(b_starts)) / 1e6)
        kernels_walls.append((max(k_ends) - min(k_starts)) / 1e6)
        b_loss = before_ranks[0][idx][8]
        k_loss = kernels_ranks[0][idx][8]
        before_losses.append(b_loss)
        kernels_losses.append(k_loss)
        denom = max(abs(b_loss), 1e-12)
        rel = abs(k_loss - b_loss) / denom
        rel_diffs.append(rel)
        ratio = k_loss / denom
        if ratio > max_ratio:
            max_ratio = ratio
            max_ratio_step = idx + 1

    sorted_rel = sorted(rel_diffs)
    mean_b_loss = statistics.fmean(before_losses)
    mean_k_loss = statistics.fmean(kernels_losses)

    report["ordered_sample_parity"] = {
        "rank_steps_checked": common_steps * WORLD,
        "mismatches": sample_mismatches,
        "all_match": sample_mismatches == 0,
    }
    report["loss_alignment"] = {
        "before_mean_loss": mean_b_loss,
        "kernels_mean_loss": mean_k_loss,
        "overall_mean_rel_delta_pct": round((mean_k_loss - mean_b_loss) / max(abs(mean_b_loss), 1e-12) * 100.0, 4),
        "stepwise_median_rel_diff_pct": round(pct(sorted_rel, 0.50) * 100.0, 4),
        "stepwise_mean_rel_diff_pct": round(statistics.fmean(sorted_rel) * 100.0, 4),
        "stepwise_p90_rel_diff_pct": round(pct(sorted_rel, 0.90) * 100.0, 4),
        "max_kernels_over_before_ratio": round(max_ratio, 4),
        "max_ratio_step": max_ratio_step,
        "latest_step": {
            "step": common_steps,
            "before_loss": before_losses[-1],
            "kernels_loss": kernels_losses[-1],
            "rel_delta_pct": round((kernels_losses[-1] - before_losses[-1]) / max(abs(before_losses[-1]), 1e-12) * 100.0, 4),
        },
    }

    all_b = summarize_wall_ms(before_walls)
    all_k = summarize_wall_ms(kernels_walls)
    report["timing_all_common_steps"] = {
        "before": all_b,
        "kernels": all_k,
        "speedup_p50": round(all_b["p50_ms"] / all_k["p50_ms"], 4),
        "speedup_mean": round(all_b["mean_ms"] / all_k["mean_ms"], 4),
    }

    skip = min(args.steady_skip, max(common_steps - 1, 0))
    if common_steps > args.steady_skip:
        st_b = summarize_wall_ms(before_walls[skip:])
        st_k = summarize_wall_ms(kernels_walls[skip:])
        report["timing_steady_state"] = {
            "first_step": skip + 1,
            "last_step": common_steps,
            "before": st_b,
            "kernels": st_k,
            "speedup_p50": round(st_b["p50_ms"] / st_k["p50_ms"], 4),
            "speedup_mean": round(st_b["mean_ms"] / st_k["mean_ms"], 4),
        }

    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
