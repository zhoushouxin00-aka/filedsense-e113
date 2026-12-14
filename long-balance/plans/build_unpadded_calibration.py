"""Calibrate the unified NC -> C unpadded cost model from 8-GPU pure-compute telemetry.

Reads barrier-free CUDA-event telemetry (`rank-compute-{0..7}.bin`) from 8-GPU
unpadded NC and C runs, joins each `(step, wave, rank)` observation with its exact
assigned structure IDs from the sealed full-OMat24 FeatureCache + active layout,
and fits physical non-negative per-feature millisecond weights:
  cost(B) = beta_0 + offset_r + beta_n * N + beta_e * E + beta_q_tile * Q_tile32 + beta_q_csr * Q_csr

Outputs `unpadded_lineage_calibration.json` (`schema: "e113-unpadded-lineage-calibration-v1"`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.optimize import lsq_linear


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "full-omat24")]

from unpadded_balance import extract_unpadded_structure_features  # noqa: E402
from full_epoch import wave_layout  # noqa: E402
from step_timing import STEP as STEP_REC  # noqa: E402

RECORD = struct.Struct("<Qffff")
WORLD = 8


def load_rank_telemetry(telemetry_dir: Path) -> dict[int, dict[int, tuple[float, float, float, float]]]:
    """Return {rank: {step: (fwd_ms, w1_nosync_ms, w2_fwd_ms, step_gpu_ms)}}."""
    by_rank: dict[int, dict[int, tuple[float, float, float, float]]] = {}
    for rank in range(WORLD):
        path = telemetry_dir / f"rank-compute-{rank}.bin"
        if not path.is_file():
            raise FileNotFoundError(f"Missing rank telemetry file: {path}")
        raw = path.read_bytes()
        n_rec = len(raw) // RECORD.size
        rows: dict[int, tuple[float, float, float, float]] = {}
        for step, fwd_ms, w1_ms, w2_ms, step_ms in RECORD.iter_unpack(raw[: n_rec * RECORD.size]):
            rows[int(step)] = (float(fwd_ms), float(w1_ms), float(w2_ms), float(step_ms))
        by_rank[rank] = rows
    return by_rank


def load_step_wall_ms(phase_dir: Path, first_step: int, last_step: int) -> dict[int, float]:
    """Return {step: max_rank_end - min_rank_start in ms}."""
    starts: dict[int, list[float]] = {}
    ends: dict[int, list[float]] = {}
    for rank in range(WORLD):
        raw = (phase_dir / f"steps-rank-{rank}.bin").read_bytes()
        n_rec = len(raw) // STEP_REC.size
        for rec in STEP_REC.iter_unpack(raw[: n_rec * STEP_REC.size]):
            step = int(rec[0])
            if first_step <= step <= last_step:
                starts.setdefault(step, []).append(float(rec[1]))
                ends.setdefault(step, []).append(float(rec[2]))
    return {
        s: (max(ends[s]) - min(starts[s])) * 1e-6
        for s in sorted(starts)
        if len(starts[s]) == WORLD
    }


def build_wave_features(
    phase: str,
    layout_phase_dir: Path,
    feature_cache,
    order: np.ndarray,
    max_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-(step, wave, rank) feature sums [max_step, accum, 8, 4] and atom sums."""
    receipt = json.loads((layout_phase_dir / "receipt.json").read_text())
    lay = receipt["layout"]
    count = int(lay["train_samples"])
    structures = int(lay["structures"])
    accum = int(lay["accumulation"])
    assert phase in ("nc", "c") and ((phase == "nc" and accum == 1) or (phase == "c" and accum == 2))

    regular, tail = wave_layout(count, WORLD, structures, accum)
    ends = np.arange(regular + 1, dtype=np.int64) * (WORLD * structures)
    if tail:
        ends = np.concatenate((ends, ends[-1] + np.cumsum(tail, dtype=np.int64)))

    owners = np.load(layout_phase_dir / "ranks.npy", mmap_mode="r", allow_pickle=False)
    feats = np.zeros((max_step, accum, WORLD, 4), dtype=np.float64)
    atom_sums = np.zeros((max_step, accum, WORLD), dtype=np.int64)

    total_waves = max_step * accum
    stop_cursor = int(ends[total_waves])
    window_ids = order[:stop_cursor].astype(np.int64)
    # Sort indices for sequential mmap read on network filesystem, then scatter back
    sort_perm = np.argsort(window_ids)
    inv_perm = np.empty_like(sort_perm)
    inv_perm[sort_perm] = np.arange(len(sort_perm))
    atoms_s, edges_s, counts_s, maxima_s = feature_cache.window(window_ids[sort_perm])
    atoms_all = np.asarray(atoms_s)[inv_perm]
    edges_all = np.asarray(edges_s)[inv_perm]
    counts_all = np.asarray(counts_s)[inv_perm]
    maxima_all = np.asarray(maxima_s)[inv_perm]
    n_f, e_f, q_tile, q_csr = extract_unpadded_structure_features(
        np.asarray(atoms_all),
        np.asarray(edges_all),
        np.asarray(counts_all),
        np.asarray(maxima_all),
    )
    owners_slice = np.asarray(owners[:stop_cursor], dtype=np.int64)

    for step_idx in range(max_step):
        for w in range(accum):
            wave_idx = step_idx * accum + w
            s0, s1 = int(ends[wave_idx]), int(ends[wave_idx + 1])
            ow = owners_slice[s0:s1]
            for r in range(WORLD):
                mask = ow == r
                feats[step_idx, w, r, 0] = n_f[s0:s1][mask].sum()
                feats[step_idx, w, r, 1] = e_f[s0:s1][mask].sum()
                feats[step_idx, w, r, 2] = q_tile[s0:s1][mask].sum()
                feats[step_idx, w, r, 3] = q_csr[s0:s1][mask].sum()
                atom_sums[step_idx, w, r] = int(n_f[s0:s1][mask].sum())
    return feats, atom_sums


def fit_constrained_linear_model(
    x_feat: np.ndarray,
    ranks: np.ndarray,
    y_ms: np.ndarray,
    *,
    require_q_csr: bool,
) -> dict:
    """Fit y_ms ~ beta_0 + offset[r] + x_feat @ beta with beta >= 0 and min(offset) == 0."""
    m = len(y_ms)
    # Design columns: [intercept, n, e, q_tile, (q_csr), r1..r7]
    scales = np.array([1e3, 1e5, 1e6, 1e7], dtype=np.float64)
    if require_q_csr:
        active_cols = [0, 1, 2, 3]
        feat_lb = [0.0, 0.0, 0.0, 0.0]
    else:
        active_cols = [0, 1, 2]
        feat_lb = [0.0, 0.0, 0.0]
    n_feat = len(active_cols)
    design = np.zeros((m, 1 + n_feat + 7), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1 : 1 + n_feat] = x_feat[:, active_cols] / scales[active_cols][None, :]
    for r in range(1, WORLD):
        design[:, n_feat + r] = (ranks == r).astype(np.float64)

    lb = np.array([0.0] + feat_lb + [-50.0] * 7)
    ub = np.array([np.inf] * (1 + n_feat) + [50.0] * 7)

    # Robust 2-pass Huber-like outlier trim (drops top 2% GC/OS jitter spikes > 3*MAD)
    res1 = lsq_linear(design, y_ms, bounds=(lb, ub), lsmr_tol="auto")
    resid1 = y_ms - design @ res1.x
    med = float(np.median(resid1))
    mad = max(float(np.median(np.abs(resid1 - med))) * 1.4826, 0.5)
    inliers = np.abs(resid1 - med) <= 3.5 * mad
    res = lsq_linear(design[inliers], y_ms[inliers], bounds=(lb, ub), lsmr_tol="auto")

    coef = res.x
    beta_0 = float(coef[0])
    betas = np.zeros(4, dtype=np.float64)
    betas[active_cols] = coef[1 : 1 + n_feat] / scales[active_cols]
    raw_offsets = np.concatenate(([0.0], coef[1 + n_feat : 1 + n_feat + 7]))
    min_off = float(raw_offsets.min())
    offsets = raw_offsets - min_off
    beta_0 = max(0.0, beta_0 + min_off)

    pred = beta_0 + offsets[ranks] + x_feat @ betas
    err = y_ms - pred
    ss_res = float(np.sum((y_ms[inliers] - pred[inliers]) ** 2))
    ss_tot = float(np.sum((y_ms[inliers] - np.mean(y_ms[inliers])) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    mean_feat = x_feat[inliers].mean(axis=0)
    contrib_ms = mean_feat * betas

    return {
        "beta_0_ms": beta_0,
        "beta_atoms_ms": float(betas[0]),
        "beta_edges_ms": float(betas[1]),
        "beta_q_tile_ms": float(betas[2]),
        "beta_q_csr_ms": float(betas[3]),
        "rank_offsets_ms": [float(v) for v in offsets],
        "fit_metrics": {
            "samples_total": int(m),
            "samples_inliers": int(inliers.sum()),
            "r2_inliers": r2,
            "rmse_all_ms": float(np.sqrt(np.mean(err**2))),
            "rmse_inliers_ms": float(np.sqrt(np.mean(err[inliers] ** 2))),
            "mae_inliers_ms": float(np.mean(np.abs(err[inliers]))),
            "mean_target_ms": float(np.mean(y_ms[inliers])),
            "mean_feature_contributions_ms": {
                "beta_0_ms": beta_0,
                "atoms_ms": float(contrib_ms[0]),
                "edges_ms": float(contrib_ms[1]),
                "q_tile_ms": float(contrib_ms[2]),
                "q_csr_ms": float(contrib_ms[3]),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nc-run", type=Path, required=True, help="Completed NC pilot output dir")
    parser.add_argument("--c-run", type=Path, required=True, help="Completed C pilot output dir")
    parser.add_argument("--layout", type=Path, required=True, help="Layout dir used during pilots")
    parser.add_argument("--features", type=Path, required=True, help="Sealed 100.8M FeatureCache dir")
    parser.add_argument("--skip-steps", type=int, default=40, help="Warmup steps to skip")
    parser.add_argument("--max-step", type=int, default=160, help="Last pilot step to include")
    parser.add_argument("--output", type=Path, default=HERE / "unpadded_lineage_calibration.json")
    args = parser.parse_args()

    from replay import build_manifest, config_for_phase, load_handoff, stage_frozen_source
    from graph_features import FeatureCache
    from tempfile import TemporaryDirectory

    handoff = load_handoff()
    source = stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]
    from orbv3_repro.data.sampler import _seeded_integer

    manifest_file = args.nc_run / "data.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.is_file() else build_manifest()
    with TemporaryDirectory(prefix="e113-calib-") as tmp:
        tmp_path = Path(tmp)
        manifest_path = tmp_path / "data.json"
        handoff.write_json(manifest_path, manifest)
        nc_cfg = config_for_phase("nc", tmp_path / "nc", manifest_path)
        cache = FeatureCache(args.features.resolve(), nc_cfg, manifest)

    count = int(cache.sample_count)
    seed = int(nc_cfg["runtime"]["seed"])
    order = np.random.default_rng(_seeded_integer(seed, 0, 43)).permutation(count).astype(np.int32)

    # 1. Calibrate NC pure compute model
    nc_tel_dir = args.nc_run / "rank-compute"
    if not nc_tel_dir.is_dir():
        nc_tel_dir = args.nc_run / "nc" / "rank-compute"
    nc_tel = load_rank_telemetry(nc_tel_dir)
    nc_feats, _ = build_wave_features("nc", args.layout / "nc", cache, order, args.max_step)
    nc_x, nc_r, nc_y_fwd, nc_step_max = [], [], [], []
    nc_fwd_gaps = []
    for step in range(args.skip_steps + 1, args.max_step + 1):
        if all(step in nc_tel[r] for r in range(WORLD)):
            fwds = [nc_tel[r][step][0] for r in range(WORLD)]
            steps_gpu = [nc_tel[r][step][3] for r in range(WORLD)]
            nc_fwd_gaps.append(max(fwds) - min(fwds))
            nc_step_max.append((max(steps_gpu), max(fwds)))
            for r in range(WORLD):
                nc_x.append(nc_feats[step - 1, 0, r])
                nc_r.append(r)
                nc_y_fwd.append(nc_tel[r][step][0])

    nc_x_arr = np.asarray(nc_x, dtype=np.float64)
    nc_r_arr = np.asarray(nc_r, dtype=np.int64)
    nc_y_fwd_arr = np.asarray(nc_y_fwd, dtype=np.float64)
    # Scale pure collective-free Forward+Loss ms to full F+B1 pure compute ms
    # (median ratio of step GPU makespan minus ~6ms AdamW/AllReduce tail over max_r fwd_ms)
    fb1_ratios = [max(2.2, (s_gpu - 8.0) / max(s_fwd, 1.0)) for s_gpu, s_fwd in nc_step_max]
    fb1_scale = float(np.median(fb1_ratios))
    nc_fit = fit_constrained_linear_model(
        nc_x_arr, nc_r_arr, nc_y_fwd_arr * fb1_scale, require_q_csr=False
    )
    nc_fit["fb1_over_fwd_scale"] = fb1_scale
    nc_fit["max_atoms_per_rank"] = 1_000_000
    nc_fit["swap_rounds"] = 32
    nc_fit["pilot_t16_fwd_spread_p50_ms"] = float(np.median(nc_fwd_gaps))
    nc_fit["pilot_t16_fwd_spread_mean_ms"] = float(np.mean(nc_fwd_gaps))

    # 2. Calibrate C double-backward (F + B1 + B2) pure compute model from collective-free Wave 1 no_sync()
    c_tel_dir = args.c_run / "rank-compute"
    if not c_tel_dir.is_dir():
        c_tel_dir = args.c_run / "c" / "rank-compute"
    c_tel = load_rank_telemetry(c_tel_dir)
    c_feats, _ = build_wave_features("c", args.layout / "c", cache, order, args.max_step)
    c_x, c_r, c_y_w1 = [], [], []
    c_w1_gaps = []
    for step in range(args.skip_steps + 1, args.max_step + 1):
        if all(step in c_tel[r] for r in range(WORLD)):
            w1s = [c_tel[r][step][1] for r in range(WORLD)]
            c_w1_gaps.append(max(w1s) - min(w1s))
            for r in range(WORLD):
                c_x.append(c_feats[step - 1, 0, r])
                c_r.append(r)
                c_y_w1.append(c_tel[r][step][1])

    c_x_arr = np.asarray(c_x, dtype=np.float64)
    c_r_arr = np.asarray(c_r, dtype=np.int64)
    c_y_w1_arr = np.asarray(c_y_w1, dtype=np.float64)
    c_fit = fit_constrained_linear_model(c_x_arr, c_r_arr, c_y_w1_arr, require_q_csr=True)
    c_fit["max_atoms_per_rank"] = 1_000_000
    c_fit["wave_activation_limit_bytes"] = int(48 * (1024**3))
    c_fit["swap_rounds"] = 32
    c_fit["joint_swap_rounds"] = 28
    c_fit["pilot_t17_wave1_nosync_spread_p50_ms"] = float(np.median(c_w1_gaps))
    c_fit["pilot_t17_wave1_nosync_spread_mean_ms"] = float(np.mean(c_w1_gaps))

    payload = {
        "schema": "e113-unpadded-lineage-calibration-v1",
        "lineage": {
            "base_strategy": "UnpaddedNCPlanner (additive unpadded (N, E, Q_tile32, Q_csr) + singleton LPT + vectorized 2-opt min-max swaps + anti-monotone rank offset assignment)",
            "derived_c_strategy": "UnpaddedCPlanner(UnpaddedNCPlanner) (inherits NC pack_wave solver + F+B1+B2 CSR double-backward weights + activation memory guard + 2-wave W1+W2 anti-monotone complementary pairing + joint 2-wave cumulative-makespan fine swaps)",
        },
        "source_pilots": {
            "nc_run": str(args.nc_run.resolve()),
            "c_run": str(args.c_run.resolve()),
            "layout": str(args.layout.resolve()),
            "steady_window": [args.skip_steps + 1, args.max_step],
        },
        "nc": nc_fit,
        "c": c_fit,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
