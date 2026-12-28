"""Freeze shared rank forecasts from the recorded T16/T17 experiments."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np

from t16_t17 import history_forecast


def payload_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fit_history(features, residual, train):
    """Learn the repeatable shape component of a historical same-batch residual."""
    rows = features[train].reshape(-1, features.shape[-1])
    mean = rows.mean(axis=0)
    scale = np.maximum(rows.std(axis=0), 1e-9)
    normalized = np.clip((rows - mean) / scale, -4.0, 4.0)
    # Linear terms capture donor-to-T1 transfer and quadratic terms capture
    # residual geometry the affine duration model misses. No rank input is used.
    basis = np.concatenate((normalized, normalized**2), axis=-1)
    center = basis.mean(axis=0)
    design = basis - center
    target = residual[train].ravel()
    penalty = 0.15 * len(design) * np.eye(design.shape[1])
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    limit = max(0.01, float(np.quantile(np.abs(design @ weights), .95)))
    return {"mean": mean.tolist(), "scale": scale.tolist(), "basis_mean": center.tolist(),
            "weights": weights.tolist(), "limit_ms": limit}


def holdout_mae(actual, forecast):
    error = forecast - actual
    return np.r_[np.abs(error).mean(axis=(0, 2)), np.abs(error.sum(axis=1)).mean()].tolist()


def c_models(archive):
    path = archive / "strategies" / "c8-whole-w1-history" / "audit.py"
    history = module(path)
    cache = {}
    runs = {name: history.c8.stage.load_case(8, name, cache) for name in ("T1", "T2", "T4", "T6")}
    data = {name: history.features(run) for name, run in runs.items()}
    models = []
    evidence_path = path.with_name("results.json")
    evidence = json.loads(evidence_path.read_text())
    for name, run in runs.items():
        if json.loads(json.dumps(run["source"])) != evidence["sources"][name]:
            raise ValueError(f"{name} archive differs from the screened T17 inputs")
    for name in ("T4", "T6"):
        for early in (True, False):
            in_training_half = (history.STEPS <= 500) == early
            train = history.c8.REGULAR & in_training_half
            test = history.c8.REGULAR & ~in_training_half
            test_shape, test_duration = data["T2"]
            score = []
            pure, adjusted = [], []
            for wave in range(2):
                shape, duration = data[name]
                beta, bias = history.fit(shape[:, wave], duration[:, wave], train)
                old_shape, old_duration = data["T1"]
                residual = old_duration[:, wave] - (old_shape[:, wave] @ beta + bias)
                residual_fit = fit_history(old_shape[:, wave], residual, train)
                score.append({"beta": beta.tolist(), "offset_ms": bias.tolist(), "history": residual_fit})
                forecast = test_shape[test, wave] @ beta + bias
                pure.append(forecast)
                adjusted.append(forecast + history_forecast(test_shape[test, wave], residual_fit))
            actual = test_duration[test]
            models.append({"donor": name, "early_training_half": early, "waves": score,
                           "t2_holdout_updates": int(test.sum()),
                           "t2_holdout_mae_ms_w1_w2_combined": {
                               "rank_and_geometry": holdout_mae(actual, np.stack(pure, axis=1)),
                               "with_historical_residual": holdout_mae(actual, np.stack(adjusted, axis=1)),
                           }})
    return models, {"source_sha256": payload_digest(path), "screen_sha256": payload_digest(evidence_path),
                    "captures": {name: run["source"] for name, run in runs.items()}}


def calibration(archive):
    nc_path = archive / "strategies" / "trial-016-nc8-expanded-slot" / "plan-8-nc.audit.json"
    nc_reference = json.loads(nc_path.read_text())
    nc_models = [model for fold in nc_reference["calibration"] for model in fold["models"]]
    c, c_provenance = c_models(archive)
    return {"schema": 1, "nc": nc_models, "c": c,
            "provenance": {"t16_audit_sha256": payload_digest(nc_path),
                           "t16_plan_sha256": nc_reference["plan_sha256"],
                           "t17": c_provenance}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Historical long-balance directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = calibration(args.archive.resolve())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
