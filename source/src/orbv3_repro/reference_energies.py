"""Dataset-fitted elemental reference energies and auditable artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
import json
import math
import os

import numpy as np


REFERENCE_ARTIFACT_SCHEMA_VERSION = 1
ORB_ELEMENT_COUNT = 118


@dataclass
class ReferenceStatistics:
    """Mergeable sufficient statistics for elemental linear regression."""

    gram_total: np.ndarray
    rhs_total: np.ndarray
    composition_sum: np.ndarray
    energy_sum: float
    energy_square_sum: float
    gram_per_atom: np.ndarray
    rhs_per_atom: np.ndarray
    composition_per_atom_sum: np.ndarray
    energy_per_atom_sum: float
    energy_per_atom_square_sum: float
    sample_count: int
    atom_count: int

    @classmethod
    def zeros(cls, element_count: int = ORB_ELEMENT_COUNT) -> "ReferenceStatistics":
        return cls(
            gram_total=np.zeros((element_count, element_count), dtype=np.float64),
            rhs_total=np.zeros(element_count, dtype=np.float64),
            composition_sum=np.zeros(element_count, dtype=np.float64),
            energy_sum=0.0,
            energy_square_sum=0.0,
            gram_per_atom=np.zeros(
                (element_count, element_count), dtype=np.float64
            ),
            rhs_per_atom=np.zeros(element_count, dtype=np.float64),
            composition_per_atom_sum=np.zeros(element_count, dtype=np.float64),
            energy_per_atom_sum=0.0,
            energy_per_atom_square_sum=0.0,
            sample_count=0,
            atom_count=0,
        )

    @property
    def element_count(self) -> int:
        return int(self.rhs_total.shape[0])

    def update(self, compositions: np.ndarray, energies: np.ndarray) -> None:
        x = np.asarray(compositions, dtype=np.float64)
        y = np.asarray(energies, dtype=np.float64).reshape(-1)
        if x.ndim != 2 or x.shape[1] != self.element_count:
            raise ValueError(
                f"compositions must have shape (n, {self.element_count}), found {x.shape}"
            )
        if x.shape[0] != y.shape[0] or x.shape[0] < 1:
            raise ValueError("composition and energy batches must be non-empty and aligned")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("composition and energy batches must be finite")
        if np.any(x < 0.0) or np.any(x != np.floor(x)):
            raise ValueError("composition counts must be non-negative integers")
        if np.any(x[:, 0] != 0.0):
            raise ValueError("atomic-number padding column 0 must remain zero")
        n_atoms = x.sum(axis=1)
        if np.any(n_atoms < 1.0):
            raise ValueError("every fitted structure must contain at least one atom")

        self.gram_total += x.T @ x
        self.rhs_total += x.T @ y
        self.composition_sum += x.sum(axis=0)
        self.energy_sum += float(y.sum(dtype=np.float64))
        self.energy_square_sum += float(np.dot(y, y))

        x_per_atom = x / n_atoms[:, None]
        y_per_atom = y / n_atoms
        self.gram_per_atom += x_per_atom.T @ x_per_atom
        self.rhs_per_atom += x_per_atom.T @ y_per_atom
        self.composition_per_atom_sum += x_per_atom.sum(axis=0)
        self.energy_per_atom_sum += float(y_per_atom.sum(dtype=np.float64))
        self.energy_per_atom_square_sum += float(
            np.dot(y_per_atom, y_per_atom)
        )
        self.sample_count += int(x.shape[0])
        self.atom_count += int(n_atoms.sum(dtype=np.float64))

    def merge(self, other: "ReferenceStatistics") -> None:
        if other.element_count != self.element_count:
            raise ValueError("cannot merge reference statistics with different widths")
        for name in (
            "gram_total",
            "rhs_total",
            "composition_sum",
            "gram_per_atom",
            "rhs_per_atom",
            "composition_per_atom_sum",
        ):
            getattr(self, name)[:] += getattr(other, name)
        self.energy_sum += other.energy_sum
        self.energy_square_sum += other.energy_square_sum
        self.energy_per_atom_sum += other.energy_per_atom_sum
        self.energy_per_atom_square_sum += other.energy_per_atom_square_sum
        self.sample_count += other.sample_count
        self.atom_count += other.atom_count

    def as_npz_payload(self) -> dict[str, np.ndarray]:
        return {
            "gram_total": self.gram_total,
            "rhs_total": self.rhs_total,
            "composition_sum": self.composition_sum,
            "energy_sum": np.asarray(self.energy_sum, dtype=np.float64),
            "energy_square_sum": np.asarray(
                self.energy_square_sum, dtype=np.float64
            ),
            "gram_per_atom": self.gram_per_atom,
            "rhs_per_atom": self.rhs_per_atom,
            "composition_per_atom_sum": self.composition_per_atom_sum,
            "energy_per_atom_sum": np.asarray(
                self.energy_per_atom_sum, dtype=np.float64
            ),
            "energy_per_atom_square_sum": np.asarray(
                self.energy_per_atom_square_sum, dtype=np.float64
            ),
            "sample_count": np.asarray(self.sample_count, dtype=np.int64),
            "atom_count": np.asarray(self.atom_count, dtype=np.int64),
        }

    @classmethod
    def from_npz(cls, values: Mapping[str, Any]) -> "ReferenceStatistics":
        required = {
            "gram_total",
            "rhs_total",
            "composition_sum",
            "energy_sum",
            "energy_square_sum",
            "gram_per_atom",
            "rhs_per_atom",
            "composition_per_atom_sum",
            "energy_per_atom_sum",
            "energy_per_atom_square_sum",
            "sample_count",
            "atom_count",
        }
        missing = sorted(required - set(values))
        if missing:
            raise ValueError(f"reference statistics are missing fields: {missing}")
        result = cls(
            gram_total=np.asarray(values["gram_total"], dtype=np.float64).copy(),
            rhs_total=np.asarray(values["rhs_total"], dtype=np.float64).copy(),
            composition_sum=np.asarray(
                values["composition_sum"], dtype=np.float64
            ).copy(),
            energy_sum=float(np.asarray(values["energy_sum"]).item()),
            energy_square_sum=float(
                np.asarray(values["energy_square_sum"]).item()
            ),
            gram_per_atom=np.asarray(
                values["gram_per_atom"], dtype=np.float64
            ).copy(),
            rhs_per_atom=np.asarray(
                values["rhs_per_atom"], dtype=np.float64
            ).copy(),
            composition_per_atom_sum=np.asarray(
                values["composition_per_atom_sum"], dtype=np.float64
            ).copy(),
            energy_per_atom_sum=float(
                np.asarray(values["energy_per_atom_sum"]).item()
            ),
            energy_per_atom_square_sum=float(
                np.asarray(values["energy_per_atom_square_sum"]).item()
            ),
            sample_count=int(np.asarray(values["sample_count"]).item()),
            atom_count=int(np.asarray(values["atom_count"]).item()),
        )
        result.validate()
        return result

    def validate(self) -> None:
        width = self.element_count
        if width != ORB_ELEMENT_COUNT:
            raise ValueError(
                f"ORB reference statistics require width {ORB_ELEMENT_COUNT}, found {width}"
            )
        expected_shapes = {
            "gram_total": (width, width),
            "rhs_total": (width,),
            "composition_sum": (width,),
            "gram_per_atom": (width, width),
            "rhs_per_atom": (width,),
            "composition_per_atom_sum": (width,),
        }
        for name, shape in expected_shapes.items():
            value = getattr(self, name)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"invalid {name} in reference statistics")
        if self.sample_count < 1 or self.atom_count < self.sample_count:
            raise ValueError("invalid reference-statistics sample or atom count")
        if not all(
            math.isfinite(value)
            for value in (
                self.energy_sum,
                self.energy_square_sum,
                self.energy_per_atom_sum,
                self.energy_per_atom_square_sum,
            )
        ):
            raise ValueError("reference-statistics energy moments must be finite")
        if np.any(self.composition_sum < 0.0):
            raise ValueError("reference-statistics compositions cannot be negative")
        if self.composition_sum[0] != 0.0:
            raise ValueError("atomic-number padding column 0 must remain unused")


def merge_statistics(values: Iterable[ReferenceStatistics]) -> ReferenceStatistics:
    merged = ReferenceStatistics.zeros()
    count = 0
    for value in values:
        value.validate()
        merged.merge(value)
        count += 1
    if count < 1:
        raise ValueError("at least one reference-statistics record is required")
    merged.validate()
    return merged


def _objective_matrices(
    statistics: ReferenceStatistics, objective: str
) -> tuple[np.ndarray, np.ndarray]:
    if objective == "total-energy-ols":
        return statistics.gram_total, statistics.rhs_total
    if objective == "per-atom-energy-ols":
        return statistics.gram_per_atom, statistics.rhs_per_atom
    raise ValueError(
        "reference objective must be total-energy-ols or per-atom-energy-ols"
    )


def solve_reference_coefficients(
    statistics: ReferenceStatistics,
    *,
    objective: str = "total-energy-ols",
    rcond: float = 1.0e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Solve a scaled, no-intercept least-squares elemental reference."""
    statistics.validate()
    if not 0.0 < rcond < 1.0:
        raise ValueError("rcond must be in (0, 1)")
    gram, rhs = _objective_matrices(statistics, objective)
    active = np.flatnonzero(np.diag(gram) > 0.0)
    active = active[active != 0]
    if len(active) < 1:
        raise ValueError("no real atomic-number columns are present in the fit")

    active_gram = gram[np.ix_(active, active)]
    scale = np.sqrt(np.diag(active_gram))
    if np.any(scale <= 0.0) or not np.isfinite(scale).all():
        raise ValueError("invalid elemental column scale in reference fit")
    scaled_gram = active_gram / np.outer(scale, scale)
    scaled_rhs = rhs[active] / scale
    scaled_gram = 0.5 * (scaled_gram + scaled_gram.T)
    eigenvalues, eigenvectors = np.linalg.eigh(scaled_gram)
    largest = float(np.max(eigenvalues))
    if not math.isfinite(largest) or largest <= 0.0:
        raise ValueError("reference-fit Gram matrix has no positive spectrum")
    cutoff = rcond * largest
    keep = eigenvalues > cutoff
    rank = int(np.count_nonzero(keep))
    if rank < 1:
        raise ValueError("reference-fit Gram matrix has zero numerical rank")
    scaled_coefficients = eigenvectors[:, keep] @ (
        (eigenvectors[:, keep].T @ scaled_rhs) / eigenvalues[keep]
    )
    coefficients = np.zeros(ORB_ELEMENT_COUNT, dtype=np.float64)
    coefficients[active] = scaled_coefficients / scale
    if not np.isfinite(coefficients).all() or coefficients[0] != 0.0:
        raise ValueError("fitted elemental reference coefficients are invalid")

    smallest_kept = float(np.min(eigenvalues[keep]))
    diagnostics = {
        "objective": objective,
        "rcond": float(rcond),
        "active_atomic_numbers": active.astype(int).tolist(),
        "active_element_count": int(len(active)),
        "rank": rank,
        "rank_deficient": bool(rank < len(active)),
        "scaled_gram_eigenvalue_max": largest,
        "scaled_gram_eigenvalue_min_kept": smallest_kept,
        "scaled_gram_condition_number_kept": largest / smallest_kept,
        "scaled_gram_cutoff": cutoff,
    }
    diagnostics["residuals"] = residual_moment_record(statistics, coefficients)
    return coefficients, diagnostics


def _moment_record(sum_value: float, square_sum: float, count: int) -> dict[str, float]:
    mean = sum_value / count
    second = max(square_sum / count, 0.0)
    variance = max(second - mean * mean, 0.0)
    return {
        "mean": mean,
        "std": math.sqrt(variance),
        "rmse": math.sqrt(second),
    }


def residual_moment_record(
    statistics: ReferenceStatistics, coefficients: np.ndarray
) -> dict[str, Any]:
    """Return exact energy-minus-reference moments without a second data pass."""
    beta = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if beta.shape != (ORB_ELEMENT_COUNT,) or not np.isfinite(beta).all():
        raise ValueError("reference coefficients must be finite with shape (118,)")
    total_sum = statistics.energy_sum - float(statistics.composition_sum @ beta)
    total_square_sum = _residual_square_sum(
        statistics.gram_total,
        statistics.rhs_total,
        statistics.energy_square_sum,
        beta,
    )
    per_atom_sum = statistics.energy_per_atom_sum - float(
        statistics.composition_per_atom_sum @ beta
    )
    per_atom_square_sum = _residual_square_sum(
        statistics.gram_per_atom,
        statistics.rhs_per_atom,
        statistics.energy_per_atom_square_sum,
        beta,
    )
    return {
        "sign": "energy-minus-reference",
        "total_energy_ev_per_structure": _moment_record(
            total_sum, total_square_sum, statistics.sample_count
        ),
        "energy_ev_per_atom": _moment_record(
            per_atom_sum, per_atom_square_sum, statistics.sample_count
        ),
    }


def _residual_square_sum(
    gram: np.ndarray,
    rhs: np.ndarray,
    target_square_sum: float,
    coefficients: np.ndarray,
) -> float:
    """Evaluate a cancellation-prone quadratic residual in extended precision."""
    extended = np.longdouble
    beta = np.asarray(coefficients, dtype=extended)
    gram_extended = np.asarray(gram, dtype=extended)
    rhs_extended = np.asarray(rhs, dtype=extended)
    target = extended(target_square_sum)
    cross = extended(2.0) * (beta @ rhs_extended)
    fitted = beta @ gram_extended @ beta
    residual = target - cross + fitted
    scale = abs(target) + abs(cross) + abs(fitted)
    tolerance = extended(64.0) * np.finfo(extended).eps * max(
        scale, extended(1.0)
    )
    if abs(residual) <= tolerance:
        residual = extended(0.0)
    if residual < 0.0:
        raise ValueError(
            "reference residual square sum is negative beyond numerical tolerance"
        )
    return float(residual)


def write_reference_artifact(
    path: str | Path,
    coefficients: np.ndarray,
    metadata: Mapping[str, Any],
) -> None:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if values.shape != (ORB_ELEMENT_COUNT,) or not np.isfinite(values).all():
        raise ValueError("reference artifact requires 118 finite coefficients")
    if values[0] != 0.0:
        raise ValueError("reference artifact coefficient 0 must be zero padding")
    payload = dict(metadata)
    payload["schema_version"] = REFERENCE_ARTIFACT_SCHEMA_VERSION
    payload["coefficient_count"] = ORB_ELEMENT_COUNT
    metadata_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                coefficients=values,
                metadata_json=np.asarray(metadata_json),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load_reference_artifact(
    path: str | Path, *, require_complete: bool = True
) -> tuple[np.ndarray, dict[str, Any]]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"dataset-fitted reference artifact not found: {source}")
    with np.load(source, allow_pickle=False) as values:
        if set(values.files) != {"coefficients", "metadata_json"}:
            raise ValueError(
                "reference artifact must contain exactly coefficients and metadata_json"
            )
        coefficients = np.asarray(values["coefficients"], dtype=np.float64).copy()
        raw_metadata = np.asarray(values["metadata_json"])
    if raw_metadata.ndim != 0 or not np.issubdtype(raw_metadata.dtype, np.str_):
        raise ValueError("reference artifact metadata_json must be a scalar string")
    metadata = json.loads(str(raw_metadata.item()))
    if not isinstance(metadata, dict):
        raise ValueError("reference artifact metadata must decode to an object")
    if metadata.get("schema_version") != REFERENCE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported reference artifact schema version")
    if metadata.get("coefficient_count") != ORB_ELEMENT_COUNT:
        raise ValueError("reference artifact coefficient count differs from ORB")
    if require_complete and metadata.get("fit_complete") is not True:
        raise ValueError("dataset-fitted reference artifact is not a complete fit")
    if coefficients.shape != (ORB_ELEMENT_COUNT,):
        raise ValueError("reference artifact coefficients must have shape (118,)")
    if not np.isfinite(coefficients).all() or coefficients[0] != 0.0:
        raise ValueError("reference artifact coefficients are invalid")
    return coefficients, metadata
