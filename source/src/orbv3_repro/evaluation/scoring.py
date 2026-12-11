"""Strict Matbench Discovery post-processing for ORB relaxation shards.

The expensive model relaxation and this CPU-only scoring phase deliberately use
different environments.  Imports from Matbench Discovery and pymatgen therefore
stay inside the functions that need them; shard validation remains usable with
only the Python standard library.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, TextIO
import csv
import gzip
import hashlib
import heapq
import io
import json
import math
import os
import re
import time


_SHARD_NAME = re.compile(r"shard-(\d+)-of-(\d+)\.jsonl\Z")
_MERGED_NAME = "merged-relaxations.jsonl.gz"
_COVERAGE_NAME = "relaxation-coverage.json"
_MISSING_NAME = "missing-index-ranges.jsonl.gz"
_PREDICTIONS_NAME = "formation-energies.csv.gz"
_STRUCTURES_NAME = "relaxed-structures.jsonl.gz"
_UNIQUE_PROTOTYPE_COLUMN = "unique_prototype"
_SPG_NUM_DIFF_COLUMN = "spg_num_diff"
_N_SYM_OPS_DIFF_COLUMN = "n_sym_ops_diff"
_STRUCTURE_RMSD_COLUMN = "structure_rmsd_vs_dft"
_CPS_NAME = "combined-performance-score.json"
_CPS_RMSD_BASELINE = 0.15
_CPS_WEIGHTS = {
    "unique_prototype_f1": 0.5,
    "geometry_rmsd": 0.1,
    "phonondb_kappa_srme": 0.4,
}


@dataclass(frozen=True)
class MergeSummary:
    """Validated coverage of a set of relaxation shards."""

    merged_path: Path
    coverage_path: Path
    missing_ranges_path: Path
    sample_count: int
    n_shards: int
    present_shards: tuple[int, ...]
    record_count: int
    success_count: int
    failure_count: int
    missing_count: int
    complete: bool


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _shared_header_identity(header: Mapping[str, Any]) -> dict[str, Any]:
    """Return cross-shard evaluation identity, excluding rank-local fields."""
    identity = {
        key: header.get(key)
        for key in ("schema_version", "model", "dataset", "settings", "n_shards", "limit")
    }
    model = identity.get("model")
    if isinstance(model, Mapping):
        identity["model"] = {
            key: value for key, value in model.items() if key != "device"
        }
    return identity


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert numpy-like scalars and non-finite floats to strict JSON values."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _finite_metric(name: str, value: Any, *, lower: float, upper: float | None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    metric = float(value)
    if not math.isfinite(metric) or metric < lower or (
        upper is not None and metric > upper
    ):
        interval = f"[{lower}, {upper}]" if upper is not None else f"[{lower}, inf)"
        raise ValueError(f"{name} must be finite and in {interval}, got {value!r}")
    return metric


def calculate_cps(
    unique_prototype_f1: float,
    geometry_rmsd: float,
    phonondb_kappa_srme: float,
) -> dict[str, Any]:
    """Calculate the frozen Matbench Discovery default-weight CPS.

    The normalization and weights mirror the benchmark snapshot's
    ``calculate_cps`` implementation. Every non-zero-weight component is
    required; invalid or out-of-range inputs fail instead of being coerced.
    """
    f1 = _finite_metric(
        "unique_prototype_f1", unique_prototype_f1, lower=0.0, upper=1.0
    )
    rmsd = _finite_metric("geometry_rmsd", geometry_rmsd, lower=0.0, upper=None)
    kappa = _finite_metric(
        "phonondb_kappa_srme", phonondb_kappa_srme, lower=0.0, upper=2.0
    )
    normalized = {
        "unique_prototype_f1": f1,
        "geometry_rmsd": max(0.0, min(1.0, 1.0 - rmsd / _CPS_RMSD_BASELINE)),
        "phonondb_kappa_srme": 1.0 - kappa / 2.0,
    }
    total_weight = sum(_CPS_WEIGHTS.values())
    contributions = {
        key: _CPS_WEIGHTS[key] * normalized[key] / total_weight
        for key in _CPS_WEIGHTS
    }
    return {
        "inputs": {
            "unique_prototype_f1": f1,
            "geometry_rmsd": rmsd,
            "phonondb_kappa_srme": kappa,
        },
        "normalization": {
            "geometry_rmsd_baseline": _CPS_RMSD_BASELINE,
            "phonondb_kappa_srme_maximum": 2.0,
        },
        "weights": dict(_CPS_WEIGHTS),
        "normalized_components": normalized,
        "weighted_contributions": contributions,
        "score": sum(contributions.values()),
    }


def _assigned_count(
    sample_count: int, *, n_shards: int, shard_index: int, limit: int
) -> int:
    count = (
        0
        if shard_index >= sample_count
        else 1 + (sample_count - 1 - shard_index) // n_shards
    )
    return min(count, limit) if limit else count


def _read_json_line(handle: TextIO, path: Path, line_number: int) -> dict[str, Any]:
    line = handle.readline()
    if not line:
        raise ValueError(f"unexpected end of file at {path}:{line_number}")
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON record is not an object at {path}:{line_number}")
    return value


def _iter_shard_records(
    handle: TextIO,
    *,
    path: Path,
    shard_index: int,
    n_shards: int,
    sample_count: int,
    count_by_shard: dict[int, int],
) -> Iterator[dict[str, Any]]:
    previous_index = -1
    count = 0
    for line_number, line in enumerate(handle, start=2):
        if not line.strip():
            raise ValueError(f"blank line in shard at {path}:{line_number}")
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid or interrupted JSON at {path}:{line_number}: {error}"
            ) from error
        if not isinstance(record, dict) or record.get("type") != "result":
            raise ValueError(f"invalid result record at {path}:{line_number}")
        database_index = record.get("database_index")
        if (
            isinstance(database_index, bool)
            or not isinstance(database_index, int)
            or not 0 <= database_index < sample_count
        ):
            raise ValueError(
                f"invalid database_index at {path}:{line_number}: {database_index!r}"
            )
        if database_index % n_shards != shard_index:
            raise ValueError(
                f"database_index {database_index} belongs to a different shard: {path}"
            )
        if database_index <= previous_index:
            raise ValueError(f"shard records are not strictly increasing: {path}")
        previous_index = database_index
        count += 1
        yield record
    count_by_shard[shard_index] = count


def _validate_result(record: Mapping[str, Any]) -> bool:
    """Validate one result and return whether it is a successful relaxation."""
    material_id = record.get("material_id")
    if not isinstance(material_id, str) or not material_id:
        raise ValueError("result has no non-empty material_id")
    error = record.get("error")
    if error is not None:
        if not isinstance(error, str) or not error:
            raise ValueError("failed result must contain a non-empty error string")
        return False
    energy = record.get("energy")
    if isinstance(energy, bool) or not isinstance(energy, (int, float)):
        raise ValueError(f"successful result has invalid energy: {energy!r}")
    if not math.isfinite(float(energy)):
        raise ValueError("successful result has non-finite energy")
    if not isinstance(record.get("structure"), dict):
        raise ValueError("successful result has no structure object")
    return True


def _validate_completion_marker(
    path: Path, *, sample_count: int, n_shards: int
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "dataset_sample_count": sample_count,
        "n_shards": n_shards,
        "assigned_count": sample_count,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"completion marker has unexpected {key}: "
                f"{payload.get(key)!r} != {value!r}"
            )
    success_count = payload.get("success_count")
    failure_count = payload.get("failure_count")
    for name, value in (
        ("success_count", success_count),
        ("failure_count", failure_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"completion marker has invalid {name}: {value!r}")
    if success_count + failure_count != sample_count:
        raise ValueError(
            "completion marker success/failure counts do not cover the dataset: "
            f"{success_count}+{failure_count}!={sample_count}"
        )
    return payload


def merge_relaxation_shards(
    relaxation_dir: str | Path,
    output_dir: str | Path,
    *,
    n_shards: int,
    allow_partial: bool = False,
) -> MergeSummary:
    """Strictly validate and stream-merge ORB relaxation shards.

    Formal mode requires every expected shard and exact ``0..sample_count-1``
    coverage. Failed relaxations remain exact-ID records and are later represented
    as NaN formation-energy predictions, matching the leaderboard's
    ``fillna=True`` classification semantics. A completion marker is validated
    when present, but exact durable shard coverage is itself sufficient proof.
    Partial mode is intentionally explicit and produces diagnostic output only.
    """
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    source = Path(relaxation_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination.mkdir(parents=True, exist_ok=True)

    discovered: dict[int, Path] = {}
    for path in source.glob("shard-*.jsonl"):
        match = _SHARD_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"unrecognized shard filename: {path.name}")
        shard_index, declared_n_shards = map(int, match.groups())
        if declared_n_shards != n_shards or not 0 <= shard_index < n_shards:
            raise ValueError(f"shard filename has unexpected topology: {path.name}")
        if shard_index in discovered:
            raise ValueError(f"duplicate shard index {shard_index}")
        discovered[shard_index] = path
    if not discovered:
        raise FileNotFoundError(f"no relaxation shards found in {source}")
    missing_shards = sorted(set(range(n_shards)) - set(discovered))
    if missing_shards and not allow_partial:
        raise FileNotFoundError(
            f"missing {len(missing_shards)} of {n_shards} shards; "
            f"first missing indices: {missing_shards[:20]}"
        )

    merged_path = destination / _MERGED_NAME
    coverage_path = destination / _COVERAGE_NAME
    missing_ranges_path = destination / _MISSING_NAME
    merged_tmp = merged_path.with_name(merged_path.name + ".tmp")
    missing_tmp = missing_ranges_path.with_name(missing_ranges_path.name + ".tmp")
    count_by_shard: dict[int, int] = {}

    with ExitStack() as stack:
        handles: dict[int, TextIO] = {
            shard_index: stack.enter_context(path.open("r", encoding="utf-8"))
            for shard_index, path in sorted(discovered.items())
        }
        headers = {
            shard_index: _read_json_line(handle, discovered[shard_index], 1)
            for shard_index, handle in handles.items()
        }
        first_index = min(headers)
        first_header = headers[first_index]
        if first_header.get("type") != "header":
            raise ValueError(f"first line is not a header: {discovered[first_index]}")
        dataset = first_header.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError("shard header has no dataset object")
        sample_count = dataset.get("sample_count")
        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, int)
            or sample_count < 1
        ):
            raise ValueError(f"invalid dataset sample_count: {sample_count!r}")
        shared_header = _shared_header_identity(first_header)
        if shared_header["n_shards"] != n_shards:
            raise ValueError("shard header n_shards does not match the requested topology")
        limit = shared_header["limit"]
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"invalid shard limit: {limit!r}")
        if limit and not allow_partial:
            raise ValueError("formal scoring does not accept limit-bounded shards")
        for shard_index, header in headers.items():
            if header.get("type") != "header":
                raise ValueError(f"first line is not a header: {discovered[shard_index]}")
            actual_shared = _shared_header_identity(header)
            if _canonical(actual_shared) != _canonical(shared_header):
                raise ValueError(f"shard headers describe different evaluations: {discovered[shard_index]}")
            expected_assigned = _assigned_count(
                sample_count,
                n_shards=n_shards,
                shard_index=shard_index,
                limit=limit,
            )
            if header.get("shard_index") != shard_index:
                raise ValueError(f"header shard_index does not match filename: {discovered[shard_index]}")
            if header.get("assigned_count") != expected_assigned:
                raise ValueError(f"header assigned_count is incorrect: {discovered[shard_index]}")

        completion_marker = None
        if not allow_partial:
            completion_marker = _validate_completion_marker(
                source / "relaxation-completed.json",
                sample_count=sample_count,
                n_shards=n_shards,
            )

        streams = [
            _iter_shard_records(
                handles[shard_index],
                path=discovered[shard_index],
                shard_index=shard_index,
                n_shards=n_shards,
                sample_count=sample_count,
                count_by_shard=count_by_shard,
            )
            for shard_index in sorted(handles)
        ]
        merged = heapq.merge(*streams, key=lambda record: record["database_index"])
        record_count = success_count = failure_count = missing_count = 0
        expected_index = 0
        material_ids: set[str] = set()
        with gzip.open(merged_tmp, "wt", encoding="utf-8") as merged_handle, gzip.open(
            missing_tmp, "wt", encoding="utf-8"
        ) as missing_handle:
            for record in merged:
                database_index = int(record["database_index"])
                if database_index < expected_index:
                    raise ValueError(f"duplicate database_index: {database_index}")
                if database_index > expected_index:
                    missing = {
                        "start": expected_index,
                        "stop": database_index,
                        "count": database_index - expected_index,
                    }
                    missing_handle.write(json.dumps(missing, sort_keys=True) + "\n")
                    missing_count += int(missing["count"])
                expected_index = database_index + 1
                success = _validate_result(record)
                material_id = str(record["material_id"])
                if material_id in material_ids:
                    raise ValueError(f"duplicate material_id: {material_id}")
                material_ids.add(material_id)
                if success:
                    success_count += 1
                else:
                    failure_count += 1
                merged_handle.write(json.dumps(record, sort_keys=True) + "\n")
                record_count += 1
            if expected_index < sample_count:
                missing = {
                    "start": expected_index,
                    "stop": sample_count,
                    "count": sample_count - expected_index,
                }
                missing_handle.write(json.dumps(missing, sort_keys=True) + "\n")
                missing_count += int(missing["count"])

    for shard_index, header in headers.items():
        actual_count = count_by_shard.get(shard_index, 0)
        expected_count = int(header["assigned_count"])
        if actual_count != expected_count and not allow_partial:
            raise ValueError(
                f"shard {shard_index} is incomplete: {actual_count} != {expected_count}"
            )
    complete = (
        not missing_shards
        and record_count == sample_count
        and missing_count == 0
        and len(material_ids) == sample_count
    )
    if not allow_partial and not complete:
        raise ValueError(
            "formal scoring requires exact durable ID coverage: "
            f"records={record_count}/{sample_count}, failures={failure_count}, "
            f"missing={missing_count}"
        )
    if completion_marker is not None:
        marker_counts = (
            int(completion_marker["success_count"]),
            int(completion_marker["failure_count"]),
        )
        actual_counts = (success_count, failure_count)
        if marker_counts != actual_counts:
            raise ValueError(
                "completion marker success/failure counts differ from shards: "
                f"{marker_counts!r} != {actual_counts!r}"
            )

    os.replace(merged_tmp, merged_path)
    os.replace(missing_tmp, missing_ranges_path)
    coverage = {
        "schema_version": 1,
        "mode": "diagnostic-partial" if allow_partial else "formal-complete",
        "formal_score_eligible": bool(complete and not allow_partial),
        "relaxation_dir": str(source),
        "merged_path": str(merged_path),
        "n_shards": n_shards,
        "present_shards": sorted(discovered),
        "missing_shards": missing_shards,
        "sample_count": sample_count,
        "record_count": record_count,
        "success_count": success_count,
        "failure_count": failure_count,
        "missing_count": missing_count,
        "completion_proof": {
            "exact_durable_shards": complete,
            "marker": "validated" if completion_marker is not None else "absent",
        },
        "failure_scoring_policy": {
            "name": "matbench-discovery-fillna-as-unstable",
            "formation_energy_representation": "NaN",
            "stable_reference_classification": "FN",
            "unstable_reference_classification": "TN",
        },
        "header": shared_header,
    }
    _atomic_json(coverage_path, coverage)
    return MergeSummary(
        merged_path=merged_path,
        coverage_path=coverage_path,
        missing_ranges_path=missing_ranges_path,
        sample_count=sample_count,
        n_shards=n_shards,
        present_shards=tuple(sorted(discovered)),
        record_count=record_count,
        success_count=success_count,
        failure_count=failure_count,
        missing_count=missing_count,
        complete=complete,
    )


def _iter_gzip_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from error
            if not isinstance(value, dict):
                raise ValueError(f"record is not an object at {path}:{line_number}")
            yield value


def prepare_mp2020_predictions(
    merged_path: str | Path,
    wbm_cse_path: str | Path,
    elemental_reference_entries_path: str | Path,
    output_dir: str | Path,
    *,
    sample_count: int,
    allow_partial: bool = False,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Apply MP2020 corrections and compute MP-reference formation energies."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    merged_file = Path(merged_path).expanduser().resolve()
    cse_file = Path(wbm_cse_path).expanduser().resolve()
    elemental_reference_file = (
        Path(elemental_reference_entries_path).expanduser().resolve()
    )
    destination = Path(output_dir).expanduser().resolve()
    if not merged_file.is_file():
        raise FileNotFoundError(merged_file)
    if not cse_file.is_file():
        raise FileNotFoundError(cse_file)
    if not elemental_reference_file.is_file():
        raise FileNotFoundError(elemental_reference_file)
    destination.mkdir(parents=True, exist_ok=True)

    from matbench_discovery import __version__ as matbench_version
    from pymatgen.core import Structure
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedEntry, ComputedStructureEntry

    with gzip.open(elemental_reference_file, "rt", encoding="utf-8") as handle:
        reference_payload = json.load(handle)
    if not isinstance(reference_payload, dict) or not reference_payload:
        raise ValueError("MP elemental reference entry file is not a non-empty object")
    elemental_reference_energies: dict[str, float] = {}
    for element, entry_dict in reference_payload.items():
        entry = ComputedEntry.from_dict(entry_dict)
        energy_per_atom = float(entry.energy_per_atom)
        if not math.isfinite(energy_per_atom):
            raise ValueError(f"non-finite MP elemental reference energy: {element}")
        elemental_reference_energies[str(element)] = energy_per_atom

    predictions_path = destination / _PREDICTIONS_NAME
    structures_path = destination / _STRUCTURES_NAME
    predictions_tmp = predictions_path.with_name(predictions_path.name + ".tmp")
    structures_tmp = structures_path.with_name(structures_path.name + ".tmp")
    merged_iter = iter(_iter_gzip_jsonl(merged_file))
    prediction = next(merged_iter, None)
    pymatgen_version = package_version("pymatgen")
    compatibility = MaterialsProject2020Compatibility()
    processed_count = reference_count = failed_count = prediction_row_count = 0
    correction_min = math.inf
    correction_max = -math.inf
    correction_sum = 0.0
    pending_entries: list[Any] = []
    pending_records: list[tuple[dict[str, Any], Any]] = []

    fieldnames = [
        "material_id",
        "database_index",
        "energy_uncorrected",
        "energy_mp2020_corrected",
        "energy_correction",
        "e_form_per_atom_orbv3",
        "converged",
        "n_steps",
        "max_force",
        "error",
    ]

    def flush_batch(writer: csv.DictWriter, structure_handle: TextIO) -> None:
        nonlocal processed_count, prediction_row_count
        nonlocal correction_min, correction_max, correction_sum
        if not pending_entries:
            return
        processed = compatibility.process_entries(
            pending_entries, clean=True, verbose=False
        )
        if len(processed) != len(pending_entries):
            raise ValueError(
                "MP2020 compatibility dropped entries: "
                f"{len(processed)} != {len(pending_entries)}"
            )
        for (record, structure), entry in zip(
            pending_records, processed, strict=True
        ):
            material_id = str(record["material_id"])
            if str(entry.entry_id) != material_id:
                raise ValueError(
                    f"MP2020 changed entry identity: {entry.entry_id!r} != {material_id!r}"
                )
            uncorrected = float(record["energy"])
            corrected = float(entry.energy)
            composition = entry.composition
            missing_references = {
                str(element)
                for element in composition.elements
                if str(element) not in elemental_reference_energies
            }
            if missing_references:
                raise ValueError(
                    f"missing MP elemental references for {material_id}: "
                    f"{sorted(missing_references)}"
                )
            elemental_energy = sum(
                elemental_reference_energies[str(element)] * amount
                for element, amount in composition.items()
            )
            formation = float(
                (entry.energy - elemental_energy) / composition.num_atoms
            )
            correction = corrected - uncorrected
            if not all(map(math.isfinite, (corrected, formation, correction))):
                raise ValueError(f"non-finite MP2020 result for {material_id}")
            correction_min = min(correction_min, correction)
            correction_max = max(correction_max, correction)
            correction_sum += correction
            writer.writerow(
                {
                    "material_id": material_id,
                    "database_index": record["database_index"],
                    "energy_uncorrected": format(uncorrected, ".17g"),
                    "energy_mp2020_corrected": format(corrected, ".17g"),
                    "energy_correction": format(correction, ".17g"),
                    "e_form_per_atom_orbv3": format(formation, ".17g"),
                    "converged": bool(record.get("converged")),
                    "n_steps": int(record.get("n_steps", 0)),
                    "max_force": record.get("max_force"),
                    "error": None,
                }
            )
            structure_handle.write(
                json.dumps(
                    {
                        "material_id": material_id,
                        "database_index": record["database_index"],
                        "structure": structure.as_dict(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            processed_count += 1
            prediction_row_count += 1
        pending_entries.clear()
        pending_records.clear()

    with gzip.open(cse_file, "rt", encoding="utf-8") as cse_handle, gzip.open(
        predictions_tmp, "wt", encoding="utf-8", newline=""
    ) as prediction_handle, gzip.open(
        structures_tmp, "wt", encoding="utf-8"
    ) as structure_handle:
        writer = csv.DictWriter(prediction_handle, fieldnames=fieldnames)
        writer.writeheader()
        for database_index, line in enumerate(cse_handle):
            reference_count += 1
            try:
                reference = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid WBM CSE JSON at {cse_file}:{database_index + 1}"
                ) from error
            if prediction is None or int(prediction["database_index"]) > database_index:
                if not allow_partial:
                    raise ValueError(
                        f"missing merged prediction at database_index {database_index}"
                    )
                continue
            if int(prediction["database_index"]) < database_index:
                raise ValueError("merged predictions are not ordered by database_index")
            material_id = prediction.get("material_id")
            if material_id != reference.get("material_id"):
                raise ValueError(
                    f"WBM material_id mismatch at database_index {database_index}: "
                    f"{material_id!r} != {reference.get('material_id')!r}"
                )
            if prediction.get("error") is not None:
                writer.writerow(
                    {
                        "material_id": material_id,
                        "database_index": database_index,
                        "energy_uncorrected": None,
                        "energy_mp2020_corrected": None,
                        "energy_correction": None,
                        "e_form_per_atom_orbv3": None,
                        "converged": False,
                        "n_steps": int(prediction.get("n_steps", 0)),
                        "max_force": prediction.get("max_force"),
                        "error": prediction["error"],
                    }
                )
                failed_count += 1
                prediction_row_count += 1
                prediction = next(merged_iter, None)
                continue
            structure = Structure.from_dict(prediction["structure"])
            entry = ComputedStructureEntry.from_dict(
                reference["computed_structure_entry"]
            )
            if entry.composition != structure.composition:
                raise ValueError(f"composition changed during relaxation: {material_id}")
            entry._energy = float(prediction["energy"])  # noqa: SLF001
            entry._structure = structure  # noqa: SLF001
            entry.entry_id = str(material_id)
            pending_entries.append(entry)
            pending_records.append((prediction, structure))
            if len(pending_entries) >= batch_size:
                flush_batch(writer, structure_handle)
            prediction = next(merged_iter, None)
        flush_batch(writer, structure_handle)

    if prediction is not None:
        raise ValueError("prediction database_index exceeds the WBM CSE reference")
    if reference_count != sample_count:
        raise ValueError(
            f"WBM CSE count differs from relaxation dataset: {reference_count} != {sample_count}"
        )
    complete = prediction_row_count == sample_count
    if not allow_partial and not complete:
        raise ValueError(
            "formal MP2020 preparation requires one row per WBM ID: "
            f"rows={prediction_row_count}/{sample_count}, "
            f"processed={processed_count}, failures={failed_count}"
        )
    os.replace(predictions_tmp, predictions_path)
    os.replace(structures_tmp, structures_path)
    report = {
        "schema_version": 1,
        "mode": "diagnostic-partial" if allow_partial else "formal-complete",
        "formal_score_eligible": bool(complete and not allow_partial),
        "matbench_discovery_version": matbench_version,
        "pymatgen_version": pymatgen_version,
        "merged_path": str(merged_file),
        "merged_sha256": _sha256(merged_file),
        "wbm_cse_path": str(cse_file),
        "wbm_cse_sha256": _sha256(cse_file),
        "mp_elemental_reference_entries_path": str(elemental_reference_file),
        "mp_elemental_reference_entries_sha256": _sha256(
            elemental_reference_file
        ),
        "reference_count": reference_count,
        "prediction_row_count": prediction_row_count,
        "processed_count": processed_count,
        "failed_count": failed_count,
        "failure_scoring_policy": {
            "name": "matbench-discovery-fillna-as-unstable",
            "formation_energy_representation": "NaN",
            "stable_reference_classification": "FN",
            "unstable_reference_classification": "TN",
        },
        "geometry_input_complete": processed_count == sample_count,
        "predictions_path": str(predictions_path),
        "structures_path": str(structures_path),
        "mp2020_correction": {
            "compatibility_class": "MaterialsProject2020Compatibility",
            "strict_anions": "version-default",
            "minimum_eV_per_structure": correction_min if processed_count else None,
            "maximum_eV_per_structure": correction_max if processed_count else None,
            "mean_eV_per_structure": correction_sum / processed_count
            if processed_count
            else None,
        },
    }
    _atomic_json(destination / "mp2020-preparation.json", report)
    return report


def _metric_payload(each_true: Any, each_pred: Any, *, stable_metrics: Any) -> dict[str, Any]:
    import pandas as pd

    metrics = stable_metrics(each_true, each_pred, fillna=True)
    valid = (~pd.isna(each_true)) & (~pd.isna(each_pred))
    return {
        "n_structures": int(len(each_true)),
        "n_regression_valid": int(valid.sum()),
        "missing_predictions": int(pd.isna(each_pred).sum()),
        "metrics": _json_safe(metrics),
    }


def _stable_metrics_api() -> Any:
    """Load the stable-metrics API from either Matbench 1.3.1 source layout."""
    try:
        from matbench_discovery.metrics.discovery import stable_metrics
    except ModuleNotFoundError:
        from matbench_discovery.metrics import stable_metrics

    return stable_metrics


def score_discovery_metrics(
    predictions_path: str | Path,
    wbm_summary_path: str | Path,
    output_dir: str | Path,
    *,
    allow_partial: bool = False,
    max_formation_error: float = 5.0,
    top_k: int = 10_000,
) -> dict[str, Any]:
    """Compute official 1.3.1 discovery metrics from formation energies."""
    if not math.isfinite(max_formation_error) or max_formation_error <= 0:
        raise ValueError("max_formation_error must be positive and finite")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    prediction_file = Path(predictions_path).expanduser().resolve()
    summary_file = Path(wbm_summary_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not prediction_file.is_file():
        raise FileNotFoundError(prediction_file)
    if not summary_file.is_file():
        raise FileNotFoundError(summary_file)
    destination.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from matbench_discovery import STABILITY_THRESHOLD, __version__ as matbench_version
    from matbench_discovery.enums import MbdKey

    stable_metrics = _stable_metrics_api()

    material_id = "material_id"
    pred_column = "e_form_per_atom_orbv3"
    e_form_dft_column = str(MbdKey.e_form_dft)
    each_true_column = str(MbdKey.each_true)
    unique_column = _UNIQUE_PROTOTYPE_COLUMN
    reference = pd.read_csv(summary_file).set_index(material_id)
    predictions = pd.read_csv(prediction_file)
    if predictions[material_id].duplicated().any():
        duplicate = predictions.loc[predictions[material_id].duplicated(), material_id].iloc[0]
        raise ValueError(f"duplicate prediction material_id: {duplicate}")
    predictions = predictions.set_index(material_id)
    unknown = predictions.index.difference(reference.index)
    if len(unknown):
        raise ValueError(f"prediction contains unknown WBM material IDs: {list(unknown[:10])}")
    missing_input = reference.index.difference(predictions.index)

    e_form_pred = pd.to_numeric(
        predictions[pred_column], errors="raise"
    ).reindex(reference.index)
    e_form_dft = pd.to_numeric(reference[e_form_dft_column], errors="raise")
    bad_mask = (e_form_pred - e_form_dft).abs() > max_formation_error
    e_form_pred.loc[bad_mask] = pd.NA
    e_form_pred = e_form_pred.round(3)
    each_true_unrounded = pd.to_numeric(
        reference[each_true_column], errors="raise"
    )
    each_true = each_true_unrounded.round(3)
    each_pred = each_true + e_form_pred - e_form_dft.round(3)

    full = _metric_payload(each_true, each_pred, stable_metrics=stable_metrics)
    unique_values = reference[unique_column]
    if pd.api.types.is_bool_dtype(unique_values):
        unique_mask = unique_values
    else:
        normalized_unique = unique_values.astype(str).str.strip().str.casefold()
        invalid_unique = ~normalized_unique.isin(("true", "false"))
        if invalid_unique.any():
            raise ValueError(
                "WBM unique_prototype column contains non-boolean values: "
                f"{list(unique_values[invalid_unique].head(10))}"
            )
        unique_mask = normalized_unique == "true"
    unique_ids = reference.index[unique_mask]
    unique = _metric_payload(
        each_true.loc[unique_ids],
        each_pred.loc[unique_ids],
        stable_metrics=stable_metrics,
    )
    unique_prevalence = float(
        (each_true_unrounded.loc[unique_ids] <= STABILITY_THRESHOLD).mean()
    )
    unique["prevalence_unrounded_reference"] = unique_prevalence
    if unique_prevalence > 0 and unique["metrics"]["Precision"] is not None:
        unique["metrics"]["DAF"] = (
            unique["metrics"]["Precision"] / unique_prevalence
        )

    finite_unique = each_pred.loc[unique_ids].dropna()
    selected_ids = finite_unique.nsmallest(top_k).index
    top = _metric_payload(
        each_true.loc[selected_ids],
        each_pred.loc[selected_ids],
        stable_metrics=stable_metrics,
    )
    top["requested_count"] = top_k
    top["actual_count"] = int(len(selected_ids))
    top["complete_requested_subset"] = len(selected_ids) == top_k
    if unique_prevalence > 0 and top["metrics"]["Precision"] is not None:
        top["metrics"]["DAF"] = top["metrics"]["Precision"] / unique_prevalence

    payload = {
        "schema_version": 1,
        "mode": "diagnostic-partial" if allow_partial else "formal-complete",
        "formal_score_eligible": not allow_partial,
        "matbench_discovery_version": matbench_version,
        "stability_threshold_eV_per_atom": float(STABILITY_THRESHOLD),
        "formation_error_mask_threshold_eV_per_atom": max_formation_error,
        "missing_prediction_policy": {
            "name": "matbench-discovery-fillna-as-unstable",
            "stable_reference_classification": "FN",
            "unstable_reference_classification": "TN",
            "regression_metrics": "excluded",
        },
        "rounding_contract": {
            "metric_reference_and_predictions_decimals": 3,
            "unique_prototype_daf_prevalence": "unrounded-reference-hull-distance",
        },
        "input": {
            "predictions_path": str(prediction_file),
            "predictions_sha256": _sha256(prediction_file),
            "wbm_summary_path": str(summary_file),
            "wbm_summary_sha256": _sha256(summary_file),
            "reference_count": int(len(reference)),
            "prediction_count": int(len(predictions)),
            "exact_input_id_coverage": len(missing_input) == 0,
            "missing_input_predictions": int(len(missing_input)),
            "masked_unrealistic_predictions": int(bad_mask.sum()),
        },
        "primary_leaderboard_metric": "unique_prototypes.F1",
        "full_test_set": full,
        "unique_prototypes": unique,
        "most_stable_10k": top,
    }
    _atomic_json(destination / "discovery-metrics.json", payload)
    return payload


def _iter_aligned_structures(
    structures_path: Path, cse_path: Path
) -> Iterator[tuple[str, Any, Any]]:
    from pymatgen.core import Structure

    prediction_iter = iter(_iter_gzip_jsonl(structures_path))
    prediction = next(prediction_iter, None)
    with gzip.open(cse_path, "rt", encoding="utf-8") as reference_handle:
        for database_index, line in enumerate(reference_handle):
            if prediction is None:
                break
            pred_index = int(prediction["database_index"])
            if pred_index > database_index:
                continue
            if pred_index < database_index:
                raise ValueError("predicted structures are not ordered by database_index")
            reference = json.loads(line)
            material_id = str(prediction["material_id"])
            if reference.get("material_id") != material_id:
                raise ValueError(
                    f"geometry material_id mismatch at {database_index}: {material_id}"
                )
            pred_structure = Structure.from_dict(prediction["structure"])
            ref_structure = Structure.from_dict(
                reference["computed_structure_entry"]["structure"]
            )
            yield material_id, pred_structure, ref_structure
            prediction = next(prediction_iter, None)
    if prediction is not None:
        raise ValueError("predicted structure index exceeds WBM CSE reference")


def _validate_geometry_relaxation_coverage(
    structures_path: Path,
    cse_path: Path,
    relaxation_records_path: Path,
    *,
    expected_count: int,
) -> tuple[int, list[dict[str, Any]]]:
    """Prove that scored structures plus durable failures cover WBM exactly.

    Matbench Discovery assigns an RMSD of 1.0 when StructureMatcher cannot
    produce an RMSD.  A relaxation that produced no structure needs an
    explicit row with the same penalty; silently dropping it would shrink the
    denominator.  This preflight only permits that representation when the
    structure file and durable relaxation records exactly partition the full
    reference set.
    """
    if expected_count < 1:
        raise ValueError("expected_count must be positive")

    structure_ids: dict[int, str] = {}
    structure_material_ids: set[str] = set()
    previous_index = -1
    for record in _iter_gzip_jsonl(structures_path):
        database_index = int(record["database_index"])
        material_id = str(record["material_id"])
        if database_index <= previous_index:
            raise ValueError(
                "geometry structures must be strictly ordered by database_index"
            )
        if record.get("structure") is None:
            raise ValueError(
                f"geometry structure row {database_index} has no structure"
            )
        if material_id in structure_material_ids:
            raise ValueError(f"duplicate geometry material_id: {material_id}")
        structure_ids[database_index] = material_id
        structure_material_ids.add(material_id)
        previous_index = database_index

    durable_ids: dict[int, str] = {}
    durable_material_ids: set[str] = set()
    durable_success_ids: dict[int, str] = {}
    failures: list[dict[str, Any]] = []
    for record in _iter_gzip_jsonl(relaxation_records_path):
        if record.get("type") != "result":
            raise ValueError("relaxation records must contain only result rows")
        database_index = int(record["database_index"])
        material_id = str(record["material_id"])
        if database_index in durable_ids:
            raise ValueError(
                f"duplicate durable relaxation database_index: {database_index}"
            )
        if material_id in durable_material_ids:
            raise ValueError(
                f"duplicate durable relaxation material_id: {material_id}"
            )
        durable_ids[database_index] = material_id
        durable_material_ids.add(material_id)
        if record.get("structure") is None:
            error = record.get("error")
            if not isinstance(error, str) or not error.strip():
                raise ValueError(
                    "a structure-less relaxation record must have a non-empty error: "
                    f"database_index={database_index}"
                )
            failures.append(
                {
                    "type": "geometry-failure-penalty",
                    "database_index": database_index,
                    "material_id": material_id,
                    "source_error": error,
                    "source_record_sha256": hashlib.sha256(
                        _canonical(record).encode("utf-8")
                    ).hexdigest(),
                    "structure_rmsd_vs_dft": 1.0,
                    "policy": "matbench-unmatched-structure-rmsd-1",
                }
            )
        else:
            if record.get("error") is not None:
                raise ValueError(
                    "a durable relaxation success cannot also contain an error: "
                    f"database_index={database_index}"
                )
            durable_success_ids[database_index] = material_id

    expected_indices = set(range(expected_count))
    durable_indices = set(durable_ids)
    if durable_indices != expected_indices:
        missing = sorted(expected_indices - durable_indices)
        extra = sorted(durable_indices - expected_indices)
        raise ValueError(
            "durable relaxation records do not exactly cover expected indices: "
            f"missing={missing[:10]} extra={extra[:10]}"
        )
    if structure_ids != durable_success_ids:
        structure_only = sorted(
            set(structure_ids.items()) - set(durable_success_ids.items())
        )
        durable_only = sorted(
            set(durable_success_ids.items()) - set(structure_ids.items())
        )
        raise ValueError(
            "geometry structures do not exactly match durable relaxation successes: "
            f"structure_only={structure_only[:10]} durable_only={durable_only[:10]}"
        )

    reference_count = 0
    reference_material_ids: set[str] = set()
    with gzip.open(cse_path, "rt", encoding="utf-8") as handle:
        for database_index, line in enumerate(handle):
            reference = json.loads(line)
            material_id = str(reference["material_id"])
            if material_id in reference_material_ids:
                raise ValueError(f"duplicate WBM reference material_id: {material_id}")
            reference_material_ids.add(material_id)
            if durable_ids.get(database_index) != material_id:
                raise ValueError(
                    "durable relaxation/reference mismatch at "
                    f"database_index={database_index}: "
                    f"durable={durable_ids.get(database_index)!r} "
                    f"reference={material_id!r}"
                )
            reference_count += 1
    if reference_count != expected_count:
        raise ValueError(
            "formal failure-aware geometry scoring requires the full reference set: "
            f"{reference_count} != {expected_count}"
        )

    failures.sort(key=lambda record: int(record["database_index"]))
    return len(structure_ids), failures


def _symmetry_info_for_structures(
    structures: Mapping[str, Any], *, symprec: float
) -> Any:
    """Matbench 1.3.1 symmetry analysis without relying on package layout.

    The PyPI 1.3.1 wheel exposes only the legacy flat ``structure.py`` while the
    public source tree contains ``structure/symmetry.py``.  This adapter keeps
    the source-tree Moyopy semantics needed by the official geometry metrics.
    """
    import moyopy
    import pandas as pd
    from moyopy.interface import MoyoAdapter
    from pymatviz.enums import Key

    results: dict[str, dict[Any, int | float]] = {}
    for material_id, structure in structures.items():
        dataset = moyopy.MoyoDataset(
            MoyoAdapter.from_py_obj(structure), symprec=symprec
        )
        results[material_id] = {
            Key.spg_num: dataset.number,
            Key.n_sym_ops: dataset.operations.num_operations,
            "symprec": symprec,
        }
    frame = pd.DataFrame(results).T
    frame.index.name = Key.mat_id
    return frame


def _compare_structure_symmetry(
    predicted_symmetry: Any,
    reference_symmetry: Any,
    predicted_structures: Mapping[str, Any],
    reference_structures: Mapping[str, Any],
) -> Any:
    """Apply Matbench 1.3.1 space-group and StructureMatcher comparisons."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatviz.enums import Key

    if reference_symmetry.index.name != Key.mat_id:
        raise ValueError(
            f"reference symmetry index name must be {Key.mat_id!s}, "
            f"got {reference_symmetry.index.name!r}"
        )
    if predicted_symmetry.index.name != Key.mat_id:
        raise ValueError(
            f"predicted symmetry index name must be {Key.mat_id!s}, "
            f"got {predicted_symmetry.index.name!r}"
        )
    result = predicted_symmetry.copy()
    result[_SPG_NUM_DIFF_COLUMN] = (
        predicted_symmetry[Key.spg_num] - reference_symmetry[Key.spg_num]
    )
    result[_N_SYM_OPS_DIFF_COLUMN] = (
        predicted_symmetry[Key.n_sym_ops] - reference_symmetry[Key.n_sym_ops]
    )
    result[_STRUCTURE_RMSD_COLUMN] = None
    matcher = StructureMatcher(stol=1.0, scale=False)
    shared_ids = set(predicted_structures) & set(reference_structures)
    if not shared_ids:
        raise ValueError("no shared material IDs for geometry comparison")
    for material_id in shared_ids:
        rmsd, max_distance = matcher.get_rms_dist(
            predicted_structures[material_id], reference_structures[material_id]
        ) or (None, None)
        result.loc[material_id, _STRUCTURE_RMSD_COLUMN] = rmsd
        result.loc[material_id, Key.max_pair_dist] = max_distance
    return result


def _score_geometry_chunk(
    chunk: list[tuple[str, Any, Any]],
    reference_symmetry: Any | None,
    symprec: float,
) -> Any:
    """Score one independent geometry chunk in a worker process."""
    from pymatviz.enums import Key

    pred_structs = {item[0]: item[1] for item in chunk}
    ref_structs = {item[0]: item[2] for item in chunk}
    captured = io.StringIO()
    with redirect_stdout(captured), redirect_stderr(captured):
        pred_sym = _symmetry_info_for_structures(pred_structs, symprec=symprec)
        if reference_symmetry is None:
            ref_sym = _symmetry_info_for_structures(ref_structs, symprec=symprec)
        else:
            ref_sym = reference_symmetry
            required = [Key.spg_num, Key.n_sym_ops]
            if ref_sym[required].isna().any(axis=None):
                missing = ref_sym.index[ref_sym[required].isna().any(axis=1)]
                raise ValueError(
                    "official reference symmetry is missing WBM rows: "
                    f"{list(missing[:10])}"
                )
        return _compare_structure_symmetry(
            pred_sym, ref_sym, pred_structs, ref_structs
        )


def _iter_geometry_comparisons(
    iterator: Iterator[tuple[str, Any, Any]],
    reference_symmetry: Any | None,
    *,
    symprec: float,
    batch_size: int,
    workers: int,
) -> Iterator[Any]:
    """Yield geometry comparisons in input order with bounded process fan-out."""
    from pymatviz.enums import Key

    def next_payload() -> tuple[list[tuple[str, Any, Any]], Any | None] | None:
        chunk: list[tuple[str, Any, Any]] = []
        for _ in range(batch_size):
            item = next(iterator, None)
            if item is None:
                break
            chunk.append(item)
        if not chunk:
            return None
        if reference_symmetry is None:
            ref_sym = None
        else:
            material_ids = [item[0] for item in chunk]
            ref_sym = reference_symmetry.reindex(material_ids)
            ref_sym.index.name = Key.mat_id
        return chunk, ref_sym

    if workers == 1:
        while True:
            payload = next_payload()
            if payload is None:
                return
            yield _score_geometry_chunk(payload[0], payload[1], symprec)

    max_in_flight = workers * 2
    pending = deque()
    executor = ProcessPoolExecutor(max_workers=workers)
    try:
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < max_in_flight:
                payload = next_payload()
                if payload is None:
                    exhausted = True
                    break
                pending.append(
                    executor.submit(
                        _score_geometry_chunk, payload[0], payload[1], symprec
                    )
                )
            if pending:
                yield pending.popleft().result()
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def score_geometry_metrics(
    structures_path: str | Path,
    wbm_cse_path: str | Path,
    output_dir: str | Path,
    *,
    expected_count: int,
    relaxation_records_path: str | Path | None = None,
    reference_symmetry_path: str | Path | None = None,
    allow_recomputed_reference_symmetry: bool = False,
    allow_partial: bool = False,
    symprec: float = 1e-2,
    batch_size: int = 256,
    workers: int = 1,
) -> dict[str, Any]:
    """Compute official geometry metrics in bounded structure batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    if not math.isfinite(symprec) or symprec <= 0:
        raise ValueError("symprec must be positive and finite")
    structure_file = Path(structures_path).expanduser().resolve()
    cse_file = Path(wbm_cse_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not structure_file.is_file():
        raise FileNotFoundError(structure_file)
    if not cse_file.is_file():
        raise FileNotFoundError(cse_file)
    destination.mkdir(parents=True, exist_ok=True)

    relaxation_records_file = (
        Path(relaxation_records_path).expanduser().resolve()
        if relaxation_records_path is not None
        else None
    )
    if (
        relaxation_records_file is not None
        and not relaxation_records_file.is_file()
    ):
        raise FileNotFoundError(relaxation_records_file)

    import pandas as pd
    from matbench_discovery import __version__ as matbench_version
    from pymatviz.enums import Key

    reference_symmetry_file = (
        Path(reference_symmetry_path).expanduser().resolve()
        if reference_symmetry_path is not None
        else None
    )
    if reference_symmetry_file is None and not allow_recomputed_reference_symmetry:
        raise ValueError(
            "formal geometry scoring requires the official precomputed WBM DFT "
            "symmetry CSV; pass allow_recomputed_reference_symmetry only for an "
            "explicit method-different diagnostic"
        )
    if reference_symmetry_file is not None:
        if not reference_symmetry_file.is_file():
            raise FileNotFoundError(reference_symmetry_file)
        reference_symmetry = pd.read_csv(reference_symmetry_file, index_col=0)
        reference_symmetry.index = reference_symmetry.index.astype(str)
        reference_symmetry.index.name = Key.mat_id
        reference_symmetry_mode = "official-precomputed"
    else:
        reference_symmetry = None
        reference_symmetry_mode = "recomputed-current-moyopy"

    expected_success_count: int | None = None
    failure_penalties: list[dict[str, Any]] = []
    if relaxation_records_file is not None:
        expected_success_count, failure_penalties = (
            _validate_geometry_relaxation_coverage(
                structure_file,
                cse_file,
                relaxation_records_file,
                expected_count=expected_count,
            )
        )

    comparison_path = destination / "geometry-comparison.csv.gz"
    comparison_tmp = comparison_path.with_name(comparison_path.name + ".tmp")
    failure_penalties_path = destination / "geometry-failure-penalties.jsonl.gz"
    failure_penalties_tmp = failure_penalties_path.with_name(
        failure_penalties_path.name + ".tmp"
    )
    iterator = iter(_iter_aligned_structures(structure_file, cse_file))
    successful_total = total = 0
    valid_symmetry = changed = decreased = increased = matched = 0
    rmsd_sum = sym_ops_abs_sum = 0.0
    first_chunk = True
    comparison_columns: list[Any] | None = None
    started = time.monotonic()
    next_progress = 10_000
    with gzip.open(comparison_tmp, "wt", encoding="utf-8", newline="") as handle:
        comparisons = _iter_geometry_comparisons(
            iterator,
            reference_symmetry,
            symprec=symprec,
            batch_size=batch_size,
            workers=workers,
        )
        for comparison in comparisons:
            if comparison_columns is None:
                comparison_columns = list(comparison.columns)
            comparison.to_csv(handle, header=first_chunk)
            first_chunk = False
            rmsd = pd.to_numeric(
                comparison[_STRUCTURE_RMSD_COLUMN], errors="coerce"
            ).fillna(1.0)
            spg_diff = pd.to_numeric(
                comparison[_SPG_NUM_DIFF_COLUMN], errors="coerce"
            )
            sym_ops_diff = pd.to_numeric(
                comparison[_N_SYM_OPS_DIFF_COLUMN], errors="coerce"
            )
            valid = spg_diff.notna()
            changed_mask = (spg_diff != 0) & valid
            total += len(comparison)
            successful_total += len(comparison)
            rmsd_sum += float(rmsd.sum())
            valid_symmetry += int(valid.sum())
            sym_ops_abs_sum += float(sym_ops_diff[valid].abs().sum())
            changed += int(changed_mask.sum())
            decreased += int(((sym_ops_diff < 0) & changed_mask).sum())
            increased += int(((sym_ops_diff > 0) & changed_mask).sum())
            matched += int((~changed_mask & valid).sum())
            if total >= next_progress:
                elapsed = time.monotonic() - started
                rate = total / elapsed if elapsed > 0 else 0.0
                remaining = max(expected_count - total, 0)
                eta = remaining / rate if rate > 0 else None
                eta_text = f"{eta:.1f}" if eta is not None else "unavailable"
                print(
                    "[orbv3-geometry] "
                    f"completed={total}/{expected_count} rate={rate:.2f}/s "
                    f"eta_seconds={eta_text}",
                    flush=True,
                )
                next_progress += 10_000

        if failure_penalties:
            if comparison_columns is None:
                comparison_columns = [
                    Key.spg_num,
                    Key.n_sym_ops,
                    "symprec",
                    _SPG_NUM_DIFF_COLUMN,
                    _N_SYM_OPS_DIFF_COLUMN,
                    _STRUCTURE_RMSD_COLUMN,
                    Key.max_pair_dist,
                ]
            failure_comparison = pd.DataFrame(
                index=[record["material_id"] for record in failure_penalties],
                columns=comparison_columns,
            )
            failure_comparison.index.name = Key.mat_id
            failure_comparison[_STRUCTURE_RMSD_COLUMN] = 1.0
            failure_comparison.to_csv(handle, header=first_chunk)
            first_chunk = False
            total += len(failure_comparison)
            rmsd_sum += float(len(failure_comparison))

    if (
        expected_success_count is not None
        and successful_total != expected_success_count
    ):
        raise ValueError(
            "scored geometry success count differs from durable coverage preflight: "
            f"{successful_total} != {expected_success_count}"
        )

    complete = total == expected_count
    if not allow_partial and not complete:
        raise ValueError(
            f"formal geometry scoring requires every structure: {total} != {expected_count}"
        )
    os.replace(comparison_tmp, comparison_path)
    if relaxation_records_file is not None:
        with gzip.open(failure_penalties_tmp, "wt", encoding="utf-8") as handle:
            for record in failure_penalties:
                handle.write(_canonical(record) + "\n")
        os.replace(failure_penalties_tmp, failure_penalties_path)
    metrics = {
        _STRUCTURE_RMSD_COLUMN: rmsd_sum / total if total else None,
        str(Key.n_sym_ops_mae): sym_ops_abs_sum / valid_symmetry
        if valid_symmetry
        else None,
        str(Key.symmetry_decrease): decreased / valid_symmetry
        if valid_symmetry
        else None,
        str(Key.symmetry_match): matched / valid_symmetry if valid_symmetry else None,
        str(Key.symmetry_increase): increased / valid_symmetry
        if valid_symmetry
        else None,
        str(Key.n_structures): valid_symmetry,
    }
    if allow_partial:
        mode = "diagnostic-partial"
    elif reference_symmetry_mode != "official-precomputed":
        mode = "diagnostic-recomputed-reference-symmetry"
    else:
        mode = "formal-complete"
    payload = {
        "schema_version": 1,
        "mode": mode,
        "formal_score_eligible": bool(
            complete
            and not allow_partial
            and reference_symmetry_mode == "official-precomputed"
        ),
        "matbench_discovery_version": matbench_version,
        "symprec": symprec,
        "reference_symmetry_mode": reference_symmetry_mode,
        "reference_symmetry_path": str(reference_symmetry_file)
        if reference_symmetry_file is not None
        else None,
        "reference_symmetry_sha256": _sha256(reference_symmetry_file)
        if reference_symmetry_file is not None
        else None,
        "expected_count": expected_count,
        "evaluated_count": total,
        "successful_structure_count": successful_total,
        "relaxation_failure_count": len(failure_penalties),
        "relaxation_failure_policy": (
            {
                "name": "matbench-unmatched-structure-rmsd-1",
                "rmsd_penalty": 1.0,
                "symmetry_metrics": "excluded-because-no-relaxed-structure",
                "coverage_requirement": (
                    "successful structures plus durable failures exactly equal the "
                    "full WBM reference set"
                ),
            }
            if relaxation_records_file is not None
            else None
        ),
        "batch_size": batch_size,
        "worker_count": workers,
        "valid_symmetry_count": valid_symmetry,
        "changed_symmetry_count": changed,
        "metrics": metrics,
        "comparison_path": str(comparison_path),
        "structures_path": str(structure_file),
        "wbm_cse_path": str(cse_file),
        "relaxation_records_path": str(relaxation_records_file)
        if relaxation_records_file is not None
        else None,
        "relaxation_records_sha256": _sha256(relaxation_records_file)
        if relaxation_records_file is not None
        else None,
        "failure_penalties_path": str(failure_penalties_path)
        if relaxation_records_file is not None
        else None,
        "failure_penalties_sha256": _sha256(failure_penalties_path)
        if relaxation_records_file is not None
        else None,
    }
    _atomic_json(destination / "geometry-metrics.json", payload)
    return payload


def _read_formal_metric_artifact(
    path: str | Path, *, label: str
) -> tuple[Path, dict[str, Any]]:
    artifact = Path(path).expanduser().resolve()
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} artifact must be a JSON object")
    if payload.get("formal_score_eligible") is not True:
        raise ValueError(f"{label} artifact is not formal-score eligible")
    return artifact, payload


def score_combined_performance(
    discovery_metrics_path: str | Path,
    geometry_metrics_path: str | Path,
    kappa_metrics_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Strictly aggregate three formal component artifacts into CPS."""
    discovery_path, discovery = _read_formal_metric_artifact(
        discovery_metrics_path, label="discovery"
    )
    geometry_path, geometry = _read_formal_metric_artifact(
        geometry_metrics_path, label="geometry"
    )
    kappa_path, kappa = _read_formal_metric_artifact(
        kappa_metrics_path, label="kappa"
    )
    if kappa.get("material_count") != 103:
        raise ValueError("formal kappa artifact must contain exactly 103 materials")
    try:
        f1 = discovery["unique_prototypes"]["metrics"]["F1"]
        rmsd = geometry["metrics"][_STRUCTURE_RMSD_COLUMN]
        kappa_srme = kappa["metrics"]["kappa_srme"]
    except (KeyError, TypeError) as error:
        raise ValueError("component artifact is missing a required CPS metric") from error

    calculation = calculate_cps(f1, rmsd, kappa_srme)
    payload = {
        "schema_version": 1,
        "mode": "formal-complete",
        "formal_score_eligible": True,
        "formula": (
            "0.5*f1 + 0.1*clip(1-rmsd/0.15,0,1) "
            "+ 0.4*(1-kappa_srme/2)"
        ),
        "components": {
            "discovery": {
                "path": str(discovery_path),
                "sha256": _sha256(discovery_path),
            },
            "geometry": {
                "path": str(geometry_path),
                "sha256": _sha256(geometry_path),
            },
            "kappa": {
                "path": str(kappa_path),
                "sha256": _sha256(kappa_path),
            },
        },
        **calculation,
    }
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    _atomic_json(destination / _CPS_NAME, payload)
    return payload


def summary_record(summary: MergeSummary) -> dict[str, Any]:
    """Return a JSON-serializable merge summary for CLI output."""
    return _json_safe(asdict(summary))
