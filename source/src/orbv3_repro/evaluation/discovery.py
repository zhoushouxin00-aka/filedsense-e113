"""Durable, bounded-memory WBM relaxation for an ASE calculator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping
import fcntl
import hashlib
import json
import math
import os

import ase
import numpy as np
from ase.calculators.calculator import Calculator
from ase.filters import FrechetCellFilter, UnitCellFilter
from ase.optimize import BFGS, FIRE, LBFGS

from orbv3_repro.data.ase_data import _close_database, _connect_database
from orbv3_repro.provenance import utc_now


SHARD_SCHEMA_VERSION = 1
_OPTIMIZERS = {"FIRE": FIRE, "BFGS": BFGS, "LBFGS": LBFGS}
_CELL_FILTERS = {
    "frechet": FrechetCellFilter,
    "unit": UnitCellFilter,
    "none": None,
}


@dataclass(frozen=True)
class RelaxationSettings:
    """Geometry-relaxation settings matching the current benchmark vocabulary."""

    max_force: float = 0.05
    max_steps: int = 500
    optimizer: str = "FIRE"
    cell_filter: str = "frechet"

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_force) or self.max_force <= 0:
            raise ValueError("max_force must be positive and finite")
        if self.max_steps < 0:
            raise ValueError("max_steps cannot be negative")
        optimizer = self.optimizer.upper()
        if optimizer not in _OPTIMIZERS:
            raise ValueError(f"unsupported optimizer: {self.optimizer}")
        cell_filter = self.cell_filter.lower()
        if cell_filter not in _CELL_FILTERS:
            raise ValueError(f"unsupported cell filter: {self.cell_filter}")
        object.__setattr__(self, "optimizer", optimizer)
        object.__setattr__(self, "cell_filter", cell_filter)


@dataclass(frozen=True)
class DiscoveryShardSummary:
    shard_path: Path
    assigned_count: int
    previously_completed: int
    newly_completed: int
    success_count: int
    failure_count: int


@dataclass(frozen=True)
class DiscoveryRunSummary:
    output_dir: Path
    dataset_sample_count: int
    n_shards: int
    shard_indices: tuple[int, ...]
    assigned_count: int
    previously_completed: int
    newly_completed: int
    success_count: int
    failure_count: int


class AseDatabaseSource:
    """Read one SQLite or ASE-LMDB database without enabling writes."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"ASE database not found: {self.path}")
        self.database = _connect_database(self.path)
        self.sample_count = int(len(self.database))
        if self.sample_count < 1:
            self.close()
            raise ValueError(f"ASE database is empty: {self.path}")

    def close(self) -> None:
        if getattr(self, "database", None) is not None:
            _close_database(self.database)
            self.database = None

    def __enter__(self) -> AseDatabaseSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get(self, index: int) -> tuple[ase.Atoms, dict[str, Any]]:
        if not 0 <= index < self.sample_count:
            raise IndexError(index)
        row = self.database.get(index + 1)
        atoms = row.toatoms()
        metadata: dict[str, Any] = {}
        if isinstance(row.data, Mapping):
            metadata.update(dict(row.data))
        key_values = getattr(row, "key_value_pairs", None)
        if isinstance(key_values, Mapping):
            metadata.update(dict(key_values))
        return atoms, metadata

    def stable_record(self) -> dict[str, Any]:
        stat = self.path.stat()
        identity = {
            "path": str(self.path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "sample_count": self.sample_count,
        }
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return {
            **identity,
            "fingerprint_mode": "metadata",
            "fingerprint": hashlib.sha256(payload).hexdigest(),
        }


def iter_shard_indices(
    sample_count: int,
    *,
    n_shards: int,
    shard_index: int,
    limit: int = 0,
) -> Iterator[int]:
    """Yield a deterministic strided shard without materializing all indices."""
    if sample_count < 0:
        raise ValueError("sample_count cannot be negative")
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    if not 0 <= shard_index < n_shards:
        raise ValueError("shard_index must be in [0, n_shards)")
    if limit < 0:
        raise ValueError("limit cannot be negative")
    values = range(shard_index, sample_count, n_shards)
    yield from (islice(values, limit) if limit else values)


def partition_shard_indices(
    n_shards: int,
    *,
    worker_count: int,
    worker_index: int,
) -> tuple[int, ...]:
    """Assign existing bounded shards to one of several independent workers."""
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    if not 0 <= worker_index < worker_count:
        raise ValueError("worker_index must be in [0, worker_count)")
    selected = tuple(range(worker_index, n_shards, worker_count))
    if not selected:
        raise ValueError("worker has no assigned shards")
    return selected


def finalize_discovery_workers(
    output_dir: str | Path,
    *,
    n_shards: int,
    worker_count: int,
    expected_assigned_count: int | None = None,
) -> dict[str, Any]:
    """Validate disjoint worker summaries for a full run or bounded pilot."""
    output_path = Path(output_dir).expanduser().resolve()
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    if worker_count < 2:
        raise ValueError("distributed finalization requires at least two workers")
    if expected_assigned_count is not None and expected_assigned_count < 1:
        raise ValueError("expected_assigned_count must be positive when provided")

    summaries: list[dict[str, Any]] = []
    for worker_index in range(worker_count):
        path = output_path / (
            f"run-summary-worker-{worker_index:03d}-of-{worker_count:03d}.json"
        )
        if not path.is_file():
            raise FileNotFoundError(f"missing worker summary: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"worker summary is not an object: {path}")
        expected_shards = partition_shard_indices(
            n_shards,
            worker_count=worker_count,
            worker_index=worker_index,
        )
        checks = {
            "all_shards": True,
            "shard_worker_index": worker_index,
            "shard_worker_count": worker_count,
            "n_shards": n_shards,
            "shard_indices": list(expected_shards),
        }
        for key, expected in checks.items():
            if payload.get(key) != expected:
                raise ValueError(
                    f"worker summary has unexpected {key}: "
                    f"{payload.get(key)!r} != {expected!r}: {path}"
                )
        if int(payload.get("failure_count", -1)) != 0:
            raise ValueError(f"worker summary contains failed relaxations: {path}")
        if int(payload.get("success_count", -1)) != int(
            payload.get("assigned_count", -2)
        ):
            raise ValueError(f"worker summary is incomplete: {path}")
        summaries.append(payload)

    dataset_counts = {int(item["dataset_sample_count"]) for item in summaries}
    if len(dataset_counts) != 1:
        raise ValueError("worker summaries disagree on dataset sample count")
    dataset_sample_count = dataset_counts.pop()
    assigned_count = sum(int(item["assigned_count"]) for item in summaries)
    required_assigned_count = (
        dataset_sample_count
        if expected_assigned_count is None
        else expected_assigned_count
    )
    if assigned_count != required_assigned_count:
        raise ValueError(
            "worker summaries have an unexpected assigned count: "
            f"{assigned_count=} {required_assigned_count=}"
        )
    shard_indices = sorted(
        int(shard_index)
        for item in summaries
        for shard_index in item["shard_indices"]
    )
    if shard_indices != list(range(n_shards)):
        raise ValueError("worker summaries do not cover each shard exactly once")

    return {
        "output_dir": str(output_path),
        "dataset_sample_count": dataset_sample_count,
        "n_shards": n_shards,
        "shard_indices": shard_indices,
        "shard_worker_count": worker_count,
        "assigned_count": assigned_count,
        "dataset_complete": assigned_count == dataset_sample_count,
        "previously_completed": sum(
            int(item["previously_completed"]) for item in summaries
        ),
        "newly_completed": sum(int(item["newly_completed"]) for item in summaries),
        "success_count": sum(int(item["success_count"]) for item in summaries),
        "failure_count": 0,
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


def _validate_sharding(*, n_shards: int, shard_index: int, limit: int) -> None:
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    if not 0 <= shard_index < n_shards:
        raise ValueError("shard_index must be in [0, n_shards)")
    if limit < 0:
        raise ValueError("limit cannot be negative")


def _index_belongs_to_shard(
    database_index: int,
    *,
    sample_count: int,
    n_shards: int,
    shard_index: int,
    assigned_count: int,
) -> bool:
    if not 0 <= database_index < sample_count:
        return False
    if database_index % n_shards != shard_index:
        return False
    ordinal = (database_index - shard_index) // n_shards
    return 0 <= ordinal < assigned_count


def _material_id(
    atoms: ase.Atoms, metadata: Mapping[str, Any], database_index: int
) -> str:
    for source in (atoms.info, metadata):
        value = source.get("material_id")
        if isinstance(value, str) and value:
            return value
    raise ValueError(
        f"database row {database_index + 1} has no non-empty material_id"
    )


def _structure_dict(atoms: ase.Atoms) -> dict[str, Any]:
    """Return the pymatgen Structure.as_dict schema without importing pymatgen."""
    matrix = np.asarray(atoms.cell.array, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("relaxed cell must be a finite 3x3 matrix")
    lengths = np.asarray(atoms.cell.lengths(), dtype=np.float64)
    angles = np.asarray(atoms.cell.angles(), dtype=np.float64)
    fractional = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=np.float64)
    cartesian = np.asarray(atoms.positions, dtype=np.float64)
    if not np.isfinite(fractional).all() or not np.isfinite(cartesian).all():
        raise ValueError("relaxed coordinates contain non-finite values")
    symbols = atoms.get_chemical_symbols()
    sites = [
        {
            "species": [{"element": symbol, "occu": 1}],
            "abc": abc.tolist(),
            "xyz": xyz.tolist(),
            "label": symbol,
            "properties": {},
        }
        for symbol, abc, xyz in zip(symbols, fractional, cartesian, strict=True)
    ]
    return {
        "@module": "pymatgen.core.structure",
        "@class": "Structure",
        "charge": 0.0,
        "lattice": {
            "matrix": matrix.tolist(),
            "pbc": [bool(value) for value in atoms.pbc],
            "a": float(lengths[0]),
            "b": float(lengths[1]),
            "c": float(lengths[2]),
            "alpha": float(angles[0]),
            "beta": float(angles[1]),
            "gamma": float(angles[2]),
            "volume": float(abs(np.linalg.det(matrix))),
        },
        "properties": {},
        "sites": sites,
    }


def relax_atoms(
    atoms: ase.Atoms,
    calculator: Calculator,
    settings: RelaxationSettings,
) -> dict[str, Any]:
    """Relax one structure and return a canonical serializable result body."""
    working = atoms.copy()
    calculator.reset()
    working.calc = calculator
    converged = False
    n_steps = 0
    if settings.max_steps:
        filter_class = _CELL_FILTERS[settings.cell_filter]
        target = filter_class(working) if filter_class is not None else working
        optimizer = _OPTIMIZERS[settings.optimizer](target, logfile=None)
        converged = bool(
            optimizer.run(fmax=settings.max_force, steps=settings.max_steps)
        )
        n_steps = int(optimizer.get_number_of_steps())

    energy = float(np.asarray(working.get_potential_energy()).reshape(-1)[0])
    forces = np.asarray(working.get_forces(), dtype=np.float64)
    stress = np.asarray(working.get_stress(voigt=True), dtype=np.float64)
    for name, value in (("energy", energy), ("forces", forces), ("stress", stress)):
        if not np.isfinite(value).all():
            raise FloatingPointError(f"non-finite {name} after relaxation")
    max_force = float(np.linalg.norm(forces, axis=1).max(initial=0.0))
    return {
        "energy": energy,
        "structure": _structure_dict(working),
        "converged": converged,
        "n_steps": n_steps,
        "max_force": max_force,
        "stress": stress.tolist(),
        "error": None,
    }


def _read_shard(path: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]], bool]:
    if not path.is_file():
        return None, [], False
    raw_lines = path.read_bytes().splitlines(keepends=True)
    valid: list[dict[str, Any]] = []
    ignored_trailing = False
    for line_index, raw_line in enumerate(raw_lines):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError:
            if line_index == len(raw_lines) - 1:
                ignored_trailing = True
                break
            raise ValueError(f"invalid JSON before end of shard: {path}") from None
        if not isinstance(record, dict):
            raise ValueError(f"shard line is not an object: {path}")
        valid.append(record)
    if not valid:
        return None, [], ignored_trailing
    header = valid[0]
    if header.get("type") != "header":
        raise ValueError(f"first shard line is not a header: {path}")
    records = valid[1:]
    seen: set[int] = set()
    for record in records:
        if record.get("type") != "result" or not isinstance(
            record.get("database_index"), int
        ):
            raise ValueError(f"invalid result record in shard: {path}")
        database_index = int(record["database_index"])
        if database_index in seen:
            raise ValueError(f"duplicate database index {database_index} in {path}")
        seen.add(database_index)
    return header, records, ignored_trailing


def _rewrite_shard(
    path: Path, header: Mapping[str, Any], records: list[Mapping[str, Any]]
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in (header, *records):
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_record(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def _exclusive_shard_lock(path: Path) -> Iterator[None]:
    """Serialize duplicate writers without adding a third-party dependency."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_discovery_shard(
    *,
    data_path: str | Path,
    output_dir: str | Path,
    calculator: Calculator,
    model_record: Mapping[str, Any],
    settings: RelaxationSettings,
    n_shards: int = 1,
    shard_index: int = 0,
    limit: int = 0,
    log_every: int = 1,
) -> DiscoveryShardSummary:
    """Run or resume one deterministic WBM shard.

    A durable JSONL record is flushed after every structure.  The header binds
    the shard to the checkpoint, data inventory, settings and shard topology;
    a mismatched rerun is rejected rather than silently mixing predictions.
    """
    _validate_sharding(
        n_shards=n_shards,
        shard_index=shard_index,
        limit=limit,
    )
    if log_every < 1:
        raise ValueError("log_every must be positive")
    with AseDatabaseSource(data_path) as source:
        return _run_discovery_shard(
            source=source,
            output_dir=output_dir,
            calculator=calculator,
            model_record=model_record,
            settings=settings,
            n_shards=n_shards,
            shard_index=shard_index,
            limit=limit,
            log_every=log_every,
        )


def _run_discovery_shard(
    *,
    source: AseDatabaseSource,
    output_dir: str | Path,
    calculator: Calculator,
    model_record: Mapping[str, Any],
    settings: RelaxationSettings,
    n_shards: int,
    shard_index: int,
    limit: int,
    log_every: int,
) -> DiscoveryShardSummary:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    shard_path = output_path / f"shard-{shard_index:03d}-of-{n_shards:03d}.jsonl"
    with _exclusive_shard_lock(shard_path):
        dataset_record = source.stable_record()
        assigned_count = _assigned_count(
            source.sample_count,
            n_shards=n_shards,
            shard_index=shard_index,
            limit=limit,
        )
        expected_header = {
            "type": "header",
            "schema_version": SHARD_SCHEMA_VERSION,
            "model": dict(model_record),
            "dataset": dataset_record,
            "settings": asdict(settings),
            "shard_index": shard_index,
            "n_shards": n_shards,
            "limit": limit,
            "assigned_count": assigned_count,
        }
        header, existing_records, ignored_trailing = _read_shard(shard_path)
        if header is None:
            _rewrite_shard(shard_path, expected_header, [])
        elif header != expected_header:
            raise ValueError(
                f"existing shard header does not match this evaluation: {shard_path}"
            )
        elif ignored_trailing:
            _rewrite_shard(shard_path, header, existing_records)

        completed = {int(record["database_index"]) for record in existing_records}
        unexpected = sorted(
            database_index
            for database_index in completed
            if not _index_belongs_to_shard(
                database_index,
                sample_count=source.sample_count,
                n_shards=n_shards,
                shard_index=shard_index,
                assigned_count=assigned_count,
            )
        )
        if unexpected:
            raise ValueError(
                f"shard contains unassigned database indices: {unexpected}"
            )

        new_records: list[dict[str, Any]] = []
        pending = (
            index
            for index in iter_shard_indices(
                source.sample_count,
                n_shards=n_shards,
                shard_index=shard_index,
                limit=limit,
            )
            if index not in completed
        )
        for sequence, database_index in enumerate(pending, start=1):
            started_at = utc_now()
            material_id: str | None = None
            try:
                atoms, metadata = source.get(database_index)
                material_id = _material_id(atoms, metadata, database_index)
                body = relax_atoms(atoms, calculator, settings)
            except Exception as exc:  # every failed structure needs a durable record
                body = {
                    "energy": None,
                    "structure": None,
                    "converged": False,
                    "n_steps": 0,
                    "max_force": None,
                    "stress": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            record = {
                "type": "result",
                "database_index": database_index,
                "material_id": material_id,
                "started_at": started_at,
                "finished_at": utc_now(),
                **body,
            }
            _append_record(shard_path, record)
            new_records.append(record)
            completed_count = len(completed) + sequence
            if (
                record["error"] is not None
                or completed_count == assigned_count
                or completed_count % log_every == 0
            ):
                print(
                    f"discovery shard {shard_index}/{n_shards}: "
                    f"completed {completed_count}/{assigned_count} "
                    f"index={database_index} material_id={material_id} "
                    f"status={'failed' if record['error'] else 'ok'}",
                    flush=True,
                )

    all_records = [*existing_records, *new_records]
    return DiscoveryShardSummary(
        shard_path=shard_path,
        assigned_count=assigned_count,
        previously_completed=len(existing_records),
        newly_completed=len(new_records),
        success_count=sum(record["error"] is None for record in all_records),
        failure_count=sum(record["error"] is not None for record in all_records),
    )


def run_discovery_shards(
    *,
    data_path: str | Path,
    output_dir: str | Path,
    calculator: Calculator,
    model_record: Mapping[str, Any],
    settings: RelaxationSettings,
    n_shards: int,
    shard_indices: Iterable[int] | None = None,
    limit: int = 0,
    log_every: int = 1,
) -> DiscoveryRunSummary:
    """Run multiple deterministic shards while reusing one model and database.

    Keeping each shard small bounds resume memory, while opening the database and
    loading the caller-owned calculator only once keeps sequential single-GPU
    evaluation practical.
    """
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if log_every < 1:
        raise ValueError("log_every must be positive")
    selected = tuple(range(n_shards) if shard_indices is None else shard_indices)
    if not selected:
        raise ValueError("at least one shard index is required")
    if len(set(selected)) != len(selected):
        raise ValueError("shard indices must be unique")
    for shard_index in selected:
        _validate_sharding(
            n_shards=n_shards,
            shard_index=shard_index,
            limit=limit,
        )

    output_path = Path(output_dir).expanduser().resolve()
    summaries: list[DiscoveryShardSummary] = []
    with AseDatabaseSource(data_path) as source:
        for shard_index in selected:
            summary = _run_discovery_shard(
                source=source,
                output_dir=output_path,
                calculator=calculator,
                model_record=model_record,
                settings=settings,
                n_shards=n_shards,
                shard_index=shard_index,
                limit=limit,
                log_every=log_every,
            )
            summaries.append(summary)
            print(
                f"discovery run: finished shard {shard_index + 1}/{n_shards} "
                f"previous={summary.previously_completed} "
                f"new={summary.newly_completed} failures={summary.failure_count}",
                flush=True,
            )
        assigned_count = sum(item.assigned_count for item in summaries)
        if selected == tuple(range(n_shards)) and limit == 0:
            if assigned_count != source.sample_count:
                raise RuntimeError(
                    "complete shard set does not cover the dataset exactly: "
                    f"{assigned_count=} {source.sample_count=}"
                )
        dataset_sample_count = source.sample_count

    return DiscoveryRunSummary(
        output_dir=output_path,
        dataset_sample_count=dataset_sample_count,
        n_shards=n_shards,
        shard_indices=selected,
        assigned_count=assigned_count,
        previously_completed=sum(item.previously_completed for item in summaries),
        newly_completed=sum(item.newly_completed for item in summaries),
        success_count=sum(item.success_count for item in summaries),
        failure_count=sum(item.failure_count for item in summaries),
    )
