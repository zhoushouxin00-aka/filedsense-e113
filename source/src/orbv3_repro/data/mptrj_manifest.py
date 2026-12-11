"""Build a bounded, shard-level manifest for the shared MPTrj ASE-LMDB data."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import hashlib
import json
import re

import numpy as np


MPTRJ_SCOPE = "mptrj"
_SHARD_PATTERN = re.compile(r"(\d+)$")


def _canonical_sha256(value: Mapping[str, Any] | Sequence[Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_count(path: Path) -> int:
    with np.load(path, allow_pickle=False) as metadata:
        if set(metadata.files) != {"natoms"}:
            raise ValueError(
                f"MPTrj metadata must contain only natoms, found {metadata.files}: {path}"
            )
        natoms = metadata["natoms"]
        if natoms.ndim != 1 or not np.issubdtype(natoms.dtype, np.integer):
            raise ValueError(f"MPTrj natoms must be a one-dimensional integer array: {path}")
        if len(natoms) and np.any(natoms < 1):
            raise ValueError(f"MPTrj metadata contains non-positive atom counts: {path}")
        return int(len(natoms))


def _database_length(path: Path) -> int:
    import ase.db

    database = ase.db.connect(str(path), readonly=True, use_lock_file=False)
    try:
        return int(len(database))
    finally:
        closer = getattr(database, "close", None)
        if closer is not None:
            closer()


def _shard_key(path: Path) -> tuple[int, str]:
    match = _SHARD_PATTERN.search(path.stem)
    return (int(match.group(1)) if match else -1, path.name)


def _split_record(
    root: Path,
    *,
    directory_name: str,
    split: str,
    database_length: Callable[[Path], int],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    split_root = root / directory_name
    if not split_root.is_dir():
        raise FileNotFoundError(f"missing MPTrj {split} directory: {split_root}")
    metadata_path = split_root / "metadata.npz"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing MPTrj atom-count metadata: {metadata_path}")
    metadata_count = _metadata_count(metadata_path)
    metadata_sha256 = _sha256_file(metadata_path)
    metadata_stat = metadata_path.stat()
    databases = sorted(split_root.glob("*.aselmdb"), key=_shard_key)
    if not databases:
        raise FileNotFoundError(f"no MPTrj ASE-LMDB shards under: {split_root}")

    issues: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    offset = 0
    for database_path in databases:
        count = int(database_length(database_path))
        if count < 1:
            issues.append(
                {
                    "kind": "empty-database-shard",
                    "split": split,
                    "file": str(database_path.relative_to(root)),
                }
            )
        stat = database_path.stat()
        record = {
            "split": split,
            "category": "mptrj",
            "family": "mptrj",
            "file": str(database_path.relative_to(root)),
            "file_size_bytes": stat.st_size,
            "file_mtime_ns": stat.st_mtime_ns,
            "sample_count": count,
            "sample_count_source": "constant-time-database-length",
            "metadata_file": str(metadata_path.relative_to(root)),
            "metadata_size_bytes": metadata_stat.st_size,
            "metadata_sha256": metadata_sha256,
            "metadata_key": "natoms",
            "metadata_offset": offset,
            "metadata_count": count,
        }
        record["fingerprint"] = _canonical_sha256(record)
        shards.append(record)
        offset += count

    if offset != metadata_count:
        issues.append(
            {
                "kind": "aggregate-metadata-database-count-mismatch",
                "split": split,
                "database_count": offset,
                "metadata_count": metadata_count,
            }
        )
    split_summary = {
        "shards": len(shards),
        "samples": offset,
        "bytes": sum(int(record["file_size_bytes"]) for record in shards),
        "metadata_file": str(metadata_path.relative_to(root)),
        "metadata_samples": metadata_count,
        "metadata_sha256": metadata_sha256,
    }
    return shards, split_summary, issues


def build_mptrj_manifest(
    root: str | Path,
    *,
    database_length: Callable[[Path], int] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Inventory MPTrj without iterating through structure payload rows."""
    inventory_root = Path(root).expanduser().resolve()
    if not inventory_root.is_dir():
        raise FileNotFoundError(f"MPTrj root not found: {inventory_root}")
    length_reader = database_length or _database_length
    shards: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    issues: list[dict[str, Any]] = []
    for directory_name, split in (("train", "train"), ("val", "validation")):
        split_shards, summary, split_issues = _split_record(
            inventory_root,
            directory_name=directory_name,
            split=split,
            database_length=length_reader,
        )
        shards.extend(split_shards)
        summaries[split] = summary
        issues.extend(split_issues)

    fingerprint_payload = {
        "schema_version": 1,
        "dataset": "MPTrj",
        "scope": MPTRJ_SCOPE,
        "fingerprint_mode": "database-stat-count-plus-aggregate-metadata-sha256-v1",
        "shards": shards,
    }
    return {
        "schema_version": 1,
        "dataset": "MPTrj",
        "scope": MPTRJ_SCOPE,
        "created_at_utc": created_at or datetime.now(timezone.utc).isoformat(),
        "inventory_root": str(inventory_root),
        "inventory_access": "read-only-shared-data",
        "fingerprint_mode": "database-stat-count-plus-aggregate-metadata-sha256-v1",
        "fingerprint_caveat": (
            "Database payload bytes are not hashed. Each shard fingerprint covers "
            "its relative path, byte size, mtime, constant-time row count, and the "
            "SHA-256 plus exact slice of the split-level natoms metadata."
        ),
        "labels": {
            "energy": {
                "stored_field": "energy",
                "source_field": "uncorrected_total_energy",
                "unit": "eV/structure",
            },
            "forces": {"stored_field": "forces", "unit": "eV/Angstrom"},
            "stress": {
                "stored_field": "stress",
                "stored_shape": [3, 3],
                "unit": "eV/Angstrom^3",
                "sign_convention": "ASE",
                "training_transform": "symmetric-3x3-to-voigt-[xx,yy,zz,yz,xz,xy]",
            },
        },
        "split_audit": {
            "provided_splits": ["train", "validation"],
            "row_metadata_observed": ["sid"],
            "metadata_fields": ["natoms"],
            "split_origin": "not-confirmed-from-available-metadata",
            "mp_id_isolation": "not-confirmed",
            "trajectory_isolation": "not-confirmed",
            "caveat": (
                "The available aggregate metadata contains only natoms. A bounded "
                "sample audit observed row.data.sid, but no source split recipe or "
                "full-inventory trajectory/mp-id isolation proof was available."
            ),
        },
        "summary": {"splits": summaries},
        "audit_issues": issues,
        "shards": shards,
        "fingerprint": _canonical_sha256(fingerprint_payload),
    }


def write_manifest(manifest: Mapping[str, Any], output_path: str | Path) -> None:
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
