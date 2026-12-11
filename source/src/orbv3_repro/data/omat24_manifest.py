"""Build bounded-memory, shard-level manifests for an OMat24 inventory."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import hashlib
import json
import re

import numpy as np


OFFICIAL_DATASET_CARD = (
    "https://huggingface.co/datasets/facebook/OMAT24/blob/"
    "ca00b8aac581497cd0a13146fb3708ad8e2e2fe8/README.md"
)

# Counts published in the official OMat24 dataset card. Keeping the table here
# makes the inventory comparison deterministic and reviewable without a network
# request on the development machine.
OFFICIAL_TRAIN_COUNTS: dict[str, int] = {
    "rattled-1000": 11_388_510,
    "rattled-1000-subsampled": 3_879_741,
    "rattled-500": 6_922_197,
    "rattled-500-subsampled": 3_975_416,
    "rattled-300": 6_319_139,
    "rattled-300-subsampled": 3_464_007,
    "aimd-from-PBE-1000-npt": 21_269_486,
    "aimd-from-PBE-1000-nvt": 20_256_650,
    "aimd-from-PBE-3000-npt": 6_076_290,
    "aimd-from-PBE-3000-nvt": 7_839_846,
    "rattled-relax": 9_433_303,
}
OFFICIAL_TRAIN_TOTAL = 100_824_585

OMAT24_SCOPES: dict[str, dict[str, Any]] = {
    "omat24-local-full": {
        "categories": ["aimd", "rattled", "rattled-relax"],
        "description": "All locally verified main training/validation families; no claim of official release completeness.",
    },
    "omat24-aimd": {
        "categories": ["aimd"],
        "description": "Only AIMD families present in the selected manifest.",
        "paper_alignment": "aligned-with-orbv3-paper-data-category",
    },
}

_SHARD_PATTERN = re.compile(r"(?:db_)?(\d+)$")


@dataclass(frozen=True)
class ShardInventory:
    split: str
    category: str
    family: str
    file: str
    file_size_bytes: int
    sample_count: int
    sample_count_source: str
    metadata_file: str
    metadata_size_bytes: int
    metadata_sha256: str
    fingerprint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "category": self.category,
            "family": self.family,
            "file": self.file,
            "file_size_bytes": self.file_size_bytes,
            "sample_count": self.sample_count,
            "sample_count_source": self.sample_count_source,
            "metadata_file": self.metadata_file,
            "metadata_size_bytes": self.metadata_size_bytes,
            "metadata_sha256": self.metadata_sha256,
            "fingerprint": self.fingerprint,
        }


def _canonical_sha256(value: Mapping[str, Any] | Sequence[Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _natural_shard_key(path: Path) -> tuple[str, int, str]:
    match = _SHARD_PATTERN.search(path.stem)
    number = int(match.group(1)) if match else -1
    return (str(path.parent), number, path.name)


def _category(family: str) -> str:
    if family.startswith("aimd-"):
        return "aimd"
    if family == "rattled-relax":
        return "rattled-relax"
    if family.startswith("rattled-"):
        return "rattled"
    raise ValueError(f"unrecognized OMat24 family: {family}")


def _metadata_count(path: Path) -> int:
    with np.load(path, allow_pickle=False) as metadata:
        if "natoms" not in metadata:
            raise ValueError(f"metadata has no natoms array: {path}")
        natoms = metadata["natoms"]
        if natoms.ndim != 1 or (
            len(natoms) and not np.issubdtype(natoms.dtype, np.integer)
        ):
            raise ValueError(f"metadata natoms must be a one-dimensional integer array: {path}")
        if len(natoms) and np.any(natoms < 1):
            raise ValueError(f"metadata contains non-positive atom counts: {path}")
        return int(len(natoms))


def _default_database_length(path: Path) -> int:
    import ase.db

    database = ase.db.connect(str(path), readonly=True, use_lock_file=False)
    try:
        return int(len(database))
    finally:
        closer = getattr(database, "close", None)
        if closer is not None:
            closer()


def _find_metadata(database_path: Path) -> Path | None:
    match = _SHARD_PATTERN.search(database_path.stem)
    if match:
        per_shard = database_path.parent / f"metadata_db_{int(match.group(1))}.npz"
        if per_shard.is_file():
            return per_shard
    aggregate = database_path.parent / "metadata.npz"
    return aggregate if aggregate.is_file() else None


def _inventory_families(
    root: Path, categories: set[str]
) -> list[tuple[str, Path]]:
    families: list[tuple[str, Path]] = []
    for directory_name, split in (("training", "train"), ("validation", "validation")):
        split_root = root / directory_name
        if not split_root.is_dir():
            raise FileNotFoundError(f"missing OMat24 split directory: {split_root}")
        for path in sorted(candidate for candidate in split_root.iterdir() if candidate.is_dir()):
            try:
                category = _category(path.name)
            except ValueError:
                continue
            if category not in categories:
                continue
            families.append((split, path))
    return families


def _build_shards(
    root: Path,
    *,
    categories: set[str],
    database_length: Callable[[Path], int],
) -> tuple[list[ShardInventory], list[dict[str, Any]]]:
    shards: list[ShardInventory] = []
    issues: list[dict[str, Any]] = []
    metadata_hash_cache: dict[Path, str] = {}
    aggregate_count_cache: dict[Path, int] = {}

    for split, family_path in _inventory_families(root, categories):
        family = family_path.name
        category = _category(family)
        database_paths = sorted(family_path.glob("*.aselmdb"), key=_natural_shard_key)
        if not database_paths:
            issues.append({"kind": "family-without-database", "path": str(family_path.relative_to(root))})
            continue
        for database_path in database_paths:
            metadata_path = _find_metadata(database_path)
            database_count = int(database_length(database_path))
            if database_count < 0:
                raise ValueError(f"negative database length for {database_path}")

            metadata_count: int | None = None
            sample_count_source = "database-length"
            if metadata_path is not None and metadata_path.name.startswith("metadata_db_"):
                metadata_count = _metadata_count(metadata_path)
                sample_count_source = "per-shard-metadata-verified-by-database-length"
                if metadata_count != database_count:
                    issues.append(
                        {
                            "kind": "metadata-database-count-mismatch",
                            "database": str(database_path.relative_to(root)),
                            "database_count": database_count,
                            "metadata_count": metadata_count,
                        }
                    )
            elif metadata_path is not None:
                aggregate_count_cache.setdefault(metadata_path, _metadata_count(metadata_path))
                sample_count_source = "database-length-with-aggregate-metadata"
            else:
                issues.append(
                    {
                        "kind": "missing-metadata",
                        "database": str(database_path.relative_to(root)),
                    }
                )

            relative_database = str(database_path.relative_to(root))
            database_size = database_path.stat().st_size
            if metadata_path is None:
                relative_metadata = ""
                metadata_size = 0
                metadata_sha256 = ""
            else:
                metadata_path = metadata_path.resolve()
                metadata_hash_cache.setdefault(metadata_path, _sha256_file(metadata_path))
                relative_metadata = str(metadata_path.relative_to(root))
                metadata_size = metadata_path.stat().st_size
                metadata_sha256 = metadata_hash_cache[metadata_path]

            fingerprint_payload = {
                "split": split,
                "category": category,
                "family": family,
                "file": relative_database,
                "file_size_bytes": database_size,
                "sample_count": database_count,
                "metadata_file": relative_metadata,
                "metadata_size_bytes": metadata_size,
                "metadata_sha256": metadata_sha256,
            }
            shards.append(
                ShardInventory(
                    split=split,
                    category=category,
                    family=family,
                    file=relative_database,
                    file_size_bytes=database_size,
                    sample_count=database_count,
                    sample_count_source=sample_count_source,
                    metadata_file=relative_metadata,
                    metadata_size_bytes=metadata_size,
                    metadata_sha256=metadata_sha256,
                    fingerprint=_canonical_sha256(fingerprint_payload),
                )
            )

    # Aggregate metadata is useful as a family-level cross-check even when the
    # manifest itself is shard-level.
    by_split_family: dict[tuple[str, str], int] = defaultdict(int)
    for shard in shards:
        by_split_family[(shard.split, shard.family)] += shard.sample_count
    for split, family_path in _inventory_families(root, categories):
        aggregate_path = family_path / "metadata.npz"
        if not aggregate_path.is_file():
            continue
        aggregate_count_cache.setdefault(aggregate_path, _metadata_count(aggregate_path))
        database_count = by_split_family[(split, family_path.name)]
        metadata_count = aggregate_count_cache[aggregate_path]
        if metadata_count != database_count:
            issues.append(
                {
                    "kind": "aggregate-metadata-database-count-mismatch",
                    "family": family_path.name,
                    "split": split,
                    "database_count": database_count,
                    "metadata_count": metadata_count,
                }
            )
    return shards, issues


def _summaries(shards: Sequence[ShardInventory]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"shards": 0, "samples": 0, "bytes": 0}
    )
    for shard in shards:
        record = grouped[(shard.split, shard.category, shard.family)]
        record["shards"] += 1
        record["samples"] += shard.sample_count
        record["bytes"] += shard.file_size_bytes
    families = [
        {"split": split, "category": category, "family": family, **values}
        for (split, category, family), values in sorted(grouped.items())
    ]
    splits: dict[str, dict[str, int]] = defaultdict(
        lambda: {"shards": 0, "samples": 0, "bytes": 0}
    )
    for record in families:
        split = record["split"]
        splits[split]["shards"] += record["shards"]
        splits[split]["samples"] += record["samples"]
        splits[split]["bytes"] += record["bytes"]
    return {"families": families, "splits": dict(sorted(splits.items()))}


def _official_comparison(
    shards: Sequence[ShardInventory], *, scope: str
) -> dict[str, Any]:
    allowed_categories = set(OMAT24_SCOPES[scope]["categories"])
    expected = {
        family: count
        for family, count in OFFICIAL_TRAIN_COUNTS.items()
        if _category(family) in allowed_categories
    }
    observed: dict[str, int] = defaultdict(int)
    for shard in shards:
        if shard.split == "train":
            observed[shard.family] += shard.sample_count
    missing = [
        {"family": family, "official_samples": count}
        for family, count in expected.items()
        if family not in observed
    ]
    count_mismatches = [
        {
            "family": family,
            "observed_samples": observed[family],
            "official_samples": official_count,
            "delta": observed[family] - official_count,
        }
        for family, official_count in expected.items()
        if family in observed and observed[family] != official_count
    ]
    extra = [
        {"family": family, "observed_samples": count}
        for family, count in sorted(observed.items())
        if family not in expected
    ]
    observed_total = sum(observed.values())
    official_scope_total = sum(expected.values())
    complete = not missing and not count_mismatches and not extra
    return {
        "official_source": OFFICIAL_DATASET_CARD,
        "scope": scope,
        "official_scope_training_total": official_scope_total,
        "official_complete_omat24_training_total_background": OFFICIAL_TRAIN_TOTAL,
        "observed_training_total": observed_total,
        "observed_minus_official_scope": observed_total - official_scope_total,
        "status": "matches-official-scope-training-inventory" if complete else "not-complete-against-official-scope-training-inventory",
        "missing_families": missing,
        "count_mismatches": count_mismatches,
        "extra_families": extra,
    }


def build_omat24_manifest(
    root: str | Path,
    *,
    scope: str = "omat24-aimd",
    database_length: Callable[[Path], int] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Inventory OMat24 shards without iterating over database structures."""
    inventory_root = Path(root).expanduser().resolve()
    if not inventory_root.is_dir():
        raise FileNotFoundError(f"OMat24 root not found: {inventory_root}")
    if scope not in OMAT24_SCOPES:
        raise ValueError(f"unknown OMat24 scope: {scope}")
    categories = set(OMAT24_SCOPES[scope]["categories"])
    shards, issues = _build_shards(
        inventory_root,
        categories=categories,
        database_length=database_length or _default_database_length,
    )
    shard_records = [shard.as_dict() for shard in shards]
    fingerprint_payload = {
        "schema_version": 1,
        "dataset": "OMat24",
        "scope": scope,
        "fingerprint_mode": "database-stat-count-plus-metadata-sha256-v1",
        "scopes": OMAT24_SCOPES,
        "shards": shard_records,
    }
    return {
        "schema_version": 1,
        "dataset": "OMat24",
        "scope": scope,
        "created_at_utc": created_at or datetime.now(timezone.utc).isoformat(),
        "inventory_root": str(inventory_root),
        "inventory_access": "read-only-shared-data",
        "fingerprint_mode": "database-stat-count-plus-metadata-sha256-v1",
        "fingerprint_caveat": (
            "Database payload bytes are not hashed; each shard fingerprint covers "
            "its relative path, byte size, constant-time database row count, and "
            "the SHA-256 of available atom-count metadata."
        ),
        "scopes": OMAT24_SCOPES,
        "summary": _summaries(shards),
        "official_training_comparison": _official_comparison(shards, scope=scope),
        "audit_issues": issues,
        "shards": shard_records,
        "fingerprint": _canonical_sha256(fingerprint_payload),
    }


def write_manifest(manifest: Mapping[str, Any], output_path: str | Path) -> None:
    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != 1 or manifest.get("dataset") not in {
        "OMat24",
        "MPTrj",
        "MPTrj+sAlex",
    }:
        raise ValueError("unsupported dataset manifest schema")
    return manifest


def select_shards(
    manifest: Mapping[str, Any], *, scope: str, split: str
) -> list[dict[str, Any]]:
    dataset = manifest.get("dataset")
    if scope == "omat24-1m":
        if dataset != "OMat24" or manifest.get("scope") != scope:
            raise ValueError("OMat24 1M requires its own exact manifest scope")
        if split not in {"train", "validation"}:
            raise ValueError("training readers cannot select the held-out test split")
        return [dict(shard) for shard in manifest["shards"] if shard["split"] == split]
    if dataset == "MPTrj+sAlex":
        if scope != "mptrj-salex-8to1":
            raise ValueError(f"unknown MPTrj+sAlex scope: {scope}")
        if split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        return [
            dict(shard)
            for shard in manifest["shards"]
            if shard["split"] == split
            and shard["category"] in {"mptrj", "salex"}
        ]
    if dataset == "MPTrj":
        if scope != "mptrj":
            raise ValueError(f"unknown MPTrj scope: {scope}")
        if split not in {"train", "validation"}:
            raise ValueError("split must be train or validation")
        return [
            dict(shard)
            for shard in manifest["shards"]
            if shard["split"] == split and shard["category"] == "mptrj"
        ]
    if dataset != "OMat24" or scope not in OMAT24_SCOPES:
        raise ValueError(f"unknown OMat24 scope: {scope}")
    if split not in {"train", "validation"}:
        raise ValueError("split must be train or validation")
    categories = set(OMAT24_SCOPES[scope]["categories"])
    return [
        dict(shard)
        for shard in manifest["shards"]
        if shard["split"] == split and shard["category"] in categories
    ]
