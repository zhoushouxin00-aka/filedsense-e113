"""Build the frozen reader's manifest from the audited full OMat24 inventory."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


DATA_ROOT = Path(os.environ.get("OMAT24_DATA_ROOT", "data/omat24"))
TRAIN_CATALOG = DATA_ROOT / "_data_scaling_20261031/partition-v1/SPLITS.json"
VALIDATION_TREES = (
    DATA_ROOT / "validation",
    DATA_ROOT / "_official_completion_20261030/available/val",
)
SCOPE = "omat24-local-full"
TRAIN_COUNT = 100_824_585
VALIDATION_COUNT = 1_025_361
VALIDATION_FAMILY_ROWS = {
    "aimd-from-PBE-1000-npt": 212_737,
    "aimd-from-PBE-1000-nvt": 205_165,
    "aimd-from-PBE-3000-npt": 62_130,
    "aimd-from-PBE-3000-nvt": 79_977,
    "rattled-1000": 117_004,
    "rattled-1000-subsampled": 39_785,
    "rattled-300": 65_235,
    "rattled-300-subsampled": 35_579,
    "rattled-500": 71_522,
    "rattled-500-subsampled": 41_021,
    "rattled-relax": 95_206,
}


def fingerprint(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def shard_record(split, database, family, count, metadata, *, metadata_offset=None):
    stat = database.stat()
    metadata_stat = metadata.stat()
    category = family if family == "rattled-relax" else family.split("-", 1)[0]
    record = {
        "split": split,
        "category": category,
        "family": family,
        "file": str(database.relative_to(DATA_ROOT)),
        "file_size_bytes": stat.st_size,
        "file_mtime_ns": stat.st_mtime_ns,
        "sample_count": count,
        "metadata_file": str(metadata.relative_to(DATA_ROOT)),
        "metadata_size_bytes": metadata_stat.st_size,
        "metadata_mtime_ns": metadata_stat.st_mtime_ns,
    }
    if metadata_offset is not None:
        record["metadata_offset"] = metadata_offset
    return {**record, "fingerprint": fingerprint(record)}


def training_records():
    rows = json.loads(TRAIN_CATALOG.read_text())["source_catalog"]
    offsets = Counter()
    for index, row in enumerate(rows):
        database = Path(row["path"])
        count = int(row["rows"])
        if row["source_index"] != index:
            raise ValueError(f"Unexpected shard order in {TRAIN_CATALOG}")
        offset = offsets[database.parent]
        offsets[database.parent] += count
        metadata = database.with_name(f"metadata_{database.stem}.npz")
        metadata_offset = None
        # The audited catalog follows each family's uncompressed natoms array,
        # including shards without individual metadata.
        if not metadata.is_file():
            metadata = database.with_name("metadata.npz")
            metadata_offset = offset
        record = shard_record(
            "train", database, row["family"], count, metadata, metadata_offset=metadata_offset
        )
        if (record["file_size_bytes"], record["file_mtime_ns"]) != (row["bytes"], row["mtime_ns"]):
            raise ValueError(f"Training shard differs from the audited catalog: {database}")
        yield record


def validation_records():
    observed = Counter()
    for tree in VALIDATION_TREES:
        for database in sorted(tree.rglob("*.aselmdb")):
            family = database.parent.name
            metadata = database.with_name("metadata.npz")
            with np.load(metadata, allow_pickle=False) as archive:
                count = len(archive["natoms"])
            observed[family] += count
            yield shard_record("validation", database, family, count, metadata)
    if observed != VALIDATION_FAMILY_ROWS:
        raise ValueError(f"Local full OMat24 validation family counts differ: {observed}")


def build_manifest():
    train, validation = list(training_records()), list(validation_records())
    records = train + validation
    if len({row["file"] for row in records}) != len(records):
        raise ValueError("Full OMat24 manifest includes a repeated shard")
    counts = tuple(sum(row["sample_count"] for row in rows) for rows in (train, validation))
    if counts != (TRAIN_COUNT, VALIDATION_COUNT):
        raise ValueError(f"Unexpected full OMat24 train/validation row counts: {counts}")
    manifest = {
        "schema_version": 1,
        "dataset": "OMat24",
        "scope": SCOPE,
        "inventory_root": str(DATA_ROOT),
        "fingerprint_mode": "audited-full-inventory-file-stat",
        "shards": records,
    }
    return {**manifest, "fingerprint": fingerprint(manifest)}
