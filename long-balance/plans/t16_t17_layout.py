"""Read a full-epoch rank layout computed once for both replay variants."""

from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np


SCHEMA = "e113-full-epoch-t16-t17-derived-v1"
UNPADDED_SCHEMA = "e113-full-epoch-unpadded-lineage-v1"
ALLOWED_SCHEMAS = {SCHEMA, UNPADDED_SCHEMA}


def hash_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def layout_identity(config, manifest, world):
    data, model, runtime = (config[key] for key in ("data", "model", "runtime"))
    body = {
        key: value
        for key, value in manifest.items()
        if key not in ("fingerprint", "canonical_inventory_root")
    }
    if "canonical_inventory_root" in manifest:
        body["inventory_root"] = manifest["canonical_inventory_root"]
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    if sha256(canonical).hexdigest() != manifest["fingerprint"]:
        raise ValueError("Full data manifest does not match its fingerprint")
    if (
        runtime["epochs"] != 1 or data["dataset_scope"] != "omat24-local-full"
        or data["train_sampling_mode"] != "global_permutation"
        or any(data[key] for key in ("train_sample_limit", "train_shard_limit", "train_samples_per_shard_limit"))
    ):
        raise ValueError("The frozen rank layout requires one unrestricted full OMat24 epoch")
    return {
        "schema": SCHEMA,
        "manifest": manifest["fingerprint"],
        "train_samples": sum(row["sample_count"] for row in manifest["shards"] if row["split"] == "train"),
        "architecture": model["architecture"],
        "structures": data["max_structures_per_batch"],
        "accumulation": runtime["gradient_accumulation_steps"],
        "seed": runtime["seed"],
        "epoch": 0,
        "world": world,
        "radius": model["radius"],
        "max_neighbors": model["max_num_neighbors"],
        "edge_width": model["pet_edge_width"],
        "augmentation_group": data["augmentation_group"],
        "train_augmentation": data["train_augmentation"],
    }


def read_layout(directory, config, world, *, verify_file=False):
    directory = Path(directory)
    manifest = json.loads(Path(config["data"]["manifest_path"]).read_text())
    expected = layout_identity(config, manifest, world)
    with (directory / "receipt.json").open() as handle:
        receipt = json.load(handle)
    actual = dict(receipt["layout"])
    actual_schema = actual.pop("schema", None)
    expected_body = {k: v for k, v in expected.items() if k != "schema"}
    if actual_schema not in ALLOWED_SCHEMAS or actual != expected_body:
        raise ValueError(f"Rank layout differs from the dataset or training recipe at {directory}")
    path = directory / "ranks.npy"
    owners = np.load(path, mmap_mode="r", allow_pickle=False)
    if owners.dtype != np.uint8 or owners.shape != (expected["train_samples"],):
        raise ValueError("Invalid rank layout shape or dtype")
    if verify_file and hash_file(path) != receipt["ranks_sha256"]:
        raise ValueError("Rank layout bytes differ from the sealed receipt")
    return owners
