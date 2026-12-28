"""Epoch-zero ORB geometry cache used by the full-data E113 sampler."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


VERSION = "e113-epoch-zero-orb-buckets-v1"
FROZEN_SOURCE_SHA256 = "5a63d44d471861d14595a61f14ded3321691e2b62dc56a72b214bf327affa249"
CAPS = np.array([2**power for power in range(5, 21)], dtype=np.int64)
GRAPH_DTYPE = np.dtype("<u4")
BUCKET_DTYPE = np.dtype("<u2")
GRAPH_SHAPE = (2,)
BUCKET_SHAPE = (2, len(CAPS), 2)
MAX_GRAPH_VALUE = np.iinfo(GRAPH_DTYPE).max
MAX_BUCKET_VALUE = np.iinfo(BUCKET_DTYPE).max


def cache_identity(config, manifest):
    data, model, runtime = (config[section] for section in ("data", "model", "runtime"))
    if (
        manifest["scope"] != data["dataset_scope"]
        or data["dataset_scope"] != "omat24-local-full"
        or runtime["epochs"] != 1
        or any(data[key] for key in (
            "train_sample_limit", "train_shard_limit", "train_samples_per_shard_limit",
        ))
    ):
        raise ValueError("Epoch-zero ORB features require one full OMat24 epoch")
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != manifest["fingerprint"]:
        raise ValueError("OMat24 manifest fingerprint differs from its contents")
    return {
        "version": VERSION,
        "manifest_fingerprint": digest,
        "sample_count": sum(row["sample_count"] for row in manifest["shards"] if row["split"] == "train"),
        "frozen_source_sha256": FROZEN_SOURCE_SHA256,
        "caps": CAPS.tolist(),
        "epoch": 0,
        "seed": runtime["seed"],
        "train_augmentation": data["train_augmentation"],
        "augmentation_group": data["augmentation_group"],
        "radius": model["radius"],
        "max_num_neighbors": model["max_num_neighbors"],
    }


def structure_features(sample):
    """Record atoms/edges and exact bucket counts/widths for each ORB direction."""
    atoms, edges = int(sample.n_node.sum()), int(sample.n_edge.sum())
    if not 0 < atoms <= MAX_BUCKET_VALUE or not 0 <= edges <= MAX_GRAPH_VALUE:
        raise ValueError(f"ORB graph exceeds cache layout: {atoms} atoms, {edges} edges")
    buckets = np.empty(BUCKET_SHAPE, dtype=BUCKET_DTYPE)
    for direction, endpoints in enumerate((sample.senders, sample.receivers)):
        endpoints = np.asarray(endpoints)
        if endpoints.shape != (edges,):
            raise ValueError(f"Expected {edges} edge endpoints, found {endpoints.shape}")
        # Self-attention adds one position per atom, also for isolated atoms.
        widths = np.bincount(endpoints, minlength=atoms) + 1
        if len(widths) != atoms or int(widths.max()) > MAX_BUCKET_VALUE:
            raise ValueError("ORB bucket width exceeds cache layout")
        bins = np.searchsorted(CAPS, widths)
        counts = np.bincount(bins, minlength=len(CAPS))
        maxima = np.zeros(len(CAPS), dtype=np.int64)
        np.maximum.at(maxima, bins, widths)
        buckets[direction, :, 0] = counts
        buckets[direction, :, 1] = maxima
    return (atoms, edges), buckets


def open_arrays(directory, count, *, mode="r"):
    directory = Path(directory)
    values = []
    for name, dtype, trailing in (
        ("graph.npy", GRAPH_DTYPE, GRAPH_SHAPE),
        ("buckets.npy", BUCKET_DTYPE, BUCKET_SHAPE),
    ):
        value = np.load(directory / name, mmap_mode=mode, allow_pickle=False)
        if value.dtype != dtype or value.shape != (count, *trailing):
            raise ValueError(f"Invalid ORB feature array: {directory / name}")
        values.append(value)
    return tuple(values)


class FeatureCache:
    """Open sealed ORB features and gather rank-sized windows by exact sample ID."""

    def __init__(self, directory, config=None, manifest=None):
        directory = Path(directory)
        marker = directory / "identity.json"
        if not marker.is_file():
            raise FileNotFoundError(f"Missing sealed ORB features: {marker}")
        self.identity = json.loads(marker.read_text())
        self.sample_count = self.identity["sample_count"]
        if (
            self.identity["version"] != VERSION
            or self.identity["caps"] != CAPS.tolist()
            or self.identity["frozen_source_sha256"] != FROZEN_SOURCE_SHA256
            or not isinstance(self.sample_count, int)
            or self.sample_count <= 0
        ):
            raise ValueError(f"Invalid ORB feature cache identity: {marker}")
        if config is not None:
            if manifest is None:
                manifest = json.loads(Path(config["data"]["manifest_path"]).read_text())
            if self.identity != cache_identity(config, manifest):
                raise ValueError("ORB features belong to a different dataset or graph configuration")
        self.graph, self.buckets = open_arrays(directory, self.sample_count)

    def window(self, ids):
        ids = np.asarray(ids)
        if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= self.sample_count):
            raise ValueError("Invalid ORB feature sample IDs")
        graph = self.graph[ids].astype(np.int64)
        if np.any(graph[..., 0] == 0):
            raise ValueError("ORB feature cache has an unwritten graph")
        flat = self.buckets[ids].astype(np.int64).reshape((*ids.shape, 2 * len(CAPS), 2))
        return graph[..., 0], graph[..., 1], flat[..., 0], flat[..., 1]
