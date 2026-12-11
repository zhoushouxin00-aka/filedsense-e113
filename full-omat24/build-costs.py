"""Build the exact epoch-zero ORB feature cache for both full-OMat24 phases."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from manifest import TRAIN_COUNT, build_manifest
from replay import WORLD, config_for_phase, load_handoff, stage_frozen_source
from graph_features import (
    BUCKET_DTYPE, BUCKET_SHAPE, FROZEN_SOURCE_SHA256, GRAPH_DTYPE, GRAPH_SHAPE,
    FeatureCache, cache_identity, open_arrays, structure_features,
)


ARRAYS = (
    ("graph.npy", GRAPH_DTYPE, GRAPH_SHAPE),
    ("buckets.npy", BUCKET_DTYPE, BUCKET_SHAPE),
)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def shard_windows(dataset):
    start = 0
    for shard, count in enumerate(dataset.source.shard_lengths):
        yield shard, start, count
        start += count
    if start != len(dataset):
        raise ValueError("Dataset size differs from the shard lengths")


def prepare_arrays(output, count):
    missing = [(name, dtype, shape) for name, dtype, shape in ARRAYS if not (output / name).exists()]
    need = sum(count * dtype.itemsize * int(np.prod(shape)) + 4096 for _, dtype, shape in missing)
    if shutil.disk_usage(output).free < need:
        raise OSError(f"ORB feature arrays require another {need:,} bytes free in {output}")
    for name, dtype, shape in missing:
        target = output / name
        temporary = target.with_suffix(".tmp")
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=dtype, shape=(count, *shape))
        del array
        temporary.replace(target)
    return tuple(array.offset for array in open_arrays(output, count))


def init_worker(dataset, output, offsets):
    global _dataset, _output, _offsets
    _dataset, _output, _offsets = dataset, output, offsets


def compute_shard(window):
    shard, start, count = window
    slices = []
    for (name, dtype, shape), offset in zip(ARRAYS, _offsets, strict=True):
        stride = dtype.itemsize * int(np.prod(shape))
        slices.append(np.memmap(
            _output / name, dtype=dtype, mode="r+", offset=offset + start * stride,
            shape=(count, *shape),
        ))
    graph, buckets = slices
    try:
        for offset in range(count):
            graph[offset], buckets[offset] = structure_features(_dataset[start + offset])
        graph.flush()
        buckets.flush()
    finally:
        # A worker opens just its current LMDB shard, even on a resumed run.
        _dataset._close_connections()
    write_json(_output / ".work" / f"done-{shard:05d}.json", [start, count])
    return count


def build_cache(output, identity, dataset, workers):
    size = len(dataset)
    if size != identity["sample_count"]:
        raise ValueError("Graph cache identity and dataset size differ")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A graph cache builder is already using {output}") from error
        seal = output / "identity.json"
        if seal.is_file():
            if FeatureCache(output).identity != identity:
                raise ValueError(f"Graph cache settings changed: {output}")
            print(f"Reusing sealed ORB features at {output}", flush=True)
            return

        work = output / ".work"
        work.mkdir(exist_ok=True)
        partial = work / "identity.json"
        if partial.is_file():
            if json.loads(partial.read_text()) != identity:
                raise ValueError(f"Partial graph cache settings changed: {output}")
        elif any((output / name).exists() for name, _, _ in ARRAYS) or any(work.glob("done-*.json")):
            raise ValueError(f"Cache has data but no matching build identity: {output}")
        else:
            write_json(partial, identity)
        offsets = prepare_arrays(output, size)

        pending, completed_paths = [], []
        for shard, first, count in shard_windows(dataset):
            marker = work / f"done-{shard:05d}.json"
            if marker.is_file():
                if json.loads(marker.read_text()) != [first, count]:
                    raise ValueError(f"Resume marker has a different shard range: {marker}")
            else:
                pending.append((shard, first, count))
            completed_paths.append(marker)
        completed_rows = size - sum(count for _, _, count in pending)
        print(f"Resuming at {completed_rows:,}/{size:,} graphs, {len(pending):,} shards pending", flush=True)
        started = monotonic()
        if pending:
            with mp.get_context("fork").Pool(workers, init_worker, (dataset, output, offsets)) as pool:
                for total, count in enumerate(pool.imap_unordered(compute_shard, pending), 1):
                    completed_rows += count
                    if total % 10 == 0 or total == len(pending):
                        print(f"{completed_rows:,}/{size:,} graphs after {monotonic() - started:.1f}s", flush=True)
        if completed_rows != size or not all(path.is_file() for path in completed_paths):
            raise ValueError("Graph cache has unfinished shards")
        graph, _ = open_arrays(output, size)
        if graph[:, 0].min() == 0:
            raise ValueError("Graph cache contains unwritten rows")
        # Readers accept the arrays only after every shard is durable.
        write_json(seal, identity)
        for path in completed_paths:
            path.unlink()
        partial.unlink()
        if not any(work.iterdir()):
            work.rmdir()
        print(f"Sealed ORB features for {size:,} structures in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("--workers must fit the available CPUs")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    handoff = load_handoff()
    if handoff.SOURCE_SHA != FROZEN_SOURCE_SHA256:
        raise ValueError("Unexpected frozen ORB graph source")
    source = stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]
    from orb_models.forcefield.atomic_system import SystemConfig
    from orbv3_repro.config import load_config
    from orbv3_repro.data.ase_data import build_data_bundle

    manifest = build_manifest()
    with TemporaryDirectory(prefix="e113-orb-cost-") as directory:
        scratch = Path(directory)
        manifest_path = scratch / "data.json"
        handoff.write_json(manifest_path, manifest)
        native = config_for_phase("nc", scratch / "nc", manifest_path)
        identity = cache_identity(native, manifest)
        if identity != cache_identity(config_for_phase("c", scratch / "c", manifest_path), manifest):
            raise ValueError("NC and C require different ORB features")
        config_path = scratch / "nc.toml"
        handoff.write_config(config_path, native)
        config = load_config(config_path)
        dataset = build_data_bundle(
            config.data,
            SystemConfig(radius=config.model.radius, max_num_neighbors=config.model.max_num_neighbors),
            seed=config.runtime.seed, rank=0, world_size=WORLD,
            balance_policy=config.distributed.batch_balance_policy,
            task="supervised", denoising_config=config.denoising,
        ).train_dataset
        if len(dataset) != TRAIN_COUNT:
            raise ValueError("ORB feature cache must cover the complete training split")
        dataset.set_epoch(0)
        build_cache(args.output.resolve(), identity, dataset, args.workers)


if __name__ == "__main__":
    main()
