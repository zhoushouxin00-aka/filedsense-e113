"""Build deterministic full-epoch unpadded NC and C rank layouts from the unified lineage."""

from __future__ import annotations

import argparse
from contextlib import suppress
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from replay import WORLD, build_manifest, config_for_phase, load_handoff, stage_frozen_source
from full_epoch import wave_layout
from t16_t17_layout import UNPADDED_SCHEMA, hash_file, layout_identity


UPDATES_PER_PART = 256


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def local_owners(ids: np.ndarray, slots: list[list[int]]) -> np.ndarray:
    """Validate quota, coverage and canonical within-rank order, encoding uint8 rank per ID."""
    rank_count = len(slots)
    width = len(ids)
    bases, extra = divmod(width, rank_count)
    quotas = [bases + (rank < extra) for rank in range(rank_count)]
    if [len(batch) for batch in slots] != quotas:
        raise ValueError("Planner changed local cardinalities")
    members = np.concatenate([np.asarray(s, dtype=ids.dtype) for s in slots])
    indices = np.argsort(ids)
    inverse = np.argsort(members)
    if not np.array_equal(ids[indices], members[inverse]):
        raise ValueError("Planner changed the global microbatch sample set")
    owners = np.empty(width, dtype=np.uint8)
    owners[indices] = np.repeat(np.arange(rank_count, dtype=np.uint8), quotas)[inverse]
    for rank, slot in enumerate(slots):
        if not np.array_equal(ids[owners == rank], np.asarray(slot, dtype=ids.dtype)):
            raise ValueError("Rank layout must retain original within-rank sample order")
    return owners


def boundaries(sample_count: int, world: int, structures: int, accumulation: int) -> np.ndarray:
    regular, tail = wave_layout(sample_count, world, structures, accumulation)
    ends = np.arange(regular + 1, dtype=np.int64) * (world * structures)
    if tail:
        ends = np.concatenate((ends, ends[-1] + np.cumsum(tail, dtype=np.int64)))
    if ends[-1] != sample_count or (len(ends) - 1) % accumulation:
        raise ValueError("Layout would omit samples or leave an incomplete optimizer update")
    return ends


def init_worker(order, ends, accumulation, feature_cache, planner, directory):
    global _order, _ends, _accumulation, _cache, _planner, _directory
    _order, _ends, _accumulation = order, ends, accumulation
    _cache, _planner, _directory = feature_cache, planner, directory


def part_file(directory: Path, first: int) -> Path:
    return directory / f"part-{first:06d}.npy"


def compute_part(task: tuple[int, int]) -> tuple[int, int]:
    first, last = task
    start = _ends[first * _accumulation]
    stop = _ends[last * _accumulation]
    values = np.empty(int(stop - start), dtype=np.uint8)
    for update in range(first, last):
        waves = range(update * _accumulation, (update + 1) * _accumulation)
        ids = tuple(_order[_ends[wave] : _ends[wave + 1]] for wave in waves)
        slots = _planner.assign(ids, _cache.window)
        for wave, window, batches in zip(waves, ids, slots, strict=True):
            owners = local_owners(window, batches)
            values[_ends[wave] - start : _ends[wave + 1] - start] = owners
    path = part_file(_directory, first)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    return first, last


def checked_part(directory: Path, first: int, count: int, world: int) -> np.ndarray:
    path = part_file(directory, first)
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (count,) or values.dtype != np.uint8 or int(values.max()) >= world:
        raise ValueError(f"Invalid layout checkpoint {path}")
    return values


def prepare(output: Path, identity: dict, calibration: Path, feature_cache, config: dict, workers: int, bindings: dict):
    from orbv3_repro.data.sampler import _seeded_integer
    from unpadded_balance import create_unpadded_planner

    world = identity["world"]
    count = identity["train_samples"]
    accumulation = identity["accumulation"]
    ends = boundaries(count, world, identity["structures"], accumulation)
    updates = (len(ends) - 1) // accumulation
    tasks = [(i, min(updates, i + UPDATES_PER_PART)) for i in range(0, updates, UPDATES_PER_PART)]
    signature = {"layout": identity, **bindings, "optimizer_steps": updates}
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = output / "receipt.json"
        if seal.is_file():
            previous = json.loads(seal.read_text())
            ranks = output / "ranks.npy"
            if previous != {**signature, "ranks_sha256": hash_file(ranks)}:
                raise ValueError(f"Completed layout does not match the inputs at {output}")
            print(f"Reusing sealed {config['model']['architecture']} unpadded layout at {output}", flush=True)
            return
        work = output / ".work"
        work.mkdir(exist_ok=True)
        previous = work / "identity.json"
        if previous.is_file():
            if json.loads(previous.read_text()) != signature:
                raise ValueError(f"Partial layout does not match the inputs at {output}")
        elif any(work.glob("part-*.npy")) or (output / "ranks.npy").exists():
            raise ValueError(f"Existing layout files have no matching identity at {output}")
        atomic_json(previous, signature)

        missing = []
        for first, last in tasks:
            if part_file(work, first).is_file():
                checked_part(work, first, int(ends[last * accumulation] - ends[first * accumulation]), world)
            else:
                missing.append((first, last))
        print(
            f"Planning {updates:,} unpadded {identity['architecture']} updates using {workers} workers, "
            f"{len(missing):,}/{len(tasks):,} parts left",
            flush=True,
        )
        if missing:
            order = np.random.default_rng(_seeded_integer(identity["seed"], 0, 43)).permutation(count).astype(np.int32)
            planner = create_unpadded_planner(calibration, identity["architecture"])
            with mp.get_context("fork").Pool(
                workers, init_worker, (order, ends, accumulation, feature_cache, planner, work),
            ) as pool:
                completed = len(tasks) - len(missing)
                for _ in pool.imap_unordered(compute_part, missing, chunksize=1):
                    completed += 1
                    if completed % 32 == 0 or completed == len(tasks):
                        print(f"Layout parts {completed:,}/{len(tasks):,}", flush=True)

        temporary = work / "ranks.npy"
        ranks = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(count,))
        for first, last in tasks:
            begin, end = int(ends[first * accumulation]), int(ends[last * accumulation])
            ranks[begin:end] = checked_part(work, first, end - begin, world)
        ranks.flush()
        del ranks
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        digest = hash_file(temporary)
        temporary.replace(output / "ranks.npy")
        atomic_json(seal, {**signature, "ranks_sha256": digest})
        for first, _ in tasks:
            part_file(work, first).unlink()
        previous.unlink()
        with suppress(OSError):
            work.rmdir()
        print(f"Sealed {count:,} unpadded owners for {updates:,} updates at {output} (sha256={digest})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("nc", "c", "both"), default="both")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Root layout dir (writes <output>/nc and <output>/c)")
    parser.add_argument("--manifest", type=Path, default=Path("runs/e113-full-t16-t17/runs-formal-orb-t16-guarded/before/data.json"))
    parser.add_argument("--workers", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("--workers exceeds available CPUs or is less than 1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from graph_features import FeatureCache

    handoff = load_handoff()
    source = stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]
    manifest = json.loads(args.manifest.read_text()) if args.manifest and args.manifest.is_file() else build_manifest()
    phases = ("nc", "c") if args.phase == "both" else (args.phase,)

    with TemporaryDirectory(prefix="e113-unpadded-layout-") as directory:
        scratch = Path(directory)
        manifest_path = scratch / "data.json"
        handoff.write_json(manifest_path, manifest)
        code = Path(__file__).resolve().parents[1] / "long-balance" / "plans"
        calibration = args.calibration.resolve()
        bindings = {
            "calibration_sha256": hash_file(calibration),
            "feature_cache_identity_sha256": hash_file(args.features / "identity.json"),
            "planner_sha256": hash_file(code / "unpadded_balance.py"),
            "builder_sha256": hash_file(Path(__file__)),
        }
        shared_features = None
        for phase in phases:
            config = config_for_phase(phase, scratch / phase, manifest_path)
            identity = layout_identity(config, manifest, WORLD)
            identity["schema"] = UNPADDED_SCHEMA
            features = FeatureCache(args.features.resolve(), config, manifest)
            if shared_features is None:
                print("Preloading sealed 100.8M ORB feature arrays sequentially into DRAM...", flush=True)
                features.graph = np.array(features.graph, copy=True)
                features.buckets = np.array(features.buckets, copy=True)
                shared_features = features
            else:
                features.graph = shared_features.graph
                features.buckets = shared_features.buckets
            target_dir = (
                args.output.resolve() / phase
                if args.phase == "both" or args.output.name not in ("nc", "c")
                else args.output.resolve()
            )
            prepare(target_dir, identity, calibration, features, config, args.workers, bindings)


if __name__ == "__main__":
    main()
