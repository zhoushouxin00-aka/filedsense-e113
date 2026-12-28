"""Calculate one deterministic full-epoch T16/T17-derived layout shared by both runs."""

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
from t16_t17_layout import hash_file, layout_identity


UPDATES_PER_PART = 128


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def local_owners(ids, slots):
    """Validate quota, coverage and order while encoding one uint8 rank per ID."""
    rank_count = len(slots)
    width = len(ids)
    bases, extra = divmod(width, rank_count)
    quotas = [bases + (rank < extra) for rank in range(rank_count)]
    if [len(batch) for batch in slots] != quotas:
        raise ValueError("Planner changed local cardinalities")
    members = np.concatenate(slots)
    indices = np.argsort(ids)
    inverse = np.argsort(members)
    if not np.array_equal(ids[indices], members[inverse]):
        raise ValueError("Planner changed the global microbatch sample set")
    owners = np.empty(width, dtype=np.uint8)
    owners[indices] = np.repeat(np.arange(rank_count, dtype=np.uint8), quotas)[inverse]
    for rank, slot in enumerate(slots):
        if not np.array_equal(ids[owners == rank], slot):
            raise ValueError("Rank layout must retain original within-rank sample order")
    return owners


def boundaries(sample_count, world, structures, accumulation):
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


def part_file(directory, first):
    return directory / f"part-{first:06d}.npy"


def compute_part(task):
    first, last = task
    start = _ends[first * _accumulation]
    stop = _ends[last * _accumulation]
    values = np.empty(int(stop - start), dtype=np.uint8)
    for update in range(first, last):
        waves = range(update * _accumulation, (update + 1) * _accumulation)
        ids = tuple(_order[_ends[wave]:_ends[wave + 1]] for wave in waves)
        slots = _planner.assign(ids, _cache.window)
        for wave, window, batches in zip(waves, ids, slots, strict=True):
            owners = local_owners(window, batches)
            # Full windows keep each native adjacent pair intact.
            if len(window) == _ends[1] and np.any(owners[::2] != owners[1::2]):
                raise ValueError(f"Planner split an adjacent sample pair at update {update + 1}")
            values[_ends[wave] - start:_ends[wave + 1] - start] = owners
    path = part_file(_directory, first)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)
    return first, last


def checked_part(directory, first, count, world):
    path = part_file(directory, first)
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (count,) or values.dtype != np.uint8 or int(values.max()) >= world:
        raise ValueError(f"Invalid layout checkpoint {path}")
    return values


def prepare(output, identity, calibration, feature_cache, config, workers, bindings):
    from orbv3_repro.data.sampler import _seeded_integer
    from t16_t17 import Planner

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
            print(f"Reusing sealed {config['model']['architecture']} layout at {output}", flush=True)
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
                checked_part(work, first, ends[last * accumulation] - ends[first * accumulation], world)
            else:
                missing.append((first, last))
        print(f"Planning {updates:,} updates using {workers} workers, {len(missing):,}/{len(tasks):,} parts left", flush=True)
        if missing:
            order = np.random.default_rng(_seeded_integer(identity["seed"], 0, 43)).permutation(count).astype(np.int32)
            planner = Planner(calibration, identity["architecture"])
            with mp.get_context("fork").Pool(
                workers, init_worker, (order, ends, accumulation, feature_cache, planner, work),
            ) as pool:
                completed = len(tasks) - len(missing)
                for _ in pool.imap_unordered(compute_part, missing, chunksize=1):
                    completed += 1
                    if completed % 8 == 0 or completed == len(tasks):
                        print(f"Layout parts {completed:,}/{len(tasks):,}", flush=True)

        temporary = work / "ranks.npy"
        ranks = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(count,))
        for first, last in tasks:
            begin, end = ends[first * accumulation], ends[last * accumulation]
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
        print(f"Sealed {count:,} owners for {updates:,} updates at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("nc", "c"), required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("--workers exceeds available CPUs or is less than 1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from graph_features import FeatureCache

    handoff = load_handoff()
    source = stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]
    manifest = build_manifest()
    with TemporaryDirectory(prefix="e113-full-layout-") as directory:
        scratch = Path(directory)
        manifest_path = scratch / "data.json"
        handoff.write_json(manifest_path, manifest)
        config = config_for_phase(args.phase, scratch / args.phase, manifest_path)
        identity = layout_identity(config, manifest, WORLD)
        features = FeatureCache(args.features.resolve(), config, manifest)
        calibration = args.calibration.resolve()
        code = Path(__file__).resolve().parents[1] / "long-balance" / "plans"
        bindings = {
            "calibration_sha256": hash_file(calibration),
            "feature_cache_identity_sha256": hash_file(args.features / "identity.json"),
            "planner_sha256": hash_file(code / "t16_t17.py"),
            "builder_sha256": hash_file(Path(__file__)),
        }
        prepare(args.output.resolve(), identity, calibration, features, config, args.workers, bindings)


if __name__ == "__main__":
    main()
