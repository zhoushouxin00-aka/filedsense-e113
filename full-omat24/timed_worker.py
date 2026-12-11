"""Launch the commit's train worker with buffered full-epoch step timings."""

import argparse
from contextlib import ExitStack, contextmanager
from functools import wraps
import os
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace

import step_timing


HARNESS = Path(__file__).resolve().parents[1] / "matrix20261202" / "harness"


def pilot_arguments():
    source = os.environ.get("E113_PILOT_SOURCE_FIRST_STEP")
    if source is None:
        return None, None, None
    source = int(source)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stop-after-steps", type=int, required=True)
    parser.add_argument("--resume-from")
    args, _ = parser.parse_known_args()
    with args.config.open("rb") as handle:
        runtime = tomllib.load(handle)["runtime"]
    if (source < 1 or args.stop_after_steps < 1 or args.resume_from or runtime["resume_from"]
            or runtime["max_steps"] or runtime["epochs"] != 1):
        raise ValueError("Late source windows require a fresh, bounded single-epoch pilot")
    return source, args.stop_after_steps, runtime["gradient_accumulation_steps"]


@contextmanager
def offset_pilot_cursor(source, updates, accumulation):
    """Seek once just before the native trainer constructs its training iterator."""
    if min(source, updates, accumulation) < 1:
        raise ValueError("Pilot source step, stop count and accumulation must be positive")
    from orbv3_repro.data.sampler import StreamingShardBatchSampler
    from orbv3_repro.training import trainer

    original = trainer.set_bundle_epoch
    applied = False

    @wraps(original)
    def set_epoch(bundle, epoch):
        nonlocal applied
        sampler = bundle.train_sampler
        if (applied or epoch != 0 or not isinstance(sampler, StreamingShardBatchSampler)
                or sampler.epoch != 0 or not getattr(sampler._iter_from, "_e113_fixed_balance", False)
                or not sampler.shuffle or sampler.sampling_mode != "global_permutation"
                or sampler.balance_policy != "rebalance" or sampler.require_full_batches
                or sampler.logical_world_size or sampler.shard_cursor or sampler.sample_cursor):
            raise ValueError("Expected a fresh full-epoch training sampler for the source seek")
        # The commit's worker has loaded the selected full-epoch balancer by
        # the time fit prepares the first DataLoader iterator.
        from full_epoch import validate_pilot_window, wave_layout

        regular, tail = wave_layout(sampler.sample_count, sampler.world_size, sampler.max_structures, accumulation)
        validate_pilot_window(regular, tail, accumulation, source, updates,
                              include_tail=os.getenv("E113_PILOT_INCLUDE_TAIL") == "1")
        original(bundle, epoch)
        sampler.sample_cursor = (source - 1) * accumulation * sampler.world_size * sampler.max_structures
        applied = True

    trainer.set_bundle_epoch = set_epoch
    try:
        yield
        if not applied:
            raise RuntimeError("Late-window pilot never reached the training sampler")
    finally:
        trainer.set_bundle_epoch = original


def main():
    sys.path.insert(0, str(HARNESS))
    import fieldsense_profile
    import train_worker

    source, updates, accumulation = pilot_arguments()

    def install():
        if source is not None and source > 1:
            scopes.enter_context(offset_pilot_cursor(source, updates, accumulation))
        recorders.append(step_timing.install(fieldsense_profile, source_first_step=source))

    recorders = []
    original_profile = sys.modules["fieldsense_profile"]
    sys.modules["fieldsense_profile"] = SimpleNamespace(install=install)
    os.environ["FIELDSENSE_PROFILE"] = step_timing.FORMAT
    os.environ.pop("FIELDSENSE_PROFILE_DETAIL", None)
    try:
        with ExitStack() as scopes:
            result = train_worker.main()
            if len(recorders) != 1:
                raise RuntimeError("The commit's worker did not install full-epoch step timing")
            return result
    finally:
        for recorder in recorders:
            recorder.close()
        sys.modules["fieldsense_profile"] = original_profile


if __name__ == "__main__":
    raise SystemExit(main())
