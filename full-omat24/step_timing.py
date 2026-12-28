"""Buffered host-wall timing of the frozen optimizer loop and the inputs it consumes."""

from contextlib import contextmanager
import functools
import hashlib
import json
import numbers
import os
from pathlib import Path
import socket
import struct
import time

import numpy as np


FORMAT = "e113-step-wall-v2"
STEP = struct.Struct("<QQQII16sQQd")
COUNT = struct.Struct("<I")


def sample_digest(waves):
    """Hash each ordered microbatch using canonical little-endian int64 IDs."""
    digest = hashlib.blake2b(digest_size=16, person=b"e113-rank-v1")
    samples = 0
    for ids in waves:
        count = len(ids)
        digest.update(COUNT.pack(count))
        digest.update(memoryview(ids).cast("B"))
        samples += count
    return samples, digest.digest()


def global_fingerprint(waves):
    """Return two additive hashes of sample IDs labeled by microbatch ordinal."""
    def mix(ids, seed):
        value = ids.astype(np.uint64, copy=True)
        value += seed
        value ^= value >> 30
        value *= 0xBF58476D1CE4E5B9
        value ^= value >> 27
        value *= 0x94D049BB133111EB
        value ^= value >> 31
        return int(value.sum(dtype=np.uint64))

    mask = (1 << 64) - 1
    salts = (0x243F6A8885A308D3, 0x13198A2E03707344)
    return tuple(
        sum(mix(ids, (salt + wave * 0x9E3779B97F4A7C15) & mask) for wave, ids in enumerate(waves)) & mask
        for salt in salts
    )


def truncate_for_resume(file, index):
    """Discard records at or after the resumed first step, including a torn last record."""
    upper = file.seek(0, os.SEEK_END) // STEP.size
    lower = 0
    while lower < upper:
        middle = (lower + upper) // 2
        file.seek(middle * STEP.size)
        step = STEP.unpack(file.read(STEP.size))[0]
        if step < index:
            lower = middle + 1
        else:
            upper = middle
    file.truncate(lower * STEP.size)


class Recorder:
    def __init__(self, output, rank, source_first_step=None):
        self.output = Path(output)
        self.rank = rank
        self.source_first_step = source_first_step
        self.file = None
        self.current = None
        self.active = False
        nsys_win = os.environ.get("NSYS_CAPTURE_STEPS", "").strip()
        if nsys_win and self.rank == 0:
            a, b = map(int, nsys_win.split(":"))
            self.nsys_window = (a, b)
        else:
            self.nsys_window = None

    def start(self, trainer, index):
        data = trainer.config["data"]
        bundle = trainer.data.manifest
        layout = os.environ.get("E113_FULL_EPOCH_LAYOUT")
        layout_sha256 = None
        if layout:
            layout_sha256 = json.loads((Path(layout) / "receipt.json").read_text())["ranks_sha256"]
        metadata = {
            "format": FORMAT,
            "clock": "monotonic_ns",
            "rank": self.rank,
            "world_size": trainer.distributed.world_size,
            "record_bytes": STEP.size,
            "dataset": bundle["fingerprint"],
            "data_scope": data["dataset_scope"],
            "seed": trainer.runtime.seed,
            "train_samples": bundle["train_sample_count"],
            "layout_sha256": layout_sha256,
            "batch_size": data["max_structures_per_batch"],
            "accumulation": trainer.runtime.gradient_accumulation_steps,
        }
        if self.source_first_step is not None:
            if self.source_first_step < 1 or index != 1:
                raise ValueError("Pilot timing needs a fresh optimizer and a positive source step")
            metadata["source_first_step"] = self.source_first_step
        prefix = self.output / f"steps-rank-{self.rank}"
        sidecar = prefix.with_suffix(".json")
        binary = prefix.with_suffix(".bin")
        segments = []
        if index == 1:
            self.file = binary.open("xb")
        else:
            if sidecar.is_file():
                saved = json.loads(sidecar.read_text())
                if any(saved.get(key) != value for key, value in metadata.items()):
                    raise ValueError("Resumed step timing has a different run identity")
                segments = [row for row in saved["segments"] if row["first_step"] < index]
            elif binary.is_file():
                raise ValueError("Resumed step timing is missing its metadata")
            self.file = binary.open("a+b")
            truncate_for_resume(self.file, index)
        segments.append({
            "first_step": index,
            "hostname": socket.gethostname(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        })
        metadata["segments"] = segments
        temporary = sidecar.with_suffix(f".{os.getpid()}.tmp")
        with temporary.open("x") as out:
            json.dump(metadata, out, sort_keys=True)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(sidecar)

    def inputs(self, batches):
        waves = []
        for batch in batches:
            ids = batch.system_id
            if ids.device.type != "cpu":
                raise RuntimeError("Optimizer input digests require CPU sample IDs")
            waves.append(ids.reshape(-1).numpy().astype("<i8", copy=False))
        samples, digest = sample_digest(waves)
        return samples, len(waves), digest, *global_fingerprint(waves)

    def capture(self, inputs, metrics):
        if self.current is not None:
            raise RuntimeError("Unexpected multiple optimizer updates inside a timing interval")
        loss = metrics["loss"]
        if not isinstance(loss, numbers.Real):
            raise RuntimeError("Step timing expects the existing reduced scalar loss")
        self.current = (*inputs, loss)

    @contextmanager
    def step(self, trainer):
        index = trainer.state.global_step + 1
        if self.file is None:
            self.start(trainer, index)
        self.current = None
        self.active = True
        in_nsys = self.nsys_window is not None and self.nsys_window[0] <= index <= self.nsys_window[1]
        if in_nsys:
            import torch
            if index == self.nsys_window[0]:
                torch.cuda.profiler.start()
            torch.cuda.nvtx.range_push(f"step-{index:06d}")
        started = time.monotonic_ns()
        try:
            yield
        finally:
            ended = time.monotonic_ns()
            if in_nsys:
                import torch
                torch.cuda.nvtx.range_pop()
                if index == self.nsys_window[1]:
                    torch.cuda.profiler.stop()
            self.active = False
            if trainer.state.global_step == index:
                if self.current is None:
                    raise RuntimeError("Completed optimizer update is missing its rank input digest")
                self.file.write(STEP.pack(index, started, ended, *self.current))
                checkpoint_every = trainer.runtime.checkpoint_every_steps
                if index % 64 == 0 or checkpoint_every and index % checkpoint_every == 0:
                    self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()

    def flush_durable(self):
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())


def install(profile, output=None, *, source_first_step=None):
    """Reuse the archived profiler's frozen-loop scope with a small CPU-only sink."""
    from orbv3_repro.training import trainer

    location = Path(output or os.environ["FIELDSENSE_PROFILE_PATH"]).resolve()
    recorder = Recorder(location, int(os.environ["RANK"]), source_first_step)
    profile._step = recorder.step
    profile._patch_fit(trainer)
    if source_first_step is None:
        fit = trainer.Trainer.fit

        @functools.wraps(fit)
        def finish_timing(self, *args, **kwargs):
            state = fit(self, *args, **kwargs)
            recorder.flush_durable()
            # Rank zero publishes completed.json after fit returns.
            self.distributed.barrier()
            return state

        trainer.Trainer.fit = finish_timing

    train_step = trainer.Trainer._train_step

    @functools.wraps(train_step)
    def measured(self, batches, *args, **kwargs):
        inputs = recorder.inputs(batches) if recorder.active else None
        metrics = train_step(self, batches, *args, **kwargs)
        if inputs is not None:
            recorder.capture(inputs, metrics)
        return metrics

    trainer.Trainer._train_step = measured
    return recorder
