"""Zero-sync ring-buffered CUDA-event per-rank pure-compute telemetry for E113 DDP runs.

Measures barrier-free per-rank GPU execution durations (without any cudaStreamSynchronize
stalls during training by retiring events >= 32 steps behind the active step):
  - NC stage: pure `forward_and_loss` GPU ms (100% collective-free) + total step GPU ms.
  - C stage: Wave-1 pure `F + B1 + B2` GPU ms (inside `ddp.no_sync()`, 100% collective-free!)
    + Wave-1 & Wave-2 pure `F + B1` (`forward_and_loss`, 100% collective-free!) + total step GPU ms.
Writes compact binary records `<Qffff` (`step, fwd_total_ms, wave1_nosync_ms, wave2_fwd_ms, step_gpu_ms`)
to `<dir>/rank-compute-{rank}.bin` using a large in-memory buffer (flushed every 500 steps and at exit)
so zero per-step filesystem I/O ever perturbs training wall-clock.
"""

from __future__ import annotations

import atexit
from collections import deque
from functools import wraps
import os
from pathlib import Path
import struct

import torch


RECORD = struct.Struct("<Qffff")
RING_LAG = 32
FLUSH_BYTES = 500 * RECORD.size


def install(trainer_module, output_dir: str | Path) -> None:
    output = Path(output_dir).resolve()
    rank = int(os.environ.get("RANK", "0"))
    out_path = output / f"rank-compute-{rank}.bin"
    buf = bytearray()
    total_records = 0

    pending: deque = deque()
    current_step_events: list | None = None
    owner = os.getpid()

    def _flush_buffer() -> None:
        if not buf:
            return
        output.mkdir(parents=True, exist_ok=True)
        with out_path.open("ab") as handle:
            handle.write(buf)
        buf.clear()

    def _drain(force: bool = False) -> None:
        nonlocal total_records
        while pending and (force or len(pending) > RING_LAG):
            step_idx, ev_step_s, ev_step_e, fwd_pairs, w1_bwd_end = pending[0]
            if not force and not ev_step_e.query():
                break
            if force:
                ev_step_e.synchronize()
            pending.popleft()
            fwd_ms = sum(s.elapsed_time(e) for s, e in fwd_pairs) if fwd_pairs else 0.0
            step_ms = ev_step_s.elapsed_time(ev_step_e)
            if len(fwd_pairs) >= 2 and w1_bwd_end is not None:
                w1_nosync_ms = fwd_pairs[0][0].elapsed_time(w1_bwd_end)
                w2_fwd_ms = fwd_pairs[1][0].elapsed_time(fwd_pairs[1][1])
            else:
                w1_nosync_ms = fwd_ms
                w2_fwd_ms = 0.0
            buf.extend(RECORD.pack(step_idx, fwd_ms, w1_nosync_ms, w2_fwd_ms, step_ms))
            total_records += 1
        if force or len(buf) >= FLUSH_BYTES:
            _flush_buffer()

    @atexit.register
    def _close() -> None:
        if os.getpid() == owner:
            _drain(force=True)
            print(
                f"E113_RANK_COMPUTE_TELEMETRY rank={rank} records={total_records}",
                flush=True,
            )

    trainer_cls = trainer_module.Trainer
    loss_cls = trainer_module.LossModule
    orig_step = trainer_cls._train_step
    orig_loss_fwd = loss_cls.forward
    orig_backward = torch.Tensor.backward

    @wraps(orig_loss_fwd)
    def timed_loss_fwd(self, *args, **kwargs):
        if current_step_events is None:
            return orig_loss_fwd(self, *args, **kwargs)
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        res = orig_loss_fwd(self, *args, **kwargs)
        ev_e.record()
        current_step_events[2].append((ev_s, ev_e))
        return res

    @wraps(orig_backward)
    def timed_backward(self, *args, **kwargs):
        res = orig_backward(self, *args, **kwargs)
        if (
            current_step_events is not None
            and len(current_step_events[2]) == 1
            and current_step_events[3] is None
        ):
            ev_b1 = torch.cuda.Event(enable_timing=True)
            ev_b1.record()
            current_step_events[3] = ev_b1
        return res

    @wraps(orig_step)
    def timed_train_step(self, *args, **kwargs):
        nonlocal current_step_events
        step_idx = self.state.global_step + 1
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        record_box = [step_idx, ev_s, [], None]
        current_step_events = record_box
        succeeded = False
        ev_s.record()
        try:
            out = orig_step(self, *args, **kwargs)
            succeeded = True
        finally:
            ev_e.record()
            current_step_events = None
        if succeeded:
            pending.append((step_idx, ev_s, ev_e, record_box[2], record_box[3]))
            _drain(force=False)
        return out

    loss_cls.forward = timed_loss_fwd
    torch.Tensor.backward = timed_backward
    trainer_cls._train_step = timed_train_step
