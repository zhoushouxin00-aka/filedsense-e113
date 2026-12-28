"""Record the maximum CUDA allocator use of each measured training rank."""

import atexit
from functools import wraps
import json
import os
from pathlib import Path

import torch


def install(trainer_module, selected):
    first, last = map(int, selected.split(":"))
    if first < 1 or first > last:
        raise ValueError("Set FIELDSENSE_E113_PEAK_WINDOW to an inclusive FIRST:LAST")
    path = Path(os.environ["FIELDSENSE_PROFILE_PATH"]) / f"peak-memory-rank-{os.environ['RANK']}.jsonl"
    original = trainer_module.Trainer._train_step
    buffered_rows = []
    owner = os.getpid()

    def _flush():
        if os.getpid() == owner and buffered_rows:
            with path.open("a") as stream:
                stream.write("".join(buffered_rows))
            buffered_rows.clear()

    atexit.register(_flush)

    @wraps(original)
    def train_step(self, *args, **kwargs):
        step = self.state.global_step + 1
        if not first <= step <= last:
            return original(self, *args, **kwargs)
        device = self.distributed.device
        torch.cuda.reset_peak_memory_stats(device)
        result = original(self, *args, **kwargs)
        row = dict(step=step, allocated_bytes=torch.cuda.max_memory_allocated(device),
                   reserved_bytes=torch.cuda.max_memory_reserved(device))
        buffered_rows.append(json.dumps(row, separators=(",", ":")) + "\n")
        if step == last:
            _flush()
        return result

    trainer_module.Trainer._train_step = train_step
