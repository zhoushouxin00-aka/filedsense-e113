"""Record CPython collections on the training process's monotonic clock."""

from array import array
import atexit
import gc
import json
import os
from pathlib import Path
from threading import get_ident
import time


_EVENT_FIELDS = ("generation", "start_ns", "end_ns", "start_thread_cpu_ns", "end_thread_cpu_ns",
                 "manual", "collected", "uncollectable")


class GcTrace:
    def __init__(self, directory, rank):
        self.rank = rank
        self.owner = os.getpid()
        self.path = Path(directory) / f"gc-rank-{rank}.jsonl"
        self._events = array("q")
        self._thresholds = gc.get_threshold()
        self._start_ns = None
        self._start_cpu_ns = None
        self._manual_thread = None
        self._started_manually = False
        self._closed = False
        self._callback = self._observe
        gc.callbacks.append(self._callback)
        atexit.register(self.close)

    def _observe(self, phase, info):
        # Workers forked by the data loader inherit gc.callbacks. The trace
        # belongs exclusively to the process that installed it.
        if os.getpid() != self.owner:
            return
        if phase == "start":
            self._start_ns = time.monotonic_ns()
            self._start_cpu_ns = time.thread_time_ns()
            self._started_manually = self._manual_thread == get_ident()
        elif phase == "stop" and self._start_ns is not None:
            stop_ns = time.monotonic_ns()
            stop_cpu_ns = time.thread_time_ns()
            # Avoid producing a retained Python object per collection. There
            # is no formatting, file I/O or logging in the callback.
            self._events.extend((info["generation"], self._start_ns, stop_ns,
                                 self._start_cpu_ns, stop_cpu_ns, self._started_manually,
                                 info["collected"], info["uncollectable"]))
            self._start_ns = None

    def collect(self, generation=2):
        """Run a normal synchronous gc.collect and label its event as manual."""
        previous = self._manual_thread
        self._manual_thread = get_ident()
        try:
            return gc.collect(generation)
        finally:
            self._manual_thread = previous

    def close(self):
        """Remove the callback and atomically publish the owner's trace."""
        if os.getpid() != self.owner or self._closed:
            return
        self._closed = True
        if self._callback in gc.callbacks:
            gc.callbacks.remove(self._callback)
        temp = self.path.with_name(f".{self.path.name}.{self.owner}.tmp")
        with temp.open("x", encoding="utf-8") as handle:
            header = dict(type="metadata", rank=self.rank, pid=self.owner, clock="CLOCK_MONOTONIC",
                          units="ns", initial_gc_thresholds=self._thresholds)
            handle.write(json.dumps(header) + "\n")
            for index in range(0, len(self._events), len(_EVENT_FIELDS)):
                values = self._events[index:index + len(_EVENT_FIELDS)]
                event = dict(zip(_EVENT_FIELDS, values, strict=True))
                event["type"] = "collection"
                event["manual"] = bool(event["manual"])
                handle.write(json.dumps(event) + "\n")
        temp.replace(self.path)
        return self.path


def install(directory=None, rank=None):
    """Attach one trace in a rank, normally using the existing profile directory."""
    if directory is None:
        directory = os.environ["FIELDSENSE_PROFILE_PATH"]
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    return GcTrace(directory, rank)
