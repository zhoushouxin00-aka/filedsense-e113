"""Exclude initialized long-lived trainer objects from CPython cycle scans."""

import atexit
from functools import wraps
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time


def _memory():
    values = {'peak_parent_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    try:
        with Path('/proc/self/smaps_rollup').open() as memory:
            wanted = {'Rss:': 'parent_rss_kib', 'Pss:': 'parent_pss_kib'}
            for line in memory:
                key, _, content = line.partition(' ')
                if key in wanted:
                    values[wanted[key]] = int(content.split()[0])
    except OSError:
        pass
    return values


def install(trainer_module, *, collect=gc.collect):
    if sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12):
        raise ValueError('The GC experiment is scoped to the pinned CPython 3.12 worker')
    trainer = trainer_module.Trainer
    native = trainer.__init__
    owner = os.getpid()
    rank = os.environ.get('RANK', '0')
    state = {}

    @wraps(native)
    def initialize(self, *args, **kwargs):
        native(self, *args, **kwargs)
        if state or os.getpid() != owner:
            return
        # Trainer construction and data setup are complete. Native fit has not
        # yet started its DataLoader workers or built an autograd step graph.
        before = time.monotonic_ns()
        existing = gc.get_freeze_count()
        collections_before = gc.get_stats()
        collected = collect(2)
        gc.freeze()
        state.update(activation_ns=before, setup_ns=time.monotonic_ns() - before,
                     previously_frozen_objects=existing,
                     frozen_objects=gc.get_freeze_count(), startup_collected=collected,
                     generations_before=collections_before, thresholds=gc.get_threshold(),
                     memory_at_activation=_memory())

    @atexit.register
    def report():
        if os.getpid() != owner or not state:
            return
        state.update(generations_after=gc.get_stats(), memory_at_exit=_memory(),
                     objects_before_unfreeze=gc.get_freeze_count())
        if not state['previously_frozen_objects']:
            gc.unfreeze()
        directory = os.environ.get('FIELDSENSE_PROFILE_PATH')
        if directory:
            path = Path(directory) / f'gc-freeze-rank-{rank}.json'
            path.write_text(json.dumps(state, indent=2) + '\n')
        print(f'E113_GC_FREEZE rank={rank} frozen={state["frozen_objects"]} setup_ns={state["setup_ns"]}', flush=True)

    trainer.__init__ = initialize
