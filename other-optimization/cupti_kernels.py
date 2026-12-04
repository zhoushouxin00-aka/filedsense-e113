"""Load a kernel-only CUPTI collector aligned to rank telemetry's monotonic clock."""

import ctypes
from importlib.util import find_spec
import json
import os
from pathlib import Path


def _check(status, action):
    if status:
        raise RuntimeError(f'{action} failed with {status}')


class KernelTrace:
    def __init__(self):
        # Use the same CUDA 12 CUPTI distribution as the pinned Torch runtime.
        package = find_spec('nvidia.cuda_cupti')
        if package and package.submodule_search_locations:
            directory = Path(next(iter(package.submodule_search_locations)))
            ctypes.CDLL(str(directory / 'lib' / 'libcupti.so.12'), mode=ctypes.RTLD_GLOBAL)
        self.library = ctypes.CDLL(str(Path(__file__).with_name('libe113_cupti_kernels.so')))
        self.library.e113_kernel_trace_start.argtypes = []
        self.library.e113_kernel_trace_start.restype = ctypes.c_int
        self.library.e113_kernel_trace_stop.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64)]
        self.library.e113_kernel_trace_stop.restype = ctypes.c_int

    def start(self):
        _check(self.library.e113_kernel_trace_start(), 'start CUPTI kernel tracing')

    def stop(self, directory):
        path = directory / 'rank0.kernels.bin'
        counters = (ctypes.c_uint64 * 3)()
        _check(self.library.e113_kernel_trace_stop(os.fsencode(path), counters), 'flush CUPTI kernel tracing')
        count, dropped, invalid = counters
        if not count or dropped or invalid or path.stat().st_size != 24 * count:
            raise RuntimeError(f'Incomplete CUPTI kernel trace: count={count}, dropped={dropped}, invalid={invalid}')
        metadata = dict(records=count, dropped=dropped, invalid=invalid, clock='CLOCK_MONOTONIC',
                        format='uint64 triples: start ns, end ns, NCCL flag')
        (directory / 'rank0.kernels.json').write_text(json.dumps(metadata, indent=2) + '\n')
