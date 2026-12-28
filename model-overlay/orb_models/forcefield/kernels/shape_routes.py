"""Observe training-time tensor layouts and the implementations actually selected."""

import atexit
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock


_audit = None
_site = ContextVar("e113_shape_route_site", default=())
_observed = ContextVar("e113_observed_route", default=None)


def operator_site(index, sequence, operation=None):
    return restore_site((index, sequence, operation))


@contextmanager
def restore_site(site):
    """Re-enter the forward site for a nested operator that records its own dispatch."""
    if site is None or not enabled():
        yield
        return
    token = _site.set(site)
    try:
        yield
    finally:
        _site.reset(token)


@contextmanager
def observe_routes(operators, stage):
    result = []
    token = _observed.set((operators, stage, result))
    try:
        yield result
    finally:
        _observed.reset(token)


def _signature(tensor):
    if tensor is None:
        return None
    layout = str(tensor.layout)
    stride = tuple(tensor.stride()) if layout == "torch.strided" else None
    offset = tensor.storage_offset() if stride is not None else None
    address = tensor.data_ptr() if stride is not None and tensor.device.type == "cuda" else 0
    alignment = min(128, address & -address) if address else None
    return (tuple(tensor.shape), stride, str(tensor.dtype), layout, tensor.requires_grad,
            tensor.device.type, offset, alignment, tensor.is_inference(), tensor.is_conj(), tensor.is_neg())


def _capture_identity():
    layout = os.getenv("E113_FULL_EPOCH_LAYOUT")
    layout_hash = json.loads((Path(layout) / "receipt.json").read_text())["ranks_sha256"] if layout else None
    trials = sorted((key, value) for key, value in os.environ.items()
                    if key.startswith("E113_") and "_TRY_" in key)
    trial_hash = sha256(json.dumps(trials, separators=(",", ":")).encode()).hexdigest()
    return {"layout_sha256": layout_hash, "trial_env_sha256": trial_hash}


class ShapeRoutes:
    def __init__(self, directory, rank, phase, mode, flush_steps, *, compact=False, max_cases=0, source_range=None):
        self.rank, self.phase = rank, phase
        self.flush_steps = flush_steps
        self.max_cases = max_cases
        self.source_first_step = int(os.getenv("E113_PILOT_SOURCE_FIRST_STEP", "1"))
        self.source_range = source_range
        self.step = None
        self.completed_steps = []
        self.counts = Counter()
        self.lock = Lock()
        capture = None
        if compact or max_cases or source_range:
            capture = {"codec": "gzip" if compact else "plain", "max_resident_cases": max_cases,
                       "source_range": source_range, **_capture_identity()}
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{phase}.rank{rank}.jsonl"
        if compact:
            self.file = gzip.open(path.with_suffix(".jsonl.gz"), "xt", compresslevel=1, encoding="utf-8")
        else:
            self.file = path.open("x", encoding="utf-8")
        header = {"type": "header", "schema": 1, "phase": phase, "rank": rank,
                  "mode": mode, "world_size": int(os.getenv("WORLD_SIZE", "1")),
                  "source_first_step": self.source_first_step, "site_labels": "macro_index,sequence,operation"}
        if capture is not None:
            header["capture"] = capture
        self._write(header)
        self.file.flush()

    def _write(self, row):
        self.file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def add(self, operator, stage, route, implementation, tensors, context, site=None):
        with self.lock:
            if self.step is None:
                return
            layout = tuple(map(_signature, tensors))
            if site is None:
                site = _site.get()
            self.counts[operator, stage, route, implementation, layout, tuple(context), site] += 1
            if self.max_cases and len(self.counts) >= self.max_cases:
                self._spill_cases()

    def _spill_cases(self):
        for (operator, stage, route, implementation, tensors, context, site), calls in self.counts.items():
            self._write({"type": "case", "operator": operator, "stage": stage,
                         "route": route, "implementation": implementation,
                         "tensors": tensors, "context": context, "site": site, "calls": calls})
        self.counts.clear()

    def flush(self, *, finished=False, aborted=False):
        with self.lock:
            self._spill_cases()
            self._write({"type": "flush", "completed_steps": self.completed_steps,
                         "finished": finished, "aborted": aborted})
            self.file.flush()
            self.completed_steps.clear()

    def close(self):
        if not self.file.closed:
            self.flush(finished=True)
            self.file.close()


def record(operator, stage, route, implementation, tensors=(), *, context=(), site=None):
    audit = _audit
    if audit is not None:
        if audit.step is not None:
            audit.add(operator, stage, route, implementation, tensors, context, site)
        current = _observed.get()
        if current is not None and stage == current[1] and operator in current[0]:
            current[2].append((route, operator, implementation))


def enabled():
    return _audit is not None and _audit.step is not None


def capture_site(*, phase=None):
    """Save the current forward site for use in an autograd callback."""
    audit = _audit
    if audit is not None and audit.step is not None and (phase is None or audit.phase == phase):
        return _site.get()
    return None


def record_forward_layout(operator, route, implementation, tensors, *, site):
    """Identify the recorded forward layout so its backward rows can be joined."""
    origin = None
    if site is not None:
        signatures = tuple(map(_signature, tensors))
        origin = sha256(json.dumps(signatures, separators=(",", ":")).encode()).hexdigest()
    record(operator, "F", route, implementation, tensors, context=() if origin is None else (origin,), site=site)
    return origin


def _record_gradient(gradient, *, operator, stage, route, implementation, context, site):
    from torch import is_grad_enabled

    if gradient is not None:
        record(operator, stage, route, implementation, (gradient,),
               context=(*context, is_grad_enabled()), site=site)


def observe_gradient(tensor, operator, stage, route, implementation, *, site, context=()):
    """Record a cotangent at an existing tensor edge without returning a replacement."""
    if site is not None and tensor is not None and tensor.requires_grad:
        tensor.register_hook(partial(_record_gradient, operator=operator, stage=stage, route=route,
                                     implementation=implementation, context=context, site=site))


def record_native_adjoint(grad_inputs, grad_outputs, *, operator, implementation, operands, site, context=()):
    """Record an executed native pullback and the second-order edges it creates."""
    from torch import is_grad_enabled

    if not enabled() or not any(gradient is not None for gradient in grad_outputs):
        return
    building_graph = is_grad_enabled()
    record(operator, "B1", "native", implementation, (*grad_outputs, *grad_inputs),
           context=(*context, building_graph), site=site)
    if building_graph:
        for operand, gradient in zip(operands, grad_inputs, strict=True):
            if operand is not None:
                observe_gradient(gradient, operator, "B2", "native", f"{implementation}_entry",
                                 site=site, context=(*context, operand))


def observe_native_adjoint(output, node_name, operator, implementation, operands, *, site, context=()):
    """Attach observation to the named original ATen autograd node."""
    if site is None:
        return
    node = output.grad_fn
    if node is not None and node.name() == node_name:
        node.register_hook(partial(record_native_adjoint, operator=operator, implementation=implementation,
                                   operands=operands, site=site, context=context))


def _source_range():
    value = os.getenv("E113_SHAPE_ROUTE_SOURCE_RANGE")
    if not value:
        return None
    try:
        first, last = map(int, value.split(":"))
        if 1 <= first <= last:
            return first, last
    except ValueError:
        pass
    raise ValueError("E113_SHAPE_ROUTE_SOURCE_RANGE needs an inclusive positive FIRST:LAST range.")


def install(trainer_module, phase, mode):
    """Enable a manifest per rank for the trainer's actual optimizer steps."""
    directory = os.getenv("E113_SHAPE_ROUTE_DIR")
    if not directory:
        return
    global _audit
    if _audit is not None:
        raise RuntimeError("Shape route audit already installed.")
    interval = int(os.getenv("E113_SHAPE_ROUTE_FLUSH_STEPS", "16"))
    if interval < 1:
        raise ValueError("E113_SHAPE_ROUTE_FLUSH_STEPS must be positive.")
    compact = os.getenv("E113_SHAPE_ROUTE_COMPACT") == "1"
    max_cases = int(os.getenv("E113_SHAPE_ROUTE_MAX_CASES", "8192" if compact else "0"))
    if max_cases < 0 or (compact and max_cases == 0):
        raise ValueError("E113_SHAPE_ROUTE_MAX_CASES must be positive in compact mode and nonnegative otherwise.")
    source_range = _source_range()
    audit = _audit = ShapeRoutes(Path(directory), int(os.getenv("RANK", "0")), phase, mode, interval,
                                 compact=compact, max_cases=max_cases, source_range=source_range)
    original = trainer_module.Trainer._train_step
    owner = os.getpid()

    @wraps(original)
    def train_step(self, *args, **kwargs):
        step = self.state.global_step + 1
        source = audit.source_first_step + step - 1
        selected = source_range is None or source_range[0] <= source <= source_range[1]
        audit.step = step if selected else None
        try:
            result = original(self, *args, **kwargs)
        except BaseException:
            audit.step = None
            audit.flush(aborted=True)
            raise
        audit.step = None
        if selected:
            audit.completed_steps.append(step)
            if len(audit.completed_steps) >= audit.flush_steps:
                audit.flush()
        return result

    def close():
        if os.getpid() == owner:
            audit.close()

    trainer_module.Trainer._train_step = train_step
    atexit.register(close)
