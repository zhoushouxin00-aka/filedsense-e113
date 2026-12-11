"""Certify an identity gradient clip from E113's existing FP64 readback."""

from __future__ import annotations

import atexit
import ast
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import inspect
from math import exp, sqrt
import os
from textwrap import dedent

import torch

from reuse_unclipped_norm import CLIP_IMPL, COUNTS, IMPL, RewritePostClip, batch_count, install as rewrite_clip


_TORCH_COMMIT = "70d99e998b4955e0049d13a98d77ae1b14db1f45"
_MAX_TENSOR_ELEMENTS = 2**22
_MAX_TENSORS = 2**16
_ORB_TO_AST = "3d96efe83fe46381b65b90d38dc5299984a9f1368030885ee4cd969009ac762c"
_COUNT_FIELDS = ("n_node", "n_edge")
_CPU = torch.device("cpu")


def _diagnostic_ceiling(max_elements, num_tensors):
    """Return a FP64 norm ceiling sufficient for native FP32 clip to be identity."""
    # For the guarded shapes let S be the exact sum of FP32 gradient squares.
    # The typed FP64 diagnostic sums squares of per-gradient L2 norms in
    # chunks, then sums the chunk totals and takes a square root. Each path
    # has at most n + 2m + 32 rounded operations in squared space, for maximum
    # tensor size n and m tensors. Nonzero FP32 squares are normal in FP64.
    # Thus total**2 >= (1 - 2**-52)**(n + 2m + 32) * S > .999999998 * S.
    #
    # Native clip uses FP32 per-gradient L2, then one FP32 L2 of their stack.
    # Both stages sum nonnegative squares. Even with serial additions, and
    # rounding at both square roots, the upper relative error in squared
    # space is less than exp((n + m + 32) * 2**-23) < 2. Zero padding adds
    # no upward error. FP32 subnormal rounding contributes less than 2**-80
    # in total even at the maximum size. It follows that native_norm**2 is
    # at most this upper factor times (total**2 / .999999998 + 2**-80).
    # Leave .05 absolute margin for the division, clamp and host formula.
    upper = exp((max_elements + num_tensors + 32) * 2**-23)
    return sqrt((0.95**2 / upper - 2**-80) * 0.999999998)


def certifies_identity(total, ceiling):
    # At native norm < .95, 1 / (norm + 1e-6) is strictly above 1, so
    # clamping produces exactly +1. Native CUDA mul preserves finite FP32
    # bits, including signed zeros and subnormals (check_unclipped_norm.py).
    return type(total) is float and 0.0 <= total <= ceiling


def _entry_ceiling(entries):
    # shared_gradient_norm already checks Tensor type, strided FP32, and
    # exact rank-local device for each entry before invoking this hook.
    if not 0 < len(entries) <= _MAX_TENSORS:
        return None
    max_elements = 0
    for grad, _ in entries:
        elements = grad.numel()
        if elements > _MAX_TENSOR_ELEMENTS or not grad.is_contiguous() or grad.is_neg():
            return None
        max_elements = max(max_elements, elements)
    return _diagnostic_ceiling(max_elements, len(entries))


@dataclass
class _Step:
    trainer: object
    ceiling: float | None = None
    total: float | None = None


class _Certificate:
    def __init__(self):
        self.active = ContextVar("e113_bounded_clip", default=None)
        self.checked = 0
        self.certified = 0
        self.fallback = 0

    def enqueue(self, trainer, entries):
        # The shared checker already has the tensor list. Returning None
        # leaves its status/NCCL/FP64 pass and packed host readback unchanged.
        step = self.active.get()
        if step is not None and step.trainer is trainer:
            step.ceiling = _entry_ceiling(entries)
        return None

    def observe_metrics(self, trainer, values):
        step = self.active.get()
        if step is not None and step.trainer is trainer and step.ceiling is not None and step.total is None:
            step.total = values["gradient_norm"]
        return values

    def clip(self, trainer):
        step = self.active.get()
        if step is not None and step.trainer is trainer and step.total is not None:
            self.checked += 1
            if certifies_identity(step.total, step.ceiling):
                self.certified += 1
                return True
        self.fallback += 1
        torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), trainer.runtime.gradient_clip_norm)
        return False

    def report(self):
        print(f"E113_BOUNDED_CLIP rank={os.getenv('RANK', '?')} checked={self.checked} "
              f"certified={self.certified} fallback={self.fallback}", flush=True)


def _post_clip(trainer, metrics, certified):
    if certified:
        return metrics["gradient_norm_before_clip"]
    return trainer._gradient_metrics()["gradient_norm"]


def _eligible_step(trainer, *, architectures, record_gradient_percent, record_optimizer_attribution):
    runtime = trainer.runtime
    model = trainer.config.get("model", {})
    return (
        trainer._strict_fp32_first_step_checked
        and trainer.distributed.device.type == "cuda"
        and model.get("architecture") in architectures
        and model.get("loss_recipe") == "pet_efs_v1"
        and runtime.verify_distributed_invariants
        and runtime.amp_dtype == "none"
        and runtime.gradient_clip_norm == 1.0
        and not trainer.scaler.is_enabled()
        and not record_gradient_percent
        and not record_optimizer_attribution
    )


def _eligible_batch_counts(trainer, architectures):
    model = trainer.config.get("model", {})
    return (
        trainer._strict_fp32_first_step_checked
        and trainer.distributed.device.type == "cuda"
        and model.get("architecture") in architectures
        and model.get("loss_recipe") == "pet_efs_v1"
        and trainer.runtime.pet_physical_merge_factor == 1
        and not trainer.config.get("denoising", {}).get("enabled")
    )


def _count_versions(graph, device):
    counts = (graph.n_node, graph.n_edge)
    if all(type(value) is torch.Tensor and value.device == device and value.ndim == 1
           and value.layout == torch.strided and value.dtype in (torch.int64, torch.int32)
           and not value.is_inference()
           for value in counts):
        return tuple(value._version for value in counts)
    return None


class _HostBatchCounts:
    def __init__(self):
        from orb_models.forcefield.base import AtomGraphs

        self.graph_type = AtomGraphs
        self.transfer = AtomGraphs.to
        source = ast.parse(dedent(inspect.getsource(self.transfer.__code__))).body[0]
        if ast.get_docstring(source, clean=False) is not None:
            del source.body[0]
        # The frozen transfer uses Tensor.to(device=...) for integer counts.
        if hashlib.sha256(ast.dump(source).encode()).hexdigest() != _ORB_TO_AST:
            raise ValueError("Host batch counts require the audited ORB AtomGraphs.to source")
        self.active = ContextVar("e113_host_batch_counts", default=None)
        self.counters = {f"{field}_{kind}": 0 for kind in ("hits", "fallbacks") for field in _COUNT_FIELDS}
        self.pid = os.getpid()

    def install(self):
        @wraps(self.transfer)
        def transfer(source, *args, **kwargs):
            active = self.active.get()
            if active is None or type(source) is not self.graph_type:
                return self.transfer(source, *args, **kwargs)
            versions = _count_versions(source, _CPU)
            prepared = self.transfer(source, *args, **kwargs)
            if versions is not None and type(prepared) is self.graph_type:
                trainer, witnessed = active
                device_versions = _count_versions(prepared, trainer.distributed.device)
                if device_versions is not None:
                    witnessed[id(prepared)] = (source, prepared, versions, device_versions)
            return prepared

        self.graph_type.to = transfer
        atexit.register(self.report)

    def count(self, trainer, raw_batches, prepared_batches, field):
        active = self.active.get()
        safe = (active is not None and active[0] is trainer and type(raw_batches) in (list, tuple)
                and len(raw_batches) == len(prepared_batches) and bool(prepared_batches)
                and not trainer.config.get("denoising", {}).get("enabled"))
        if safe:
            index = _COUNT_FIELDS.index(field)
            for raw, prepared in zip(raw_batches, prepared_batches, strict=True):
                proof = active[1].get(id(prepared))
                if (proof is None or proof[0] is not raw or proof[1] is not prepared
                        or getattr(raw, field)._version != proof[2][index]
                        or getattr(prepared, field)._version != proof[3][index]):
                    safe = False
                    break
        # A witnessed, unchanged transfer gives the field the same shape and
        # integer dtype. Reuse the native-equivalent CPU sum or force the helper's
        # original prepared graph reduction when any proof is missing.
        value = batch_count(trainer, raw_batches if safe else None, prepared_batches, field)
        self.counters[f"{field}_{'hits' if safe else 'fallbacks'}"] += 1
        return value

    def report(self):
        if os.getpid() == self.pid:
            counts = " ".join(f"{key}={value}" for key, value in self.counters.items())
            print(f"E113_HOST_BATCH_COUNTS rank={os.getenv('RANK', '?')} {counts}", flush=True)


def _rewrite_with_metric_sync(trainer_module, clip, host_counter):
    """Retain the two active C metric rewrites when replacing clip and norm."""
    from metric_sync import BUCKET_IMPL, REDUCE_IMPL, RewriteMetricCalls

    original = inspect.unwrap(trainer_module.Trainer._train_step)
    namespace = original.__globals__
    if (original.__closure__ or IMPL in namespace or CLIP_IMPL in namespace or COUNTS in namespace
            or not {REDUCE_IMPL, BUCKET_IMPL} <= set(original.__code__.co_names)):
        raise ValueError("The C certificate expects the existing metric-sync rewrite")
    lines, first = inspect.getsourcelines(original)
    tree = ast.parse(dedent("".join(lines)))
    metrics = RewriteMetricCalls()
    metrics.visit(tree)
    if (metrics.reductions, metrics.bucket_gathers) != (1, 1):
        raise ValueError("The C metric sites differ from the audited source")

    def compile_step():
        compiled = {}
        exec(compile(tree, original.__code__.co_filename, "exec"), namespace, compiled)
        return compiled[original.__name__]

    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    if compile_step().__code__ != original.__code__:
        raise ValueError("The C training function has additional source rewrites")
    transform = RewritePostClip(host_counts=host_counter is not None, custom_clip=True)
    transform.visit(tree)
    if (transform.clips, transform.norms, transform.counts) != (1, 1, 2 if host_counter else 0):
        raise ValueError("The C clip and batch count sites differ from the audited source")
    ast.fix_missing_locations(tree)
    replacement = compile_step()
    if replacement.__code__.co_freevars or inspect.signature(replacement) != inspect.signature(original):
        raise ValueError("The C trainer signature changed during the combined rewrite")
    namespace[CLIP_IMPL] = clip
    namespace[IMPL] = _post_clip
    if host_counter is not None:
        namespace[COUNTS] = host_counter.count
    original.__code__ = replacement.__code__


def install(trainer_module, *, conservative=False, host_counts=False, with_metric_sync=None):
    """Install after shared diagnostics and typed_gradient_norm, before profiling."""
    import shared_gradient_norm
    import typed_gradient_norm

    if (os.getenv("E113_SHARED_GRADIENT_NORM") != "1"
            or shared_gradient_norm.clip_probe is not None
            or shared_gradient_norm._gradient_metric_tensors is not typed_gradient_norm.metric_tensors):
        raise ValueError("The bounded clip requires the unmodified typed shared diagnostic")
    if torch.version.git_version != _TORCH_COMMIT or torch.version.cuda != "12.8":
        raise ValueError("The bounded clip requires the audited PyTorch 2.11 CUDA 12.8 build")

    if with_metric_sync is None:
        with_metric_sync = conservative
    certificate = _Certificate()
    host_counter = _HostBatchCounts() if host_counts else None
    if with_metric_sync:
        _rewrite_with_metric_sync(trainer_module, certificate.clip, host_counter)
    else:
        rewrite_clip(trainer_module, host_counts=host_counts, clip=certificate.clip, post_clip=_post_clip)
        if host_counter is not None:
            inspect.unwrap(trainer_module.Trainer._train_step).__globals__[COUNTS] = host_counter.count
    architectures = ("conservative",) if conservative else ("direct",)
    trainer = trainer_module.Trainer
    original_step = trainer._train_step
    original_metrics = trainer._gradient_metrics

    @wraps(original_metrics)
    def gradient_metrics(self):
        return certificate.observe_metrics(self, original_metrics(self))

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        step = None
        if _eligible_step(self, architectures=architectures,
                         record_gradient_percent=kwargs.get("record_gradient_percent", False),
                         record_optimizer_attribution=kwargs.get("record_optimizer_attribution", False)):
            step = _Step(self)
        token = certificate.active.set(step)
        counts_token = None
        try:
            if host_counter is not None:
                scope = (self, {}) if _eligible_batch_counts(self, architectures) else None
                counts_token = host_counter.active.set(scope)
            return original_step(self, *args, **kwargs)
        finally:
            if counts_token is not None:
                host_counter.active.reset(counts_token)
            certificate.active.reset(token)

    trainer._gradient_metrics = gradient_metrics
    trainer._train_step = train_step
    shared_gradient_norm.clip_probe = certificate
    if host_counter is not None:
        host_counter.install()
    atexit.register(certificate.report)
    return certificate
