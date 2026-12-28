"""Schedule both native conservative normalizer checks without a blocking gap."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from types import FunctionType

import torch
import torch.distributed as dist


@dataclass
class _Pending:
    low: torch.Tensor
    high: torch.Tensor
    works: tuple

    def delta_tensor(self) -> torch.Tensor:
        for work in self.works:
            work.wait()
        return (self.high - self.low).abs().max()

    def delta(self) -> float:
        return float(self.delta_tensor().item())


@dataclass
class _Window:
    model: torch.nn.Module
    pending: list[_Pending] = field(default_factory=list)
    first_buffers: tuple = ()
    checked_sites: int = 0
    first_buffers_invalid: bool = False


class _RejectGradientStatus:
    """Convert the existing rank-wide native check into a failure on mutation."""

    ReduceOp = dist.ReduceOp

    @staticmethod
    def all_reduce(status, *, op):
        if status.dtype != torch.int32 or status.ndim != 0 or op != dist.ReduceOp.MIN:
            raise RuntimeError("Expected the original scalar gradient status reduction")
        status.zero_()
        return dist.all_reduce(status, op=op)


def install(trainer_module, *, state_vector=None, iter_normalizers=None, buffer_guard=None, batch_readback=False):
    """Install before profiling wraps the frozen native gradient-check method.

    Post microbatch 1 MIN/MAX before its no_sync backward. Post microbatch 2
    MIN/MAX after its synchronized backward. The collective sequence on the
    default process group is preserved, including the later native gradient
    status MIN. Validate both snapshots before updating parameters.
    """
    if state_vector is None or iter_normalizers is None:
        from orbv3_repro.training.normalizer import (
            iter_synchronized_normalizers,
            normalizer_state_vector,
        )
        state_vector = state_vector or normalizer_state_vector
        iter_normalizers = iter_normalizers or iter_synchronized_normalizers

    trainer = trainer_module.Trainer
    native_step = trainer._train_step
    native_metrics = trainer_module._verify_training_metrics
    native_normalizer = trainer_module.normalizer_max_rank_delta
    native_gradients = trainer._verify_gradients
    invalid_gradients = None
    if buffer_guard is None:
        if getattr(native_gradients, "__wrapped__", None) is not None or native_gradients.__globals__["dist"] is not dist:
            raise ValueError("Install C overlap before wrapping the native gradient check")
        invalid_gradients = FunctionType(
            native_gradients.__code__,
            dict(native_gradients.__globals__, dist=_RejectGradientStatus()),
            native_gradients.__name__,
            native_gradients.__defaults__,
            native_gradients.__closure__,
        )
    active = ContextVar("clean_c_overlap_window", default=None)
    pinned_deltas: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
    delta_events: dict[torch.device, torch.cuda.Event] = {}

    def frozen_buffers(model):
        buffers = []
        for normalizer in iter_normalizers(model):
            if normalizer.online:
                raise RuntimeError("Expected frozen synchronized normalizers")
            for value in (normalizer.bn.running_mean, normalizer.bn.running_var, normalizer.bn.num_batches_tracked):
                buffers.append((value, value._version))
        if not buffers:
            raise RuntimeError("Expected synchronized normalizer buffers")
        return tuple(buffers)

    @torch.no_grad()
    def enqueue(model):
        snapshot = state_vector(model)
        low, high = snapshot.clone(), snapshot.clone()
        min_work = dist.all_reduce(low, op=dist.ReduceOp.MIN, async_op=True)
        max_work = dist.all_reduce(high, op=dist.ReduceOp.MAX, async_op=True)
        return _Pending(low, high, (min_work, max_work))

    @wraps(native_step)
    def train_step(self, *args, **kwargs):
        model = self.config["model"]
        if (model["architecture"] != "conservative" or model["normalizer_online"]
                or self.runtime.gradient_accumulation_steps != 2
                or not self.runtime.verify_distributed_invariants
                or not self.distributed.enabled or not dist.is_initialized()):
            raise ValueError("C overlap needs distributed conservative training with two microbatches and frozen normalizers")
        window = _Window(self.model)
        token = active.set(window)
        try:
            result = native_step(self, *args, **kwargs)
            if window.checked_sites != 2 or window.pending:
                raise RuntimeError("Expected to verify both snapshots before updating parameters")
            return result
        finally:
            active.reset(token)

    @wraps(native_metrics)
    def verify_metrics(values, step):
        result = native_metrics(values, step)
        window = active.get()
        if window is not None and window.checked_sites == 0 and not window.pending:
            window.first_buffers = frozen_buffers(window.model)
            window.pending.append(enqueue(window.model))
        return result

    @wraps(native_normalizer)
    def normalizer_site(model):
        window = active.get()
        if window is None:
            return native_normalizer(model)
        if window.model is not model or len(window.pending) != 1 or window.checked_sites not in (0, 1):
            raise RuntimeError("Unexpected C normalizer check site")
        if window.checked_sites == 0:
            current = frozen_buffers(model)
            window.first_buffers_invalid = len(current) != len(window.first_buffers) or any(
                before is not after or before_version != after_version
                for (before, before_version), (after, after_version) in zip(window.first_buffers, current)
            )
        else:
            window.pending.append(enqueue(model))
        window.checked_sites += 1
        # The actual agreement result is consumed before the optimizer.
        return 0.0

    @wraps(native_gradients)
    def verify_gradients(self):
        window = active.get()
        if window is None:
            return native_gradients(self)
        if window.checked_sites != 2 or len(window.pending) != 2:
            raise RuntimeError("Expected both C normalizer snapshots")
        if window.first_buffers_invalid:
            if buffer_guard is not None:
                guard_token = buffer_guard.set(False)
                try:
                    native_gradients(self)
                finally:
                    buffer_guard.reset(guard_token)
                raise AssertionError("Gradient diagnostics accepted a failed local check")
            try:
                invalid_gradients(self)
            except FloatingPointError as error:
                raise RuntimeError("A frozen normalizer buffer changed during the first backward") from error
            raise AssertionError("The native gradient status accepted a failed local check")
        # Keep the original finite scan and use its existing scalar MIN.
        # The in-flight normalizer reductions can run during the scan.
        native_gradients(self)
        if batch_readback:
            stacked = torch.stack([check.delta_tensor() for check in window.pending])
            dev = stacked.device
            buf_key = (dev, stacked.dtype)
            host_deltas = pinned_deltas.get(buf_key)
            if host_deltas is None or host_deltas.numel() < stacked.numel():
                host_deltas = torch.empty(max(stacked.numel(), 4), dtype=stacked.dtype, device="cpu", pin_memory=True)
                pinned_deltas[buf_key] = host_deltas
            view = host_deltas[: stacked.numel()]
            view.copy_(stacked, non_blocking=True)
            ev = delta_events.get(dev)
            if ev is None:
                ev = torch.cuda.Event()
                delta_events[dev] = ev
            ev.record(torch.cuda.current_stream(dev))
            ev.synchronize()
            deltas = view.tolist()
        else:
            deltas = [check.delta() for check in window.pending]
        window.pending.clear()
        if any(delta != 0.0 for delta in deltas):
            raise RuntimeError(f"normalizer buffers differ across ranks by {max(deltas)}")

    trainer._train_step = train_step
    trainer._verify_gradients = verify_gradients
    trainer_module._verify_training_metrics = verify_metrics
    trainer_module.normalizer_max_rank_delta = normalizer_site
