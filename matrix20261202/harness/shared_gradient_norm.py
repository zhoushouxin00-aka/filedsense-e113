"""Share one FP64 norm pass between the FP32 gradient check and telemetry."""

from contextvars import ContextVar
from functools import wraps
import os

import torch
import torch.distributed as dist

from batched_diagnostics import _gradient_entries, _gradient_metric_tensors, _gradient_metric_values


clip_probe = None
_PINNED_READBACK: dict[torch.device, tuple[torch.Tensor, torch.cuda.Event]] = {}


def install(trainer_module, *, frozen_buffer_guard=None) -> None:
    """Install after batched diagnostics and before profiling or async checks."""
    trainer = trainer_module.Trainer
    original_step = trainer._train_step
    original_verify = trainer._verify_gradients
    original_metrics = trainer._gradient_metrics
    pending = ContextVar("e113_fp32_gradients", default=None)

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        cache = []
        token = pending.set(cache)
        try:
            return original_step(self, *args, **kwargs)
        finally:
            pending.reset(token)

    @wraps(original_verify)
    def verify_gradients(self):
        cache = pending.get()
        if cache is None or self.distributed.device.type not in ("cpu", "cuda"):
            return original_verify(self)
        entries, confidence_without_grad = _gradient_entries(self)
        if any(
            grad.dtype != torch.float32 or grad.layout != torch.strided
            or type(grad) is not torch.Tensor or grad.device != self.distributed.device
            for grad, _ in entries
        ):
            return original_verify(self)

        tensors, confidence_with_grad = _gradient_metric_tensors(self, entries)
        # A finite FP32 tensor cannot overflow the FP64 sum of squares.
        # NaN or infinity in any element makes the L2 norm non-finite.
        status = torch.isfinite(tensors[0]).to(dtype=torch.int32)
        if frozen_buffer_guard is not None and not frozen_buffer_guard.get():
            status.fill_(-1)
        if self.distributed.enabled:
            dist.all_reduce(status, op=dist.ReduceOp.MIN)
        clip_total = None if clip_probe is None else clip_probe.enqueue(self, entries)
        clip_values = () if clip_total is None else (clip_total.to(torch.float64),)
        stacked = torch.stack((status.to(torch.float64), *tensors, *clip_values))
        if (
            self.distributed.device.type == "cuda"
            and os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower() == "tier1"
        ):
            dev = self.distributed.device
            rb = _PINNED_READBACK.get(dev)
            if rb is None or rb[0].numel() < stacked.numel():
                rb = (
                    torch.empty(max(stacked.numel(), 8), dtype=torch.float64, device="cpu", pin_memory=True),
                    torch.cuda.Event(),
                )
                _PINNED_READBACK[dev] = rb
            pin_buf, pin_ev = rb
            pin_view = pin_buf[: stacked.numel()]
            pin_view.copy_(stacked, non_blocking=True)
            pin_ev.record(torch.cuda.current_stream(dev))
            pin_ev.synchronize()
            global_status, *values = pin_view.tolist()
        else:
            global_status, *values = stacked.tolist()
        if global_status < 0:
            raise RuntimeError("A frozen normalizer buffer changed during backward")
        if global_status == 0:
            raise FloatingPointError(f"non-finite gradient at step {self.state.global_step}")
        if clip_total is not None:
            clip_probe.record(self, clip_total, values.pop())
        cache[:] = [(self, _gradient_metric_values(
            *values, confidence_with_grad, confidence_without_grad
        ))]

    @wraps(original_metrics)
    def gradient_metrics(self):
        cache = pending.get()
        # The frozen trainer reads the pre-clip metrics immediately after
        # verification. Its post-clip call always recomputes from gradients.
        if cache and cache[-1][0] is self:
            return cache.pop()[1]
        return original_metrics(self)

    trainer._train_step = train_step
    trainer._verify_gradients = verify_gradients
    trainer._gradient_metrics = gradient_metrics
