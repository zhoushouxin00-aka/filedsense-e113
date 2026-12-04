"""Opt-in, exact host readback for real scalar training metrics."""

from collections import defaultdict
from contextvars import ContextVar
from functools import wraps

import torch


_STANDARD_REAL_DTYPES = frozenset((
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
))


def _read_scalars(values, is_private, *, device_type="cuda"):
    groups = defaultdict(list)
    for name, value in values.items():
        if (not is_private(name) and type(value) is torch.Tensor
                and value.device.type == device_type and value.ndim == 0
                and value.layout == torch.strided and value.dtype in _STANDARD_REAL_DTYPES):
            groups[value.device, value.dtype].append((name, value.detach()))
    if not groups:
        return values

    converted = dict(values)
    for items in groups.values():
        host_values = torch.stack([value for _, value in items]).tolist()
        for (name, _), scalar in zip(items, host_values, strict=True):
            converted[name] = scalar
    return converted


def install(trainer_module):
    """Keep the original validator and accumulator, changing only scalar readback."""
    if getattr(trainer_module, "_e113_batched_metric_readback", False):
        raise RuntimeError("Batched scalar metric readback is already installed")
    trainer = trainer_module.Trainer
    accumulator = trainer_module._MetricAccumulator
    train_step = trainer._train_step
    verify = trainer_module._verify_training_metrics
    update = accumulator.update
    is_private = trainer_module.is_private_metric_metadata
    pending_readback = ContextVar("e113_pending_metric_readback", default=None)

    @wraps(train_step)
    def scoped_train_step(self, *args, **kwargs):
        token = pending_readback.set([None])
        try:
            return train_step(self, *args, **kwargs)
        finally:
            pending_readback.reset(token)

    @wraps(verify)
    def verify_after_readback(values, step):
        cache = pending_readback.get()
        if cache is None:
            return verify(values, step)
        converted = _read_scalars(values, is_private)
        result = verify(converted, step)
        # In the frozen trainer the same mapping is used by the next accumulator
        # update, with no mutation between them. If legacy scaling constructs a
        # different mapping, update reads that mapping independently instead.
        cache[0] = (values, converted)
        return result

    @wraps(update)
    def update_after_readback(self, values, *args, **kwargs):
        cache = pending_readback.get()
        if cache is None:
            return update(self, values, *args, **kwargs)
        cached = cache[0]
        cache[0] = None
        converted = cached[1] if cached is not None and cached[0] is values else _read_scalars(values, is_private)
        return update(self, converted, *args, **kwargs)

    trainer._train_step = scoped_train_step
    trainer_module._verify_training_metrics = verify_after_readback
    accumulator.update = update_after_readback
    trainer_module._e113_batched_metric_readback = True
