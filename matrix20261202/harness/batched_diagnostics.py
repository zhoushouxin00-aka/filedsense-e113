"""Opt-in batching for E113's finite checks and FP64 gradient telemetry."""

from contextvars import ContextVar
from functools import wraps

import torch
import torch.distributed as dist


# Bound temporary double storage to 128 MiB, unless one parameter is larger.
_FP64_CHUNK_ELEMENTS = 16 * 1024 * 1024

frozen_buffer_guard = ContextVar("e113_frozen_buffer_guard", default=True)


def _verify_gradients(self):
    gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
    if gradients:
        flags = torch.stack([torch.isfinite(grad).all() for grad in gradients])
        status = flags.all().to(device=self.distributed.device, dtype=torch.int32)
    else:
        status = torch.ones((), device=self.distributed.device, dtype=torch.int32)

    if not frozen_buffer_guard.get():
        status.fill_(-1)
    if self.distributed.enabled:
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
    value = status.item()
    if value < 0:
        raise RuntimeError("A frozen normalizer buffer changed during backward")
    if value == 0:
        raise FloatingPointError(f"non-finite gradient at step {self.state.global_step}")


def _chunks(entries):
    chunk = []
    elements = 0
    for grad, is_confidence in entries:
        if chunk and elements + grad.numel() > _FP64_CHUNK_ELEMENTS:
            yield chunk
            chunk = []
            elements = 0
        chunk.append((grad, is_confidence))
        elements += grad.numel()
    if chunk:
        yield chunk


def _gradient_entries(self):
    entries = []
    confidence_without_grad = 0
    for name, parameter in self.model.named_parameters():
        is_confidence = "heads.confidence." in name
        if parameter.grad is not None:
            entries.append((parameter.grad.detach(), is_confidence))
        elif is_confidence and parameter.requires_grad:
            confidence_without_grad += 1
    return entries, confidence_without_grad


def _gradient_metric_tensors(self, entries):
    squared_norms = []
    confidence_squared_norms = []
    confidence_maxima = []
    confidence_with_grad = 0
    for chunk in _chunks(entries):
        grads64 = [grad.to(torch.float64) for grad, _ in chunk]
        norms = torch._foreach_norm(grads64, 2)
        squared = torch.stack(norms).square()
        squared_norms.append(squared.sum())

        members = [i for i, (_, is_confidence) in enumerate(chunk) if is_confidence]
        if members:
            confidence_with_grad += len(members)
            confidence_squared_norms.append(squared[members].sum())
            confidence_maxima.extend(grads64[i].abs().max() for i in members if grads64[i].numel())
        del grads64

    zero = torch.zeros((), dtype=torch.float64, device=self.distributed.device)
    total = torch.stack(squared_norms).sum().sqrt() if squared_norms else zero
    confidence = torch.stack(confidence_squared_norms).sum().sqrt() if confidence_squared_norms else zero
    confidence_max = torch.stack(confidence_maxima).max() if confidence_maxima else zero
    return (total, confidence, confidence_max), confidence_with_grad


def _gradient_metric_values(norm, confidence_norm, confidence_max_abs, confidence_with_grad, confidence_without_grad):
    return {
        "gradient_norm": norm,
        "confidence_gradient_norm": confidence_norm,
        "confidence_gradient_max_abs": confidence_max_abs,
        "confidence_parameters_with_grad": float(confidence_with_grad),
        "confidence_parameters_without_grad": float(confidence_without_grad),
    }


def _gradient_metrics(self):
    entries, confidence_without_grad = _gradient_entries(self)
    tensors, confidence_with_grad = _gradient_metric_tensors(self, entries)
    return _gradient_metric_values(
        *torch.stack(tensors).tolist(), confidence_with_grad, confidence_without_grad
    )


def install(trainer_module):
    """Install before profiling and any wrappers around the two methods."""
    trainer = trainer_module.Trainer
    trainer._verify_gradients = wraps(trainer._verify_gradients)(_verify_gradients)
    trainer._gradient_metrics = wraps(trainer._gradient_metrics)(_gradient_metrics)
