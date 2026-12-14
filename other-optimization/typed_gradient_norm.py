"""Compute the existing diagnostic norm in FP64 without explicit gradient copies."""

import torch

import batched_diagnostics as diagnostics
import shared_gradient_norm


def metric_tensors(trainer, entries, *, confidence_indices=None):
    if any(grad.dtype != torch.float32 or grad.device.type != "cuda" for grad, _ in entries):
        return native_metric_tensors(trainer, entries)

    squared_norms = []
    confidence_squared_norms = []
    conf_nonempty_grads = []
    confidence_with_grad = 0
    for index, chunk in enumerate(diagnostics._chunks(entries)):
        gradients = [grad for grad, _ in chunk]
        norms = torch._foreach_norm(gradients, 2, dtype=torch.float64)
        squared = torch.stack(norms).square()
        squared_norms.append(squared.sum())
        members = [i for i, (_, is_confidence) in enumerate(chunk) if is_confidence]
        if members:
            confidence_with_grad += len(members)
            selection = members if confidence_indices is None else confidence_indices[index]
            confidence_squared_norms.append(squared[selection].sum())
            for i in members:
                if gradients[i].numel():
                    conf_nonempty_grads.append(gradients[i])

    zero = torch.zeros((), dtype=torch.float64, device=trainer.distributed.device)
    total = torch.stack(squared_norms).sum().sqrt() if squared_norms else zero
    confidence = torch.stack(confidence_squared_norms).sum().sqrt() if confidence_squared_norms else zero
    if conf_nonempty_grads:
        confidence_max = torch.stack(
            torch._foreach_norm(conf_nonempty_grads, float("inf"), dtype=torch.float64)
        ).max()
    else:
        confidence_max = zero
    return (total, confidence, confidence_max), confidence_with_grad


native_metric_tensors = diagnostics._gradient_metric_tensors


def install():
    diagnostics._gradient_metric_tensors = metric_tensors
    shared_gradient_norm._gradient_metric_tensors = metric_tensors
