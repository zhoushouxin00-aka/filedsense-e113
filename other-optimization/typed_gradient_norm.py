"""Compute the existing diagnostic norm in FP64 without explicit gradient copies."""

import os
import torch

import batched_diagnostics as diagnostics
import shared_gradient_norm


_CONF_IDX_CACHE: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}


def metric_tensors(trainer, entries, *, confidence_indices=None):
    if any(grad.dtype != torch.float32 or grad.device.type != "cuda" for grad, _ in entries):
        return native_metric_tensors(trainer, entries)

    if os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower() == "tier1":
        dev = trainer.distributed.device
        zero = torch.zeros((), dtype=torch.float64, device=dev)
        if not entries:
            return (zero, zero, zero), 0
        all_grads = [grad for grad, _ in entries]
        norms = torch._foreach_norm(all_grads, 2, dtype=torch.float64)
        squared = torch.stack(norms).square()
        total = squared.sum().sqrt()
        conf_members = tuple(i for i, (_, is_c) in enumerate(entries) if is_c)
        confidence_with_grad = len(conf_members)
        if conf_members:
            key = (dev, conf_members)
            idx_gpu = _CONF_IDX_CACHE.get(key)
            if idx_gpu is None:
                idx_gpu = torch.tensor(conf_members, dtype=torch.long, device=dev)
                _CONF_IDX_CACHE[key] = idx_gpu
            confidence = torch.index_select(squared, 0, idx_gpu).sum().sqrt()
            conf_nonempty = [all_grads[i] for i in conf_members if all_grads[i].numel()]
            if conf_nonempty:
                confidence_max = torch.stack(
                    torch._foreach_norm(conf_nonempty, float("inf"), dtype=torch.float64)
                ).max()
            else:
                confidence_max = zero
        else:
            confidence = zero
            confidence_max = zero
        return (total, confidence, confidence_max), confidence_with_grad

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
