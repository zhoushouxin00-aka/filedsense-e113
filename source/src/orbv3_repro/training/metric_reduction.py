"""Private metric-reduction metadata shared by loss and trainer code."""

from __future__ import annotations

from typing import Any, Mapping

import math

import torch


METRIC_COUNT_PREFIX = "__metric_count__/"


def metric_count_key(metric_name: str) -> str:
    """Return the private metadata key carrying a metric's denominator."""
    return f"{METRIC_COUNT_PREFIX}{metric_name}"


def metric_counts(values: Mapping[str, Any]) -> dict[str, float]:
    """Extract finite non-negative denominators without exposing them as metrics."""
    counts: dict[str, float] = {}
    for key, value in values.items():
        if not key.startswith(METRIC_COUNT_PREFIX):
            continue
        metric_name = key[len(METRIC_COUNT_PREFIX) :]
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            value = value.detach().item()
        if not isinstance(value, (int, float)):
            continue
        count = float(value)
        if math.isfinite(count) and count >= 0.0:
            counts[metric_name] = count
    return counts


def is_private_metric_metadata(name: str) -> bool:
    return name.startswith(METRIC_COUNT_PREFIX)
