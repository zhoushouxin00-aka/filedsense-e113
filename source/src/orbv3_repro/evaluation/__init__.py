"""ORB-v3 evaluation adapters with dependency-isolated lazy exports."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "DiscoveryRunSummary",
    "DiscoveryShardSummary",
    "LoadedEvaluationModel",
    "RelaxationSettings",
    "finalize_discovery_workers",
    "load_evaluation_model",
    "partition_shard_indices",
    "run_discovery_shard",
    "run_discovery_shards",
]


_EXPORTS = {
    "LoadedEvaluationModel": ("orbv3_repro.evaluation.checkpoint", "LoadedEvaluationModel"),
    "load_evaluation_model": ("orbv3_repro.evaluation.checkpoint", "load_evaluation_model"),
    "DiscoveryRunSummary": ("orbv3_repro.evaluation.discovery", "DiscoveryRunSummary"),
    "DiscoveryShardSummary": ("orbv3_repro.evaluation.discovery", "DiscoveryShardSummary"),
    "RelaxationSettings": ("orbv3_repro.evaluation.discovery", "RelaxationSettings"),
    "finalize_discovery_workers": ("orbv3_repro.evaluation.discovery", "finalize_discovery_workers"),
    "partition_shard_indices": ("orbv3_repro.evaluation.discovery", "partition_shard_indices"),
    "run_discovery_shard": ("orbv3_repro.evaluation.discovery", "run_discovery_shard"),
    "run_discovery_shards": ("orbv3_repro.evaluation.discovery", "run_discovery_shards"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(name) from error
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
