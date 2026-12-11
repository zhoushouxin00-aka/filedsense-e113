"""Small explicit wrapper around torch.distributed lifecycle and reductions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar
import os

import torch
import torch.distributed as dist

from orbv3_repro.config import DistributedConfig
from orbv3_repro.training.metric_reduction import metric_count_key


T = TypeVar("T")


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    initialized_here: bool = False

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        if self.enabled:
            if self.device.type == "cuda":
                dist.barrier(device_ids=[self.local_rank])
            else:
                dist.barrier()

    def broadcast_from_primary(self, value: T) -> T:
        payload: list[T] = [value]
        if self.enabled:
            dist.broadcast_object_list(payload, src=0)
        return payload[0]

    def reduce_metrics(
        self,
        sums: dict[str, float],
        counts: dict[str, int | float],
        *,
        include_counts: bool = False,
    ) -> dict[str, float]:
        local_keys = sorted(set(sums) | set(counts))
        if self.enabled:
            gathered_keys: list[list[str] | None] = [None] * self.world_size
            dist.all_gather_object(gathered_keys, local_keys)
            keys = sorted(
                {
                    key
                    for rank_keys in gathered_keys
                    if rank_keys is not None
                    for key in rank_keys
                }
            )
        else:
            keys = local_keys
        if not keys:
            return {}
        tensor = torch.tensor(
            [[float(sums.get(key, 0.0)), float(counts.get(key, 0))] for key in keys],
            dtype=torch.float64,
            device=self.device,
        )
        if self.enabled:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        output = {}
        for key, (total, count) in zip(keys, tensor.tolist(), strict=True):
            if count > 0:
                output[key] = total / count
                if include_counts:
                    output[metric_count_key(key)] = count
        return output

    def close(self) -> None:
        if self.enabled and self.initialized_here and dist.is_initialized():
            dist.destroy_process_group()


def initialize_distributed(config: DistributedConfig, device_name: str) -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    requested = config.enabled or world_size > 1
    if world_size > 1 and not config.enabled:
        raise ValueError(
            "WORLD_SIZE > 1 but distributed.enabled=false; refusing an ambiguous launch"
        )
    if config.enabled and world_size == 1:
        raise ValueError(
            "distributed.enabled=true requires torchrun environment variables"
        )

    if device_name == "auto":
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if requested and device.type == "cuda":
        torch.cuda.set_device(device)

    initialized_here = False
    if requested and not dist.is_initialized():
        backend = config.backend
        if backend == "auto":
            backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        initialized_here = True
    return DistributedContext(
        enabled=requested,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        initialized_here=initialized_here,
    )
