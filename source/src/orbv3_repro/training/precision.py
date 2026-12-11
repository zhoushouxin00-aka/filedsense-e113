"""Fail-closed runtime contract for strict FP32 training."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist


STRICT_FP32_CONTRACT = "strict-fp32-v1"


def precision_state(
    *, rank: int | None = None, device: torch.device | None = None
) -> dict[str, Any]:
    """Return the actual process precision state without changing it."""
    record: dict[str, Any] = {
        "rank": rank,
        "default_dtype": str(torch.get_default_dtype()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "cuda_autocast_enabled": bool(torch.is_autocast_enabled("cuda")),
        "cuda_autocast_dtype": str(torch.get_autocast_dtype("cuda")),
    }
    if device is not None:
        record["device"] = str(device)
        if device.type == "cuda":
            record["gpu_name"] = torch.cuda.get_device_name(device)
            record["gpu_capability"] = list(torch.cuda.get_device_capability(device))
    return record


def _strict_fp32_errors(state: Mapping[str, Any]) -> list[str]:
    expected = {
        "default_dtype": "torch.float32",
        "float32_matmul_precision": "highest",
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "nvidia_tf32_override": "0",
        "cuda_autocast_enabled": False,
    }
    return [
        f"{name}={state.get(name)!r}, expected {value!r}"
        for name, value in expected.items()
        if state.get(name) != value
    ]


def configure_training_precision(amp_dtype: str) -> dict[str, Any]:
    """Configure strict FP32 before distributed/CUDA initialization.

    The NVIDIA override must be present in the process environment before Python
    starts. Setting it inside this function would be too late to serve as a
    fail-closed launcher contract.
    """
    if amp_dtype != "none":
        return {
            "contract": f"amp-{amp_dtype}",
            "amp_dtype": amp_dtype,
            "strict_fp32": False,
            "pre_distributed_state": precision_state(),
        }
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError(
            "strict FP32 training requires NVIDIA_TF32_OVERRIDE=0 in the "
            "launcher environment before Python starts"
        )
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = precision_state()
    errors = _strict_fp32_errors(state)
    if errors:
        raise RuntimeError("strict FP32 setup failed: " + "; ".join(errors))
    return {
        "contract": STRICT_FP32_CONTRACT,
        "amp_dtype": amp_dtype,
        "strict_fp32": True,
        "pre_distributed_state": state,
    }


def verify_precision_across_ranks(
    distributed: Any,
    amp_dtype: str,
    setup_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect and verify the actual state on every rank before model build."""
    local = precision_state(rank=distributed.rank, device=distributed.device)
    gathered: list[dict[str, Any] | None]
    if distributed.enabled:
        gathered = [None for _ in range(distributed.world_size)]
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]
    states = [state for state in gathered if state is not None]
    if len(states) != distributed.world_size:
        raise RuntimeError(
            f"precision state coverage is {len(states)}/{distributed.world_size} ranks"
        )
    if amp_dtype == "none":
        failures = {
            int(state["rank"]): errors
            for state in states
            if (errors := _strict_fp32_errors(state))
        }
        if failures:
            raise RuntimeError(f"strict FP32 rank verification failed: {failures}")
    return {
        **dict(setup_record),
        "rank_verification": {
            "status": "passed",
            "world_size": distributed.world_size,
            "states": states,
        },
    }


def _float_dtype_errors(value: Any, prefix: str) -> tuple[list[str], int]:
    errors: list[str] = []
    floating_elements = 0
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            floating_elements = value.numel()
            if value.dtype != torch.float32:
                errors.append(f"{prefix} has dtype {value.dtype}")
        return errors, floating_elements
    if isinstance(value, Mapping):
        for name, item in value.items():
            child_errors, child_elements = _float_dtype_errors(
                item, f"{prefix}.{name}"
            )
            errors.extend(child_errors)
            floating_elements += child_elements
        return errors, floating_elements
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            child_errors, child_elements = _float_dtype_errors(
                item, f"{prefix}.{index}"
            )
            errors.extend(child_errors)
            floating_elements += child_elements
    return errors, floating_elements


def verify_fp32_tensors_across_ranks(
    value: Any,
    *,
    label: str,
    distributed: Any,
) -> dict[str, Any]:
    """Fail collectively when a strict-FP32 tensor boundary is downgraded."""
    errors, floating_elements = _float_dtype_errors(value, label)
    local = {
        "rank": distributed.rank,
        "floating_elements": floating_elements,
        "errors": errors[:20],
    }
    if distributed.enabled:
        gathered: list[dict[str, Any] | None] = [
            None for _ in range(distributed.world_size)
        ]
        dist.all_gather_object(gathered, local)
    else:
        gathered = [local]
    records = [record for record in gathered if record is not None]
    failures = {
        int(record["rank"]): record["errors"]
        for record in records
        if record["errors"]
    }
    if failures:
        raise RuntimeError(f"strict FP32 tensor gate failed for {label}: {failures}")
    return {
        "label": label,
        "status": "passed",
        "world_size": distributed.world_size,
        "floating_elements_by_rank": {
            str(record["rank"]): int(record["floating_elements"])
            for record in records
        },
    }
