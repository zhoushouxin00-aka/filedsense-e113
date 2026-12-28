"""Unpadded LocalAttention runtime dispatch replacing bucket32 packing/streams."""

from __future__ import annotations

import atexit
from contextvars import ContextVar
from functools import wraps
import os

import torch

from unpadded_csr_layout import UnpaddedCSRMetadata, matches_model_config


def _strict_fp32() -> bool:
    if torch.is_autocast_enabled("cuda"):
        return False
    prec = torch.get_float32_matmul_precision()
    if torch.backends.cuda.matmul.allow_tf32:
        return prec in ("high", "highest")
    return not torch.backends.cudnn.allow_tf32 and prec == "highest"


def _eligible(model_cfg: dict, architecture: str) -> bool:
    return model_cfg.get("architecture") == architecture and matches_model_config(model_cfg)


def install(
    trainer_module,
    *,
    active_var: ContextVar,
    architecture: str,
    final_center: bool = True,
):
    """Install unpadded SM120 LocalAttention forward dispatch for NC or C training."""
    from orb_models.forcefield.local_recipe_processor import LocalAttention

    if architecture not in ("direct", "conservative"):
        raise ValueError(f"Unsupported architecture {architecture!r}")
    is_conservative = architecture == "conservative"
    if is_conservative:
        from orb_models.forcefield.kernels.unpadded_attention.unpadded_c_attention import (
            ensure_c_unpadded_loaded,
            run_unpadded_c_local_attention,
        )

        if not ensure_c_unpadded_loaded():
            raise RuntimeError("Missing native library c-unpadded-attention-sm120.so")
        run_op = run_unpadded_c_local_attention
    else:
        from orb_models.forcefield.kernels.unpadded_attention.unpadded_nc_attention import (
            ensure_nc_unpadded_loaded,
            run_unpadded_nc_local_attention,
        )

        if not ensure_nc_unpadded_loaded():
            raise RuntimeError("Missing native library nc-unpadded-attention-sm120.so")
        run_op = run_unpadded_nc_local_attention

    center_eligible = None
    if final_center:
        from orb_models.forcefield.kernels.final_edge_tail.install import (
            center_eligible as _center_eligible,
        )

        center_eligible = _center_eligible

    trainer = trainer_module.Trainer
    original_step = trainer._train_step
    original_forward = LocalAttention.forward
    if hasattr(original_forward, "__wrapped__"):
        raise ValueError("Install unpadded LocalAttention before profiling hooks")

    cold = None
    trial = os.getenv("E113_BUCKET_COLD_DISPATCH_TRIAL")
    if trial:
        from cold_bucket_scope import configure

        exact_graph = (trial == "nc" and not is_conservative) or (
            trial == "c" and is_conservative
        )
        cold = configure(trainer_module, active_var, trial, exact_graph=exact_graph)

    counts = {
        "full_calls": 0,
        "terminal_1q_calls": 0,
        "fallbacks": 0,
    }
    owner = os.getpid()

    @atexit.register
    def _report():
        if os.getpid() == owner:
            fields = " ".join(f"{k}={v}" for k, v in counts.items())
            print(
                f"E113_UNPADDED_ATTENTION rank={os.environ.get('RANK', '0')} "
                f"arch={architecture} {fields}",
                flush=True,
            )

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        for ns_name in ("e113_unpadded_nc", "e113_unpadded_c", "e113_geometry_group"):
            ns = getattr(torch.ops, ns_name, None)
            if ns is not None and hasattr(ns, "bump_weight_cache_epoch"):
                ns.bump_weight_cache_epoch()
        first_step_checked = self._strict_fp32_first_step_checked
        eligible = (first_step_checked or cold is not None) and _eligible(
            self.config.get("model", {}), architecture
        )
        enabled = first_step_checked and eligible
        cold_enabled = not first_step_checked and eligible
        if (
            (enabled or cold_enabled)
            and torch.are_deterministic_algorithms_enabled()
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}
        ):
            raise ValueError(
                "Set CUBLAS_WORKSPACE_CONFIG on both sides of deterministic validation"
            )
        token = active_var.set(enabled)
        try:
            if cold_enabled:
                return cold.run(self, original_step, args, kwargs)
            return original_step(self, *args, **kwargs)
        finally:
            active_var.reset(token)

    @wraps(original_forward)
    def forward(self, nodes, edges, metadata, manual):
        if (
            active_var.get()
            and type(metadata) is UnpaddedCSRMetadata
            and self.training
            and (manual is is_conservative)
            and _strict_fp32()
        ):
            is_1q = bool(
                center_eligible is not None and center_eligible(self, nodes, edges)
            )
            result = run_op(self, nodes, edges, metadata, center_only=is_1q)
            if result is not None:
                if is_1q:
                    counts["terminal_1q_calls"] += 1
                else:
                    counts["full_calls"] += 1
                return result
        counts["fallbacks"] += 1
        if type(metadata) is UnpaddedCSRMetadata:
            raise RuntimeError(
                "UnpaddedCSRMetadata reached fallback LocalAttention.forward unexpectedly"
            )
        return original_forward(self, nodes, edges, metadata, manual)

    trainer._train_step = train_step
    LocalAttention.forward = forward
    return counts
