"""Single-pass strict-FP32 fused AdamW + AveragedModel EMA runner on UpdateLane."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_library(path: str | Path | None = None):
    if path is None:
        path = Path(__file__).resolve().parent / "captures" / "nc-fused-adamw-ema-sm120.so"
    resolved = Path(path).resolve(strict=True)
    torch.ops.load_library(str(resolved))
    return torch.ops.e113_fused_adamw_ema


@dataclass
class _CachedPlan:
    trainer_id: int
    model_id: int
    static_signature: tuple
    model_params: tuple[torch.Tensor, ...]
    has_grads: tuple[int, ...]
    entries_bytes: torch.Tensor
    block_to_entry: torch.Tensor
    grad_ptrs_dev: torch.Tensor
    total_blocks: int
    all_step_tensors: list[torch.Tensor]
    group_steps: list[float]
    group_step_refs: list[torch.Tensor | None]
    group_step_versions: list[int]
    buffer_pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...]


class FusedAdamWEmaRunner:
    def __init__(self, library: str | Path | None = None) -> None:
        self.ops = load_library(library)
        self._cached: _CachedPlan | None = None
        self.fused_steps = 0
        self.fallback_steps = 0

    def can_fuse(self, trainer) -> bool:
        optimizer = trainer.optimizer
        ema_model = trainer.ema_model
        if (
            not trainer._strict_fp32_first_step_checked
            or trainer.distributed.device.type != "cuda"
            or trainer.runtime.amp_dtype != "none"
            or trainer.scaler.is_enabled()
            or type(optimizer) is not torch.optim.AdamW
            or optimizer._optimizer_step_pre_hooks
            or optimizer._optimizer_step_post_hooks
            or len(optimizer.param_groups) == 0
            or len(optimizer.param_groups) > 8
        ):
            return False
        if self._cached is not None and self._cached.trainer_id == id(trainer):
            return True
        for group in optimizer.param_groups:
            if (
                group.get("amsgrad", False)
                or group.get("maximize", False)
                or group.get("capturable", False)
                or group.get("differentiable", False)
                or type(group["lr"]) not in (int, float)
            ):
                return False
            for p in group["params"]:
                if p.grad is None:
                    continue
                if (
                    p.dtype != torch.float32
                    or not p.is_cuda
                    or not p.is_contiguous()
                    or not p.grad.is_cuda
                    or p.grad.dtype != torch.float32
                    or not p.grad.is_contiguous()
                ):
                    return False
                st = optimizer.state.get(p)
                if st is None or "exp_avg" not in st or "exp_avg_sq" not in st or "step" not in st:
                    return False
        if ema_model is not None:
            if (
                type(ema_model) is not torch.optim.swa_utils.AveragedModel
                or getattr(ema_model, "use_buffers", False)
                or int(ema_model.n_averaged.item()) < 1
                or not (0.0 < float(trainer.runtime.ema_decay) < 1.0)
            ):
                return False
        return True

    def _build_plan(self, trainer, raw_model) -> _CachedPlan | None:
        optimizer = trainer.optimizer
        ema_model = trainer.ema_model
        device = trainer.distributed.device

        param_to_group: dict[int, int] = {}
        for gid, group in enumerate(optimizer.param_groups):
            for p in group["params"]:
                param_to_group[id(p)] = gid

        model_params = tuple(raw_model.parameters())
        ema_params = tuple(ema_model.module.parameters()) if ema_model is not None else (torch.Tensor(),) * len(model_params)
        if len(model_params) != len(ema_params):
            return None

        sig_items = []
        params_list = []
        exp_avgs_list = []
        exp_avg_sqs_list = []
        emas_list = []
        has_grads_list = []
        group_ids_list = []

        for p, ep in zip(model_params, ema_params, strict=True):
            if p.dtype != torch.float32 or not p.is_cuda or not p.is_contiguous():
                return None
            if ema_model is not None and (ep.dtype != torch.float32 or not ep.is_cuda or not ep.is_contiguous() or ep.shape != p.shape):
                return None
            gid = param_to_group.get(id(p), 0)
            g = p.grad
            if g is not None and id(p) in param_to_group:
                st = optimizer.state[p]
                ea = st["exp_avg"]
                eas = st["exp_avg_sq"]
                if not (ea.is_contiguous() and eas.is_contiguous()):
                    return None
                exp_avgs_list.append(ea)
                exp_avg_sqs_list.append(eas)
                has_grads_list.append(1)
                sig_items.append((p.data_ptr(), ea.data_ptr(), eas.data_ptr(), ep.data_ptr() if ema_model is not None else 0, p.numel(), 1, gid))
            else:
                empty = torch.Tensor()
                exp_avgs_list.append(empty)
                exp_avg_sqs_list.append(empty)
                has_grads_list.append(0)
                sig_items.append((p.data_ptr(), 0, 0, ep.data_ptr() if ema_model is not None else 0, p.numel(), 0, gid))
            params_list.append(p)
            emas_list.append(ep if ema_model is not None else torch.Tensor())
            group_ids_list.append(gid)

        entries_bytes, block_to_entry, grad_ptrs_dev, total_blocks = self.ops.build_plan(
            params_list, exp_avgs_list, exp_avg_sqs_list, emas_list, has_grads_list, group_ids_list, device
        )

        all_step_tensors: list[torch.Tensor] = []
        group_steps: list[float] = []
        group_step_refs: list[torch.Tensor | None] = []
        group_step_versions: list[int] = []
        for group in optimizer.param_groups:
            ref = None
            for p in group["params"]:
                if p.grad is not None and p in optimizer.state:
                    st_t = optimizer.state[p]["step"]
                    all_step_tensors.append(st_t)
                    if ref is None:
                        ref = st_t
            if ref is not None:
                group_steps.append(float(ref.item()))
                group_step_refs.append(ref)
                group_step_versions.append(ref._version)
            else:
                group_steps.append(0.0)
                group_step_refs.append(None)
                group_step_versions.append(0)

        buffer_pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
        if ema_model is not None:
            buffer_pairs = tuple(zip(ema_model.module.buffers(), raw_model.buffers(), strict=True))

        self._cached = _CachedPlan(
            trainer_id=id(trainer),
            model_id=id(raw_model),
            static_signature=tuple(sig_items),
            model_params=model_params,
            has_grads=tuple(has_grads_list),
            entries_bytes=entries_bytes,
            block_to_entry=block_to_entry,
            grad_ptrs_dev=grad_ptrs_dev,
            total_blocks=int(total_blocks),
            all_step_tensors=all_step_tensors,
            group_steps=group_steps,
            group_step_refs=group_step_refs,
            group_step_versions=group_step_versions,
            buffer_pairs=buffer_pairs,
        )
        return self._cached

    def step_both(self, trainer, raw_model) -> bool:
        plan = self._cached
        if plan is None or plan.trainer_id != id(trainer) or plan.model_id != id(raw_model):
            plan = self._build_plan(trainer, raw_model)
            if plan is None:
                self.fallback_steps += 1
                return False

        grad_ptrs: list[int] = []
        for p, hg in zip(plan.model_params, plan.has_grads):
            g = p.grad
            if hg:
                if g is None or not g.is_contiguous() or g.dtype != torch.float32:
                    plan = self._build_plan(trainer, raw_model)
                    if plan is None:
                        self.fallback_steps += 1
                        return False
                    return self.step_both(trainer, raw_model)
                grad_ptrs.append(g.data_ptr())
            else:
                if g is not None:
                    plan = self._build_plan(trainer, raw_model)
                    if plan is None:
                        self.fallback_steps += 1
                        return False
                    return self.step_both(trainer, raw_model)
                grad_ptrs.append(0)

        # Detect any external load_state_dict on optimizer step tensors without GPU syncs.
        for gid, ref in enumerate(plan.group_step_refs):
            if ref is not None and ref._version != plan.group_step_versions[gid]:
                plan.group_steps[gid] = float(ref.item())
                plan.group_step_versions[gid] = ref._version

        optimizer = trainer.optimizer
        lrs: list[float] = []
        beta1s: list[float] = []
        beta2s: list[float] = []
        epss: list[float] = []
        wds: list[float] = []
        steps: list[float] = []

        for gid, group in enumerate(optimizer.param_groups):
            ref = plan.group_step_refs[gid]
            if ref is not None:
                plan.group_steps[gid] += 1.0
            b1, b2 = group["betas"]
            lrs.append(float(group["lr"]))
            beta1s.append(float(b1))
            beta2s.append(float(b2))
            epss.append(float(group["eps"]))
            wds.append(float(group["weight_decay"]))
            steps.append(plan.group_steps[gid] if ref is not None else 1.0)

        has_ema = trainer.ema_model is not None
        ema_decay = float(trainer.runtime.ema_decay) if has_ema else 0.0
        # Launch fused_adamw_ema_kernel FIRST so the 4+ ms GPU update runs while CPU updates step tensors.
        self.ops.step(
            plan.entries_bytes,
            plan.block_to_entry,
            plan.grad_ptrs_dev,
            plan.total_blocks,
            grad_ptrs,
            lrs,
            beta1s,
            beta2s,
            epss,
            wds,
            steps,
            ema_decay,
            has_ema,
        )
        if plan.all_step_tensors:
            torch._foreach_add_(plan.all_step_tensors, 1)
            for gid, ref in enumerate(plan.group_step_refs):
                if ref is not None:
                    plan.group_step_versions[gid] = ref._version
        if has_ema:
            for eb, mb in plan.buffer_pairs:
                eb.detach().copy_(mb.detach())
            trainer.ema_model.n_averaged.add_(1)
        for ns_name in ("e113_unpadded_nc", "e113_unpadded_c", "e113_geometry_group"):
            ns = getattr(torch.ops, ns_name, None)
            if ns is not None and hasattr(ns, "bump_weight_cache_epoch"):
                ns.bump_weight_cache_epoch()
        self.fused_steps += 1
        return True
