"""Optimizer and step scheduler construction."""

from __future__ import annotations

import re
import math
import torch

from orbv3_repro.config import OptimizerConfig


def build_optimizer(
    config: OptimizerConfig, model: torch.nn.Module
) -> torch.optim.Optimizer:
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if re.search(r"(bias|norm|bn\.)", name, flags=re.IGNORECASE):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    optimizer_class = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
    }[config.name]
    learning_rate = (
        config.max_learning_rate
        if config.scheduler in {"warmup_cosine", "warmup_constant"}
        else config.learning_rate
    )
    return optimizer_class(
        groups,
        lr=learning_rate,
        betas=(config.beta1, config.beta2),
        eps=config.epsilon,
    )


def build_scheduler(
    config: OptimizerConfig,
    optimizer: torch.optim.Optimizer,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if config.scheduler == "pet_warmup_cosine":
        warmup = int(config.warmup_fraction * total_steps)
        def scale(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = min(1., (step-warmup)/max(1,total_steps-warmup))
            return .5*(1+math.cos(math.pi*progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    if config.scheduler == "none":
        return None
    if config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    if config.scheduler in {"warmup_cosine", "warmup_constant"}:
        warmup_steps = round(config.warmup_fraction * total_steps)
        if warmup_steps <= 1:
            raise ValueError(
                f"{config.scheduler} warmup must contain more than one step; "
                "increase total_steps or optimizer.warmup_fraction"
            )
        if warmup_steps >= total_steps:
            raise ValueError(
                f"{config.scheduler} requires at least one post-warmup step"
            )
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=config.learning_rate / config.max_learning_rate,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        if config.scheduler == "warmup_constant":
            return warmup
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=config.min_learning_rate,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )
    if config.warmup_fraction * total_steps <= 1.0:
        raise ValueError(
            "one_cycle warmup must contain more than one step; increase total_steps "
            "or optimizer.warmup_fraction"
        )
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate * config.one_cycle_div_factor,
        total_steps=total_steps,
        pct_start=config.warmup_fraction,
        div_factor=config.one_cycle_div_factor,
        final_div_factor=config.one_cycle_final_div_factor,
    )
