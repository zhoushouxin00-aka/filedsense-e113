"""Overlap native AdamW and EMA device work with the independent step tail."""

import atexit
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os
from weakref import WeakKeyDictionary

import torch


PRE_SYNC_HOOKS: list = []


@dataclass
class UpdateLane:
    stream: torch.cuda.Stream
    finished: torch.cuda.Event


@dataclass
class Step:
    trainer: object
    lane: UpdateLane | None = None
    fused_done: bool = False


def eligible(trainer, step_options):
    optimizer, scaler = trainer.optimizer, trainer.scaler
    if (trainer.distributed.device.type != "cuda" or not trainer._strict_fp32_first_step_checked
            or trainer.runtime.amp_dtype != "none" or trainer.runtime.profile_performance
            or trainer.config.get("model", {}).get("loss_recipe") != "pet_efs_v1"
            or trainer.config.get("optimizer", {}).get("scheduler") != "pet_warmup_cosine"
            or step_options.get("record_optimizer_attribution", False)
            or step_options.get("record_gradient_percent", False)
            or type(optimizer) is not torch.optim.AdamW or type(scaler) is not torch.amp.GradScaler
            or scaler.is_enabled() or type(trainer.scheduler) is not torch.optim.lr_scheduler.LambdaLR
            or optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks):
        return False
    return all(not group.get("capturable") and not group.get("differentiable")
               and type(group["lr"]) in (int, float) for group in optimizer.param_groups)


def install(trainer_module, *, fused_adamw_ema: bool = False):
    """Share one ordered, completion-checked update lane per supported trainer."""
    from orbv3_repro.training.checkpoint import unwrap_model

    fused_runner = None
    if fused_adamw_ema or os.environ.get("E113_FUSED_ADAMW_EMA") == "1":
        from fused_adamw_ema import FusedAdamWEmaRunner

        fused_runner = FusedAdamWEmaRunner()

    trainer = trainer_module.Trainer
    scaler = torch.amp.GradScaler
    averaged_model = torch.optim.swa_utils.AveragedModel
    original_step = trainer._train_step
    original_optimizer = scaler.step
    original_ema = averaged_model.update_parameters
    current = ContextVar("e113_parameter_update_stream", default=None)
    lanes = WeakKeyDictionary()
    counters = {"optimizer": 0, "ema": 0, "joined": 0, "fused": 0}
    owner = os.getpid()

    @atexit.register
    def report():
        if os.getpid() == owner:
            counts = " ".join(f"{key}={value}" for key, value in counters.items())
            print(f"E113_UPDATE_STREAM_TOTAL rank={os.environ.get('RANK', '0')} {counts}", flush=True)

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        if not eligible(self, kwargs):
            return original_step(self, *args, **kwargs)
        state = Step(self)
        token = current.set(state)
        try:
            return original_step(self, *args, **kwargs)
        finally:
            try:
                if state.lane is not None:
                    # All update work stays inside this optimizer step's wall
                    # interval, including when it outlasts the main-stream tail.
                    state.lane.finished.record(state.lane.stream)
                    for hook in PRE_SYNC_HOOKS:
                        hook(self)
                    state.lane.finished.synchronize()
                    counters["joined"] += 1
            finally:
                current.reset(token)

    @wraps(original_optimizer)
    def optimizer_step(self, optimizer, *args, **kwargs):
        state = current.get()
        if (state is None or state.trainer.scaler is not self or state.trainer.optimizer is not optimizer
                or state.lane is not None or args or kwargs):
            return original_optimizer(self, optimizer, *args, **kwargs)
        device = state.trainer.distributed.device
        lane = lanes.get(state.trainer)
        if lane is None:
            lane = UpdateLane(torch.cuda.Stream(device=device), torch.cuda.Event())
            lanes[state.trainer] = lane
        lane.stream.wait_stream(torch.cuda.current_stream(device))
        state.lane = lane
        with torch.cuda.stream(lane.stream):
            if fused_runner is not None and fused_runner.can_fuse(state.trainer):
                if fused_runner.step_both(state.trainer, unwrap_model(state.trainer.model)):
                    state.fused_done = True
                    counters["fused"] += 1
                    counters["optimizer"] += 1
                    return None
            result = original_optimizer(self, optimizer)
        counters["optimizer"] += 1
        return result

    @wraps(original_ema)
    def update_parameters(self, model):
        state = current.get()
        if state is None or state.lane is None:
            return original_ema(self, model)
        if state.trainer.ema_model is not self or unwrap_model(state.trainer.model) is not model:
            # An unrecognized consumer stays on the original stream after the
            # parameter write it may read.
            torch.cuda.current_stream(state.trainer.distributed.device).wait_stream(state.lane.stream)
            return original_ema(self, model)
        if state.fused_done and state.trainer.ema_model is self and unwrap_model(state.trainer.model) is model:
            counters["ema"] += 1
            return None
        with torch.cuda.stream(state.lane.stream):
            result = original_ema(self, model)
        counters["ema"] += 1
        return result

    trainer._train_step = train_step
    scaler.step = optimizer_step
    averaged_model.update_parameters = update_parameters
