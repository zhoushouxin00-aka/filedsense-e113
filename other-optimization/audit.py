"""Opt-in numerical audit for short runs, outside the benchmark capture."""

from functools import wraps
import json
import os
from pathlib import Path

from verify_equivalence import AUDIT_SCHEMA, input_fingerprints, losses_from_metrics, parse_state_steps, state_fingerprints


def trainer_fingerprints(trainer):
    from orbv3_repro.training.checkpoint import unwrap_model

    ema = trainer.ema_model
    return state_fingerprints({
        "model": unwrap_model(trainer.model).state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "ema_model": ema.module.state_dict() if ema is not None else None,
        "ema_updates": int(ema.n_averaged.item()) - 1 if ema is not None else 0,
        "scheduler": trainer.scheduler.state_dict() if trainer.scheduler is not None else None,
        "scaler": trainer.scaler.state_dict(),
    })


def install(trainer_module, out):
    """Record every step's losses and audit selected post-update states on rank 0."""
    original = trainer_module.Trainer._train_step
    if getattr(original, "_other_equivalence_audit", False):
        raise ValueError("the numerical audit is already installed")
    state_steps = parse_state_steps(os.environ.get("E113_OTHER_AUDIT_STATE_STEPS", "1"))
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    path = None

    @wraps(original)
    def train_step(self, *args, **kwargs):
        nonlocal path
        step = self.state.global_step + 1
        batches = args[0] if args else kwargs["batches"]
        if hasattr(batches, "system_id"):
            batches = [batches]
        inputs = input_fingerprints([batch.system_id.reshape(-1).tolist() for batch in batches])
        values = original(self, *args, **kwargs)
        rank = self.distributed.rank
        if path is None:
            candidate = directory / f"audit-rank-{rank}.jsonl"
            candidate.touch(exist_ok=False)
            path = candidate
        record = {
            "schema": AUDIT_SCHEMA, "rank": rank, "step": step,
            "inputs": inputs, "losses": losses_from_metrics(values),
        }
        if rank == 0 and step in state_steps:
            record["state"] = trainer_fingerprints(self)
        with path.open("a") as stream:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        return values

    train_step._other_equivalence_audit = True
    trainer_module.Trainer._train_step = train_step
