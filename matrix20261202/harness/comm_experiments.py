"""Benchmark FP32 DDP scheduling and frozen-normalizer diagnostic placement."""

import functools
import json
import os
from pathlib import Path
import sys
import tomllib


def install():
    bucket_mb = os.environ.get("E113_DDP_BUCKET_MB")
    bucket_list = os.environ.get("E113_DDP_BUCKET_LIST_MB")
    gradient_views = os.environ.get("E113_DDP_GRAD_VIEWS") == "1"
    defer = os.environ.get("E113_DEFER_FIXED_NORM_CHECK") == "1"
    log_ddp = os.environ.get("E113_LOG_DDP") == "1"
    if not (bucket_mb or bucket_list or gradient_views or defer or log_ddp):
        return

    import torch
    from orbv3_repro.training import trainer
    from orbv3_repro.training.normalizer import iter_synchronized_normalizers

    if bucket_mb or bucket_list or gradient_views:
        kwargs = {}
        if bucket_mb:
            kwargs["bucket_cap_mb"] = int(bucket_mb)
        if bucket_list:
            kwargs["bucket_cap_mb_list"] = [int(value) for value in bucket_list.split(",")]
        if gradient_views:
            kwargs["gradient_as_bucket_view"] = True
            if "--config" in sys.argv:
                cfg_p = Path(sys.argv[sys.argv.index("--config") + 1])
                if cfg_p.is_file():
                    with cfg_p.open("rb") as cfg_s:
                        cfg_d = tomllib.load(cfg_s)
                    if not cfg_d.get("model", {}).get("normalizer_online", True):
                        kwargs["broadcast_buffers"] = False
        trainer.DistributedDataParallel = functools.partial(torch.nn.parallel.DistributedDataParallel, **kwargs)

    if defer:
        config_path = Path(sys.argv[sys.argv.index("--config") + 1])
        with config_path.open("rb") as stream:
            config = tomllib.load(stream)
        if (config["model"]["architecture"] != "conservative"
                or config["model"]["normalizer_online"]
                or config["runtime"]["gradient_accumulation_steps"] != 2
                or not config["runtime"]["verify_distributed_invariants"]):
            raise ValueError("Moving the check requires conservative training with two microbatches and frozen normalizers")

        check = trainer.normalizer_max_rank_delta
        train_step = trainer.Trainer._train_step
        checks = None

        @functools.wraps(check)
        def check_after_final_microbatch(model):
            nonlocal checks
            if checks is None:
                return check(model)
            checks += 1
            if checks == 1:
                return 0.0
            return check(model)

        fit_before_normalizer = trainer.Trainer.fit

        @functools.wraps(fit_before_normalizer)
        def verify_frozen_on_entry(self, *args, **kwargs):
            state = list(iter_synchronized_normalizers(self.model))
            if not state or any(module.online for module in state):
                raise ValueError("Expected only frozen synchronized normalizers")
            if check(self.model) != 0.0:
                raise ValueError("Initial normalizer buffers differ across ranks")

            originals = [tuple(t.detach().clone() for t in (
                module.bn.running_mean, module.bn.running_var, module.bn.num_batches_tracked))
                for module in state]
            result = fit_before_normalizer(self, *args, **kwargs)
            if any(not torch.equal(t, before) for module, values in zip(state, originals) for t, before in zip(
                    (module.bn.running_mean, module.bn.running_var, module.bn.num_batches_tracked), values)):
                raise RuntimeError("A frozen normalizer buffer changed during the capture")
            return result

        @functools.wraps(train_step)
        def train_with_one_normalizer_check(self, *args, **kwargs):
            nonlocal checks
            checks = 0
            try:
                result = train_step(self, *args, **kwargs)
                if checks != 2:
                    raise RuntimeError(f"Expected two original normalizer check call sites, got {checks}")
                return result
            finally:
                checks = None

        trainer.Trainer.fit = verify_frozen_on_entry
        trainer.Trainer._train_step = train_with_one_normalizer_check
        trainer.normalizer_max_rank_delta = check_after_final_microbatch

    if log_ddp:
        fit_before_logging = trainer.Trainer.fit

        @functools.wraps(fit_before_logging)
        def fit_with_logging(self, *args, **kwargs):
            result = fit_before_logging(self, *args, **kwargs)
            if int(os.environ.get("RANK", "0")) == 0:
                ddp = self.model
                path = Path(os.environ["FIELDSENSE_PROFILE_PATH"]) / "ddp-logging.json"
                path.write_text(json.dumps(ddp._get_ddp_logging_data(), indent=2) + "\n")
            return result

        trainer.Trainer.fit = fit_with_logging
