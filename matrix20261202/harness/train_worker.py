"""Launch the frozen FieldSense trainer with a checked CUDA precision policy."""

import argparse
import os
from pathlib import Path
import sys


HANDOFF_ROOT = Path(os.environ.get(
    "FIELDSENSE_HANDOFF_ROOT",
    str(Path(__file__).resolve().parents[2]),
)).resolve()
SOURCE = Path(os.environ.get("FIELDSENSE_TRAINING_SOURCE", HANDOFF_ROOT / "source")).resolve()
PRECISIONS = ("fp32", "tf32", "bf16")
GATE_UPDATES = 3
GATE_VALIDATION_STRUCTURES = 107732


def worker_environment(precision):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="42",
               PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    local_experiment = env.get("E113_OTHER_EXPERIMENT")
    if local_experiment and (local_experiment == "async-allocator" or "-async-allocator" in local_experiment):
        env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
    if local_experiment in {"threads1", "typed-norm-metric-threads1"}:
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    if precision == "tf32":
        env.pop("NVIDIA_TF32_OVERRIDE", None)
    else:
        env["NVIDIA_TF32_OVERRIDE"] = "0"
    return env


def install_precision(cli, precision):
    import torch
    from orbv3_repro.training import precision as native

    if precision == "fp32":
        return

    want_tf32 = precision == "tf32"
    requested_amp = "none" if want_tf32 else "bfloat16"
    expected_override = None if want_tf32 else "0"
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != expected_override:
        raise RuntimeError(f"{precision} requires NVIDIA_TF32_OVERRIDE={expected_override!r} "
                           "in the worker launch environment")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise RuntimeError("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE must be unset")

    def configure(amp_dtype):
        if amp_dtype != requested_amp:
            raise ValueError(f"{precision} expects runtime.amp_dtype={requested_amp}, got {amp_dtype}")
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = want_tf32
        torch.backends.cudnn.allow_tf32 = want_tf32
        return {
            "contract": "cuda-tf32-v1" if want_tf32 else "cuda-bfloat16-autocast-v1",
            "amp_dtype": amp_dtype,
            "strict_fp32": False,
            "pre_distributed_state": native.precision_state(),
        }

    def verify(distributed, amp_dtype, setup_record):
        # A non-"none" value gathers the states without running the strict-FP32
        # assertion. It does not alter the actual amp_dtype seen by the trainer.
        record = native.verify_precision_across_ranks(distributed, precision, setup_record)
        expected = {
            "default_dtype": "torch.float32",
            "float32_matmul_precision": "high" if want_tf32 else "highest",
            "cuda_matmul_allow_tf32": want_tf32,
            "cudnn_allow_tf32": want_tf32,
            "nvidia_tf32_override": expected_override,
            "cuda_autocast_enabled": False,
        }
        for state in record["rank_verification"]["states"]:
            mismatches = {
                key: (state.get(key), value)
                for key, value in expected.items() if state.get(key) != value
            }
            if mismatches or not state.get("gpu_capability") or state["gpu_capability"][0] < 8:
                raise RuntimeError(f"{precision} CUDA state failed verification: {state}, {mismatches}")
        if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("This GPU does not support native CUDA BF16")
        return record

    cli.configure_training_precision = configure
    cli.verify_precision_across_ranks = verify


def install_validation_gate():
    import torch
    import torch.distributed as dist
    from orbv3_repro.training.trainer import Trainer

    original_validate = Trainer.validate

    def validate(self):
        local_count = 0
        original_forward = self._validation_forward

        def count_forward(batch):
            nonlocal local_count
            local_count += len(batch.n_node)
            return original_forward(batch)

        self._validation_forward = count_forward
        try:
            metrics = original_validate(self)
        finally:
            del self._validation_forward
        count = torch.tensor(local_count, dtype=torch.int64, device=self.distributed.device)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        if count.item() != GATE_VALIDATION_STRUCTURES:
            raise ValueError(f"GPU gate validated {count.item()} structures, expected {GATE_VALIDATION_STRUCTURES}")
        metrics["gate_validation_structures"] = count.item()
        return metrics

    Trainer.validate = validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", required=True, choices=PRECISIONS)
    parser.add_argument("--gpu-gate", action="store_true")
    selected, cli_args = parser.parse_known_args()
    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "orb-models")]
    os.chdir(SOURCE)
    from orbv3_repro import cli

    install_precision(cli, selected.precision)
    if selected.gpu_gate:
        install_validation_gate()
    if os.environ.get("E113_BATCHED_DIAGNOSTICS") == "1":
        from orbv3_repro.training import trainer as trainer_module
        from batched_diagnostics import install as install_diagnostics
        install_diagnostics(trainer_module)
        if os.environ.get("E113_SHARED_GRADIENT_NORM") == "1":
            from batched_diagnostics import frozen_buffer_guard
            from shared_gradient_norm import install as install_shared_norm
            install_shared_norm(trainer_module, frozen_buffer_guard=frozen_buffer_guard)
    if os.environ.get("E113_BATCHED_METRIC_READBACK") == "1":
        from orbv3_repro.training import trainer as trainer_module
        from batched_metric_readback import install as install_metric_readback
        install_metric_readback(trainer_module)
    if os.environ.get("E113_CACHED_EMA_COUNTER") == "1":
        from cached_ema_counter import install as install_cached_ema
        install_cached_ema()
    if os.environ.get("E113_CLEAN_C_OVERLAP") == "1":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c-overlap"))
        from orbv3_repro.training import trainer as trainer_module
        from clean_c_overlap import install as install_clean_c_overlap
        guard = None
        if os.environ.get("E113_BATCHED_DIAGNOSTICS") == "1":
            from batched_diagnostics import frozen_buffer_guard
            guard = frozen_buffer_guard
        experiment = os.environ.get("E113_OTHER_EXPERIMENT", "")
        batch_normalizer_readback = experiment in {
            "check-readback", "layout-norm-metric",
        } or "-batch-normalizer-readback" in experiment
        install_clean_c_overlap(trainer_module, buffer_guard=guard, batch_readback=batch_normalizer_readback)
        if "-batch-normalizer-readback" in experiment:
            print(f"E113_BATCHED_NORMALIZER_READBACK rank={os.environ.get('RANK', '0')}", flush=True)
    mode = os.environ.get("FIELDSENSE_E113_KERNEL_MODE")
    if mode:
        from orb_models import forcefield

        overlay = Path(__file__).resolve().parents[2] / "model-overlay" / "orb_models" / "forcefield"
        forcefield.__path__.append(str(overlay.resolve(strict=True)))
    if os.environ.get("E113_OTHER_EXPERIMENT") or os.environ.get("E113_OTHER_AUDIT_DIR"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "other-optimization"))
        from orbv3_repro.training import trainer as trainer_module
        from runtime import install as install_other_experiment

        install_other_experiment(trainer_module)
    mk2_mode = os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower()
    if selected.precision == "tf32" and (not mode or mk2_mode == "tier2_bf16"):
        other_opt_dir = str(Path(__file__).resolve().parents[2] / "other-optimization")
        if other_opt_dir not in sys.path:
            sys.path.insert(0, other_opt_dir)
        from before_tf32_guard import install as install_before_tf32_guard

        install_before_tf32_guard(include_geometry_fusion=(mk2_mode == "tier2_bf16"))
    if mode:
        from orb_models.forcefield.kernels.integration import install as install_kernels
        from orbv3_repro.training import trainer as trainer_module

        install_kernels(trainer_module, mode)
    if mk2_mode == "tier1":
        other_opt_dir = str(Path(__file__).resolve().parents[2] / "other-optimization")
        if other_opt_dir not in sys.path:
            sys.path.insert(0, other_opt_dir)
        from orbv3_repro.training import trainer as trainer_module
        from fast_syncfree_loss_metrics import install as install_fast_syncfree_loss_metrics

        install_fast_syncfree_loss_metrics(trainer_module)
    if memory_window := os.environ.get("FIELDSENSE_E113_PEAK_WINDOW"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "other-optimization"))
        from orbv3_repro.training import trainer as trainer_module
        from peak_memory import install as install_peak

        install_peak(trainer_module, memory_window)
    if os.environ.get("FIELDSENSE_PROFILE"):
        if os.environ.get("FIELDSENSE_PROFILE_DETAIL") == "1":
            import fieldsense_detail_profile as profile
        else:
            import fieldsense_profile as profile
        profile.install()
    import functools
    import traceback
    import torch
    from orbv3_repro.training.trainer import Trainer

    train_step = Trainer._train_step

    @functools.wraps(train_step)
    def report_training_error(self, *args, **kwargs):
        try:
            return train_step(self, *args, **kwargs)
        except Exception as error:
            print(f"rank={os.environ.get('RANK')} optimizer_step={self.state.global_step + 1}", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stderr.flush()
            if isinstance(error, torch.OutOfMemoryError) or "CUDA out of memory" in str(error):
                os._exit(70)
            raise

    Trainer._train_step = report_training_error
    import comm_experiments
    comm_experiments.install()
    if os.environ.get("E113_FIXED_BALANCE"):
        if loader := os.environ.get("LONG_BALANCE_LOADER"):
            sys.path.insert(0, str(Path(loader).resolve(strict=True)))
        from fixed_balance import install as install_fixed_balance
        install_fixed_balance(cli_args[cli_args.index("--config") + 1])
    if os.environ.get("E113_ASYNC_NORMALIZER_CHECK") == "1":
        from orbv3_repro.training import trainer as trainer_module
        if os.environ.get("E113_EARLY_NORMALIZER_CHECK") == "1":
            from early_normalizer_check import install as install_async_check
        else:
            from async_normalizer_check import install as install_async_check
        install_async_check(trainer_module)
    return cli.main(cli_args)


if __name__ == "__main__":
    raise SystemExit(main())
