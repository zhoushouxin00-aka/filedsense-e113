"""Launch the frozen FieldSense trainer with a checked CUDA precision policy."""

import argparse
import os
from pathlib import Path
import sys


HANDOFF_ROOT = Path(os.environ.get(
    "FIELDSENSE_HANDOFF_ROOT",
    "/home/tione/notebook/home/zhoushouxin/mlip/fieldsense/20261124",
)).resolve()
SOURCE = Path(os.environ.get("FIELDSENSE_TRAINING_SOURCE", HANDOFF_ROOT / "source")).resolve()
PRECISIONS = ("fp32", "tf32", "bf16")
GATE_UPDATES = 3
GATE_VALIDATION_STRUCTURES = 107732


def worker_environment(precision):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="42",
               PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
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
    return cli.main(cli_args)


if __name__ == "__main__":
    raise SystemExit(main())
