"""8-GPU parallel per-parameter & per-layer gradient drift probe for FieldSense E113 NC.

Evaluates 32 real full-OMat24 microbatches (128 structures each, drawn from the
formal guarded-ORB rank layout around historical spike steps 22,772 and 28,049)
on fixed checkpoint weights across isolated single-GPU processes.

Measures:
  1. Per-batch loss / energy_loss / forces_loss / stress_loss / grad_norm discrepancy vs stock.
  2. 32-batch FP64-accumulated mean gradient bias ||E[g_arm] - E[g_stock]||_2 / ||E[g_stock]||_2
     globally, per macro layer, and per individual parameter (especially deep biases/weights).
  3. Cosine alignment between 32-batch signed gradient bias (E[g_arm] - E[g_stock]) and the
     observed 20,000-step checkpoint parameter drift -(w_arm_20k - w_before_20k).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "matrix20261202" / "harness"
EXP_ROOT = Path("runs/e113-full-t16-t17")
FORMAL_BEFORE_DIR = EXP_ROOT / "runs-formal-orb-t16-guarded" / "before"
FORMAL_LAYOUT_NC = EXP_ROOT / "layouts-formal-orb-t16-guarded-c" / "nc"

CKPT_BEFORE_20K = EXP_ROOT / "preserved-nc-instability-22772" / "before" / "step-00020000.pt"
CKPT_B3A7_20K = EXP_ROOT / "preserved-nc-instability-22772" / "kernels" / "step-00020000.pt"
CKPT_E9FF_20K = EXP_ROOT / "runs-formal-orb-t16-guarded" / "kernels-prior-gate-fresh" / "nc" / "checkpoints" / "step-00020000.pt"
CKPT_3A35_20K = EXP_ROOT / "runs-formal-orb-t16-guarded" / "kernels-no-ghost-no-reverse" / "nc" / "checkpoints" / "step-00020000.pt"
CKPT_3A35_25K = EXP_ROOT / "preserved-no-ghost-no-reverse-nc-25000" / "step-00025000.pt"

DEFAULT_STEPS = [*range(22765, 22781), *range(28040, 28056)]  # 32 microbatches (4,096 structures)

FULL_NC_MODE = (REPO_ROOT / "configs" / "kernels-nc.mode").read_text().strip()
PRIOR_GATE_NC_MODE = FULL_NC_MODE.removesuffix("+edge-gate-bias-exact-nc")
MODE_3A35 = (
    "gate+pack+ragged-nc-dense+edge-readout+joint-input-pack+qkv-unbind-nc"
    "+final-edge-tail+final-center-nc+edge-ffn-residual-nc"
)
MODE_3A35_NO_DENSE = (
    "gate+pack+edge-readout+joint-input-pack+qkv-unbind-nc"
    "+final-edge-tail+final-center-nc+edge-ffn-residual-nc"
)

ARM_SPECS: dict[str, dict[str, object]] = {
    "stock": {
        "other_experiment": "stock",
        "kernel_mode": "",
        "env": {},
        "custom_install": None,
        "ckpt_20k": None,
    },
    "before": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": "",
        "env": {},
        "custom_install": None,
        "ckpt_20k": CKPT_BEFORE_20K,
    },
    "b3a7_full_r131": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": FULL_NC_MODE,
        "env": {},
        "custom_install": None,
        "ckpt_20k": CKPT_B3A7_20K,
    },
    "e9ff_prior_gate": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {},
        "custom_install": None,
        "ckpt_20k": CKPT_E9FF_20K,
    },
    "3a35_no_ghost_no_reverse": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": MODE_3A35,
        "env": {},
        "custom_install": "3a35_with_dense",
        "ckpt_20k": CKPT_3A35_20K,
    },
    "3a35_minus_ragged_dense": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": MODE_3A35_NO_DENSE,
        "env": {},
        "custom_install": "3a35_no_dense",
        "ckpt_20k": None,
    },
    "op_review_qualified": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
        },
        "custom_install": None,
        "ckpt_20k": None,
    },
    "op_review_no_reverse_vjp": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
        },
        "custom_install": None,
        "ckpt_20k": None,
    },
    "cand_norms_gates": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
            "E113_NC_TRY_FFN_RMS_RESIDUAL": "1",
            "E113_NC_TRY_RMS_NORM_COLUMNS": "1",
            "E113_NC_TRY_EDGE_GATE_BIAS_EXACT": "1",
            "E113_NC_TRY_REVERSE_SILU_BIAS": "1",
        },
        "custom_install": None,
        "ckpt_20k": CKPT_E9FF_20K,
    },
    "cand_self_adjoint_ghost": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
            "E113_NC_TRY_SELF_ADJOINT_GHOST": "1",
            "E113_NC_TRY_COMPACT_GHOST_NORM": "1",
            "E113_NC_TRY_GHOST_TILE32": "1",
            "E113_NC_TRY_LIVE_OUTPUT_ALL": "1",
        },
        "custom_install": None,
        "ckpt_20k": CKPT_E9FF_20K,
    },
    "cand_ghost_plus_1q_center": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_FINAL_CENTER_1Q_ALL": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
            "E113_NC_TRY_SELF_ADJOINT_GHOST": "1",
            "E113_NC_TRY_COMPACT_GHOST_NORM": "1",
            "E113_NC_TRY_GHOST_TILE32": "1",
            "E113_NC_TRY_LIVE_OUTPUT_ALL": "1",
        },
        "custom_install": None,
        "ckpt_20k": CKPT_E9FF_20K,
    },
    "cand_geometry_group": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
            "E113_NC_TRY_GEOMETRY_GROUP": "1",
        },
        "custom_install": None,
        "ckpt_20k": CKPT_E9FF_20K,
    },
    "cand_stable_1p5x_all": {
        "other_experiment": "typed-norm-parallel-buckets",
        "kernel_mode": PRIOR_GATE_NC_MODE,
        "env": {
            "E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS": "1",
            "E113_NC_TRY_FINAL_CENTER_1Q_ALL": "1",
            "E113_NC_TRY_PHYSICAL_BIAS_CACHE": "1",
            "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP": "1",
            "E113_TRY_EDGE_RESIDUAL_ALL_ROWS": "1",
            "E113_NC_TRY_SELF_ADJOINT_GHOST": "1",
            "E113_NC_TRY_COMPACT_GHOST_NORM": "1",
            "E113_NC_TRY_GHOST_TILE32": "1",
            "E113_NC_TRY_LIVE_OUTPUT_ALL": "1",
            "E113_NC_TRY_GEOMETRY_GROUP": "1",
            "E113_NC_TRY_FFN_RMS_RESIDUAL": "1",
            "E113_NC_TRY_RMS_NORM_COLUMNS": "1",
            "E113_NC_TRY_EDGE_GATE_BIAS_EXACT": "1",
            "E113_NC_TRY_REVERSE_SILU_BIAS": "1",
        },
        "custom_install": None,
        "ckpt_20k": CKPT_E9FF_20K,
    },
}

DEFAULT_8_ARMS = (
    "stock",
    "before",
    "b3a7_full_r131",
    "e9ff_prior_gate",
    "3a35_no_ghost_no_reverse",
    "3a35_minus_ragged_dense",
    "op_review_qualified",
    "op_review_no_reverse_vjp",
)

MACRO_RE = re.compile(r"(?:.*\.)?macros\.\d+\.\d+\.")


def layer_of(name: str) -> str:
    match = MACRO_RE.match(name)
    return name[: match.end() - 1] if match else (name.rpartition(".")[0] or "<root>")


def stage_source() -> Path:
    sys.path.insert(0, str(HARNESS_DIR))
    from train_precision import load_handoff, stage_frozen_source

    handoff = load_handoff()
    source = stage_frozen_source(handoff)
    sys.path[:0] = [str(source / "src"), str(source / "orb-models")]
    return source


def load_formal_nc_config(temp_dir: Path):
    from train_precision import load_handoff
    from orbv3_repro.config import load_config

    handoff = load_handoff()
    with (FORMAL_BEFORE_DIR / "nc.toml").open("rb") as handle:
        raw = tomllib.load(handle)
    raw["data"]["manifest_path"] = str(FORMAL_BEFORE_DIR / "data.json")
    raw["runtime"]["output_dir"] = str(temp_dir / "nc_probe_out")
    cfg_path = temp_dir / "nc.toml"
    handoff.write_config(cfg_path, raw)
    return load_config(cfg_path), raw, cfg_path


def cmd_prepare(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    stage_source()
    from orbv3_repro.cli import _seed_everything
    from orbv3_repro.data import build_data_bundle
    from orbv3_repro.models import build_supervised_model

    out_path = Path(args.batches_file).resolve()
    if out_path.is_file() and not args.overwrite:
        payload = torch.load(out_path, map_location="cpu", weights_only=False)
        print(f"Reusing existing probe batches ({len(payload['batches'])} batches) at {out_path}", flush=True)
        return

    with TemporaryDirectory(prefix="e113-probe-prep-") as tmp:
        config, _, _ = load_formal_nc_config(Path(tmp))
        _seed_everything(config.runtime.seed, 0, False)
        model = build_supervised_model(config.model, torch.device("cpu"))
        bundle = build_data_bundle(
            config.data,
            model.system_config,
            seed=config.runtime.seed,
            rank=0,
            world_size=8,
            balance_policy="rebalance",
            task="supervised",
            denoising_config=config.denoising,
        )
        order = bundle.train_sampler._global_order()
        owners = np.load(FORMAL_LAYOUT_NC / "ranks.npy", mmap_mode="r", allow_pickle=False)
        steps = [int(s) for s in args.steps.split(",")] if args.steps else list(DEFAULT_STEPS)
        all_indices: list[int] = []
        per_step_counts: list[int] = []
        for step in steps:
            begin = (step - 1) * 8 * 128
            end = begin + 8 * 128
            selected = order[begin:end][owners[begin:end] == 0].tolist()
            if len(selected) != 128:
                raise RuntimeError(f"Expected 128 rank-0 structures at step {step}, got {len(selected)}")
            all_indices.extend(selected)
            per_step_counts.append(len(selected))

        dataset = bundle.train_loader.dataset
        collate_fn = bundle.train_loader.collate_fn
        subset = torch.utils.data.Subset(dataset, all_indices)
        loader = torch.utils.data.DataLoader(
            subset,
            batch_size=128,
            shuffle=False,
            num_workers=16,
            collate_fn=collate_fn,
        )
        batches = list(loader)
        if len(batches) != len(steps):
            raise RuntimeError(f"Expected {len(steps)} batches, got {len(batches)}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(".tmp.pt")
        torch.save(
            {
                "schema": "e113-nc-probe-batches-v1",
                "steps": steps,
                "rank": 0,
                "structures_per_batch": 128,
                "batches": batches,
            },
            tmp_out,
        )
        tmp_out.replace(out_path)
    elapsed = time.perf_counter() - started
    print(f"Materialized {len(steps)} real full-OMat24 microbatches to {out_path} in {elapsed:.1f}s", flush=True)


def install_custom_3a35(trainer_module, *, include_ragged_dense: bool) -> None:
    from orb_models.forcefield._pet_transformer import FeedForward
    from orb_models.forcefield.kernels.integration import _install_gate
    from orb_models.forcefield.kernels.ffn_gate_op import ffn_gate
    from orb_models.forcefield.kernels.qkv_unbind.install import install as install_qkv_unbind
    from orb_models.forcefield.kernels.final_edge_tail.install import install as install_final_edge_tail

    _install_gate(FeedForward.forward, ffn_gate)
    if include_ragged_dense:
        from orb_models.forcefield.kernels.bucket_ragged import install as install_ragged

        install_ragged(
            efficient=True,
            dense_nc=True,
            dense_nc_ghost=False,
            dense_nc_ghost_small=False,
            widths=(32, 64),
        )
    install_qkv_unbind("nc", report=False)
    install_final_edge_tail(trainer_module, report=True, center=True, shape_sites=False)


def cmd_worker(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    arm = args.arm
    if arm in ARM_SPECS:
        spec = ARM_SPECS[arm]
    elif args.custom_other_experiment is not None:
        env_extra = json.loads(args.custom_env_json) if args.custom_env_json else {}
        spec = {
            "other_experiment": args.custom_other_experiment,
            "kernel_mode": args.custom_kernel_mode or "",
            "env": env_extra,
            "custom_install": None,
            "ckpt_20k": None,
        }
    else:
        raise ValueError(f"Unknown probe arm {arm!r}")

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ["E113_OTHER_EXPERIMENT"] = str(spec["other_experiment"])
    kernel_mode = str(spec["kernel_mode"])
    if kernel_mode:
        os.environ["FIELDSENSE_E113_KERNEL_MODE"] = kernel_mode
        os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/e113-triton-{os.geteuid()}-arm-{arm}")
    else:
        os.environ.pop("FIELDSENSE_E113_KERNEL_MODE", None)
    for k, v in dict(spec["env"]).items():
        os.environ[k] = str(v)

    stage_source()

    if kernel_mode:
        from orb_models import forcefield

        overlay = REPO_ROOT / "model-overlay" / "orb_models" / "forcefield"
        forcefield.__path__.append(str(overlay.resolve(strict=True)))

    if spec["other_experiment"] != "stock":
        sys.path.insert(0, str(REPO_ROOT / "other-optimization"))
        from orbv3_repro.training import trainer as trainer_module
        from runtime import install as install_other_experiment

        install_other_experiment(trainer_module)

    if kernel_mode:
        from orbv3_repro.training import trainer as trainer_module

        if spec["custom_install"] == "3a35_with_dense":
            install_custom_3a35(trainer_module, include_ragged_dense=True)
        elif spec["custom_install"] == "3a35_no_dense":
            install_custom_3a35(trainer_module, include_ragged_dense=False)
        else:
            from orb_models.forcefield.kernels.integration import install as install_kernels

            install_kernels(trainer_module, kernel_mode)

    from orbv3_repro.cli import _seed_everything
    from orbv3_repro.models import build_supervised_model
    from orbv3_repro.provenance import CompositeLogger
    from orbv3_repro.training.checkpoint import CheckpointManager
    from orbv3_repro.training.distributed import initialize_distributed
    from orbv3_repro.training.optim import build_optimizer
    from orbv3_repro.training.precision import configure_training_precision
    from orbv3_repro.training.trainer import Trainer, unwrap_model, wrap_for_training

    precision = configure_training_precision("none")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 must remain disabled in strict FP32 probe")
    if torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("Expected float32_matmul_precision == 'highest'")

    payload_batches = torch.load(args.batches_file, map_location="cpu", weights_only=False)
    steps = payload_batches["steps"]
    batches = payload_batches["batches"]

    with TemporaryDirectory(prefix=f"e113-probe-{arm}-") as tmp:
        tmp_path = Path(tmp)
        config, raw_cfg, _ = load_formal_nc_config(tmp_path)
        distributed = initialize_distributed(replace(config.distributed, enabled=False), "cuda:0")
        device = distributed.device
        _seed_everything(config.runtime.seed, 0, False)
        model = build_supervised_model(config.model, device)
        ckpt_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(ckpt_payload["model"], strict=True)
        del ckpt_payload

        wrapped = wrap_for_training(model, distributed, False)
        optimizer = build_optimizer(config.optimizer, wrapped)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        runtime_cfg = replace(
            config.runtime,
            gradient_clip_norm=0.0,
            verify_distributed_invariants=False,
            verify_sample_ids=False,
            profile_performance=False,
            ema_decay=0.0,
        )
        dummy_data = type("DummyData", (), {"train_loader": (), "validation_loader": None, "train_sampler": None})()
        trainer = Trainer(
            model=wrapped,
            optimizer=optimizer,
            scheduler=None,
            scaler=scaler,
            data=dummy_data,
            runtime=runtime_cfg,
            distributed=distributed,
            checkpoint_manager=CheckpointManager(tmp_path / "ckpts", enabled=False),
            logger=CompositeLogger([]),
            config=raw_cfg,
            config_hash="probe",
            provenance={"precision": precision},
        )
        trainer._strict_fp32_first_step_checked = True
        trainer.ema_model = None
        trainer.scheduler = None
        # Freeze model parameters across all 32 microbatches by making optimizer.step a no-op
        trainer.optimizer.step = lambda *a, **kw: None

        raw_model = unwrap_model(trainer.model)
        initial_weight_norm = sum(
            float(torch.linalg.vector_norm(p.detach().double()).item() ** 2)
            for p in raw_model.parameters()
        )

        # Warmup 1 batch so Triton/lazy caches initialize without affecting measurements
        _ = trainer._train_step([batches[0]])
        torch.cuda.synchronize(device)

        post_warmup_weight_norm = sum(
            float(torch.linalg.vector_norm(p.detach().double()).item() ** 2)
            for p in raw_model.parameters()
        )
        if post_warmup_weight_norm != initial_weight_norm:
            raise RuntimeError("Model weights mutated during no-op optimizer probe!")

        mean_grads: dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, dtype=torch.float64, device=device)
            for name, param in raw_model.named_parameters()
            if param.requires_grad
        }
        batch_records = []
        inv_n = 1.0 / len(batches)

        t0 = time.perf_counter()
        for step_id, batch in zip(steps, batches, strict=True):
            metrics = trainer._train_step([batch])
            sq_norm = torch.zeros((), dtype=torch.float64, device=device)
            for name, param in raw_model.named_parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                g64 = param.grad.detach().to(torch.float64)
                mean_grads[name].add_(g64, alpha=inv_n)
                sq_norm.add_(torch.sum(g64 * g64))
            batch_records.append(
                {
                    "step": int(step_id),
                    "loss": float(metrics["loss"]),
                    "energy_loss": float(metrics["energy_loss"]),
                    "forces_loss": float(metrics["forces_loss"]),
                    "stress_loss": float(metrics["stress_loss"]),
                    "grad_norm": float(torch.sqrt(sq_norm).item()),
                }
            )
        torch.cuda.synchronize(device)
        eval_seconds = time.perf_counter() - t0

        final_weight_norm = sum(
            float(torch.linalg.vector_norm(p.detach().double()).item() ** 2)
            for p in raw_model.parameters()
        )
        if final_weight_norm != initial_weight_norm:
            raise RuntimeError("Model weights mutated during 32-batch gradient evaluation!")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_grads = {name: tensor.cpu() for name, tensor in mean_grads.items()}
    torch.save(cpu_grads, out_dir / f"{arm}.mean_grads.pt")
    summary = {
        "arm": arm,
        "other_experiment": spec["other_experiment"],
        "kernel_mode": kernel_mode,
        "env": spec["env"],
        "checkpoint": str(args.checkpoint),
        "num_batches": len(batches),
        "eval_seconds": eval_seconds,
        "ms_per_batch_single_gpu": 1000.0 * eval_seconds / len(batches),
        "batches": batch_records,
    }
    (out_dir / f"{arm}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[{arm}] finished {len(batches)} batches in {eval_seconds:.1f}s "
        f"({summary['ms_per_batch_single_gpu']:.1f} ms/batch), total elapsed {time.perf_counter() - started:.1f}s",
        flush=True,
    )


def compare_arms(work_dir: Path, arms: list[str], report_out: Path) -> dict[str, object]:
    if "stock" not in arms:
        raise ValueError("Arms list must include 'stock' as reference")

    stock_grads: dict[str, torch.Tensor] = torch.load(
        work_dir / "stock.mean_grads.pt", map_location="cpu", weights_only=False
    )
    stock_summary = json.loads((work_dir / "stock.summary.json").read_text())

    # Load 20k checkpoint weight drifts (w_arm - w_before) where available for alignment check
    before_20k_weights = None
    if CKPT_BEFORE_20K.is_file():
        before_20k_weights = torch.load(CKPT_BEFORE_20K, map_location="cpu", weights_only=False, mmap=True)["model"]

    stock_global_sq = 0.0
    stock_layer_sq: dict[str, float] = defaultdict(float)
    for name, g_ref in stock_grads.items():
        sq = float(torch.sum(g_ref * g_ref).item())
        stock_global_sq += sq
        stock_layer_sq[layer_of(name)] += sq
    stock_global_l2 = math.sqrt(stock_global_sq)

    key_params = (
        "model._token_processor.macros.11.1.edge.w_in.bias",
        "model._token_processor.macros.12.1.edge.w_in.bias",
        "model._token_processor.macros.13.1.edge.w_in.bias",
        "model._token_processor.macros.14.1.edge.w_in.bias",
        "model._token_processor.macros.11.1.node.w_out.bias",
        "model._token_processor.macros.12.1.node.w_out.bias",
        "model._token_processor.macros.13.1.node.w_out.bias",
        "model._token_processor.macros.14.1.node.w_out.bias",
        "model._token_processor.macros.13.1.node.w_out.weight",
        "model._token_processor.macros.14.1.node.w_out.weight",
        "model._token_processor.macros.15.1.node.w_out.weight",
        "model._token_processor.macros.13.2.norm.bias",
        "model._token_processor.macros.14.2.norm.bias",
    )

    comparisons: dict[str, object] = {}
    for arm in arms:
        arm_summary = json.loads((work_dir / f"{arm}.summary.json").read_text())
        if arm == "stock":
            comparisons[arm] = {
                "ms_per_batch_single_gpu": arm_summary["ms_per_batch_single_gpu"],
                "mean_loss": sum(r["loss"] for r in arm_summary["batches"]) / len(arm_summary["batches"]),
                "mean_grad_norm": sum(r["grad_norm"] for r in arm_summary["batches"]) / len(arm_summary["batches"]),
                "global_rel_l2_vs_stock": 0.0,
                "max_abs_grad_diff_vs_stock": 0.0,
            }
            continue

        arm_grads: dict[str, torch.Tensor] = torch.load(
            work_dir / f"{arm}.mean_grads.pt", map_location="cpu", weights_only=False
        )
        loss_abs_diffs = [
            abs(a["loss"] - b["loss"])
            for a, b in zip(arm_summary["batches"], stock_summary["batches"], strict=True)
        ]
        loss_rel_diffs = [
            abs(a["loss"] - b["loss"]) / max(abs(b["loss"]), 1e-30)
            for a, b in zip(arm_summary["batches"], stock_summary["batches"], strict=True)
        ]
        gnorm_rel_diffs = [
            abs(a["grad_norm"] - b["grad_norm"]) / max(abs(b["grad_norm"]), 1e-30)
            for a, b in zip(arm_summary["batches"], stock_summary["batches"], strict=True)
        ]

        diff_global_sq = 0.0
        max_abs_diff = 0.0
        max_abs_param = ""
        layer_diff_sq: dict[str, float] = defaultdict(float)
        param_rel_ranking: list[tuple[float, float, str]] = []
        focused: dict[str, dict[str, float | None]] = {}

        ckpt_arm_path = ARM_SPECS.get(arm, {}).get("ckpt_20k")
        arm_20k_weights = None
        if ckpt_arm_path and Path(ckpt_arm_path).is_file():
            arm_20k_weights = torch.load(ckpt_arm_path, map_location="cpu", weights_only=False, mmap=True)["model"]

        for name, g_ref in stock_grads.items():
            g_arm = arm_grads[name]
            delta = g_arm - g_ref
            d_sq = float(torch.sum(delta * delta).item())
            r_sq = float(torch.sum(g_ref * g_ref).item())
            diff_global_sq += d_sq
            layer_diff_sq[layer_of(name)] += d_sq
            p_max = float(delta.abs().max().item()) if delta.numel() else 0.0
            if p_max > max_abs_diff:
                max_abs_diff = p_max
                max_abs_param = name
            rel = math.sqrt(d_sq / r_sq) if r_sq > 0 else (0.0 if d_sq == 0 else float("inf"))
            if r_sq > 1e-20:
                param_rel_ranking.append((rel, p_max, name))

            if name in key_params:
                cos_with_20k_drift = None
                if before_20k_weights is not None and arm_20k_weights is not None and name in before_20k_weights:
                    # In gradient descent, +delta_g pushes weight in -delta_g direction
                    w_drift = arm_20k_weights[name].detach().double() - before_20k_weights[name].detach().double()
                    denom = float(torch.linalg.vector_norm(delta).item() * torch.linalg.vector_norm(w_drift).item())
                    if denom > 0:
                        cos_with_20k_drift = float(torch.sum((-delta) * w_drift).item() / denom)
                focused[name] = {
                    "rel_l2": rel,
                    "max_abs": p_max,
                    "signed_mean_shift": float(delta.mean().item()),
                    "ref_l2": math.sqrt(r_sq),
                    "arm_l2": float(torch.linalg.vector_norm(g_arm).item()),
                    "cosine_neg_grad_bias_vs_20k_weight_drift": cos_with_20k_drift,
                }

        param_rel_ranking.sort(reverse=True)
        layer_rel = {
            layer: (math.sqrt(d_sq / stock_layer_sq[layer]) if stock_layer_sq[layer] > 0 else 0.0)
            for layer, d_sq in sorted(layer_diff_sq.items())
        }
        top_layers = sorted(layer_rel.items(), key=lambda kv: kv[1], reverse=True)[:16]

        comparisons[arm] = {
            "ms_per_batch_single_gpu": arm_summary["ms_per_batch_single_gpu"],
            "mean_loss_rel_diff_vs_stock": sum(loss_rel_diffs) / len(loss_rel_diffs),
            "max_loss_rel_diff_vs_stock": max(loss_rel_diffs),
            "max_loss_abs_diff_vs_stock": max(loss_abs_diffs),
            "mean_grad_norm_rel_diff_vs_stock": sum(gnorm_rel_diffs) / len(gnorm_rel_diffs),
            "global_rel_l2_vs_stock": math.sqrt(diff_global_sq) / stock_global_l2,
            "max_abs_grad_diff_vs_stock": max_abs_diff,
            "max_abs_grad_diff_param": max_abs_param,
            "top_16_layers_by_rel_l2": [{"layer": k, "rel_l2": v} for k, v in top_layers],
            "top_20_params_by_rel_l2": [
                {"param": name, "rel_l2": rel, "max_abs": p_max}
                for rel, p_max, name in param_rel_ranking[:20]
            ],
            "focused_deep_parameters": focused,
        }
        del arm_grads

    report = {
        "schema": "e113-nc-gradient-drift-report-v1",
        "checkpoint": stock_summary["checkpoint"],
        "num_batches": stock_summary["num_batches"],
        "steps": [r["step"] for r in stock_summary["batches"]],
        "stock_global_mean_grad_l2": stock_global_l2,
        "arms": comparisons,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def cmd_run_all(args: argparse.Namespace) -> None:
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if len(arms) > 8:
        raise ValueError(f"At most 8 arms can run simultaneously on 8 GPUs, got {len(arms)}")
    if "stock" not in arms:
        arms = ["stock", *arms]
        if len(arms) > 8:
            raise ValueError("Arms including 'stock' exceed 8 GPUs")

    cmd_prepare(args)
    work_dir = Path(args.work_dir).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    processes: list[tuple[str, subprocess.Popen, Path]] = []
    for gpu_idx, arm in enumerate(arms):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "4"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        log_path = work_dir / f"{arm}.worker.log"
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "worker",
            "--arm",
            arm,
            "--batches-file",
            str(Path(args.batches_file).resolve()),
            "--checkpoint",
            str(Path(args.checkpoint).resolve()),
            "--output-dir",
            str(work_dir),
        ]
        handle = log_path.open("w")
        proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        processes.append((arm, proc, log_path))
        print(f"Launched [{arm}] on GPU {gpu_idx} (pid={proc.pid})", flush=True)

    failures = []
    for arm, proc, log_path in processes:
        rc = proc.wait()
        if rc != 0:
            failures.append((arm, rc, log_path.read_text()[-4000:]))
        else:
            lines = log_path.read_text().strip().splitlines()
            tail = lines[-1] if lines else ""
            print(f"  OK: {tail}", flush=True)

    if failures:
        for arm, rc, log_tail in failures:
            print(f"=== FAILED [{arm}] rc={rc} ===\n{log_tail}", file=sys.stderr, flush=True)
        raise SystemExit(1)

    report_out = Path(args.report_out).resolve()
    report = compare_arms(work_dir, arms, report_out)
    print(f"\n=== Gradient Drift Summary ({Path(args.checkpoint).name}, {report['num_batches']} batches) ===", flush=True)
    for arm in arms:
        info = report["arms"][arm]
        if arm == "stock":
            print(
                f"  {arm:26s} | reference | {info['ms_per_batch_single_gpu']:6.1f} ms/batch "
                f"| mean_loss={info['mean_loss']:.6e} | mean_gnorm={info['mean_grad_norm']:.6e}",
                flush=True,
            )
        else:
            top_layer = info["top_16_layers_by_rel_l2"][0]
            print(
                f"  {arm:26s} | global_rel_L2={info['global_rel_l2_vs_stock']:.3e} "
                f"| max_abs={info['max_abs_grad_diff_vs_stock']:.3e} "
                f"| loss_rel={info['mean_loss_rel_diff_vs_stock']:.3e} "
                f"| worst_layer={top_layer['layer'].split('._token_processor.')[-1]} ({top_layer['rel_l2']:.3e}) "
                f"| {info['ms_per_batch_single_gpu']:6.1f} ms/batch",
                flush=True,
            )
    if not args.keep_work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--batches-file", default="/dev/shm/e113_nc_probe_batches_32.pt")
    prep.add_argument("--steps", default="", help="Comma-separated step IDs")
    prep.add_argument("--overwrite", action="store_true")

    work = sub.add_parser("worker")
    work.add_argument("--arm", required=True)
    work.add_argument("--batches-file", required=True)
    work.add_argument("--checkpoint", required=True)
    work.add_argument("--output-dir", required=True)
    work.add_argument("--custom-other-experiment")
    work.add_argument("--custom-kernel-mode")
    work.add_argument("--custom-env-json")

    run_all = sub.add_parser("run-all")
    run_all.add_argument("--arms", default=",".join(DEFAULT_8_ARMS))
    run_all.add_argument("--batches-file", default="/dev/shm/e113_nc_probe_batches_32.pt")
    run_all.add_argument("--steps", default="")
    run_all.add_argument("--overwrite", action="store_true")
    run_all.add_argument("--checkpoint", default=str(CKPT_BEFORE_20K))
    run_all.add_argument("--work-dir", default="/dev/shm/e113_nc_probe_work")
    run_all.add_argument("--report-out", required=True)
    run_all.add_argument("--keep-work-dir", action="store_true")

    args = parser.parse_args()
    if args.subcommand == "prepare":
        cmd_prepare(args)
    elif args.subcommand == "worker":
        cmd_worker(args)
    elif args.subcommand == "run-all":
        cmd_run_all(args)


if __name__ == "__main__":
    main()
