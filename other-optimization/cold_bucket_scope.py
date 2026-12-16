"""Opt-in permission for exactly one native precision-verified training microbatch."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
import os
from pathlib import Path
import sys

import torch


TRIAL = "E113_BUCKET_COLD_DISPATCH_TRIAL"
NATIVE_TRAINER_SHA256 = "85f24ef440380808d2896f1dfc1470b69fc3a7e4613ffc14c5e9fbd7172ab7b6"
AMP_CONTRACT = "strict-fp32-v1"
TF32_CONTRACT = "cuda-tf32-v1"
ALLOWED_PRESETS = {
    "nc": {
        "typed-norm-parallel-buckets",
        "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts-worker-layout-fused-update-worker-topology-reverse-single-metric-nc-async-checks-gc-freeze",
        "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts-worker-layout-fused-update-worker-topology-counts-gc-freeze",
        "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts-worker-layout-fused-update-gc-freeze",
        "layout-norm-metric-parallel-buckets-bounded-clip-update-stream-host-counts-fused-update-gc-freeze",
    },
    "c": {
        "layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm-gc-freeze-gc-trace",
        "layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm-gc-freeze",
        "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts-worker-layout-fused-update-single-metric-exact-reverse-norm-gc-freeze",
        "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts-worker-layout-fused-update-worker-topology-reverse-single-metric-exact-reverse-norm-gc-freeze",
        "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts-worker-layout-fused-update-worker-topology-reverse-single-metric-nc-async-checks-exact-reverse-norm-gc-freeze",
        "layout-norm-metric-parallel-buckets-update-stream-bounded-clip-host-counts-worker-layout-fused-update-worker-topology-reverse-single-metric-nc-async-checks-exact-reverse-norm-batch-normalizer-readback-gc-freeze",
    },
}
PRESETS = {
    "nc": "typed-norm-parallel-buckets",
    "c": "layout-norm-metric-parallel-buckets-update-stream-exact-reverse-norm-gc-freeze-gc-trace",
}
ACCUMULATION = {"nc": 1, "c": 2}
GRAPH = {"nc": "nc_r8_with_aten_fast_f32", "c": "c_r8_bucket_input_adjoint"}
MODES = {
    "nc": ("gate+neighborhood+pack+ragged-nc-ghost-small+edge-readout+joint-input-pack+qkv-unbind-nc+"
           "reverse-pair-nc+final-edge-tail+final-center-nc+edge-ffn-residual-nc+reverse-pair-forward-nc+"
           "reverse-affine-large-nc+reverse-pair-raw-nc"),
    "c": ("gate-accum+neighborhood+rms2-prune-large+ragged32+manual-deep+reverse-norm-rows+silu-adjoint+"
          "qkv-unbind+geometry-cat+c-input-adjoint+rms-outer-columns+softmax-double-c+reverse-affine-small-c+"
          "dense-w32-four-warps-c"),
}
OPTIONAL_NC_TRIALS = {
    "E113_NC_TRY_FINAL_CENTER_1Q_ALL",
    "E113_NC_TRY_SELF_ADJOINT_GHOST",
    "E113_NC_TRY_COMPACT_GHOST_NORM",
    "E113_NC_TRY_GHOST_TILE32",
    "E113_NC_TRY_LIVE_OUTPUT_ALL",
    "E113_NC_TRY_GEOMETRY_GROUP",
    "E113_NC_TRY_FFN_RMS_RESIDUAL",
    "E113_NC_TRY_RMS_NORM_COLUMNS",
    "E113_NC_TRY_EDGE_GATE_BIAS_EXACT",
    "E113_NC_TRY_REVERSE_SILU_BIAS",
    "E113_NC_TRY_UNPADDED_ATTENTION",
}
OPTIONAL_C_TRIALS = {
    "E113_TRY_C_CUDA_ATTENTION_ALL",
    "E113_TRY_C_UNPADDED_ATTENTION",
    "E113_TRY_C_DEEP_CACHED_FUSED_VJP",
    "E113_TRY_C_EDGE_READOUT",
    "E113_TRY_C_FAST_BUCKET_PACK",
    "E113_TRY_C_FINAL_EDGE_CENTER",
    "E113_TRY_C_FUSED_ATTENTION_SCORE_BIAS",
    "E113_TRY_C_REVERSE_AFFINE_SMALL_TAIL",
    "E113_TRY_C_RMS_EXACT_TERMINAL",
    "E113_TRY_C_RMS_INPUT_VJP",
    "E113_TRY_C_RUNTIME_WIDTH_PACK",
    "E113_TRY_C_SOFTMAX_GENERAL_ROWS",
    "E113_TRY_C_SOFTMAX_TILED_ROWS",
    "E113_TRY_C_W32_NATIVE_PREFIX",
}
TRIALS = {
    "nc": {"E113_NC_TRY_FINAL_CENTER_ALL_WIDTHS", "E113_NC_TRY_PHYSICAL_BIAS_CACHE",
           "E113_NC_TRY_REVERSE_PAIR_EXACT_FAST_VJP", "E113_TRY_EDGE_RESIDUAL_ALL_ROWS"},
    "c": {"E113_TRY_C_REVERSE_AFFINE_SMALL_TAIL"},
}


@dataclass
class Step:
    trainer: object
    pending: object = None
    verified: int = 0
    consumed: int = 0
    executing: bool = False


def verify_native_trainer(trainer_module):
    path = Path(trainer_module.__file__).resolve(strict=True)
    if sha256(path.read_bytes()).hexdigest() != NATIVE_TRAINER_SHA256:
        raise RuntimeError("Cold bucket dispatch requires the pinned native Trainer source")
    return path


def precision_ready(trainer, phase):
    from orbv3_repro.training.precision import _strict_fp32_errors, precision_state

    distributed = trainer.distributed
    ready = trainer.provenance.get("precision", {})
    ranks = set(map(str, range(distributed.world_size)))
    rank_state = ready.get("rank_verification", {})
    model_gate = ready.get("initial_model_tensor_gate", {})
    seen = {str(state.get("rank")) for state in rank_state.get("states", ())}
    state = precision_state()
    contract = ready.get("contract")
    strict_ok = (
        contract == AMP_CONTRACT
        and ready.get("strict_fp32") is True
        and not _strict_fp32_errors(state)
    )
    tf32_ok = (
        contract == TF32_CONTRACT
        and ready.get("strict_fp32") is False
        and state.get("default_dtype") == "torch.float32"
        and state.get("float32_matmul_precision") == "high"
        and state.get("cuda_matmul_allow_tf32") is True
        and state.get("cudnn_allow_tf32") is True
        and state.get("cuda_autocast_enabled") is False
    )
    if (distributed.device.type != "cuda" or not distributed.enabled or distributed.world_size != 8
            or trainer.runtime.amp_dtype != "none" or trainer.scaler.is_enabled()
            or trainer.runtime.compile_model or trainer.runtime.gradient_accumulation_steps != ACCUMULATION[phase]
            or not (strict_ok or tf32_ok)
            or rank_state.get("world_size") != 8 or rank_state.get("status") != "passed" or seen != ranks
            or model_gate.get("status") != "passed" or model_gate.get("world_size") != 8
            or set(model_gate.get("floating_elements_by_rank", {})) != ranks
            or any(count < 1 for count in model_gate.get("floating_elements_by_rank", {}).values())):
        raise RuntimeError("Cold bucket dispatch requires native rank and initial-model FP32/TF32 evidence")


def exact_batch_site(frame, native_path, trainer, value, label, index):
    code = frame.f_code
    local = frame.f_locals
    return (code.co_filename == str(native_path) and code.co_name == "_train_step"
            and code.co_firstlineno == 792 and local.get("self") is trainer
            and local.get("strict_fp32_first_step") is True and local.get("batch") is value
            and local.get("microbatch_index") == index
            and label == f"first training microbatch {index} batch")


def verify_gate_result(result, label, distributed):
    sizes = result.get("floating_elements_by_rank", {})
    if (result.get("status") != "passed" or result.get("label") != label
            or result.get("world_size") != distributed.world_size
            or set(sizes) != set(map(str, range(distributed.world_size)))
            or any(type(value) is not int or value < 1 for value in sizes.values())):
        raise RuntimeError("The actual prepared microbatch has no complete native per-rank FP32 proof")


class ColdScope:
    def __init__(self, trainer_module, active, phase, record):
        self.active = active
        self.phase = phase
        self.record = record
        self.scope = ContextVar("cold_bucket_native_batch", default=None)
        native_path = verify_native_trainer(trainer_module)
        original_gate = trainer_module.verify_fp32_tensors_across_ranks

        @wraps(original_gate)
        def gate(value, *, label, distributed):
            result = original_gate(value, label=label, distributed=distributed)
            step = self.scope.get()
            if step is None or not exact_batch_site(
                sys._getframe(1), native_path, step.trainer, value, label, step.verified,
            ):
                return result
            if distributed is not step.trainer.distributed or step.pending is not None or step.executing:
                raise RuntimeError("Overlapping or unexpected native cold batch verification")
            verify_gate_result(result, label, distributed)
            step.pending = value
            step.verified += 1
            return result

        trainer_module.verify_fp32_tensors_across_ranks = gate

    def run(self, trainer, train_step, args, kwargs):
        precision_ready(trainer, self.phase)
        model = trainer.model
        if "forward" in vars(model):
            raise RuntimeError("Cold bucket dispatch requires the unmodified top-level model forward")
        original_forward = model.forward
        step = Step(trainer)

        @wraps(original_forward)
        def forward(*inputs, **options):
            if self.scope.get() is not step:
                return original_forward(*inputs, **options)
            if step.executing:
                raise RuntimeError("Cold bucket dispatch cannot consume a reentrant top-level forward")
            if step.pending is None:
                return original_forward(*inputs, **options)
            if len(inputs) != 1 or options or inputs[0] is not step.pending:
                raise RuntimeError("The model forward did not consume the same prepared microbatch")
            batch, step.pending = step.pending, None
            step.executing = True
            token = self.active.set(True)
            try:
                result = original_forward(*inputs, **options)
            finally:
                step.executing = False
                self.active.reset(token)
            self.record("cold_bucket_scope", "F", "delegated", GRAPH[self.phase],
                        (batch.node_features["positions"],), context=(step.consumed, ACCUMULATION[self.phase]))
            step.consumed += 1
            return result

        token = self.scope.set(step)
        try:
            model.forward = forward
            result = train_step(trainer, *args, **kwargs)
            if (step.pending is not None or step.verified != ACCUMULATION[self.phase]
                    or step.consumed != step.verified or trainer._strict_fp32_first_step_checked is not True):
                raise RuntimeError("Cold step did not complete every native microbatch check and forward")
            return result
        finally:
            if vars(model).get("forward") is forward:
                del model.forward
            self.scope.reset(token)


def configure(trainer_module, active, phase, *, exact_graph):
    selected = {key: value for key, value in os.environ.items() if key.startswith("E113_") and "_TRY_" in key}
    if phase == "nc":
        extra_ok = set(selected) >= TRIALS["nc"] and (set(selected) - TRIALS["nc"]) <= OPTIONAL_NC_TRIALS and all(v == "1" for v in selected.values())
    elif phase == "c":
        extra_ok = set(selected) >= TRIALS["c"] and (set(selected) - TRIALS["c"]) <= OPTIONAL_C_TRIALS and all(v == "1" for v in selected.values())
    else:
        extra_ok = selected == dict.fromkeys(TRIALS.get(phase, ()), "1")
    if (phase not in PRESETS or not exact_graph or os.getenv("E113_OTHER_EXPERIMENT") not in ALLOWED_PRESETS[phase]
            or os.getenv("FIELDSENSE_E113_KERNEL_MODE") != MODES[phase]
            or os.getenv("E113_FIXED_BALANCE") not in {"t16-t17-full-epoch", "unpadded-full-epoch"}
            or not extra_ok):
        raise ValueError("Cold dispatch is limited to the sealed NC and C R8 candidate graphs")
    from orb_models.forcefield.kernels.shape_routes import record

    return ColdScope(trainer_module, active, phase, record)
