"""e113_sm120 — SM120 (Blackwell) Mixed-Precision & Strict-FP32 Inference SDK for FieldSense E113.

1-line training acceleration::

    import e113_sm120
    e113_sm120.enable("c-sm120")      # Conservative (C-stage), 5M to 1.16B
    e113_sm120.enable("nc-bf16")      # Non-conservative (NC-stage)

Context-scoped acceleration::

    with e113_sm120.accelerated("c-sm120"):
        ...

Strict IEEE-754 FP32 inference & fast periodic graph construction::

    e113_sm120.enable_fp32_inference(model)
    e113_sm120.install_fast_graph()

Standalone twice-differentiable (``create_graph=True`` ready) functional ops::

    y = e113_sm120.sm120_swiglu_ffn(x, gamma, w1, b1, w2, b2, mode="auto")
    y = e113_sm120.sm120_silu_mlp(x, w1, b1, w2, b2, mode="act_quant")
    o = e113_sm120.sm120_local_attention(qkv, log_cutoff, csr_meta, prec_mode="3xtf32")
    dw = e113_sm120.sm120_wgrad(grad_out, inp)
    z, x_skip = e113_sm120.sm120_rmsnorm_residual(x, gamma)
"""
from __future__ import annotations

from .accelerate import (
    EnableResult,
    accelerated,
    current_policy,
    current_preset,
    disable,
    enable,
)
from .build import audit_cubin_zero_spill, build_all
from .device import device_info, is_available
from .eval_fp32 import (
    apply_fast_fp32_model_hook,
    disable_fast_fp32_inference,
    enable_fast_fp32_inference,
    fast_fp32_inference,
    is_fast_fp32_enabled,
    verify_efs_parity,
)
from .fast_graph import (
    build_atom_graph_fast,
    build_batched_graphs,
    build_batched_rotated_graphs,
    fast_graph_context,
    install_fast_graph,
    uninstall_fast_graph,
)
from .modules import SM120SiLUMLP, SM120SwiGLUFFN
from .ops import (
    build_csr_meta,
    resolve_sm_sched_mode,
    resolve_swiglu_mode,
    sm120_dual_wgrad,
    sm120_local_attention,
    sm120_rev_silu_mlp,
    sm120_rmsnorm_residual,
    sm120_silu_mlp,
    sm120_swiglu_ffn,
    sm120_wgrad,
)
from .presets import PRESETS, PresetSpec, build_policy, get_preset, list_presets
from .telemetry import format_summary, print_summary, reset_telemetry, telemetry

# Clean ergonomic aliases
enable_fp32_inference = enable_fast_fp32_inference
disable_fp32_inference = disable_fast_fp32_inference

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Device & availability
    "is_available",
    "device_info",
    # 1-line training acceleration & presets
    "enable",
    "disable",
    "accelerated",
    "current_preset",
    "current_policy",
    "EnableResult",
    "PRESETS",
    "PresetSpec",
    "list_presets",
    "get_preset",
    "build_policy",
    # Strict IEEE-754 FP32 inference & fast periodic graph
    "enable_fp32_inference",
    "disable_fp32_inference",
    "enable_fast_fp32_inference",
    "disable_fast_fp32_inference",
    "is_fast_fp32_enabled",
    "fast_fp32_inference",
    "apply_fast_fp32_model_hook",
    "verify_efs_parity",
    "install_fast_graph",
    "uninstall_fast_graph",
    "fast_graph_context",
    "build_atom_graph_fast",
    "build_batched_graphs",
    "build_batched_rotated_graphs",
    # Telemetry
    "telemetry",
    "reset_telemetry",
    "format_summary",
    "print_summary",
    # Build system
    "build_all",
    "audit_cubin_zero_spill",
    # Standalone twice-differentiable functional ops
    "sm120_swiglu_ffn",
    "sm120_silu_mlp",
    "sm120_rev_silu_mlp",
    "sm120_local_attention",
    "sm120_wgrad",
    "sm120_dual_wgrad",
    "sm120_rmsnorm_residual",
    "build_csr_meta",
    "resolve_swiglu_mode",
    "resolve_sm_sched_mode",
    # Drop-in nn.Module wrappers
    "SM120SwiGLUFFN",
    "SM120SiLUMLP",
]
