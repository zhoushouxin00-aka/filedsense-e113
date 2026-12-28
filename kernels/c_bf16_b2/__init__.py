"""C-phase (double-backward) BF16-B2 edge-FFN and Reverse-Edge R blocks (TF32/FP32 Fwd+B1, BF16-resident B2)."""
from .edge_ffn_c import (
    RMS_EPS,
    edge_ffn_c_bf16_b2,
    edge_ffn_c_fp32_actual,
    edge_ffn_c_fp64_ref,
    edge_ffn_c_tf32_actual,
    get_c_bf16_b2_stats,
    load_c_bf16_b2_library,
    reset_c_bf16_b2_stats,
)
from .rev_mlp_c import (
    get_c_rev_bf16_b2_stats,
    reset_c_rev_bf16_b2_stats,
    rev_mlp_c_bf16_b2,
    rev_mlp_c_fp32_actual,
    rev_mlp_c_fp64_ref,
    rev_mlp_c_tf32_actual,
)

__all__ = [
    "RMS_EPS",
    "edge_ffn_c_bf16_b2",
    "edge_ffn_c_fp32_actual",
    "edge_ffn_c_fp64_ref",
    "edge_ffn_c_tf32_actual",
    "get_c_bf16_b2_stats",
    "get_c_rev_bf16_b2_stats",
    "load_c_bf16_b2_library",
    "reset_c_bf16_b2_stats",
    "reset_c_rev_bf16_b2_stats",
    "rev_mlp_c_bf16_b2",
    "rev_mlp_c_fp32_actual",
    "rev_mlp_c_fp64_ref",
    "rev_mlp_c_tf32_actual",
]
