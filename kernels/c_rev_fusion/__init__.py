"""Stage-3 Fusion #1: C-phase Fused Reverse-Edge LayerNorm(512) + MLP + Residual."""
from .rev_fusion_c import (
    REV_FUSION_OP_COUNTS,
    format_c_rev_fusion_stats,
    get_c_rev_fusion_stats,
    load_c_rev_fusion_library,
    reset_c_rev_fusion_stats,
    rev_fusion_c_b2_fused_ln,
    rev_fusion_c_b2_fused_ln_raw,
    rev_fusion_c_b2_tf32dg_bf16wg,
)

__all__ = [
    "REV_FUSION_OP_COUNTS",
    "load_c_rev_fusion_library",
    "rev_fusion_c_b2_fused_ln",
    "rev_fusion_c_b2_fused_ln_raw",
    "rev_fusion_c_b2_tf32dg_bf16wg",
    "get_c_rev_fusion_stats",
    "reset_c_rev_fusion_stats",
    "format_c_rev_fusion_stats",
]
