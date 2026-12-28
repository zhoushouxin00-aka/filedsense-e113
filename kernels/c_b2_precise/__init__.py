"""Optimized C-phase Precise B2 Edge-FFN and Reverse-Edge R kernels (b2_precise / b2_tf32dg_bf16wg)."""
from .edge_ffn_precise import (
    RMS_EPS,
    edge_ffn_c_b2_precise,
    edge_ffn_c_b2_proj_bf16_gemm,
    edge_ffn_c_b2_proj_tf32dg_bf16wg,
    edge_ffn_c_b2_tf32dg_bf16wg,
    get_c_edge_b2_precise_stats,
    load_c_b2_precise_library,
    reset_c_edge_b2_precise_stats,
)
from .rev_mlp_precise import (
    get_c_rev_b2_precise_stats,
    reset_c_rev_b2_precise_stats,
    rev_mlp_c_b2_precise,
    rev_mlp_c_b2_tf32dg_bf16wg,
)

__all__ = [
    "RMS_EPS",
    "load_c_b2_precise_library",
    "edge_ffn_c_b2_precise",
    "edge_ffn_c_b2_tf32dg_bf16wg",
    "edge_ffn_c_b2_proj_tf32dg_bf16wg",
    "edge_ffn_c_b2_proj_bf16_gemm",
    "get_c_edge_b2_precise_stats",
    "reset_c_edge_b2_precise_stats",
    "rev_mlp_c_b2_precise",
    "rev_mlp_c_b2_tf32dg_bf16wg",
    "get_c_rev_b2_precise_stats",
    "reset_c_rev_b2_precise_stats",
]
