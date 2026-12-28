"""BF16-resident activations prototype for the NC edge-FFN block (sm_120)."""
from .edge_ffn import (
    BYTES_PER_ROW,
    OP_COUNTS,
    SAVED_BYTES_PER_ROW,
    VARIANTS,
    edge_ffn_bf16_fused_gate,
    edge_ffn_bf16_resident,
    edge_ffn_fp32_actual,
    edge_ffn_fp64_ref,
    edge_ffn_tf32_cublas,
    estimate_bytes,
    get_bf16_fused_gate_stats,
    load_bf16_resident_library,
    run_variant,
    set_matmul_mode,
)

__all__ = [
    "BYTES_PER_ROW",
    "OP_COUNTS",
    "SAVED_BYTES_PER_ROW",
    "VARIANTS",
    "edge_ffn_bf16_fused_gate",
    "edge_ffn_bf16_resident",
    "edge_ffn_fp32_actual",
    "edge_ffn_fp64_ref",
    "edge_ffn_tf32_cublas",
    "estimate_bytes",
    "get_bf16_fused_gate_stats",
    "load_bf16_resident_library",
    "run_variant",
    "set_matmul_mode",
]
