"""C-phase BF16-B2 LocalAttention (TF32/FP32 Fwd+B1, BF16-TC & BF16-resident B2)."""
from .attn_c import (
    c_attention_bf16_b2,
    c_attention_fp32_actual,
    c_attention_fp64_ref,
    c_attention_tf32_actual,
    get_c_attn_bf16_b2_stats,
    load_c_bf16_attn_library,
    reset_c_attn_bf16_b2_stats,
)

__all__ = [
    "c_attention_bf16_b2",
    "c_attention_fp32_actual",
    "c_attention_fp64_ref",
    "c_attention_tf32_actual",
    "get_c_attn_bf16_b2_stats",
    "load_c_bf16_attn_library",
    "reset_c_attn_bf16_b2_stats",
]
