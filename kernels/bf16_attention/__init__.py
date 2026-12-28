"""BF16-resident NC LocalAttention kernels."""
from .nc_attn_block import (
    BYTES_PER_TOKEN,
    SAVED_BYTES_PER_TOKEN,
    VARIANTS,
    load_bf16_attention_library,
    make_synthetic_csr,
    nc_attention_bf16_full,
    nc_attention_bf16_proj,
    nc_attention_block,
    nc_attention_fp64_ref,
)

__all__ = [
    "BYTES_PER_TOKEN",
    "SAVED_BYTES_PER_TOKEN",
    "VARIANTS",
    "load_bf16_attention_library",
    "make_synthetic_csr",
    "nc_attention_bf16_full",
    "nc_attention_bf16_proj",
    "nc_attention_block",
    "nc_attention_fp64_ref",
]
