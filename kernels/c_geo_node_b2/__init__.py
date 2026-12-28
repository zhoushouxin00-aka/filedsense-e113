"""C-Stage Geometry G (15 grouped blocks) & Node-FFN (D=1024) double-backward kernels."""

from .geo_b2 import (
    CGeoB2Plan,
    format_c_geo_b2_stats,
    get_c_geo_b2_stats,
    prepare_c_geo_b2,
    reset_c_geo_b2_stats,
    run_c_geo_b2_block,
)
from .node_ffn_b2 import (
    RMS_EPS,
    bf16_mm_f32,
    format_c_node_ffn_stats,
    get_c_node_ffn_stats,
    load_c_geo_node_b2_library,
    node_ffn_c_b2_tf32dg_bf16wg,
    reset_c_node_ffn_stats,
)

__all__ = [
    "CGeoB2Plan",
    "RMS_EPS",
    "bf16_mm_f32",
    "format_c_geo_b2_stats",
    "format_c_node_ffn_stats",
    "get_c_geo_b2_stats",
    "get_c_node_ffn_stats",
    "load_c_geo_node_b2_library",
    "node_ffn_c_b2_tf32dg_bf16wg",
    "prepare_c_geo_b2",
    "reset_c_geo_b2_stats",
    "reset_c_node_ffn_stats",
    "run_c_geo_b2_block",
]
