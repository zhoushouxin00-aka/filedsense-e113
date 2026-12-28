"""Optional entry point for the E113 conservative attention experiment."""

import torch

from .c_manual_attention.ops import _HAS_TRITON, c_manual_attention as _experimental_attention, native_manual_attention
from .c_manual_attention.strict_simt_autograd import manual_fused_attention, manual_fused_saved_attention
from .c_manual_attention.strict_simt_training import manual_fused_deep_attention

__all__ = ["c_manual_attention", "manual_fused_attention", "manual_fused_saved_attention", "manual_fused_deep_attention"]


def _supported_inputs(q, k, v, bias, temperature):
    inputs = q, k, v, bias
    if (not _HAS_TRITON or type(temperature) not in (int, float) or temperature != 1.0
            or not all(type(x) is torch.Tensor and x.is_cuda and x.layout == torch.strided
                       and x.dtype == torch.float32 and not x.is_conj() and not x.is_neg() for x in inputs)
            or any(x.device != q.device for x in inputs)
            or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32
            or q.ndim != 4 or q.shape != k.shape or q.shape != v.shape):
        return False
    batch, heads, width, depth = q.shape
    stride = (3 * width * heads * depth, depth, 3 * heads * depth, 1)
    return (batch >= 90 and 60 <= width <= 160 and (heads, depth) == (8, 32)
            and batch * heads * width * width < 2**31
            and all(x.stride() == stride for x in (q, k, v))
            and bias.shape == (batch, 1, width, width) and bias.is_contiguous())


def c_manual_attention(q, k, v, bias, temperature):
    """Use the measured C large-bucket route on the exact production layout."""
    if _supported_inputs(q, k, v, bias, temperature):
        return _experimental_attention(q, k, v, bias, temperature)
    return native_manual_attention(q, k, v, bias, temperature)
