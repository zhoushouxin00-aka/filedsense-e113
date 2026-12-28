"""Opt-in wide C attention using one FP32 QKV materialization."""

from functools import cache

import torch

from ..c_softmax_double.ops import _TORCH_COMMIT, SoftmaxExperiment
from ..shape_routes import capture_site, observe_native_adjoint, record, record_forward_layout
from .ops import _HAS_TRITON, _pack_qkv, native_manual_attention


@cache
def _device_supported(device):
    return torch.cuda.get_device_capability(device) == (12, 0)


def rejection_reason(q, k, v, bias, temperature, *, minimum_width=65):
    if type(q) is not torch.Tensor or q.ndim != 4:
        return "rank"
    batch, heads, width, depth = q.shape
    if not (batch > 0 and (heads, depth) == (8, 32) and minimum_width <= width <= 150
            and q.numel() < 2**31 // 3 and batch * heads * width * width < 2**31):
        return "shape"
    if (not _HAS_TRITON or torch.version.git_version != _TORCH_COMMIT
            or not q.is_cuda or not _device_supported(q.device)):
        return "runtime"
    if (type(temperature) not in (int, float) or temperature != 1.0
            or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32):
        return "precision"
    if not all(type(x) is torch.Tensor and x.device == q.device and x.dtype == torch.float32
               and x.layout == torch.strided and not x.is_neg() and not x.is_conj() and not x._is_zerotensor()
               for x in (q, k, v, bias)):
        return "dtype_or_layout"
    if not torch.is_grad_enabled() or not all(x.requires_grad for x in (q, k, v, bias)):
        return "autograd"
    stride = (3 * width * heads * depth, depth, 3 * heads * depth, 1)
    if (any(x.shape != q.shape or x.stride() != stride for x in (q, k, v))
            or bias.shape != (batch, 1, width, width) or not bias.is_contiguous()):
        return "qkv_or_bias_stride"
    return None


def make_wide_packed_attention(*, native_fallback=native_manual_attention, counts=None, general_rows=False,
                               tiled_rows=False, minimum_width=65, pack_qkv=None, fused_score_bias=False,
                               score_probabilities=None):
    """Try a common QKV pack for the chosen widths and preserve ATen matmuls."""
    if fused_score_bias and score_probabilities is not None:
        raise ValueError("Choose one candidate for the score transform")
    softmax = SoftmaxExperiment("cuda", general_rows=general_rows, tiled_rows=tiled_rows)
    pack = _pack_qkv if pack_qkv is None else pack_qkv
    score_bias = None
    if fused_score_bias:
        from .score_bias import fuse_supported_scores

        score_bias = fuse_supported_scores

    def attention(q, k, v, bias, temperature):
        reason = rejection_reason(q, k, v, bias, temperature, minimum_width=minimum_width)
        if reason is not None:
            record("c_wide_attention", "F", "delegated", reason, (q, k, v, bias))
            if counts is not None:
                counts[reason] += 1
            return native_fallback(q, k, v, bias, temperature)
        batch, heads, width, depth = q.shape
        site = capture_site()
        origin = record_forward_layout("c_wide_attention", "custom_graph", "packed_qkv_native_matmuls",
                                       (q, k, v, bias), site=site)
        q, k, v = pack(q, k, v).reshape(3, batch * heads, width, depth).unbind(0)
        score_product = torch.bmm(q, k.transpose(-2, -1))
        scores = score_product.unflatten(0, (batch, heads))
        if score_probabilities is not None:
            probability = score_probabilities(scores, bias)
        else:
            logits = scores / (depth**0.5) + bias if score_bias is None else score_bias(scores, bias)
            if 32 <= width < 128 or general_rows:
                if counts is not None:
                    counts["packed_custom_softmax" if 32 <= width < 128 else "packed_general_softmax"] += 1
                probability = softmax(logits)
            else:
                if counts is not None:
                    counts["packed_native_softmax"] += 1
                probability = logits.softmax(-1)
        value_product = torch.bmm(probability.flatten(0, 1), v)
        if site is not None:
            geometry = batch, width, origin
            observe_native_adjoint(score_product, "BmmBackward0", "c_wide_attention", "aten_score_bmm",
                                   ("query", "transposed_key"), site=site, context=geometry)
            observe_native_adjoint(value_product, "BmmBackward0", "c_wide_attention", "aten_value_bmm",
                                   ("probability", "value"), site=site, context=geometry)
        return value_product.unflatten(0, (batch, heads))

    return attention
