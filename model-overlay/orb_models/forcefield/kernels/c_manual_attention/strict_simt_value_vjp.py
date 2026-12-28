"""Shared-load strict FP32 products for the cached value adjoint."""

import torch
import triton
import triton.language as tl


VALUE_VJP_SCHEDULES = {
    "shared": (64, 4),
    "split64-w4": (64, 4),
    "split64-w8": (64, 8),
    "split32-w8": (32, 8),
}


@triton.jit(do_not_specialize=("width", "upstream_batch_stride", "upstream_token_stride"))
def _value_adjoint(upstream, probability, value, out_probability, out_value, width,
                   upstream_batch_stride, upstream_token_stride, TILE: tl.constexpr):
    batch_head = tl.program_id(0)
    batch, head = batch_head // 8, batch_head % 8
    token = tl.arange(0, TILE)
    feature = tl.arange(0, 32)
    live = token < width
    matrix_mask = live[:, None] & live[None, :]
    matrix_offset = (batch_head * width + token[:, None]) * width + token[None, :]
    value_offset = ((batch * width + token[:, None]) * 24 + head) * 32 + feature[None, :]
    upstream_offset = (batch_head * upstream_batch_stride
                       + token[:, None] * upstream_token_stride + feature[None, :])
    g = tl.load(upstream + upstream_offset, live[:, None], other=0.0)
    p = tl.load(probability + matrix_offset, matrix_mask, other=0.0)
    v = tl.load(value + value_offset, live[:, None], other=0.0)
    grad_p = tl.dot(g, tl.trans(v), input_precision="ieee", out_dtype=tl.float32)
    grad_v = tl.dot(tl.trans(p), g, input_precision="ieee", out_dtype=tl.float32)
    tl.store(out_probability + matrix_offset, grad_p, matrix_mask)
    output_offset = (batch_head * width + token[:, None]) * 32 + feature[None, :]
    tl.store(out_value + output_offset, grad_v, live[:, None])


@triton.jit(do_not_specialize=("width", "upstream_batch_stride", "upstream_token_stride"))
def _split_value_adjoint(upstream, probability, value, out_probability, out_value, width,
                         upstream_batch_stride, upstream_token_stride, ROWS: tl.constexpr):
    batch_head, tile = tl.program_id(0), tl.program_id(1)
    batch, head = batch_head // 8, batch_head % 8
    token = tl.arange(0, 64)
    feature = tl.arange(0, 32)
    output_row = (tile % (64 // ROWS)) * ROWS + tl.arange(0, ROWS)
    live_token, live_output = token < width, output_row < width
    upstream_base = batch_head * upstream_batch_stride + feature[None, :]
    # Each CTA computes one product while retaining the full contraction dimension.
    if tile < 64 // ROWS:
        gp_offset = upstream_base + output_row[:, None] * upstream_token_stride
        gp = tl.load(upstream + gp_offset, live_output[:, None], other=0.0)
        value_offset = ((batch * width + token[:, None]) * 24 + head) * 32 + feature[None, :]
        v = tl.load(value + value_offset, live_token[:, None], other=0.0)
        result_p = tl.dot(gp, tl.trans(v), input_precision="ieee", out_dtype=tl.float32)
        output_p = (batch_head * width + output_row[:, None]) * width + token[None, :]
        tl.store(out_probability + output_p, result_p, live_output[:, None] & live_token[None, :])
    else:
        gv_offset = upstream_base + token[:, None] * upstream_token_stride
        gv = tl.load(upstream + gv_offset, live_token[:, None], other=0.0)
        probability_offset = (batch_head * width + token[:, None]) * width + output_row[None, :]
        p = tl.load(probability + probability_offset, live_token[:, None] & live_output[None, :], other=0.0)
        result_v = tl.dot(tl.trans(p), gv, input_precision="ieee", out_dtype=tl.float32)
        output_v = (batch_head * width + output_row[:, None]) * 32 + feature[None, :]
        tl.store(out_value + output_v, result_v, live_output[:, None])


def eligible(upstream, probability, value):
    if (value.ndim != 4 or not value.is_cuda or torch.is_autocast_enabled("cuda")
            or torch.backends.cuda.matmul.allow_tf32):
        return False
    batch, heads, width, channels = value.shape
    return (
        (heads, channels) == (8, 32) and width in (62, 63, 64)
        and upstream.shape == (batch * heads, width, channels)
        and probability.shape == (batch * heads, width, width) and probability.is_contiguous()
        and value.stride() == (3 * width * 8 * 32, 32, 3 * 8 * 32, 1)
        and upstream.stride(-1) == 1 and probability.numel() < 2**31
        and sum((size - 1) * stride for size, stride in zip(upstream.shape, upstream.stride())) < 2**31
        and all(type(tensor) is torch.Tensor and tensor.device == value.device and tensor.dtype == torch.float32
                and tensor.layout == torch.strided and not tensor.is_neg() and not tensor.is_conj()
                and not tensor._is_zerotensor() for tensor in (upstream, probability, value))
    )


def launch_value_vjp(upstream, probability, value, *, schedule="shared"):
    rows, warps = VALUE_VJP_SCHEDULES[schedule]
    batch, heads, width, channels = value.shape
    grad_probability = probability.new_empty(probability.shape)
    grad_value = value.new_empty((batch * heads, width, channels))
    args = upstream, probability, value, grad_probability, grad_value, width, *upstream.stride()[:2]
    if schedule == "shared":
        _value_adjoint[(batch * heads,)](*args, 64, num_warps=warps, enable_fp_fusion=False)
    else:
        _split_value_adjoint[(batch * heads, 2 * (64 // rows))](
            *args, rows, num_warps=warps, enable_fp_fusion=False,
        )
    return grad_probability, grad_value
