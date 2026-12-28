"""Compute strict FP32 score VJPs in one launch with the native BMM layouts."""

import torch
import triton
import triton.language as tl


SCORE_VJP_SCHEDULES = {
    "shared-w4": (64, 4),
    "shared-w8": (64, 8),
    "shared-w64-aligned-w4": (64, 4),
    "split64-w4": (64, 4),
    "split64-w8": (64, 8),
    "split32-w4": (32, 4),
    "split32-w8": (32, 8),
}


@triton.jit
def _projection_offset(batch_head, token, feature, width, PACKED: tl.constexpr, KEY: tl.constexpr):
    if PACKED:
        if KEY:
            return (batch_head * 32 + feature) * width + token
        return (batch_head * width + token) * 32 + feature
    batch, head = batch_head // 8, batch_head % 8
    return ((batch * width + token) * 24 + head) * 32 + feature


@triton.jit(do_not_specialize=("width",))
def _score_adjoint(scores, q, kt, out_q, out_kt, width, ROWS: tl.constexpr, PACKED: tl.constexpr):
    batch_head, tile = tl.program_id(0), tl.program_id(1)
    token = tl.arange(0, 64)
    feature = tl.arange(0, 32)
    out_row = (tile % (64 // ROWS)) * ROWS + tl.arange(0, ROWS)
    valid_token, valid_output = token < width, out_row < width
    if tile < 64 // ROWS:
        row_offset = (batch_head * width + out_row[:, None]) * width + token[None, :]
        score_rows = tl.load(scores + row_offset, valid_output[:, None] & valid_token[None, :], 0.0)
        key_offset = _projection_offset(batch_head, token[:, None], feature[None, :], width, PACKED, True)
        key = tl.load(kt + key_offset, valid_token[:, None], 0.0)
        dq = tl.dot(score_rows, key, input_precision="ieee", out_dtype=tl.float32)
        dq_offset = (batch_head * width + out_row[:, None]) * 32 + feature[None, :]
        tl.store(out_q + dq_offset, dq, valid_output[:, None])
    else:
        column_offset = (batch_head * width + token[:, None]) * width + out_row[None, :]
        score_columns = tl.load(scores + column_offset, valid_token[:, None] & valid_output[None, :], 0.0)
        query_offset = _projection_offset(batch_head, token[:, None], feature[None, :], width, PACKED, False)
        query = tl.load(q + query_offset, valid_token[:, None], 0.0)
        dkt = tl.dot(tl.trans(query), score_columns, input_precision="ieee", out_dtype=tl.float32)
        dkt_offset = (batch_head * 32 + feature[:, None]) * width + out_row[None, :]
        tl.store(out_kt + dkt_offset, dkt, valid_output[None, :])


@triton.jit(do_not_specialize=("width",))
def _score_shared_adjoint(scores, q, kt, out_q, out_kt, width, PACKED: tl.constexpr):
    batch_head = tl.program_id(0)
    token = tl.arange(0, 64)
    feature = tl.arange(0, 32)
    valid = token < width
    offset = (batch_head * width + token[:, None]) * width + token[None, :]
    grad = tl.load(scores + offset, valid[:, None] & valid[None, :], 0.0)

    key_offset = _projection_offset(batch_head, token[:, None], feature[None, :], width, PACKED, True)
    key = tl.load(kt + key_offset, valid[:, None], 0.0)
    dq = tl.dot(grad, key, input_precision="ieee", out_dtype=tl.float32)
    dq_offset = (batch_head * width + token[:, None]) * 32 + feature[None, :]
    tl.store(out_q + dq_offset, dq, valid[:, None])

    query_offset = _projection_offset(batch_head, token[:, None], feature[None, :], width, PACKED, False)
    query = tl.load(q + query_offset, valid[:, None], 0.0)
    dkt = tl.dot(tl.trans(query), grad, input_precision="ieee", out_dtype=tl.float32)
    dkt_offset = (batch_head * 32 + feature[:, None]) * width + token[None, :]
    tl.store(out_kt + dkt_offset, dkt, valid[None, :])


@triton.jit
def _score_shared_w64(scores, q, kt, out_q, out_kt):
    _score_shared_adjoint(scores, q, kt, out_q, out_kt, 64, False)


def w64_specialization_miss(grad_scores, query, key_t):
    if query.shape[2] != 64:
        return "width"
    if query.stride() != (64 * 768, 32, 768, 1) or key_t.stride() != (64 * 768, 32, 1, 768):
        return "projection_layout"
    if not grad_scores.is_contiguous():
        return "score_layout"
    if any(t.data_ptr() % 16 for t in (grad_scores, query, key_t)):
        return "alignment"
    return None


def supports_w64_specialization(grad_scores, query, key_t):
    return w64_specialization_miss(grad_scores, query, key_t) is None


def eligible(grad_scores, query, key_t):
    if (query.ndim != 4 or not query.is_cuda or torch.is_autocast_enabled("cuda")
            or torch.backends.cuda.matmul.allow_tf32):
        return False
    batch, heads, width, depth = query.shape
    if not (batch > 0 and (heads, depth) == (8, 32) and width in (62, 63, 64)
            and grad_scores.shape == (batch * heads, width, width)
            and grad_scores.is_contiguous() and grad_scores.numel() < 2**31
            and key_t.shape == (batch, heads, depth, width)
            and query.numel() < 2**31 // 3):
        return False
    if not all(type(x) is torch.Tensor and x.device == query.device and x.dtype == torch.float32
               and x.layout == torch.strided and not x.is_neg() and not x.is_conj() and not x._is_zerotensor()
               for x in (grad_scores, query, key_t)):
        return False
    contiguous = query.is_contiguous() and key_t.is_contiguous()
    native_query = (width * 768, 32, 768, 1)
    native_key = (width * 768, 32, 1, 768)
    return contiguous or (query.stride() == native_query and key_t.stride() == native_key)


def launch_score_vjp(grad_scores, query, key_t, *, schedule="split64-w4"):
    rows, warps = SCORE_VJP_SCHEDULES[schedule]
    batch, heads, width, depth = query.shape
    grad_query = query.new_empty((batch * heads, width, depth))
    grad_key_t = key_t.new_empty((batch * heads, depth, width))
    inputs = grad_scores, query, key_t, grad_query, grad_key_t, width
    packed = query.is_contiguous()
    if schedule == "shared-w64-aligned-w4" and supports_w64_specialization(grad_scores, query, key_t):
        _score_shared_w64[(batch * heads,)](
            *inputs[:5], num_warps=warps, enable_fp_fusion=False,
        )
    elif schedule.startswith("shared-"):
        _score_shared_adjoint[(batch * heads,)](
            *inputs, packed, num_warps=warps, enable_fp_fusion=False,
        )
    else:
        _score_adjoint[(batch * heads, 2 * (64 // rows))](
            *inputs, rows, packed, num_warps=warps, enable_fp_fusion=False,
        )
    return grad_query, grad_key_t
