"""Prototype joining four strict-FP32 first-adjoint batched matrix products."""

import triton
import triton.language as tl

from .triton_impl import _warp_sum


@triton.jit(do_not_specialize=("width", "g_batch_stride", "g_head_stride", "g_token_stride"))
def _first_head(g, q, k, v, p, out_q, out_kt, out_v, out_l, out_gp, out_scores,
                width, g_batch_stride, g_head_stride, g_token_stride, g_feature_stride,
                TILE: tl.constexpr, FMA: tl.constexpr):
    bh = tl.program_id(0)
    batch, head = bh // 8, bh % 8
    token = tl.arange(0, TILE)
    feature = tl.arange(0, 32)
    valid_token = token < width
    qkv_offset = ((batch * width + token[:, None]) * 24 + head) * 32 + feature[None, :]
    grad_offset = (batch * g_batch_stride + head * g_head_stride
                   + token[:, None] * g_token_stride + feature[None, :] * g_feature_stride)
    matrix_offset = (bh * width + token[:, None]) * width + token[None, :]
    valid_matrix = valid_token[:, None] & valid_token[None, :]
    qv = tl.load(q + qkv_offset, valid_token[:, None], other=0.0)
    kv = tl.load(k + qkv_offset, valid_token[:, None], other=0.0)
    vv = tl.load(v + qkv_offset, valid_token[:, None], other=0.0)
    gv = tl.load(g + grad_offset, valid_token[:, None], other=0.0)
    probability = tl.load(p + matrix_offset, valid_matrix, other=0.0)

    grad_p = tl.dot(gv, tl.trans(vv), input_precision="ieee", out_dtype=tl.float32)
    weighted = probability * grad_p
    if TILE == 32:
        reduce = _warp_sum(weighted, feature, token)
    else:
        lower, upper = tl.split(tl.permute(tl.reshape(weighted, (TILE, 2, 32)), (0, 2, 1)))
        lanes = lower + upper
        partial = _warp_sum(lanes, feature, token)
        reduce = tl.reshape(tl.permute(tl.join(partial, partial), (0, 2, 1)), (TILE, TILE))
    if FMA:
        logits_grad = tl.fma(-probability, reduce, weighted)
    else:
        logits_grad = weighted - probability * reduce
    logits_grad = tl.where(valid_matrix, logits_grad, 0.0)
    scores_grad = logits_grad * 0.17677669529663687
    grad_q = tl.dot(scores_grad, kv, input_precision="ieee", out_dtype=tl.float32)
    grad_kt = tl.dot(tl.trans(qv), scores_grad, input_precision="ieee", out_dtype=tl.float32)
    grad_v = tl.dot(tl.trans(probability), gv, input_precision="ieee", out_dtype=tl.float32)

    output_offset = (bh * width + token[:, None]) * 32 + feature[None, :]
    output_kt = (bh * 32 + feature[:, None]) * width + token[None, :]
    tl.store(out_q + output_offset, grad_q, valid_token[:, None])
    tl.store(out_kt + output_kt, grad_kt, valid_token[None, :])
    tl.store(out_v + output_offset, grad_v, valid_token[:, None])
    tl.store(out_l + matrix_offset, logits_grad, valid_matrix)
    tl.store(out_gp + matrix_offset, grad_p, valid_matrix)
    tl.store(out_scores + matrix_offset, scores_grad, valid_matrix)


def launch_first(g, q, k, v, p, *, fma=True, num_warps=4):
    batch, heads, width, depth = q.shape
    result = (q.new_empty(q.shape), k.new_empty((batch, heads, depth, width)), v.new_empty(v.shape),
              *(p.new_empty(p.shape) for _ in range(3)))
    _first_head[(batch * heads,)](
        g, q, k, v, p, *result, width, *g.stride(), triton.next_power_of_2(width), fma,
        num_warps=num_warps, enable_fp_fusion=False,
    )
    return result
