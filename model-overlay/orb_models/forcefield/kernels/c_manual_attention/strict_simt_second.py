"""Grouped second-adjoint contractions with native correction reductions."""

import atexit
from functools import wraps
import os

import triton
import triton.language as tl

from .triton_impl import _warp_sum


@triton.jit
def _load_matrix(pointer, batch, head, row, column, bs, hs, rs, cs, valid):
    return tl.load(pointer + batch * bs + head * hs + row[:, None] * rs + column[None, :] * cs,
                   valid, other=0.0)


@triton.jit
def _sum_score_rows(value, lane, token, TILE: tl.constexpr):
    if TILE == 32:
        result = _warp_sum(value, lane, token)
    else:
        lo, hi = tl.split(tl.permute(tl.reshape(value, (TILE, 2, 32)), (0, 2, 1)))
        total = _warp_sum(lo + hi, lane, token)
        result = tl.reshape(tl.permute(tl.join(total, total), (0, 2, 1)), (TILE, TILE))
    return result


@triton.jit
def _sum_corrections(value, valid_matrix, lane, token):
    # The current ATen reduction uses 32 lanes and separate +0 accumulators.
    # Its last-dimension length is 62–64 and its input is contiguous.
    masked = tl.where(valid_matrix, value, 0.0)
    lo, hi = tl.split(tl.permute(tl.reshape(masked, (64, 2, 32)), (0, 2, 1)))
    lane_total = ((0.0 + lo) + (0.0 + hi)) + 0.0 + 0.0
    return _warp_sum(lane_total, lane, token)


@triton.jit(do_not_specialize=("width", "qb", "qh", "qr", "kb", "kh", "kr", "lb", "lh", "lr"))
def _directions(q, k, p, g_p, d_q, d_kt, d_l, direction, direction_p, product_gp, product_direction,
                width, qb, qh, qr, qc, kb, kh, kr, kc, lb, lh, lr, lc,
                TILE: tl.constexpr, FMA: tl.constexpr, COMPACT_CORRECTIONS: tl.constexpr):
    bh = tl.program_id(0)
    batch, head = bh // 8, bh % 8
    token, lane = tl.arange(0, TILE), tl.arange(0, 32)
    valid = token < width
    valid_matrix = valid[:, None] & valid[None, :]
    original = ((batch * width + token[:, None]) * 24 + head) * 32 + lane[None, :]
    q_value = tl.load(q + original, valid[:, None], other=0.0)
    k_value = tl.load(k + original, valid[:, None], other=0.0)
    uq = _load_matrix(d_q, batch, head, token, lane, qb, qh, qr, qc, valid[:, None])
    ukt = _load_matrix(d_kt, batch, head, lane, token, kb, kh, kr, kc, valid[None, :])
    ul = _load_matrix(d_l, batch, head, token, token, lb, lh, lr, lc, valid_matrix)
    from_q = tl.dot(uq, tl.trans(k_value), input_precision="ieee", out_dtype=tl.float32)
    from_k = tl.dot(q_value, ukt, input_precision="ieee", out_dtype=tl.float32)
    merged = (from_q + from_k) * 0.17677669529663687 + ul
    matrix = (bh * width + token[:, None]) * width + token[None, :]
    probability = tl.load(p + matrix, valid_matrix, other=0.0)
    grad_p = tl.load(g_p + matrix, valid_matrix, other=0.0)
    product = probability * merged
    reduce = _sum_score_rows(product, lane, token, TILE)
    if FMA:
        gp_direction = tl.fma(-probability, reduce, product)
    else:
        gp_direction = product - probability * reduce
    tl.store(direction + matrix, merged, valid_matrix)
    tl.store(direction_p + matrix, gp_direction, valid_matrix)
    product_grad = probability * grad_p
    if COMPACT_CORRECTIONS:
        tl.static_assert(TILE == 64)
        reduce_grad = _sum_corrections(product_grad, valid_matrix, lane, token)
        reduce_direction = _sum_corrections(product, valid_matrix, lane, token)
        row = bh * width + token[:, None] + tl.full((1, 32), 0, tl.int32)
        store_row = valid[:, None] & (lane[None, :] == 0)
        tl.store(product_gp + row, reduce_grad, store_row)
        tl.store(product_direction + row, reduce_direction, store_row)
    else:
        tl.store(product_gp + matrix, product_grad, valid_matrix)
        tl.store(product_direction + matrix, product, valid_matrix)


@triton.jit(do_not_specialize=("width", "gb", "gh", "gr", "qb", "qh", "qr", "kb", "kh", "kr",
                               "vb", "vh", "vr"))
def _second_outputs(g, v, p, g_p, g_scores, d_q, d_kt, d_v, direction, direction_p,
                    sum_product_gp, sum_product_direction, output_g, output_q, output_k, output_v, output_p,
                    width, gb, gh, gr, gc, qb, qh, qr, qc, kb, kh, kr, kc, vb, vh, vr, vc,
                    TILE: tl.constexpr):
    bh = tl.program_id(0)
    branch = tl.program_id(1)
    batch, head = bh // 8, bh % 8
    token, lane = tl.arange(0, TILE), tl.arange(0, 32)
    valid = token < width
    valid_matrix = valid[:, None] & valid[None, :]
    matrix = (bh * width + token[:, None]) * width + token[None, :]
    result = (bh * width + token[:, None]) * 32 + lane[None, :]
    if branch == 0:
        s = tl.load(g_scores + matrix, valid_matrix, other=0.0)
        uq = _load_matrix(d_q, batch, head, token, lane, qb, qh, qr, qc, valid[:, None])
        ukt = _load_matrix(d_kt, batch, head, lane, token, kb, kh, kr, kc, valid[None, :])
        direct_q = tl.dot(s, tl.trans(ukt), input_precision="ieee", out_dtype=tl.float32)
        direct_kt = tl.dot(tl.trans(uq), s, input_precision="ieee", out_dtype=tl.float32)
        tl.store(output_q + result, direct_q, valid[:, None])
        tl.store(output_k + result, tl.trans(direct_kt), valid[:, None])
    elif branch == 1:
        dp = tl.load(direction_p + matrix, valid_matrix, other=0.0)
        probability = tl.load(p + matrix, valid_matrix, other=0.0)
        original = ((batch * width + token[:, None]) * 24 + head) * 32 + lane[None, :]
        value = tl.load(v + original, valid[:, None], other=0.0)
        uv = _load_matrix(d_v, batch, head, token, lane, vb, vh, vr, vc, valid[:, None])
        from_p = tl.dot(dp, value, input_precision="ieee", out_dtype=tl.float32)
        from_v = tl.dot(probability, uv, input_precision="ieee", out_dtype=tl.float32)
        tl.store(output_g + result, from_p + from_v, valid[:, None])
    else:
        gv = _load_matrix(g, batch, head, token, lane, gb, gh, gr, gc, valid[:, None])
        uv = _load_matrix(d_v, batch, head, token, lane, vb, vh, vr, vc, valid[:, None])
        dp = tl.load(direction_p + matrix, valid_matrix, other=0.0)
        grad_vt = tl.dot(tl.trans(gv), dp, input_precision="ieee", out_dtype=tl.float32)
        grad_p_from_v = tl.dot(gv, tl.trans(uv), input_precision="ieee", out_dtype=tl.float32)
        grad_p = tl.load(g_p + matrix, valid_matrix, other=0.0)
        dl = tl.load(direction + matrix, valid_matrix, other=0.0)
        reduce_gp = tl.load(sum_product_gp + bh * width + token, valid, other=0.0)
        reduce_direction = tl.load(sum_product_direction + bh * width + token, valid, other=0.0)
        correction_dl = reduce_gp[:, None] * dl
        correction_grad = grad_p * reduce_direction[:, None]
        grad_p_from_l = (grad_p * dl - correction_dl) - correction_grad
        tl.store(output_v + result, tl.trans(grad_vt), valid[:, None])
        tl.store(output_p + matrix, grad_p_from_l + grad_p_from_v, valid_matrix)


def launch_second(g, q, k, v, p, grad_p, grad_scores, d_q, d_kt, d_v, d_l, *, fma, num_warps=None,
                  compact_corrections=False):
    batch, heads, width, _ = q.shape
    tile = triton.next_power_of_2(width)
    if num_warps is None:
        num_warps = 8 if tile == 64 else 4
    compact_corrections = compact_corrections and 62 <= width <= 64
    direction, direction_p = p.new_empty(p.shape), p.new_empty(p.shape)
    correction_shape = p.shape[:-1] if compact_corrections else p.shape
    product_gp, product_direction = p.new_empty(correction_shape), p.new_empty(correction_shape)
    _directions[(batch * heads,)](
        q, k, p, grad_p, d_q, d_kt, d_l, direction, direction_p, product_gp, product_direction,
        width, *d_q.stride(), *d_kt.stride(), *d_l.stride(), tile, fma, compact_corrections,
        num_warps=num_warps, enable_fp_fusion=False,
    )
    if compact_corrections:
        sum_gp, sum_direction = product_gp, product_direction
    else:
        sum_gp, sum_direction = product_gp.sum(-1), product_direction.sum(-1)
    result = (*(x.new_empty(x.shape) for x in (g, q, k, v)), p.new_empty(p.shape))
    _second_outputs[(batch * heads, 3)](
        g, v, p, grad_p, grad_scores, d_q, d_kt, d_v, direction, direction_p,
        sum_gp, sum_direction, *result, width, *g.stride(), *d_q.stride(), *d_kt.stride(), *d_v.stride(), tile,
        num_warps=num_warps, enable_fp_fusion=False,
    )
    return result


def install_compact_corrections():
    global launch_second

    original = launch_second
    calls = 0
    owner = os.getpid()

    @wraps(original)
    def launch(g, q, *args, **kwargs):
        nonlocal calls
        compact = 62 <= q.size(2) <= 64
        outputs = original(g, q, *args, **kwargs, compact_corrections=compact)
        calls += int(compact)
        return outputs

    @atexit.register
    def report():
        if os.getpid() == owner:
            print(f"E113_C_COMPACT_ATTENTION_CORRECTIONS rank={os.getenv('RANK', '0')} calls={calls}",
                  flush=True)

    launch_second = launch
