"""Fuse the FP32 attention score affine transform with persistent row softmax."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _warp_max(value, lane, row_axis):
    for shift in tl.static_range(4, -1, -1):
        index = (lane[None, :] ^ (1 << shift)) + row_axis[:, None] * 0
        other = tl.gather(value, index, axis=1)
        value = tl.where(value < other, other, value)
    return value


@triton.jit
def _warp_sum(value, lane, row_axis):
    for shift in tl.static_range(4, -1, -1):
        index = (lane[None, :] ^ (1 << shift)) + row_axis[:, None] * 0
        value = value + tl.gather(value, index, axis=1)
    return value


@triton.jit(do_not_specialize=("row_count",))
def _probabilities_kernel(scores, bias, output, row_count, inv,
                           WIDTH: tl.constexpr, HEADS: tl.constexpr, BIAS_QUERIES: tl.constexpr,
                           ROW_TILE: tl.constexpr):
    row_axis = tl.arange(0, ROW_TILE)
    row = tl.program_id(0) * ROW_TILE + row_axis
    lane = tl.arange(0, 32)
    batch = row // (HEADS * WIDTH)
    if BIAS_QUERIES == 1:
        bias_row = batch
    else:
        bias_row = batch * WIDTH + row % WIDTH
    values = ()
    local_max = tl.full((ROW_TILE, 32), -float("inf"), tl.float32)
    for tile in tl.static_range(triton.cdiv(triton.next_power_of_2(WIDTH), 32)):
        col = lane + 32 * tile
        valid = (row[:, None] < row_count) & (col[None, :] < WIDTH)
        raw = tl.load(scores + row[:, None] * WIDTH + col[None, :], valid, other=0.0)
        mask = tl.load(bias + bias_row[:, None] * WIDTH + col[None, :], valid, other=0.0)
        logit = tl.where(valid, raw * inv + mask, -float("inf"))
        values += (logit,)
        local_max = tl.where(local_max > logit, local_max, logit)
    max_value = _warp_max(local_max, lane, row_axis)
    weights = ()
    subtotal = tl.full((ROW_TILE, 32), 0.0, tl.float32)
    for tile in tl.static_range(triton.cdiv(triton.next_power_of_2(WIDTH), 32)):
        exponent = libdevice.exp(values[tile] - max_value)
        weights += (exponent,)
        subtotal = subtotal + exponent
    total = _warp_sum(subtotal, lane, row_axis)
    for tile in tl.static_range(triton.cdiv(triton.next_power_of_2(WIDTH), 32)):
        col = lane + 32 * tile
        valid = (row[:, None] < row_count) & (col[None, :] < WIDTH)
        tl.store(output + row[:, None] * WIDTH + col[None, :], tl.div_rn(weights[tile], total), valid)


@triton.jit(do_not_specialize=("row_count",))
def _adjoint_kernel(grad, probabilities, score_grad, logit_grad, row_count, inv,
                     WIDTH: tl.constexpr, ROW_TILE: tl.constexpr):
    row_axis = tl.arange(0, ROW_TILE)
    row = tl.program_id(0) * ROW_TILE + row_axis
    lane = tl.arange(0, 32)
    weights = ()
    products = ()
    subtotal = tl.full((ROW_TILE, 32), 0.0, tl.float32)
    for tile in tl.static_range(triton.cdiv(triton.next_power_of_2(WIDTH), 32)):
        col = lane + 32 * tile
        valid = (row[:, None] < row_count) & (col[None, :] < WIDTH)
        offset = row[:, None] * WIDTH + col[None, :]
        weight = tl.load(probabilities + offset, valid, other=0.0)
        value = tl.load(grad + offset, valid, other=0.0)
        product = weight * value
        weights += (weight,)
        products += (product,)
        subtotal = subtotal + product
    total = _warp_sum(subtotal, lane, row_axis)
    for tile in tl.static_range(triton.cdiv(triton.next_power_of_2(WIDTH), 32)):
        col = lane + 32 * tile
        valid = (row[:, None] < row_count) & (col[None, :] < WIDTH)
        offset = row[:, None] * WIDTH + col[None, :]
        value = products[tile] - weights[tile] * total
        tl.store(score_grad + offset, value * inv, valid)
        tl.store(logit_grad + offset, value, valid)


def launch_probabilities(scores, bias, inv):
    output = scores.new_empty(scores.shape)
    _, heads, _, width = scores.shape
    rows = scores.numel() // width
    tile = 4
    _probabilities_kernel[(triton.cdiv(rows, tile),)](
        scores, bias, output, rows, inv, width, heads, bias.shape[2], tile,
        num_warps=4, enable_fp_fusion=False,
    )
    return output


def launch_adjoint(grad, probabilities, inv):
    score_grad = probabilities.new_empty(probabilities.shape)
    logit_grad = probabilities.new_empty(probabilities.shape)
    width = probabilities.shape[-1]
    rows = probabilities.numel() // width
    tile = 4
    _adjoint_kernel[(triton.cdiv(rows, tile),)](
        grad, probabilities, score_grad, logit_grad, rows, inv, width, tile,
        num_warps=4, enable_fp_fusion=False,
    )
    return score_grad, logit_grad


@triton.jit(do_not_specialize=("count", "bias_batch_stride", "bias_head_stride", "bias_query_stride"))
def _prepare_second_kernel(grad, probabilities, score_dir, logit_dir,
                           direction, p_times_grad, p_times_direction, count, inv,
                           bias_batch_stride, bias_head_stride, bias_query_stride, bias_key_stride,
                           WIDTH: tl.constexpr, HEADS: tl.constexpr, BLOCK: tl.constexpr,
                           HAS_SCORE: tl.constexpr, HAS_LOGIT: tl.constexpr, NEED_PROB: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < count
    if HAS_SCORE:
        d_score = tl.load(score_dir + offset, valid, other=0.0) * inv
    if HAS_LOGIT:
        row = offset // WIDTH
        key = offset % WIDTH
        query = row % WIDTH
        head = (row // WIDTH) % HEADS
        batch = row // (WIDTH * HEADS)
        bias_offset = (batch * bias_batch_stride + head * bias_head_stride
                       + query * bias_query_stride + key * bias_key_stride)
        d_logit = tl.load(logit_dir + bias_offset, valid, other=0.0)
    if HAS_SCORE and HAS_LOGIT:
        merged = d_score + d_logit
    elif HAS_SCORE:
        merged = d_score
    else:
        merged = d_logit
    tl.store(direction + offset, merged, valid)
    if NEED_PROB:
        probability = tl.load(probabilities + offset, valid, other=0.0)
        grad_value = tl.load(grad + offset, valid, other=0.0)
        tl.store(p_times_grad + offset, probability * grad_value, valid)
        tl.store(p_times_direction + offset, probability * merged, valid)


@triton.jit(do_not_specialize=("count",))
def _finish_second_kernel(grad, direction, sum_p_grad, sum_p_direction, output, count,
                          WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offset < count
    row = offset // WIDTH
    v_grad = tl.load(grad + offset, valid, other=0.0)
    v_direction = tl.load(direction + offset, valid, other=0.0)
    correction_for_direction = tl.load(sum_p_grad + row, valid, other=0.0) * v_direction
    correction_for_grad = v_grad * tl.load(sum_p_direction + row, valid, other=0.0)
    result = (v_grad * v_direction - correction_for_direction) - correction_for_grad
    tl.store(output + offset, result, valid)


def launch_second(grad, probabilities, score_direction, logit_direction, inv, *, need_grad, need_probability):
    _, heads, _, width = probabilities.shape
    count = probabilities.numel()
    block = 512
    grid = (triton.cdiv(count, block),)
    direction = probabilities.new_empty(probabilities.shape)
    if need_probability:
        p_times_grad = probabilities.new_empty(probabilities.shape)
        p_times_direction = probabilities.new_empty(probabilities.shape)
    else:
        p_times_grad = p_times_direction = direction
    _prepare_second_kernel[grid](
        grad, probabilities,
        score_direction if score_direction is not None else probabilities,
        logit_direction if logit_direction is not None else probabilities,
        direction, p_times_grad, p_times_direction, count, inv,
        *(logit_direction.stride() if logit_direction is not None else (0, 0, 0, 0)),
        width, heads, block, score_direction is not None, logit_direction is not None,
        need_probability, enable_fp_fusion=False,
    )
    grad_grad = None
    if need_grad:
        grad_grad = torch.ops.aten._softmax_backward_data(direction, probabilities, -1, probabilities.dtype)
    grad_probability = None
    if need_probability:
        sum_p_grad = p_times_grad.sum(-1)
        sum_p_direction = p_times_direction.sum(-1)
        grad_probability = probabilities.new_empty(probabilities.shape)
        _finish_second_kernel[grid](
            grad, direction, sum_p_grad, sum_p_direction, grad_probability, count, width, block,
            enable_fp_fusion=False,
        )
    return grad_grad, grad_probability


@triton.jit(do_not_specialize=("num_elements",))
def _pack_qkv_kernel(q, k, v, output, num_elements,
                     WIDTH: tl.constexpr, HEADS: tl.constexpr,
                     DEPTH: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    matrix = offset // num_elements
    local = offset % num_elements
    feature = local % DEPTH
    token = (local // DEPTH) % WIDTH
    head = (local // (WIDTH * DEPTH)) % HEADS
    batch = local // (HEADS * WIDTH * DEPTH)
    x = ((batch * WIDTH + token) * 3 * HEADS + head) * DEPTH + feature
    value_q = tl.load(q + x, matrix == 0, other=0.0)
    value_k = tl.load(k + x, matrix == 1, other=0.0)
    value_v = tl.load(v + x, matrix == 2, other=0.0)
    value = tl.where(matrix == 0, value_q, tl.where(matrix == 1, value_k, value_v))
    tl.store(output + offset, value, matrix < 3)


def launch_qkv(q, k, v):
    _, heads, width, depth = q.shape
    output = q.new_empty((3, *q.shape))
    if q.numel():
        block = 512
        _pack_qkv_kernel[(triton.cdiv(output.numel(), block),)](
            q, k, v, output, q.numel(), width, heads, depth, block,
        )
    return output
