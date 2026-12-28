"""Use one packed QKV projection for live tokens and their shared padding keys."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..live_projection_op import _restore_dense
from ..shape_routes import record


@dataclass(frozen=True)
class GhostRows:
    counts: torch.Tensor
    starts: torch.Tensor
    input_rows: torch.Tensor
    inverse: torch.Tensor
    key_bias: torch.Tensor
    bias_table: torch.Tensor
    width: int

    def record_stream(self, stream):
        for tensor in (self.counts, self.starts, self.input_rows, self.inverse,
                       self.key_bias, self.bias_table):
            tensor.record_stream(stream)


@triton.jit(do_not_specialize=["WIDTH", "BIAS_STRIDE"])
def _prepare_rows(counts, starts, key_bias, input_rows, inverse, bias_table,
                  WIDTH, BIAS_STRIDE, TILE: tl.constexpr):
    row = tl.program_id(0)
    token = tl.arange(0, TILE)
    count = tl.load(counts + row)
    start = tl.load(starts + row)
    live = token < count
    ghost = (token == count) & (count < WIDTH)
    used = live | ghost
    dense = row * WIDTH + token
    packed = start + token
    cutoff = tl.load(key_bias + dense, used, other=0.0)
    repeat = libdevice.log(tl.maximum(WIDTH - count, 1).to(tl.float32))
    tl.store(input_rows + packed, dense, used)
    tl.store(inverse + dense, tl.where(live, packed, -1), token < WIDTH)
    tl.store(bias_table + row * BIAS_STRIDE + token,
             cutoff + tl.where(ghost, repeat, 0.0), used)


def prepare_ghost_rows(counts, key_bias, live_rows):
    batch, width = key_bias.shape
    if (not key_bias.is_cuda or key_bias.requires_grad or not 1 <= width <= 160
            or counts.shape != (batch,) or not key_bias.is_contiguous()):
        raise ValueError("Expected the verified NC layout with constant per-key bias")
    starts = torch.cat((counts.new_zeros(1), (counts + (counts < width).to(torch.int32)).cumsum(0, dtype=torch.int32)))
    capacity = live_rows + batch
    input_rows = torch.zeros(capacity, dtype=torch.int64, device=counts.device)
    inverse = torch.empty(batch * width, dtype=torch.int32, device=counts.device)
    stride = triton.cdiv(width + 1, 8) * 8
    bias_table = key_bias.new_empty((batch, stride))
    record("nc_ghost_attention", "prepare", "custom_kernel", "ghost_rows", (counts, key_bias))
    _prepare_rows[(batch,)](counts, starts, key_bias, input_rows, inverse, bias_table, width, stride,
                            triton.next_power_of_2(width), num_warps=1, enable_fp_fusion=False)
    return GhostRows(counts, starts, input_rows, inverse, key_bias, bias_table, width)


@triton.jit(do_not_specialize=["CAPACITY", "BATCH"])
def _ghost_adjoint(qkv, bias, upstream, starts, counts, output, CAPACITY, BATCH,
                   WIDTH: tl.constexpr):
    owner = tl.program_id(0)
    row, head = owner // 8, owner % 8
    start = tl.load(starts + row)
    count = tl.load(counts + row)
    token = tl.arange(0, WIDTH)
    feature = tl.arange(0, 32)
    live = token < count
    ghost = (token == count) & (count < WIDTH)
    key = live | ghost
    qkv_index = (start + token[:, None]) * 768 + head * 32 + feature[None, :]
    dense_index = (row * WIDTH + token[:, None]) * 256 + head * 32 + feature[None, :]
    q = tl.load(qkv + qkv_index, live[:, None], other=0.0)
    k = tl.load(qkv + qkv_index + 256, key[:, None], other=0.0)
    v = tl.load(qkv + qkv_index + 512, key[:, None], other=0.0)
    dy = tl.load(upstream + dense_index, live[:, None], other=0.0)
    weights = tl.load(bias + row * WIDTH + token, key, other=0.0)
    repeat = libdevice.log(tl.maximum(WIDTH - count, 1).to(tl.float32))

    raw = tl.dot(q, tl.trans(k), input_precision="ieee")
    logits = raw * 0.17677669529663687 + (weights + tl.where(ghost, repeat, 0.0))[None, :]
    valid = live[:, None] & key[None, :]
    masked = tl.where(valid, logits, -float("inf"))
    maximum = tl.where(live[:, None], tl.max(masked, axis=1, keep_dims=True), 0.0)
    exponent = libdevice.exp(masked - maximum)
    total = tl.where(live[:, None], tl.sum(exponent, axis=1, keep_dims=True), 1.0)
    p = tl.div_rn(exponent, total)
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    score_grad = p * (dp - tl.sum(dp * p, axis=1, keep_dims=True)) * 0.17677669529663687
    dq = tl.dot(score_grad, k, input_precision="ieee")
    dk = tl.dot(tl.trans(score_grad), q, input_precision="ieee")
    dv = tl.dot(tl.trans(p), dy, input_precision="ieee")

    tl.store(output + qkv_index, tl.where(live[:, None], dq, 0.0), key[:, None])
    tl.store(output + qkv_index + 256, dk, key[:, None])
    tl.store(output + qkv_index + 512, dv, key[:, None])

    # Each sequence reserves at most one padding slot. One CTA per
    # sequence and head can zero its share of the unused capacity tail.
    tail = tl.load(starts + BATCH) + row
    tail_index = tail * 768 + head * 32 + feature
    tl.store(output + tail_index, 0.0, tail < CAPACITY)
    tl.store(output + tail_index + 256, 0.0, tail < CAPACITY)
    tl.store(output + tail_index + 512, 0.0, tail < CAPACITY)


def _packed_forward(qkv, plan, *, save_normalizer=False):
    count = len(qkv)
    bias = plan.bias_table.as_strided((1, 8, count, count), (plan.bias_table.stride(0), 0, 0, 1))
    q, k, v = (qkv[:, i].unsqueeze(0) for i in (0, 1, 2))
    output, normalizer, *_ = torch.ops.aten._efficient_attention_forward.default(
        q, k, v, bias, plan.starts, plan.starts, plan.width, plan.width, 0.0, 0, save_normalizer,
        scale=1.0 / 32**0.5,
    )
    return output, normalizer


def _higher_adjoint(qkv, upstream, plan):
    batch = len(plan.counts)
    ghost = plan.starts[1:].sub(1)[:, None]
    dense_positions = torch.where(plan.inverse.view(batch, plan.width) >= 0,
                                  plan.inverse.view(batch, plan.width), ghost)
    dense = qkv.index_select(0, dense_positions.reshape(-1)).view(batch, plan.width, 3, 8, 32)
    q, k, v = dense.permute(2, 0, 3, 1, 4).unbind(0)
    logits = (q @ k.transpose(-1, -2)) * (1.0 / 32**0.5) + plan.key_bias[:, None, None, :]
    result = (logits.softmax(dim=-1) @ v).transpose(1, 2).reshape(-1, 256)
    upstream = torch.where(plan.inverse[:, None] >= 0, upstream, 0.0)
    return torch.autograd.grad(result, qkv, upstream, create_graph=True)[0]


class _GhostAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, plan):
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        wide = plan.width > 64
        record("nc_ghost_attention", "F", "custom_graph", "packed_efficient_sdpa_restore",
               (qkv, plan.key_bias), context=(wide,))
        output, normalizer = _packed_forward(qkv, plan, save_normalizer=wide)
        if wide:
            ctx.save_for_backward(qkv, output, normalizer)
        else:
            ctx.save_for_backward(qkv)
        return _restore_dense(output.reshape(-1, 256), plan.inverse)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return None, None
        qkv, *state = ctx.saved_tensors
        plan = ctx.plan
        operands = (qkv, plan.key_bias, upstream)
        if torch.is_grad_enabled():
            record("nc_ghost_attention", "B1", "native", "higher_ad_eager", operands)
            return _higher_adjoint(qkv, upstream, plan), None
        if state:
            from .ghost_wide import wide_adjoint

            context, normalizer = state
            record("nc_ghost_attention", "B1", "custom_kernel", "ghost_wide_adjoint", operands)
            return wide_adjoint(qkv, context, upstream, normalizer, plan), None
        output = torch.empty_like(qkv)
        batch = len(plan.counts)
        record("nc_ghost_attention", "B1", "custom_kernel", "ghost_adjoint", operands)
        _ghost_adjoint[(batch * 8,)](
            qkv, plan.key_bias, upstream.contiguous(), plan.starts, plan.counts, output,
            len(qkv), batch, plan.width, num_warps=8 if plan.width == 64 else 4, enable_fp_fusion=False,
        )
        return output, None


class _SelfAdjointGhostAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, plan, live_offsets, live_rows, return_compact_live, allow_tile32):
        from .ghost_cutlass_b1 import load_library

        ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.live_rows = live_rows
        ctx.return_compact_live = return_compact_live
        ctx.allow_tile32 = allow_tile32
        record("nc_ghost_attention", "F", "custom_graph", "self_adjoint_packed_sdpa",
               (qkv, plan.key_bias), context=(return_compact_live, allow_tile32))
        output, normalizer = _packed_forward(qkv, plan, save_normalizer=True)
        if return_compact_live:
            ctx.save_for_backward(qkv, output, normalizer, live_offsets)
            ops = load_library()
            return ops.extract_live_rows(
                output.reshape(-1, 256), plan.counts, plan.starts, live_offsets, live_rows, plan.width
            )
        ctx.save_for_backward(qkv, output, normalizer)
        return _restore_dense(output.reshape(-1, 256), plan.inverse)

    @staticmethod
    def backward(ctx, upstream):
        from .ghost_cutlass_b1 import load_library

        if upstream is None:
            return (None,) * 6
        plan = ctx.plan
        if ctx.return_compact_live:
            qkv, output, normalizer, live_offsets = ctx.saved_tensors
        else:
            qkv, output, normalizer = ctx.saved_tensors
            live_offsets = plan.counts
        operands = (qkv, plan.key_bias, upstream)
        if torch.is_grad_enabled():
            record("nc_ghost_attention", "B1", "native", "higher_ad_eager", operands)
            if ctx.return_compact_live:
                # Reconstruct dense upstream for rare higher-order check
                batch = len(plan.counts)
                dense_up = upstream.new_zeros((batch * plan.width, 256))
                live_mask = plan.inverse >= 0
                dense_up[live_mask] = upstream
                upstream = dense_up
            return _higher_adjoint(qkv, upstream, plan), None, None, None, None, None
        ops = load_library()
        record("nc_ghost_attention", "B1", "custom_kernel", "self_adjoint_cutlass_b1", operands)
        dqkv = ops.varlen_biased_backward(
            qkv,
            plan.bias_table,
            output.reshape(-1, 256),
            normalizer,
            upstream,
            plan.counts,
            plan.starts,
            live_offsets,
            plan.width,
            ctx.return_compact_live,
            ctx.allow_tile32,
        )
        return dqkv, None, None, None, None, None


def ghost_attention(
    qkv,
    rows,
    *,
    self_adjoint_cutlass=False,
    live_offsets=None,
    live_rows=0,
    return_compact_live=False,
    allow_tile32=False,
):
    if (not qkv.is_cuda or torch.version.git_version != "70d99e998b4955e0049d13a98d77ae1b14db1f45"
            or qkv.shape != (len(rows.input_rows), 3, 8, 32) or qkv.dtype != torch.float32
            or not qkv.is_contiguous()):
        raise ValueError("Ghost-packed attention requires the pinned FP32 CUDA projection")
    if self_adjoint_cutlass:
        return _SelfAdjointGhostAttention.apply(
            qkv, rows, live_offsets, int(live_rows), bool(return_compact_live), bool(allow_tile32)
        )
    return _GhostAttention.apply(qkv, rows)
