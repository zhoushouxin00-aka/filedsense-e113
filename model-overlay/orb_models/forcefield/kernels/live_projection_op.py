"""Project real neighborhood rows and keep the original dense parameter reduction."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@dataclass(frozen=True)
class ProjectionRows:
    live: torch.Tensor
    dense_to_live: torch.Tensor


def prepare_live_projection(live, dense_rows):
    """Build the inverse of an already verified, unique live-row map."""
    inverse = torch.full((dense_rows,), -1, dtype=torch.int32, device=live.device)
    inverse.index_copy_(0, live, torch.arange(len(live), dtype=torch.int32, device=live.device))
    return ProjectionRows(live, inverse)


@triton.jit
def _restore(active, inverse, padding, output, N_ROWS, WIDTH: tl.constexpr,
             ROWS: tl.constexpr, COLS: tl.constexpr, USE_BIAS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    source = tl.load(inverse + rows, rows < N_ROWS, other=-1)
    real = source >= 0
    value = tl.load(active + source[:, None] * WIDTH + cols[None, :],
                    real[:, None] & (cols[None, :] < WIDTH), other=0.0)
    if USE_BIAS:
        bias = tl.load(padding + cols, cols < WIDTH, other=0.0)
        value = tl.where(real[:, None], value, bias[None, :])
    tl.store(output + rows[:, None] * WIDTH + cols[None, :], value,
             (rows[:, None] < N_ROWS) & (cols[None, :] < WIDTH))


def _restore_dense(active, inverse, *, padding=None):
    width = active.size(1)
    rows = len(inverse)
    if not active.is_cuda:
        present = inverse >= 0
        data = active.index_select(0, inverse.clamp_min(0).long())
        return torch.where(present[:, None], data, 0.0 if padding is None else padding)
    output = active.new_empty((rows, width))
    _restore[(triton.cdiv(rows, 8), triton.cdiv(width, 128))](
        active, inverse, active if padding is None else padding, output,
        rows, width, 8, 128, padding is not None, num_warps=4,
    )
    return output


class _RestoreLiveRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, active, live, inverse):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(live)
        return _restore_dense(active, inverse)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return None, None, None
        live, = ctx.saved_tensors
        return gradient.index_select(0, live), None, None


def restore_live_rows(active, rows):
    return _RestoreLiveRows.apply(active, rows.live, rows.dense_to_live)


class _ProjectLiveRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, bias, live, inverse, compact_dw):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(value, weight, live, inverse)
        ctx.compact_dw = compact_dw
        projection = F.linear(value.index_select(0, live), weight, bias)
        return _restore_dense(projection, inverse, padding=bias)

    @staticmethod
    def backward(ctx, gradient):
        if gradient is None:
            return (None,) * 6
        value, weight, live, inverse = ctx.saved_tensors
        grad_value = grad_weight = grad_bias = None
        higher = torch.is_grad_enabled()
        grad_live = (gradient.index_select(0, live)
                     if not higher and (ctx.needs_input_grad[0] or ctx.compact_dw and ctx.needs_input_grad[1])
                     else None)
        if ctx.needs_input_grad[0]:
            if higher:
                grad_value = torch.where(inverse[:, None] >= 0, gradient.mm(weight), 0.0)
            else:
                compact = grad_live.mm(weight)
                grad_value = _restore_dense(compact, inverse)
        if ctx.needs_input_grad[1]:
            if ctx.compact_dw and not higher:
                grad_weight = grad_live.T.mm(value.index_select(0, live))
            else:
                grad_weight = gradient.T.mm(value)
        if ctx.needs_input_grad[2]:
            grad_bias = gradient.sum(0)
        return grad_value, grad_weight, grad_bias, None, None, None


def project_live_rows(value, weight, bias, rows, *, compact_dw=False):
    """Use the plan when the inactive input rows are structural zeros.

    The caller owns the layout proof. By default, the dense row order is retained for
    both parameter gradients, including bias contributions from inactive rows.
    First-order callers can opt into compact dW after checking its FP32
    accumulation against their dense reference.
    """
    if (value.ndim != 2 or value.size(0) != len(rows.dense_to_live)
            or not 0 < len(rows.live) < len(value)
            or any(t.dtype != torch.float32 or t.device != value.device or not t.is_contiguous()
                   for t in (value, weight, bias))
            or torch.is_autocast_enabled(value.device.type)
            or value.is_cuda and torch.backends.cuda.matmul.allow_tf32):
        return F.linear(value, weight, bias)
    return _ProjectLiveRows.apply(value, weight, bias, rows.live, rows.dense_to_live, compact_dw)
