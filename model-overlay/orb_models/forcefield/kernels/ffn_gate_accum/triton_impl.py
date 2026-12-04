"""Finish both FFN gate input contributions in one FP32 pass."""

import torch
import triton
import triton.language as tl

from ..ffn_gate.triton_kernel import _sigmoid


@triton.jit
def _accumulate_first_vjp(
    projected, upstream, projected_adjoint, gradients, total, width: tl.constexpr,
    upstream_row: tl.constexpr, upstream_col: tl.constexpr, block: tl.constexpr,
):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    row, col = offset // width, offset % width
    start = offset + row * width
    valid = offset < total
    value = tl.load(projected + start, valid, other=0)
    gate = tl.load(projected + start + width, valid, other=0)
    dy = tl.load(upstream + row * upstream_row + col * upstream_col, valid, other=0)
    prior_value = tl.load(projected_adjoint + start, valid, other=0)
    prior_gate = tl.load(projected_adjoint + start + width, valid, other=0)
    sigmoid = _sigmoid(gate)
    direct_value = dy * sigmoid
    direct_gate = ((dy * value) * (1.0 - sigmoid)) * sigmoid
    tl.store(gradients + start, prior_value + direct_value, valid)
    tl.store(gradients + start + width, prior_gate + direct_gate, valid)


def accumulate_first_vjp(projected, upstream, projected_adjoint):
    result = torch.empty_like(projected)
    total = upstream.numel()
    block = 1024
    _accumulate_first_vjp[(triton.cdiv(total, block),)](
        projected, upstream, projected_adjoint, result, total, upstream.shape[-1],
        *upstream.stride(), block, num_warps=4, enable_fp_fusion=False,
    )
    return result
