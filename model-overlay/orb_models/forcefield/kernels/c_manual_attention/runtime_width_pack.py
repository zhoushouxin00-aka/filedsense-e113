"""Opt-in C QKV packing with one compiled layout per tile size, independent of width."""

import torch

from ..shape_routes import record
from .ops import _HAS_TRITON, _qkv_backward, _setup_qkv_site
from .wide_plane_pack import BLOCK_SIZES, _supported


if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=("width", "batches"),
                do_not_specialize_on_alignment=("width", "batches"))
    def _copy_runtime_width(q, k, v, packed, width, batches, TOKEN_TILE: tl.constexpr):
        batch = tl.program_id(0)
        plane_head = tl.program_id(2)
        plane = plane_head // 8
        head = plane_head % 8
        element = tl.arange(0, TOKEN_TILE * 32)
        token = tl.program_id(1) * TOKEN_TILE + element // 32
        feature = element % 32
        source_offset = ((batch * width + token) * 24 + head) * 32 + feature
        packed_offset = (((plane * batches + batch) * 8 + head) * width + token) * 32 + feature
        source = tl.where(plane == 0, q, tl.where(plane == 1, k, v))
        present = token < width
        value = tl.load(source + source_offset, present, other=0.0)
        tl.store(packed + packed_offset, value, present)


@torch.library.custom_op("e113_kernels::c_attention_qkv_runtime_width_pack", mutates_args=())
def _pack(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int) -> torch.Tensor:
    token_tile = block // 32
    tensors = q, k, v
    if not _supported(*tensors):
        reason = "runtime_or_qkv_layout"
    elif triton.cdiv(q.shape[2], token_tile) > 65535:
        reason = "token_grid_limit"
    else:
        batch, _, width, _ = q.shape
        packed = q.new_empty((3, *q.shape))
        _copy_runtime_width[(batch, triton.cdiv(width, token_tile), 24)](
            q, k, v, packed, width, batch, token_tile, num_warps=4,
        )
        record("c_attention_qkv_pack", "F", "custom_kernel", "runtime_width", tensors)
        return packed
    result = torch.stack(tensors)
    record("c_attention_qkv_pack", "F", "native", reason, tensors)
    return result


@_pack.register_fake
def _fake_pack(q, k, v, block):
    return q.new_empty((3, *q.shape))


def _backward(ctx, grad_packed):
    return (*_qkv_backward(ctx, grad_packed), None)


_pack.register_autograd(_backward, setup_context=_setup_qkv_site)


def runtime_width_pack(q, k, v, *, block=512):
    """Copy native interleaved inputs to the same three contiguous FP32 planes."""
    if block not in BLOCK_SIZES:
        raise ValueError(f"Pack block size must be one of {BLOCK_SIZES}")
    return _pack(q, k, v, block)
