"""Optional plane-aware copy of the native C attention QKV layout."""

import torch

from ..shape_routes import record
from .ops import _HAS_TRITON, _qkv_backward, _setup_qkv_site


BLOCK_SIZES = (128, 256, 512)

if _HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=("num_elements",))
    def _copy_planes(q, k, v, packed, num_elements,
                     WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        plane = tl.program_id(1)
        local = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        feature = local % 32
        token = (local // 32) % WIDTH
        head = (local // (WIDTH * 32)) % 8
        batch = local // (8 * WIDTH * 32)
        original = ((batch * WIDTH + token) * 24 + head) * 32 + feature
        mask = local < num_elements
        source = tl.where(plane == 0, q, tl.where(plane == 1, k, v))
        value = tl.load(source + original, mask, other=0.0)
        tl.store(packed + plane * num_elements + local, value, mask)


def _supported(q, k, v):
    if not _HAS_TRITON or not q.is_cuda or q.ndim != 4:
        return False
    batch, heads, width, depth = q.shape
    stride = (3 * width * heads * depth, depth, 3 * heads * depth, 1)
    return (
        batch > 0 and width > 0 and (heads, depth) == (8, 32) and q.numel() < 2**31 // 3
        and all(x.device == q.device and x.shape == q.shape and x.layout == torch.strided
                and x.dtype == torch.float32 and x.stride() == stride and not x.is_neg()
                and not x.is_conj() and not x._is_zerotensor() for x in (q, k, v))
    )


@torch.library.custom_op("e113_kernels::c_attention_qkv_plane_pack", mutates_args=())
def _pack(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int) -> torch.Tensor:
    if not _supported(q, k, v):
        record("c_attention_qkv_pack", "F", "native", "plane_pack_layout_guard", (q, k, v))
        return torch.stack((q, k, v))
    output = q.new_empty((3, *q.shape))
    _copy_planes[(triton.cdiv(q.numel(), block), 3)](
        q, k, v, output, q.numel(), q.shape[2], block, num_warps=4,
    )
    record("c_attention_qkv_pack", "F", "custom_kernel", "plane_pack", (q, k, v))
    return output


@_pack.register_fake
def _fake_pack(q, k, v, block):
    return q.new_empty((3, *q.shape))


def _backward(ctx, grad_packed):
    return (*_qkv_backward(ctx, grad_packed), None)


_pack.register_autograd(_backward, setup_context=_setup_qkv_site)


def plane_pack_qkv(q, k, v, *, block=256):
    """Return the same contiguous FP32 planes with a separate grid axis for Q/K/V."""
    if block not in BLOCK_SIZES:
        raise ValueError(f"Pack block size must be one of {BLOCK_SIZES}")
    return _pack(q, k, v, block)
