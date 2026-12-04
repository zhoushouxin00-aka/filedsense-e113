"""Fuse the frozen ATen multiply/add chain without changing its FP32 order."""

import torch
import triton
import triton.language as tl

from ..ffn_gate.triton_kernel import _sigmoid


@triton.jit
def _first(X, G, DX, n, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    active = i < n
    x = tl.load(X + i, active, 0.)
    grad = tl.load(G + i, active, 0.)
    sigmoid = _sigmoid(x)
    complement = 1.0 - sigmoid
    factor = 1.0 + x * complement
    tl.store(DX + i, (grad * sigmoid) * factor, active)


@triton.jit
def _second(X, G, V, DX, DG, n, block: tl.constexpr, needs_x: tl.constexpr, needs_upstream: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    active = i < n
    x = tl.load(X + i, active, 0.)
    v = tl.load(V + i, active, 0.)
    sigmoid = _sigmoid(x)
    complement = 1.0 - sigmoid
    factor = 1.0 + x * complement
    toward_product = v * factor
    if needs_upstream:
        tl.store(DG + i, toward_product * sigmoid, active)
    if needs_x:
        grad = tl.load(G + i, active, 0.)
        toward_factor = v * (grad * sigmoid)
        direct = toward_factor * complement
        from_product = toward_product * grad
        from_factor = -(toward_factor * x)
        toward_sigmoid = from_factor + from_product
        via_sigmoid = (toward_sigmoid * complement) * sigmoid
        tl.store(DX + i, direct + via_sigmoid, active)


def first(x, upstream, *, block=1024, warps=4):
    output = torch.empty_like(x)
    _first[(triton.cdiv(x.numel(), block),)](
        x, upstream, output, x.numel(), block, num_warps=warps, enable_fp_fusion=False,
    )
    return output


def second(x, upstream, direction, needs_x=True, needs_upstream=True, *, block=1024, warps=4):
    dx = torch.empty_like(x) if needs_x else None
    dg = torch.empty_like(upstream) if needs_upstream else None
    _second[(triton.cdiv(x.numel(), block),)](
        x, upstream, direction, x if dx is None else dx, upstream if dg is None else dg,
        x.numel(), block, needs_x, needs_upstream, num_warps=warps, enable_fp_fusion=False,
    )
    return dx, dg
