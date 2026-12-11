"""Fuse the width-512 input VJP with reverse-edge accumulation by pair."""

import triton
import triton.language as tl

from ..c_manual_attention.triton_impl import _warp_sum


@triton.jit
def _sum_native_128(values):
    lanes = tl.arange(0, 32)
    warps = tl.arange(0, 4)
    sums = _warp_sum(tl.reshape(values, (4, 32)), lanes, warps)
    warp_values = tl.reshape(tl.gather(sums, tl.full((4, 1), 0, tl.int32), axis=1), (2, 2))
    even, odd = tl.split(warp_values)
    return tl.sum(even, axis=0) + tl.sum(odd, axis=0)


@triton.jit
def _native_dx(x, dy, gamma, mean, inv):
    sum_a = tl.full((128,), 0.0, tl.float32)
    sum_b = tl.full((128,), 0.0, tl.float32)
    for component in tl.static_range(0, 4):
        column = tl.full((128, 1), component, tl.int32)
        xi = tl.reshape(tl.gather(x, column, axis=1), (128,))
        gi = tl.reshape(tl.gather(dy, column, axis=1), (128,))
        wi = tl.reshape(tl.gather(gamma, column, axis=1), (128,))
        # Preserve the rounded product shared by both native accumulators.
        product = gi * wi
        sum_a = sum_a + product
        sum_b = tl.fma(product * (xi - mean), inv, sum_b)
    a = _sum_native_128(sum_a)
    b = _sum_native_128(sum_b)
    correction = ((x - mean) * inv) * b
    # The native SM120 code contracts the scaled upstream term into this sum.
    dx = tl.fma(512.0 * gamma, dy, -correction)
    return (dx - a) * (0.001953125 * inv)


@triton.jit
def _pack(first, second):
    return tl.reshape(tl.permute(tl.join(first, second), (2, 0, 1)), (128, 4))


@triton.jit
def _unpack(row):
    return tl.split(tl.permute(tl.reshape(row, (2, 64, 4)), (1, 2, 0)))


@triton.jit
def _write_edge(output, residual, row, direct, reflected, offset, active,
                RESIDUAL_STRIDE: tl.constexpr, EXACT_ORDER: tl.constexpr):
    # The native reverse scatter starts with positive zero.
    reflected = tl.where(reflected == 0.0, 0.0, reflected)
    skip = tl.load(residual + row * RESIDUAL_STRIDE + offset, active, other=0.0)
    if EXACT_ORDER:
        # The eager cat branch and residual combine before the reverse scatter.
        value = (direct + skip) + reflected
    else:
        value = (direct + reflected) + skip
    tl.store(output + row * 256 + offset, tl.where(active, value, 0.0))


@triton.jit
def _write_pair(source, upstream, weight, mean, inv, residual, cutoff, edge, exists, mate, output,
                SOURCE_STRIDE: tl.constexpr, RESIDUAL_STRIDE: tl.constexpr, EXACT_ORDER: tl.constexpr):
    active_edge = tl.load(cutoff + edge) > 0.0
    active_mate = tl.load(cutoff + mate, exists, other=0.0) > 0.0
    component = tl.arange(0, 4)
    offset = tl.arange(0, 64)[:, None] * 4 + component[None, :]
    packed = tl.arange(0, 128)[:, None] * 4 + component[None, :]
    edge_values = tl.load(source + edge * SOURCE_STRIDE + offset, active_edge, other=0.0)
    mate_values = tl.load(source + mate * SOURCE_STRIDE + offset, exists & active_mate, other=0.0)
    gamma = tl.load(weight + packed)
    left = _pack(edge_values, mate_values)
    dy = tl.load(upstream + edge * 512 + packed)
    direct, reflected = _unpack(_native_dx(left, dy, gamma, tl.load(mean + edge), tl.load(inv + edge)))
    if exists & (mate != edge):
        right = _pack(mate_values, edge_values)
        dy_mate = tl.load(upstream + mate * 512 + packed)
        mate_direct, mate_reflected = _unpack(_native_dx(
            right, dy_mate, gamma, tl.load(mean + mate), tl.load(inv + mate),
        ))
        _write_edge(output, residual, edge, direct, mate_reflected, offset, active_edge, RESIDUAL_STRIDE, EXACT_ORDER)
        _write_edge(output, residual, mate, mate_direct, reflected, offset, active_mate, RESIDUAL_STRIDE, EXACT_ORDER)
    else:
        _write_edge(output, residual, edge, direct, tl.where(exists, reflected, 0.0), offset, active_edge,
                    RESIDUAL_STRIDE, EXACT_ORDER)


@triton.jit
def _reverse_pair_vjp(source, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, output,
                      SOURCE_STRIDE: tl.constexpr, RESIDUAL_STRIDE: tl.constexpr,
                      COMPACT: tl.constexpr, EXACT_ORDER: tl.constexpr):
    edge = tl.program_id(0)
    if COMPACT:
        edge = tl.load(owners + edge).to(tl.int32)
    exists = tl.load(valid + edge)
    mate = tl.load(reverse + edge, exists, other=0).to(tl.int32)
    if COMPACT or not exists or mate >= edge:
        _write_pair(source, upstream, weight, mean, inv, residual, cutoff, edge, exists, mate, output,
                    SOURCE_STRIDE, RESIDUAL_STRIDE, EXACT_ORDER)


def _launch(source, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, source_stride, exact_order):
    result = source.new_empty((source.shape[0], 256))
    compact = owners is not None
    programs = owners.numel() if compact else source.shape[0]
    _reverse_pair_vjp[(programs,)](
        source, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, result, source_stride,
        residual.stride(0) if exact_order else 256, compact, exact_order, num_warps=4, enable_fp_fusion=False,
    )
    return result


def launch(edges, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, *, exact_order=False):
    return _launch(edges, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, 256, exact_order)


def launch_packed(packed, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners):
    # The first half of each native F row is its masked canonical edge feature.
    return _launch(packed, upstream, weight, mean, inv, residual, cutoff, reverse, valid, owners, 512, False)
