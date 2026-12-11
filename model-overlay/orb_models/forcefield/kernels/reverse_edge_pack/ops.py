"""PyTorch registration for E113's linear reverse-edge packing map."""

from importlib.util import find_spec

import torch

from ..shape_routes import enabled, record

_HAS_TRITON = find_spec("triton") is not None


def native_pack(edges, reverse, valid):
    opposite = torch.where(valid[:, None], edges[reverse], 0.0) if len(edges) else edges
    return torch.cat((edges, opposite), dim=-1)


def _native_transpose(grad_packed, reverse, valid):
    left, right = grad_packed.chunk(2, dim=-1)
    selected = torch.where(valid[:, None], right, 0.0)
    return left + torch.zeros_like(left).index_put((reverse,), selected, accumulate=True)


def validate_reverse_map(reverse, valid):
    """Check a fixture's topology once. CUDA inputs synchronize for the check."""
    if (reverse.ndim != 1 or reverse.dtype != torch.int64 or reverse.layout != torch.strided
            or valid.shape != reverse.shape or valid.dtype != torch.bool or valid.layout != torch.strided
            or reverse.device != valid.device):
        raise ValueError("Expected same-device int64 reverse and bool validity vectors")
    reverse, valid = reverse.cpu(), valid.cpu()
    if not len(reverse):
        return
    if not bool(torch.all((reverse >= 0) & (reverse < len(reverse)))):
        raise ValueError("Periodic reverse map contains an out-of-bounds edge index")
    if not bool(torch.all(reverse[~valid] == 0)):
        raise ValueError("Missing reverse edges must use the native zero sentinel")
    target = reverse[valid]
    if not (bool(valid[target].all())
            and torch.equal(reverse[target], torch.arange(len(reverse), dtype=torch.int64)[valid])):
        raise ValueError("Valid periodic reverse edges must form a partial involution")


def _eligible_tensor(matrix, reverse, valid, *, packed=False):
    if (type(matrix) is not torch.Tensor or matrix.ndim != 2 or matrix.layout != torch.strided
            or matrix.dtype != torch.float32 or matrix.is_neg() or matrix.is_conj()
            or type(reverse) is not torch.Tensor or type(valid) is not torch.Tensor
            or reverse.layout != torch.strided or valid.layout != torch.strided
            or not reverse.is_contiguous() or not valid.is_contiguous()
            or reverse.is_neg() or valid.is_neg()
            or reverse.device != matrix.device or valid.device != matrix.device
            or reverse.dtype != torch.int64 or valid.dtype != torch.bool):
        return False
    rows, width = matrix.shape
    return (reverse.shape == valid.shape == (rows,)
            and rows > 0 and width > 0 and width % (64 if packed else 32) == 0
            and 2 * rows * width < 2**31 and (packed or matrix.is_contiguous()))


@torch.library.custom_op("e113_kernels::reverse_edge_pack", mutates_args=())
def _pack(edges: torch.Tensor, reverse: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and edges.is_cuda and _eligible_tensor(edges, reverse, valid):
        from .triton_impl import launch_pack

        return launch_pack(edges, reverse, valid)
    return native_pack(edges, reverse, valid)


@torch.library.custom_op("e113_kernels::reverse_edge_unpack_grad", mutates_args=())
def _unpack(grad_packed: torch.Tensor, reverse: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and grad_packed.is_cuda and _eligible_tensor(grad_packed, reverse, valid, packed=True):
        from .triton_impl import launch_unpack

        result = launch_unpack(grad_packed, reverse, valid)
        record("reverse_edge_pack", "B1", "custom_kernel", "triton_unpack", (grad_packed, reverse, valid))
        return result
    record("reverse_edge_pack", "B1", "native", "eager_unpack", (grad_packed, reverse, valid))
    return _native_transpose(grad_packed, reverse, valid)


@_pack.register_fake
def _fake_pack(edges, reverse, valid):
    return edges.new_empty((edges.shape[0], 2 * edges.shape[1]))


@_unpack.register_fake
def _fake_unpack(grad_packed, reverse, valid):
    return grad_packed.new_empty((grad_packed.shape[0], grad_packed.shape[1] // 2))


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[2])
    ctx.set_materialize_grads(False)


def _pack_backward(ctx, grad_packed):
    if grad_packed is None or not ctx.needs_input_grad[0]:
        return None, None, None
    reverse, valid = ctx.saved_tensors
    return _unpack(grad_packed, reverse, valid), None, None


def _unpack_backward(ctx, grad_edges):
    if grad_edges is None or not ctx.needs_input_grad[0]:
        return None, None, None
    reverse, valid = ctx.saved_tensors
    higher_order = torch.is_grad_enabled()
    pack = native_pack if higher_order else _pack
    result = pack(grad_edges, reverse, valid)
    if enabled():
        fused = not higher_order and _HAS_TRITON and grad_edges.is_cuda and _eligible_tensor(grad_edges, reverse, valid)
        record("reverse_edge_pack", "B2", "custom_kernel" if fused else "native",
               "triton_pack" if fused else "eager_pack", (grad_edges, reverse, valid))
    return result, None, None


_pack.register_autograd(_pack_backward, setup_context=_setup_context)
_unpack.register_autograd(_unpack_backward, setup_context=_setup_context)


def reverse_edge_pack(edges, reverse, valid, *, verified=False):
    """Pack edge pairs, specializing on a witnessed native reverse map."""
    if verified and _eligible_tensor(edges, reverse, valid):
        result = _pack(edges, reverse, valid)
        fused = _HAS_TRITON and edges.is_cuda
        record("reverse_edge_pack", "F", "custom_kernel" if fused else "native",
               "triton_pack" if fused else "eager_pack", (edges, reverse, valid))
        return result
    record("reverse_edge_pack", "F", "native", "pack_guard", (edges, reverse, valid), context=(verified,))
    return native_pack(edges, reverse, valid)


def reverse_edge_pack_backward(grad_packed, reverse, valid, *, verified=False):
    """Apply the transpose to the right/left upstream gradient halves."""
    if verified and _eligible_tensor(grad_packed, reverse, valid, packed=True):
        return _unpack(grad_packed, reverse, valid)
    record("reverse_edge_pack", "B1", "native", "unpack_guard", (grad_packed, reverse, valid), context=(verified,))
    return _native_transpose(grad_packed, reverse, valid)
