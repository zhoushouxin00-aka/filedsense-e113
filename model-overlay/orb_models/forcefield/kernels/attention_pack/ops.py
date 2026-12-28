"""Autograd and layout provenance for the E113 bucket packing map."""

from dataclasses import dataclass
from importlib.util import find_spec

import torch

from ..shape_routes import capture_site, enabled, record, restore_site


_HAS_TRITON = find_spec("triton") is not None
_INDEX_LIMIT = 2**31


def native_attention_pack(projected_centers, edges, edge_ids, positions, width):
    rows, features = projected_centers.shape[0], edges.shape[1]
    gathered = edges.index_select(0, edge_ids)
    packed = edges.new_zeros((rows * width, features)).index_copy(0, positions, gathered)
    packed = packed.reshape(rows, width, features)
    return torch.cat((projected_centers[:, None], packed[:, 1:]), dim=1)


def _size_ok(value):
    return type(value) is int and 0 <= value < _INDEX_LIMIT


def _plain_tensor(value, dtype, ndim):
    return (type(value) is torch.Tensor and value.dtype == dtype and value.ndim == ndim
            and value.layout == torch.strided and not value.is_conj() and not value.is_neg())


def _supported_indices(rows, width, num_edges, edge_ids, positions):
    return (_size_ok(rows) and rows > 0 and _size_ok(width) and width > 0
            and _size_ok(rows * width) and _size_ok(num_edges)
            and _plain_tensor(edge_ids, torch.int64, 1) and _plain_tensor(positions, torch.int64, 1)
            and edge_ids.shape == positions.shape and edge_ids.device == positions.device
            and edge_ids.is_contiguous() and positions.is_contiguous()
            and edge_ids.numel() <= min(num_edges, rows * (width - 1)))


def validate_attention_pack_layout(rows, width, num_edges, edge_ids, positions):
    """Explicitly validate a fixture once. Checking CUDA indices synchronizes."""
    if not _supported_indices(rows, width, num_edges, edge_ids, positions):
        raise ValueError("Unsupported bucket dimensions or malformed index vectors")
    ids, slots = edge_ids.cpu(), positions.cpu()
    if not bool(((ids >= 0) & (ids < num_edges)).all()):
        raise ValueError("Bucket contains an out-of-range canonical edge ID")
    if not bool(((slots >= 0) & (slots < rows * width) & (slots % width != 0)).all()):
        raise ValueError("Bucket contains an invalid or reserved edge position")
    if len(ids.unique()) != len(ids) or len(slots.unique()) != len(slots):
        raise ValueError("Bucket canonical edge IDs and edge positions must both be unique")


@dataclass(frozen=True, eq=False)
class AttentionPackPlan:
    rows: int
    width: int
    num_edges: int
    edge_ids: torch.Tensor
    positions: torch.Tensor
    slot_to_edge: torch.Tensor
    edge_to_slot: torch.Tensor
    versions: tuple[int, int, int, int]
    producer_stream: torch.cuda.Stream | None
    ready_event: torch.cuda.Event | None

    def _matches(self, rows, width, num_edges, edge_ids, positions):
        return (self.rows == rows and self.width == width and self.num_edges == num_edges
                and self.edge_ids is edge_ids and self.positions is positions
                and self.versions == (edge_ids._version, positions._version,
                                      self.slot_to_edge._version, self.edge_to_slot._version))

    def _make_maps_available(self):
        if self.ready_event is None:
            return
        stream = torch.cuda.current_stream(self.edge_ids.device)
        if stream != self.producer_stream:
            stream.wait_event(self.ready_event)
            for indices in (self.edge_ids, self.positions, self.slot_to_edge, self.edge_to_slot):
                indices.record_stream(stream)


def prepare_attention_pack(rows, width, num_edges, edge_ids, positions, *, verified=False):
    """Prepare maps from the actual immutable index tensors of a verified producer."""
    if (not verified or not _supported_indices(rows, width, num_edges, edge_ids, positions)
            or edge_ids.device.type not in ("cpu", "cuda")
            or torch.is_inference_mode_enabled() or edge_ids.is_inference() or positions.is_inference()):
        return None
    slot_to_edge = edge_ids.new_full((rows * width,), -1).index_copy_(0, positions, edge_ids)
    edge_to_slot = positions.new_full((num_edges,), -1).index_copy_(0, edge_ids, positions)
    producer_stream = ready_event = None
    if edge_ids.is_cuda:
        producer_stream = torch.cuda.current_stream(edge_ids.device)
        ready_event = producer_stream.record_event()
    versions = edge_ids._version, positions._version, slot_to_edge._version, edge_to_slot._version
    return AttentionPackPlan(rows, width, num_edges, edge_ids, positions, slot_to_edge,
                             edge_to_slot, versions, producer_stream, ready_event)


def _supported_strides(value):
    return (all(0 <= stride < _INDEX_LIMIT for stride in value.stride())
            and sum((max(size, 1) - 1) * stride for size, stride in zip(value.shape, value.stride()))
            < _INDEX_LIMIT)


def _supported_matrices(projected_centers, edges, width, *, allow_strided=False):
    if not (_plain_tensor(projected_centers, torch.float32, 2)
            and _plain_tensor(edges, torch.float32, 2)
            and type(width) is int and width > 0
            and projected_centers.device == edges.device):
        return False
    compact = projected_centers.is_contiguous() and edges.is_contiguous()
    if not compact and not (allow_strided and _supported_strides(projected_centers) and _supported_strides(edges)):
        return False
    rows, features = projected_centers.shape
    return (rows > 0 and edges.shape[1] == features and features > 0 and features % 32 == 0
            and rows * width * features < _INDEX_LIMIT
            and (rows + len(edges)) * features < _INDEX_LIMIT)


def _supported_unpack(grad_packed, num_edges):
    if not _plain_tensor(grad_packed, torch.float32, 3):
        return False
    rows, width, features = grad_packed.shape
    return (rows > 0 and width > 0 and features > 0 and features % 32 == 0
            and grad_packed.numel() < _INDEX_LIMIT and (rows + num_edges) * features < _INDEX_LIMIT
            and _supported_strides(grad_packed))


def _native_transpose(grad_packed, edge_ids, positions, num_edges):
    features = grad_packed.shape[2]
    selected = grad_packed.reshape(-1, features).index_select(0, positions)
    edge_grad = grad_packed.new_zeros((num_edges, features)).index_add(0, edge_ids, selected)
    center_grad = grad_packed[:, 0].clone(memory_format=torch.contiguous_format)
    return center_grad, edge_grad


@torch.library.custom_op("e113_kernels::attention_pack", mutates_args=())
def _pack(projected_centers: torch.Tensor, edges: torch.Tensor,
          edge_ids: torch.Tensor, positions: torch.Tensor,
          slot_to_edge: torch.Tensor, edge_to_slot: torch.Tensor, width: int) -> torch.Tensor:
    if _HAS_TRITON and edges.is_cuda and _supported_matrices(projected_centers, edges, width, allow_strided=True):
        from .triton_impl import launch_pack

        return launch_pack(projected_centers, edges, slot_to_edge, width)
    return native_attention_pack(projected_centers, edges, edge_ids, positions, width)


@torch.library.custom_op("e113_kernels::attention_unpack_grad", mutates_args=())
def _unpack(grad_packed: torch.Tensor, edge_ids: torch.Tensor, positions: torch.Tensor,
            slot_to_edge: torch.Tensor, edge_to_slot: torch.Tensor,
            num_edges: int) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = grad_packed, edge_ids, positions
    if _HAS_TRITON and grad_packed.is_cuda and _supported_unpack(grad_packed, num_edges):
        from .triton_impl import launch_unpack

        gradients = launch_unpack(grad_packed, edge_to_slot, num_edges)
        record("attention_pack", "B1", "custom_kernel", "unpack_verified", tensors, context=(num_edges,))
        return gradients
    reason = "gradient_layout" if grad_packed.is_cuda and _HAS_TRITON else "backend"
    record("attention_pack", "B1", "native", reason, tensors, context=(num_edges,))
    return _native_transpose(grad_packed, edge_ids, positions, num_edges)


@_pack.register_fake
def _fake_pack(projected_centers, edges, edge_ids, positions, slot_to_edge, edge_to_slot, width):
    rows, features = projected_centers.shape
    return projected_centers.new_empty((rows, width, features))


@_unpack.register_fake
def _fake_unpack(grad_packed, edge_ids, positions, slot_to_edge, edge_to_slot, num_edges):
    rows, _, features = grad_packed.shape
    return grad_packed.new_empty((rows, features)), grad_packed.new_empty((num_edges, features))


def _setup_pack(ctx, inputs, output):
    ctx.save_for_backward(*inputs[2:6])
    ctx.num_edges = inputs[1].shape[0]
    ctx.audit_site = capture_site()
    ctx.set_materialize_grads(False)


def _pack_backward(ctx, grad_packed):
    if grad_packed is None or not any(ctx.needs_input_grad[:2]):
        return (None,) * 7
    if ctx.audit_site is None:
        center_grad, edge_grad = _unpack(grad_packed, *ctx.saved_tensors, ctx.num_edges)
    else:
        with restore_site(ctx.audit_site):
            center_grad, edge_grad = _unpack(grad_packed, *ctx.saved_tensors, ctx.num_edges)
    return center_grad, edge_grad, None, None, None, None, None


def _setup_unpack(ctx, inputs, output):
    grad_packed, *indices, num_edges = inputs
    ctx.save_for_backward(*indices)
    ctx.rows, ctx.width, ctx.features = grad_packed.shape
    ctx.num_edges = num_edges
    ctx.audit_site = capture_site()
    ctx.set_materialize_grads(False)


def _unpack_backward(ctx, grad_centers, grad_edges):
    if (grad_centers is None and grad_edges is None) or not ctx.needs_input_grad[0]:
        return (None,) * 6
    original = grad_centers, grad_edges
    if grad_centers is None:
        grad_centers = grad_edges.new_zeros((ctx.rows, ctx.features))
    if grad_edges is None:
        grad_edges = grad_centers.new_zeros((ctx.num_edges, ctx.features))
    edge_ids, positions, slot_to_edge, edge_to_slot = ctx.saved_tensors
    tensors = *original, edge_ids, positions
    shape = ctx.rows, ctx.width, ctx.features, ctx.num_edges
    if torch.is_grad_enabled():
        grad_packed = native_attention_pack(grad_centers, grad_edges, edge_ids, positions, ctx.width)
        record("attention_pack", "B2", "native", "higher_order", tensors, context=shape, site=ctx.audit_site)
    else:
        grad_packed = _pack(grad_centers, grad_edges, edge_ids, positions, slot_to_edge,
                            edge_to_slot, ctx.width)
        if enabled():
            if not _HAS_TRITON or not grad_edges.is_cuda:
                record("attention_pack", "B2", "native", "backend", tensors, context=shape, site=ctx.audit_site)
            elif not _supported_matrices(grad_centers, grad_edges, ctx.width, allow_strided=True):
                record("attention_pack", "B2", "native", "direction_layout", tensors, context=shape, site=ctx.audit_site)
            else:
                record("attention_pack", "B2", "custom_kernel", "repack_verified", tensors, context=shape,
                       site=ctx.audit_site)
    return grad_packed, None, None, None, None, None


_pack.register_autograd(_pack_backward, setup_context=_setup_pack)
_unpack.register_autograd(_unpack_backward, setup_context=_setup_unpack)


def attention_pack(projected_centers, edges, edge_ids, positions, width, *, plan=None):
    """Pack tokens using a current producer plan or the native expression."""
    tensors = projected_centers, edges, edge_ids, positions
    if type(plan) is not AttentionPackPlan:
        reason = "plan_unavailable"
    elif not _supported_matrices(projected_centers, edges, width):
        reason = "tensor_layout"
    elif (plan.edge_ids.device != edges.device
          or not plan._matches(len(projected_centers), width, len(edges), edge_ids, positions)):
        reason = "plan_mismatch"
    else:
        plan._make_maps_available()
        output = _pack(projected_centers, edges, edge_ids, positions, plan.slot_to_edge, plan.edge_to_slot, width)
        if edges.is_cuda and _HAS_TRITON:
            record("attention_pack", "F", "custom_kernel", "pack_verified", tensors, context=(width,))
        else:
            record("attention_pack", "F", "native", "backend", tensors, context=(width,))
        return output
    record("attention_pack", "F", "native", reason, tensors, context=(width,))
    return native_attention_pack(projected_centers, edges, edge_ids, positions, width)
