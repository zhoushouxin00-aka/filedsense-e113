"""Assemble edge output with the verified canonical bijection from S/D buckets."""

from dataclasses import dataclass
from importlib.util import find_spec

import torch

from ..attention_pack.ops import _supported_indices, validate_attention_pack_layout
from ..shape_routes import capture_site, record, restore_site


_HAS_TRITON = find_spec("triton") is not None
_LIMIT = 2**31


def native_edge_readout(edges, scale, dense_outputs, buckets):
    selected = [out.flatten(0, 1).index_select(0, positions)
                for out, (_, _, _, positions) in zip(dense_outputs, buckets, strict=True)]
    edge_ids = torch.cat([ids for _, _, ids, _ in buckets])
    delta = torch.zeros_like(edges).index_copy(0, edge_ids, torch.cat(selected))
    return edges + scale * delta


def _layout_ok(num_edges, buckets):
    return (bool(buckets) and all(_supported_indices(rows, width, num_edges, ids, positions)
                                  and ids.device == buckets[0][2].device
                                  for rows, width, ids, positions in buckets)
            and sum(ids.numel() for _, _, ids, _ in buckets) == num_edges)


def validate_edge_readout_layout(num_edges, buckets):
    """Check bounds, no center writes, per-bucket uniqueness and cross-bucket coverage."""
    if not _layout_ok(num_edges, buckets):
        raise ValueError("Malformed bucket layout or incomplete canonical edge coverage")
    for rows, width, ids, positions in buckets:
        validate_attention_pack_layout(rows, width, num_edges, ids, positions)
    canonical = torch.cat([ids.cpu() for _, _, ids, _ in buckets]).sort().values
    if not torch.equal(canonical, torch.arange(num_edges, dtype=torch.int64)):
        raise ValueError("The buckets must partition all canonical edges without cross-bucket collisions")


@dataclass(frozen=True, eq=False)
class EdgeReadoutPlan:
    num_edges: int
    buckets: tuple
    inverse: tuple[torch.Tensor, ...]
    versions: tuple[int, ...]
    producer_stream: torch.cuda.Stream | None
    ready_event: torch.cuda.Event | None

    def _versions(self):
        return tuple(t._version for t in self._tensors())

    def _tensors(self):
        return (*self.inverse, *(t for _, _, ids, slots in self.buckets for t in (ids, slots)))

    def _matches(self, num_edges, buckets):
        return (self.num_edges == num_edges and len(self.buckets) == len(buckets)
                and all((rows, width) == saved[:2] and ids is saved[2] and slots is saved[3]
                        for saved, (rows, width, ids, slots) in zip(self.buckets, buckets))
                and self._versions() == self.versions)

    def _wait(self):
        if self.ready_event is not None:
            stream = torch.cuda.current_stream(self.inverse[0].device)
            if stream != self.producer_stream:
                stream.wait_event(self.ready_event)
                for tensor in self._tensors():
                    tensor.record_stream(stream)


def prepare_edge_readout(num_edges, buckets, *, verified=False):
    """Prepare one orientation's immutable plan from the verified TokenLayout producer."""
    buckets = tuple(tuple(bucket) for bucket in buckets)
    if (not verified or not _layout_ok(num_edges, buckets) or torch.is_inference_mode_enabled()
            or any(ids.is_inference() or slots.is_inference() for _, _, ids, slots in buckets)):
        return None
    device = buckets[0][2].device
    if device.type not in {"cpu", "cuda"}:
        return None
    if device.type == "cpu":
        validate_edge_readout_layout(num_edges, buckets)
    inverse = tuple(torch.full((rows * width,), -1, dtype=torch.int32, device=device).index_copy_(
                    0, positions, edge_ids.to(dtype=torch.int32)) for rows, width, edge_ids, positions in buckets)
    tensors = (*inverse, *(t for _, _, ids, positions in buckets for t in (ids, positions)))
    versions = tuple(tensor._version for tensor in tensors)
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    return EdgeReadoutPlan(num_edges, buckets, inverse, versions, stream, None if stream is None else stream.record_event())


def _float_tensor(tensor, ndim, device):
    return (type(tensor) is torch.Tensor and tensor.ndim == ndim and tensor.dtype == torch.float32
            and tensor.device == device and tensor.layout == torch.strided and not tensor.is_neg() and not tensor.is_conj()
            and sum(max(0, size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())) < _LIMIT)


def _supported(edges, scale, dense_outputs, plan):
    device = edges.device
    if (not _float_tensor(edges, 2, device) or not _float_tensor(scale, 0, device) or scale.requires_grad
            or not edges.is_contiguous() or edges.numel() >= _LIMIT
            or not edges.size(1) or edges.size(1) % 32 or len(dense_outputs) != len(plan.buckets)
            or any(ids.device != device for _, _, ids, _ in plan.buckets) or torch.is_autocast_enabled(device.type)):
        return False
    return all(_float_tensor(out, 3, device) and out.shape == (rows, width, edges.shape[1])
               and out.is_contiguous() and out.numel() < _LIMIT
               for out, (rows, width, _, _) in zip(dense_outputs, plan.buckets, strict=True))


def _torch_gather_backward(grad, scale, plan):
    result = []
    scaled = grad * scale
    for rows, width, ids, positions in plan.buckets:
        source = scaled.index_select(0, ids)
        target = grad.new_zeros((rows * width, grad.shape[1])).index_add(0, positions, source)
        result.append(target.reshape(rows, width, grad.shape[1]))
    return tuple(result)


def _torch_scatter_backward(directions, scale, plan, features):
    parts = [scale.new_zeros((ids.numel(), features)) if values is None
             else values.flatten(0, 1).index_select(0, positions)
             for values, (_, _, ids, positions) in zip(directions, plan.buckets, strict=True)]
    ids = torch.cat([ids for _, _, ids, _ in plan.buckets])
    delta = scale.new_zeros((plan.num_edges, features)).index_copy(0, ids, torch.cat(parts))
    return delta * scale


def _stable(plan):
    if plan._versions() != plan.versions:
        raise RuntimeError("The verified E113 readout maps changed after forward")
    plan._wait()


class _EdgeAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, scale, plan):
        ctx.set_materialize_grads(False)
        ctx.plan, ctx.features = plan, grad.shape[1]
        ctx.audit_site = capture_site()
        ctx.save_for_backward(scale)
        _stable(plan)
        tensors = grad, scale, *plan.inverse
        buckets = tuple((rows, width) for rows, width, _, _ in plan.buckets) if ctx.audit_site is not None else ()
        if grad.is_cuda and _float_tensor(grad, 2, grad.device):
            from .triton_impl import launch_adjoint

            result = launch_adjoint(grad, scale, plan)
            record("attention_edge_readout", "B1", "custom_kernel", "gather_verified", tensors, context=buckets)
            return result
        record("attention_edge_readout", "B1", "native", "gradient_layout" if grad.is_cuda else "backend", tensors,
               context=buckets)
        return _torch_gather_backward(grad, scale, plan)

    @staticmethod
    def backward(ctx, *directions):
        if not ctx.needs_input_grad[0] or all(value is None for value in directions):
            return None, None, None
        scale, = ctx.saved_tensors
        plan = ctx.plan
        _stable(plan)
        tensors = scale, *directions, *plan.inverse
        if (scale.is_cuda and not torch.is_grad_enabled()
                and all(value is None or _float_tensor(value, 3, scale.device) for value in directions)):
            from .triton_impl import launch_adjoint_transpose

            result = launch_adjoint_transpose(directions, scale, plan, ctx.features)
            record("attention_edge_readout", "B2", "custom_kernel", "scatter_verified", tensors,
                   context=(ctx.features,), site=ctx.audit_site)
        else:
            result = _torch_scatter_backward(directions, scale, plan, ctx.features)
            reason = "higher_order" if torch.is_grad_enabled() else "direction_layout" if scale.is_cuda else "backend"
            record("attention_edge_readout", "B2", "native", reason, tensors, context=(ctx.features,),
                   site=ctx.audit_site)
        return result, None, None


class _EdgeReadout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, scale, plan, *dense_outputs):
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.audit_site = capture_site()
        ctx.save_for_backward(scale)
        plan._wait()
        tensors = edges, scale, *dense_outputs
        if edges.is_cuda:
            from .triton_impl import launch_readout

            result = launch_readout(edges, scale, plan, dense_outputs)
            record("attention_edge_readout", "F", "custom_kernel", "readout_verified", tensors)
            return result
        record("attention_edge_readout", "F", "native", "backend", tensors)
        result = torch.empty_like(edges)
        for output, (_, _, ids, positions) in zip(dense_outputs, plan.buckets, strict=True):
            base = edges.index_select(0, ids)
            delta = output.flatten(0, 1).index_select(0, positions)
            result.index_copy_(0, ids, base + scale * delta)
        return result

    @staticmethod
    def backward(ctx, grad):
        needs = ctx.needs_input_grad[3:]
        scale, = ctx.saved_tensors
        if grad is None or not any(needs):
            dense = (None,) * len(needs)
        elif ctx.audit_site is None:
            dense = _EdgeAdjoint.apply(grad, scale, ctx.plan)
        else:
            with restore_site(ctx.audit_site):
                dense = _EdgeAdjoint.apply(grad, scale, ctx.plan)
        return grad if ctx.needs_input_grad[0] else None, None, None, *(
            value if needed else None for value, needed in zip(dense, needs, strict=True))


def attention_edge_readout(edges, scale, dense_outputs, buckets, *, plan=None):
    """Consume dense outputs after their producer streams have joined the caller."""
    if type(plan) is not EdgeReadoutPlan:
        reason = "plan_unavailable"
    elif not _supported(edges, scale, dense_outputs, plan):
        reason = "tensor_layout_or_precision"
    elif not plan._matches(len(edges), buckets):
        reason = "plan_mismatch"
    elif edges.is_cuda and not _HAS_TRITON:
        reason = "backend"
    else:
        return _EdgeReadout.apply(edges, scale, plan, *dense_outputs)
    record("attention_edge_readout", "F", "native", reason, (edges, scale, *dense_outputs))
    return native_edge_readout(edges, scale, dense_outputs, buckets)
