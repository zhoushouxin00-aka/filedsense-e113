"""A single adjoint for the private edge input of an E113 NC attention block."""

from dataclasses import dataclass
from importlib.util import find_spec

import torch

from ..attention_edge_readout.ops import validate_edge_readout_layout
from ..attention_pack.ops import _supported_indices, native_attention_pack
from ..shape_routes import capture_site, record


_FEATURES = 256
_OFFSET_LIMIT = 2**31
_HAS_TRITON = find_spec("triton") is not None


@dataclass(frozen=True, eq=False)
class InputPlan:
    num_edges: int
    buckets: tuple
    slot_to_edge: tuple
    edge_bucket: torch.Tensor
    edge_offset: torch.Tensor
    versions: tuple
    stream: torch.cuda.Stream | None
    ready: torch.cuda.Event | None

    def tensors(self):
        return (*self.slot_to_edge, self.edge_bucket, self.edge_offset,
                *(tensor for _, _, ids, slots in self.buckets for tensor in (ids, slots)))

    def stable(self):
        return self.versions == tuple(tensor._version for tensor in self.tensors())

    def wait(self):
        if self.ready is not None and torch.cuda.current_stream(self.edge_bucket.device) != self.stream:
            stream = torch.cuda.current_stream(self.edge_bucket.device)
            stream.wait_event(self.ready)
            for tensor in self.tensors():
                tensor.record_stream(stream)


def prepare_input_plan(num_edges, buckets, *, verified=False):
    """Bind the existing immutable S/D maps to an orientation's canonical edge order."""
    buckets = tuple(buckets)
    if (not verified or not 2 <= len(buckets) <= 4 or torch.is_inference_mode_enabled()
            or not 0 < num_edges * _FEATURES < _OFFSET_LIMIT):
        return None
    device = buckets[0][2].device
    if (device.type not in {"cpu", "cuda"}
            or sum(ids.numel() for _, _, ids, _ in buckets) != num_edges
            or not all(_supported_indices(rows, width, num_edges, ids, slots)
                       and ids.device == device and ids.numel() > 0 and not ids.is_inference()
                       and not slots.is_inference() and rows * width * _FEATURES < _OFFSET_LIMIT
                       for rows, width, ids, slots in buckets)):
        return None
    if device.type == "cpu":
        validate_edge_readout_layout(num_edges, buckets)
    edge_bucket = torch.empty(num_edges, dtype=torch.int32, device=device)
    edge_offset = torch.empty_like(edge_bucket)
    slot_to_edge = []
    for bucket, (rows, width, ids, slots) in enumerate(buckets):
        slot_to_edge.append(torch.full((rows * width,), -1, dtype=torch.int32, device=device)
                            .index_copy_(0, slots, ids.to(torch.int32)))
        edge_bucket.index_fill_(0, ids, bucket)
        edge_offset.index_copy_(0, ids, slots.to(torch.int32))
    stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    indices = (*slot_to_edge, edge_bucket, edge_offset,
               *(tensor for _, _, ids, slots in buckets for tensor in (ids, slots)))
    return InputPlan(num_edges, buckets, tuple(slot_to_edge), edge_bucket, edge_offset,
                     tuple(tensor._version for tensor in indices), stream,
                     None if stream is None else stream.record_event())


def prepare_from_metadata(metadata, *, verified=False):
    entries, _, edge_ids = metadata
    buckets = ((*group.weights.shape, ids, slots) for group, _, ids, slots in entries)
    return prepare_input_plan(edge_ids.numel(), buckets, verified=verified)


def _float_tensor(tensor, shape, device):
    return (type(tensor) is torch.Tensor and tensor.shape == shape and tensor.dtype == torch.float32
            and tensor.layout == torch.strided and tensor.device == device and not tensor.is_conj()
            and not tensor.is_neg() and all(0 <= stride < _OFFSET_LIMIT for stride in tensor.stride())
            and sum((length - 1) * stride for length, stride in zip(shape, tensor.stride())) < _OFFSET_LIMIT)


def _current(plan):
    if not plan.stable():
        raise RuntimeError("The verified E113 input bucket maps changed during the attention call")
    plan.wait()


def _torch_join(residual, parts, plan):
    present = [(part, ids, slots) for part, (_, _, ids, slots) in zip(parts, plan.buckets, strict=True)
               if part is not None]
    if not present:
        return residual
    output = present[0][0].new_zeros((plan.num_edges, _FEATURES))
    for part, ids, slots in present:
        live = part.flatten(0, 1).index_select(0, slots)
        output.index_copy_(0, ids, live)
    if residual is not None:
        output = output + residual
    if len(present) > 1:
        # All other used buckets contributed positive zero at each live row.
        output = output + 0.0
    return output


class _EdgeGradientLinks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, edges, plan):
        ctx.set_materialize_grads(False)
        ctx.plan = plan
        ctx.audit_site = capture_site()
        # The auxiliary outputs carry only each bucket's gradient shape. Pack
        # reads its values directly from canonical storage, in the old order.
        carriers = tuple(edges.as_strided((rows, width, _FEATURES), (0, 0, 1))
                         for rows, width, _, _ in plan.buckets)
        return edges.view_as(edges), *carriers

    @staticmethod
    def backward(ctx, residual, *parts):
        plan = ctx.plan
        buckets = tuple((rows, width) for rows, width, _, _ in plan.buckets) if ctx.audit_site is not None else ()
        if all(part is None for part in parts):
            record("joint_bucket_input_join", "B1", "native", "residual_only", (residual, *parts),
                   context=buckets, site=ctx.audit_site)
            return residual, None
        _current(plan)
        device = plan.edge_bucket.device
        if (device.type == "cuda" and not torch.is_grad_enabled()
                and all(part is None or _float_tensor(part, (rows, width, _FEATURES), device)
                        for part, (rows, width, _, _) in zip(parts, plan.buckets, strict=True))
                and (residual is None or _float_tensor(residual, (plan.num_edges, _FEATURES), device))):
            from .triton_impl import launch_join

            joined = launch_join(residual, parts, plan)
            record("joint_bucket_input_join", "B1", "custom_kernel", "edge_join_verified", (residual, *parts),
                   context=buckets, site=ctx.audit_site)
            return joined, None
        reason = "recorded_native_graph" if torch.is_grad_enabled() else "layout" if device.type == "cuda" else "backend"
        result = _torch_join(residual, parts, plan)
        record("joint_bucket_input_join", "B1", "native", reason, (residual, *parts),
               context=buckets, site=ctx.audit_site)
        return result, None


def _center_cotangent(upstream):
    center = upstream[:, 0]
    if (center.is_cuda and _HAS_TRITON and not torch.is_grad_enabled()
            and 0 < center.numel() < _OFFSET_LIMIT
            and _float_tensor(center, (center.shape[0], _FEATURES), center.device)
            and not center._is_zerotensor()):
        from .triton_impl import launch_center_copy

        return launch_center_copy(center), True
    return center.contiguous(), False


def _native_center_receiver(projected):
    node = projected.grad_fn
    if (node is None or node.name() != "AddmmBackward0"
            or not _float_tensor(projected, (projected.shape[0], _FEATURES), projected.device)
            or not projected.is_contiguous() or projected._backward_hooks):
        return False
    bias, inputs, weight = (edge[0] for edge in node.next_functions)
    return (all(edge is not None for edge in (bias, inputs, weight))
            and bias.name() == "torch::autograd::AccumulateGrad"
            and inputs.name() == "IndexSelectBackward0" and weight.name() == "TBackward0")


def _center_view_cotangent(upstream):
    center = upstream[:, 0]
    if (not torch.is_grad_enabled() and upstream.is_contiguous()
            and center.shape[0] > 0 and not center._is_zerotensor()
            and _float_tensor(upstream, (*upstream.shape[:2], _FEATURES), upstream.device)):
        # CatBackward's first narrow, followed by UnsqueezeBackward, has this
        # same layout. The receiving native Linear reads the original storage.
        return center, True
    return center.contiguous(), False


class _PackBucket(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, canonical, carrier, plan, index, custom_center_vjp, center_view):
        ctx.set_materialize_grads(False)
        ctx.custom_center_vjp = custom_center_vjp
        ctx.center_view = center_view
        ctx.audit_site = capture_site()
        rows, width, ids, slots = plan.buckets[index]
        if canonical.is_cuda and _float_tensor(center, (rows, _FEATURES), canonical.device):
            from ..attention_pack.triton_impl import launch_pack

            result = launch_pack(center, canonical, plan.slot_to_edge[index], width)
            record("joint_bucket_input_pack", "F", "custom_kernel", "pack_verified",
                   (center, canonical, ids, slots), context=(rows, width))
            return result
        record("joint_bucket_input_pack", "F", "native", "center_layout" if canonical.is_cuda else "backend",
               (center, canonical, ids, slots), context=(rows, width))
        return native_attention_pack(center, canonical, ids, slots, width)

    @staticmethod
    def backward(ctx, upstream):
        if upstream is None:
            return (None,) * 7
        needs_center, _, needs_edges = ctx.needs_input_grad[:3]
        if needs_center and ctx.center_view:
            center, retained = _center_view_cotangent(upstream)
            if retained:
                route, implementation = "custom_graph", "center_view_native_linear"
            else:
                route, implementation = "native", "center_view_upstream_guard"
        elif needs_center and ctx.custom_center_vjp:
            center, launched = _center_cotangent(upstream)
            if launched:
                route, implementation = "custom_kernel", "center_copy_verified"
            else:
                route, implementation = "native", "center_copy_guard"
        else:
            center = upstream[:, 0].contiguous() if needs_center else None
            route, implementation = "native", "center_and_carrier"
        record("joint_bucket_input_pack", "B1", route, implementation, (upstream,),
               context=(needs_center, needs_edges), site=ctx.audit_site)
        # The carrier delivers the original upstream tensor to the shared edge join.
        return center, None, upstream if needs_edges else None, None, None, None, None


@dataclass(frozen=True, eq=False)
class JointInput:
    canonical: torch.Tensor
    residual: torch.Tensor
    carriers: tuple
    plan: InputPlan
    custom_center_vjp: bool = False
    retain_center_view: bool = False

    def pack(self, projected, index):
        """Run one original pack at its normal position in the bucket loop."""
        _current(self.plan)
        center_view = self.retain_center_view and _native_center_receiver(projected)
        return _PackBucket.apply(projected, self.canonical, self.carriers[index], self.plan, index,
                                 self.custom_center_vjp, center_view)


def begin_joint_input(edges, plan, *, verified_private_input=False, custom_center_vjp=False, retain_center_view=False):
    """Return a local-only input link, or None so the caller can run its existing path."""
    if custom_center_vjp and retain_center_view:
        raise ValueError("Choose one joint-center VJP trial")
    if not verified_private_input:
        reason = "private_input_unverified"
    elif type(plan) is not InputPlan or not plan.stable():
        reason = "plan_unavailable_or_stale"
    elif (not _float_tensor(edges, (plan.num_edges, _FEATURES), plan.edge_bucket.device)
          or not edges.is_contiguous()):
        reason = "edge_layout"
    elif not edges.requires_grad or not torch.is_grad_enabled() or torch.compiler.is_compiling():
        reason = "autograd_or_compilation"
    elif (torch.is_autocast_enabled(edges.device.type)
          or (edges.is_cuda and (not _HAS_TRITON or torch.backends.cuda.matmul.allow_tf32
                                  or torch.get_float32_matmul_precision() != "highest"))):
        reason = "precision_or_backend"
    else:
        plan.wait()
        residual, *carriers = _EdgeGradientLinks.apply(edges, plan)
        record("joint_bucket_input_link", "F", "custom_graph", "private_input_carriers", (edges, *carriers))
        return JointInput(edges.detach(), residual, tuple(carriers), plan, custom_center_vjp, retain_center_view)
    record("joint_bucket_input_link", "F", "delegated", reason, (edges,))
    return None
