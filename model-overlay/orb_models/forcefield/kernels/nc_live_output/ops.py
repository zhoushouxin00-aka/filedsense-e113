"""Attach live-only S/D output projection to scheduled canonical attention readout."""

from contextvars import ContextVar
from dataclasses import dataclass, field
import os

import torch
from torch.nn import functional as F
from torch.nn.modules import module as module_api

from ..attention_edge_readout.ops import EdgeReadoutPlan, _float_tensor, attention_edge_readout
from ..rms_norm_columns.nc_fused_b1 import fast_linear, injective_gather_w256
from ..shape_routes import enabled, record


_CURRENT = ContextVar("e113_nc_live_output_bucket", default=None)
_WIDTH = 64
_FEATURES = 256
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_LIMIT = 2**31


@dataclass(frozen=True, eq=False)
class _CompactBucket:
    index: int
    live_rows: int
    ids: torch.Tensor
    edge_rows: torch.Tensor
    inverse: torch.Tensor
    centers: torch.Tensor
    source: object
    source_versions: tuple[int, int]


@dataclass(eq=False)
class LiveOutputRoute:
    base: EdgeReadoutPlan
    eligible_weights: dict[int, tuple[int, torch.Tensor, int]]  # id(weights) -> (bucket_idx, weights, version)
    index: int  # kept for single-bucket backward compatibility
    all_buckets: bool = False
    compact_buckets: dict[int, _CompactBucket] = field(default_factory=dict)
    merged_cache: dict[tuple[int, ...], EdgeReadoutPlan] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class CompactOutput:
    values: torch.Tensor
    route: LiveOutputRoute
    bucket: _CompactBucket

    @property
    def layout(self):
        return self.bucket

    def record_stream(self, stream):
        self.values.record_stream(stream)


def prepare_live_output(metadata, plan, *, all_buckets: bool | None = None):
    """Associate one or all eligible S/D buckets with the verified dense readout."""
    if all_buckets is None:
        all_buckets = os.getenv("E113_NC_TRY_LIVE_OUTPUT_ALL") == "1"
    if type(plan) is not EdgeReadoutPlan:
        record("nc_live_output_prepare", "F", "delegated", "plan_unavailable")
        return None
    entries = metadata[0]
    if not entries or any(group.weights.ndim != 2 for group, _, _, _ in entries):
        record("nc_live_output_prepare", "F", "delegated", "bucket_layout",
               tuple(group.weights for group, _, _, _ in entries))
        return None
    buckets = tuple((*group.weights.shape, ids, positions) for group, _, ids, positions in entries)
    if not plan._matches(plan.num_edges, buckets):
        record("nc_live_output_prepare", "F", "delegated", "bucket_widths_or_plan",
               tuple(group.weights for group, _, _, _ in entries))
        return None

    if not all_buckets:
        if len(entries) != 3:
            return None
        widths = tuple(bucket[1] for bucket in buckets)
        if widths[:2] != (32, _WIDTH) or widths[2] <= _WIDTH:
            return None
        candidate_indices = (1,)
    else:
        candidate_indices = tuple(range(len(entries)))

    eligible_weights: dict[int, tuple[int, torch.Tensor, int]] = {}
    for index in candidate_indices:
        rows, width, ids, _ = buckets[index]
        weights = entries[index][0].weights
        if (not rows or width < 1 or width > 160 or weights.dtype != torch.float32
                or weights.device != ids.device or weights.requires_grad or weights.is_inference()):
            continue
        live_total = len(ids) + rows
        if not all_buckets and live_total * 5 > rows * width * 4:
            continue
        if all_buckets and live_total >= rows * width:
            continue
        eligible_weights[id(weights)] = (index, weights, weights._version)

    if not eligible_weights:
        record("nc_live_output_prepare", "F", "delegated", "density")
        return None
    first_idx = next(iter(eligible_weights.values()))[0]
    return LiveOutputRoute(plan, eligible_weights, first_idx, all_buckets=all_buckets)


def run_bucket(route, layer, tokens, weights, manual, edges):
    """Scope the currently scheduled call to deltas, within its existing stream context."""
    match = None if route is None else route.eligible_weights.get(id(weights))
    active = (
        route is not None and match is not None and not manual and layer.training and layer.recipe == "pet"
        and weights is match[1] and weights._version == match[2]
        and route.base._versions() == route.base.versions
        and _float_tensor(edges, 2, tokens.device) and edges.shape == (route.base.num_edges, _FEATURES)
        and edges.is_contiguous() and edges.numel() < _LIMIT
        and _float_tensor(layer.scale, 0, tokens.device) and not layer.scale.requires_grad
        and torch.is_grad_enabled() and not torch.is_autocast_enabled(tokens.device.type)
    )
    if not active and route is not None and enabled():
        record("nc_live_output_scope", "F", "delegated", "inactive_bucket", (tokens, weights, edges, layer.scale))
    token = _CURRENT.set((route, match[0], weights, layer.attention.output_linear) if active else None)
    try:
        return layer.deltas(tokens, weights, manual)
    finally:
        _CURRENT.reset(token)


def _compact_bucket_plan(route: LiveOutputRoute, bucket_idx: int, bucket) -> _CompactBucket | None:
    versions = bucket.live._version, bucket.offsets._version
    cached = route.compact_buckets.get(bucket_idx)
    if cached is not None:
        if cached.source is not bucket or cached.source_versions != versions:
            return None
        if cached.centers.is_cuda:
            consumer = torch.cuda.current_stream(cached.centers.device)
            if consumer != route.base.producer_stream and route.base.ready_event is not None:
                consumer.wait_event(route.base.ready_event)
                cached.centers.record_stream(consumer)
                cached.edge_rows.record_stream(consumer)
                cached.inverse.record_stream(consumer)
        return cached

    base = route.base
    base._wait()
    bucket_rows, width, ids, slots = base.buckets[bucket_idx]
    live = bucket.live
    centers = bucket.offsets.long()
    edge_rows = torch.searchsorted(live, slots)
    inverse = base.inverse[bucket_idx].index_select(0, live)
    if live.device.type == "cpu":
        center_slots = torch.arange(bucket_rows, dtype=torch.long) * width
        if (not torch.equal(live.index_select(0, centers), center_slots)
                or not torch.equal(live.index_select(0, edge_rows), slots)
                or not torch.equal(inverse.index_select(0, edge_rows), ids.to(torch.int32))):
            raise ValueError("The compact slots must preserve the verified canonical readout")

    compact = _CompactBucket(bucket_idx, len(live), ids, edge_rows, inverse, centers, bucket, versions)
    route.compact_buckets[bucket_idx] = compact
    return compact


def _plain_linear(layer, context):
    return (
        type(layer) is torch.nn.Linear and layer.training and layer.in_features == layer.out_features == _FEATURES
        and getattr(layer.forward, "__func__", None) is torch.nn.Linear.forward
        and layer.bias is not None
        and all(value.device == context.device and value.dtype == torch.float32 and value.is_contiguous()
                for value in (layer.weight, layer.bias))
        and not any(getattr(layer, name, None) or getattr(module_api, f"_global{name}", None) for name in _HOOKS)
    )


def can_project_compact_direct(layer, bucket, weights, device) -> bool:
    """Return True when the active scope can consume an already-extracted [live_rows, 256] context."""
    current = _CURRENT.get()
    if current is None:
        return False
    route, bucket_idx, expected_weights, expected_layer = current
    rows, width, ids, _ = route.base.buckets[bucket_idx]
    live_count = len(ids) + rows
    return (
        layer is expected_layer
        and weights is expected_weights
        and bucket.ghost is not None
        and bucket.ghost.width == width
        and (route.all_buckets or width == _WIDTH)
        and type(layer) is torch.nn.Linear
        and layer.training
        and layer.in_features == layer.out_features == _FEATURES
        and getattr(layer.forward, "__func__", None) is torch.nn.Linear.forward
        and layer.bias is not None
        and all(v.device == device and v.dtype == torch.float32 and v.is_contiguous()
                for v in (layer.weight, layer.bias))
        and not any(getattr(layer, name, None) or getattr(module_api, f"_global{name}", None) for name in _HOOKS)
        and bucket.live.shape == (live_count,)
        and bucket.live.dtype == torch.long
        and bucket.offsets.shape == (rows,)
        and bucket.offsets.dtype == torch.int32
        and bucket.live.device == device
        and bucket.offsets.device == device
    )


def project_ghost(layer, context, bucket, weights, *, already_compact: bool = False):
    """Project only live rows and attach compact readout metadata."""
    current = _CURRENT.get()
    if current is None:
        record("nc_live_output", "F", "delegated", "scope_unavailable", (context, weights))
        return None
    route, bucket_idx, expected_weights, expected_layer = current
    rows, width, ids, _ = route.base.buckets[bucket_idx]
    live_count = len(ids) + rows
    expected_rows = live_count if already_compact else rows * width
    if (layer is not expected_layer or weights is not expected_weights or bucket.ghost is None
            or bucket.ghost.width != width or (not route.all_buckets and width != _WIDTH)
            or not _plain_linear(layer, context)
            or context.shape != (expected_rows, _FEATURES) or not context.is_contiguous()
            or not _float_tensor(context, 2, weights.device)
            or bucket.live.shape != (live_count,) or bucket.live.dtype != torch.long
            or bucket.offsets.shape != (rows,) or bucket.offsets.dtype != torch.int32
            or bucket.live.device != context.device or bucket.offsets.device != context.device):
        record("nc_live_output", "F", "delegated", "projection_or_layout",
               (context, weights, bucket.live, bucket.offsets), context=(rows, width, live_count))
        return None
    compact_bucket = _compact_bucket_plan(route, bucket_idx, bucket)
    if compact_bucket is None:
        record("nc_live_output", "F", "delegated", "compact_layout_mismatch",
               (context, weights, bucket.live, bucket.offsets), context=(rows, width, live_count))
        return None
    live_input = context if already_compact else context.index_select(0, bucket.live)
    projected = fast_linear(live_input, layer.weight, layer.bias) if route.all_buckets else F.linear(live_input, layer.weight, layer.bias)
    record("nc_live_output", "F", "custom_graph",
           "direct_live_projection" if already_compact else "live_projection",
           (context, weights, bucket.live, bucket.offsets), context=(rows, width, live_count))
    return CompactOutput(projected.unsqueeze(1), route, compact_bucket)


def center_output(output):
    """Read center output within the same bucket stream that issued its projection."""
    if type(output) is CompactOutput:
        record("nc_live_center_readout", "F", "native", "compact_center_gather",
               (output.values, output.bucket.centers))
        if output.route.all_buckets:
            return injective_gather_w256(output.values[:, 0], output.bucket.centers)
        return output.values[:, 0].index_select(0, output.bucket.centers)
    record("nc_live_center_readout", "F", "native", "dense_center_view", (output,))
    return output[:, 0]


def merge_live_outputs(edges, scale, outputs, buckets, plan):
    """Call after the scheduler joins; use the canonical readout kernel for mixed/all-compact layouts."""
    compact = [(index, out) for index, out in enumerate(outputs) if type(out) is CompactOutput]
    if not compact:
        record("nc_live_merge_readout", "F", "delegated", "dense", (edges, scale, *outputs))
        return attention_edge_readout(edges, scale, outputs, buckets, plan=plan)

    route = compact[0][1].route
    if route.base is not plan or not plan._matches(len(edges), buckets):
        raise RuntimeError("The compact output no longer matches the canonical edge layout")

    active_key = tuple(idx for idx, _ in compact)
    mixed = route.merged_cache.get(active_key)
    if mixed is None:
        mixed_buckets = list(plan.buckets)
        mixed_inverses = list(plan.inverse)
        for index, projected in compact:
            cb = projected.bucket
            if index != cb.index or route.compact_buckets.get(index) is not cb:
                raise RuntimeError("Mismatched compact bucket slot")
            mixed_buckets[index] = (cb.live_rows, 1, cb.ids, cb.edge_rows)
            mixed_inverses[index] = cb.inverse
        tensors = (*mixed_inverses, *(t for _, _, edge_ids, positions in mixed_buckets for t in (edge_ids, positions)))
        stream = torch.cuda.current_stream(edges.device) if edges.is_cuda else None
        ready = stream.record_event() if stream is not None else None
        mixed = EdgeReadoutPlan(plan.num_edges, tuple(mixed_buckets), tuple(mixed_inverses),
                                tuple(t._version for t in tensors), stream, ready)
        route.merged_cache[active_key] = mixed
    elif mixed._versions() != mixed.versions:
        raise RuntimeError("The mixed compact readout plan tensors mutated unexpectedly")

    dense_and_live = tuple(out.values if type(out) is CompactOutput else out for out in outputs)
    record("nc_live_merge_readout", "F", "delegated", "mixed_dense_and_compact",
           (edges, scale, *dense_and_live), context=active_key)
    return attention_edge_readout(edges, scale, dense_and_live, mixed.buckets, plan=mixed)
