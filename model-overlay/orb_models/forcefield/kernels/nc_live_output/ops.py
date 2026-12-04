"""Attach the NC W64 live projection to scheduled canonical attention readout."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.modules import module as module_api

from ..attention_edge_readout.ops import EdgeReadoutPlan, _float_tensor, attention_edge_readout


_CURRENT = ContextVar("e113_nc_live_output_bucket", default=None)
_WIDTH = 64
_FEATURES = 256
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks")
_LIMIT = 2**31


@dataclass(frozen=True, eq=False)
class _CompactLayout:
    readout: EdgeReadoutPlan
    centers: torch.Tensor
    source: object
    source_versions: tuple[int, int]


@dataclass(eq=False)
class LiveOutputRoute:
    base: EdgeReadoutPlan
    weights: torch.Tensor
    weights_version: int
    index: int
    compact: _CompactLayout | None = None


@dataclass(frozen=True, eq=False)
class CompactOutput:
    values: torch.Tensor
    route: LiveOutputRoute
    layout: _CompactLayout

    def record_stream(self, stream):
        # BucketStreams leases or records the original side allocation as before.
        self.values.record_stream(stream)


def prepare_live_output(metadata, plan):
    """Associate one W64 bucket with the verified dense readout for this orientation."""
    if type(plan) is not EdgeReadoutPlan:
        return None
    entries = metadata[0]
    if len(entries) != 3 or any(group.weights.ndim != 2 for group, _, _, _ in entries):
        return None
    buckets = tuple((*group.weights.shape, ids, positions) for group, _, ids, positions in entries)
    widths = tuple(bucket[1] for bucket in buckets)
    if (widths[:2] != (32, _WIDTH) or widths[2] <= _WIDTH
            or not plan._matches(plan.num_edges, buckets)):
        return None
    index = 1
    rows, width, ids, _ = buckets[index]
    weights = entries[index][0].weights
    if (not rows or weights.dtype != torch.float32 or weights.device != ids.device or weights.requires_grad
            or weights.is_inference() or (len(ids) + rows) * 5 > rows * width * 4):
        return None
    return LiveOutputRoute(plan, weights, weights._version, index)


def run_bucket(route, layer, tokens, weights, manual, edges):
    """Scope the currently scheduled call to deltas, within its existing stream context."""
    active = (
        route is not None and not manual and layer.training and layer.recipe == "pet"
        and weights is route.weights and weights._version == route.weights_version
        and route.base._versions() == route.base.versions
        and _float_tensor(edges, 2, tokens.device) and edges.shape == (route.base.num_edges, _FEATURES)
        and edges.is_contiguous() and edges.numel() < _LIMIT
        and _float_tensor(layer.scale, 0, tokens.device) and not layer.scale.requires_grad
        and torch.is_grad_enabled() and not torch.is_autocast_enabled(tokens.device.type)
    )
    token = _CURRENT.set((route, layer.attention.output_linear) if active else None)
    try:
        return layer.deltas(tokens, weights, manual)
    finally:
        _CURRENT.reset(token)


def _compact_layout(route, bucket):
    versions = bucket.live._version, bucket.offsets._version
    if route.compact is not None:
        cached = route.compact
        if cached.source is not bucket or cached.source_versions != versions:
            return None
        cached.readout._wait()
        if cached.centers.is_cuda:
            consumer = torch.cuda.current_stream(cached.centers.device)
            if consumer != cached.readout.producer_stream:
                cached.centers.record_stream(consumer)
        return cached

    base, index = route.base, route.index
    base._wait()
    bucket_rows, width, ids, slots = base.buckets[index]
    live = bucket.live
    centers = bucket.offsets.long()
    edge_rows = torch.searchsorted(live, slots)
    inverse = base.inverse[index].index_select(0, live)
    if live.device.type == "cpu":
        center_slots = torch.arange(bucket_rows, dtype=torch.long) * width
        if (not torch.equal(live.index_select(0, centers), center_slots)
                or not torch.equal(live.index_select(0, edge_rows), slots)
                or not torch.equal(inverse.index_select(0, edge_rows), ids.to(torch.int32))):
            raise ValueError("The compact slots must preserve the verified canonical readout")

    buckets = list(base.buckets)
    inverses = list(base.inverse)
    buckets[index] = (len(live), 1, ids, edge_rows)
    inverses[index] = inverse
    tensors = (*inverses, *(t for _, _, edge_ids, positions in buckets for t in (edge_ids, positions)))
    stream = torch.cuda.current_stream(live.device) if live.is_cuda else None
    ready = stream.record_event() if stream is not None else None
    readout = EdgeReadoutPlan(base.num_edges, tuple(buckets), tuple(inverses),
                              tuple(t._version for t in tensors), stream, ready)
    route.compact = _CompactLayout(readout, centers, bucket, versions)
    return route.compact


def _plain_linear(layer, context):
    return (
        type(layer) is torch.nn.Linear and layer.training and layer.in_features == layer.out_features == _FEATURES
        and getattr(layer.forward, "__func__", None) is torch.nn.Linear.forward
        and layer.bias is not None
        and all(value.device == context.device and value.dtype == torch.float32 and value.is_contiguous()
                for value in (layer.weight, layer.bias))
        and not any(getattr(layer, name, None) or getattr(module_api, f"_global{name}", None) for name in _HOOKS)
    )


def project_ghost(layer, context, bucket, weights):
    """Call only in the incumbent ghost branch after it has waited on its producer."""
    current = _CURRENT.get()
    if current is None:
        return None
    route, expected_layer = current
    rows, width, ids, _ = route.base.buckets[route.index]
    live_count = len(ids) + rows
    if (layer is not expected_layer or weights is not route.weights or bucket.ghost is None
            or bucket.ghost.width != width or width != _WIDTH or not _plain_linear(layer, context)
            or context.shape != (rows * width, _FEATURES) or not context.is_contiguous()
            or not _float_tensor(context, 2, weights.device)
            or bucket.live.shape != (live_count,) or bucket.live.dtype != torch.long
            or bucket.offsets.shape != (rows,) or bucket.offsets.dtype != torch.int32
            or bucket.live.device != context.device or bucket.offsets.device != context.device):
        return None
    layout = _compact_layout(route, bucket)
    if layout is None:
        return None
    projected = F.linear(context.index_select(0, bucket.live), layer.weight, layer.bias)
    return CompactOutput(projected.unsqueeze(1), route, layout)


def center_output(output):
    """Read center output within the same bucket stream that issued its projection."""
    if type(output) is CompactOutput:
        return output.values[:, 0].index_select(0, output.layout.centers)
    return output[:, 0]


def merge_live_outputs(edges, scale, outputs, buckets, plan):
    """Call after the scheduler joins; use the original canonical kernel for both layouts."""
    compact = [(index, out) for index, out in enumerate(outputs) if type(out) is CompactOutput]
    if not compact:
        return attention_edge_readout(edges, scale, outputs, buckets, plan=plan)
    (index, projected), = compact
    route, layout = projected.route, projected.layout
    if (index != route.index or route.base is not plan or route.compact is not layout
            or not plan._matches(len(edges), buckets) or layout.readout._versions() != layout.readout.versions):
        raise RuntimeError("The compact output no longer matches the canonical edge layout")
    dense_and_live = tuple(projected.values if i == index else out for i, out in enumerate(outputs))
    mixed = layout.readout
    return attention_edge_readout(edges, scale, dense_and_live, mixed.buckets, plan=mixed)
