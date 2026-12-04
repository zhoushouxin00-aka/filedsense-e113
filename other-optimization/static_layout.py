"""Prepare E113 bucket32 S/D integer indices from the current CPU graph."""

import atexit
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os

import numpy as np
import torch


@dataclass(frozen=True)
class Bucket:
    shape: tuple[int, int]
    tokens: slice
    positions: slice
    centers: slice
    edges: slice
    edge_positions: slice


@dataclass(frozen=True)
class Layout:
    indices: torch.Tensor
    buckets: tuple[Bucket, ...]
    centers: slice
    edges: slice


def matches_model_config(model):
    # ExperimentConfig.as_dict omits ModelConfig's default PET recipe.
    return (model.get("pet_local_sequence") == "SFR-DFR"
            and model.get("pet_block_recipe", "pet") == "pet"
            and model.get("pet_attention_layout") == "bucket32")


def precompute(endpoint, num_nodes):
    """Match TokenLayout's stable rows and first-seen buckets without a dense table."""
    if (num_nodes < 1 or endpoint.device.type != "cpu"
            or endpoint.ndim != 1 or endpoint.dtype != torch.long):
        return None
    centers = endpoint.numpy()
    if centers.size and (centers.min() < 0 or centers.max() >= num_nodes):
        return None
    degree = np.bincount(centers, minlength=num_nodes)
    lengths = degree + 1
    starts = np.cumsum(lengths) - lengths
    # Stable sort preserves the original edge order even for repeated centers.
    order = np.argsort(centers, kind="stable")
    canonical = np.empty(num_nodes + len(centers), dtype=np.int64)
    canonical[starts] = np.arange(num_nodes)
    edge_positions = np.arange(len(centers)) + np.repeat(np.arange(1, num_nodes + 1), degree)
    canonical[edge_positions] = num_nodes + order

    buckets = {}
    for node, length in enumerate(lengths.tolist()):
        buckets.setdefault(max(5, (length - 1).bit_length()), []).append(node)
    parts, size = [], 0

    def append(values):
        nonlocal size
        section = slice(size, size + len(values))
        parts.append(values)
        size = section.stop
        return section

    pending = []
    for node_group in buckets.values():
        nodes = np.asarray(node_group, dtype=np.int64)
        count = lengths[nodes]
        width = int(count.max())
        within = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        real = canonical[np.repeat(starts[nodes], count) + within]
        positions = np.repeat(np.arange(len(nodes)), count) * width + within
        edges = within != 0
        pending.append(((len(nodes), width), append(real), append(positions), nodes,
                        real[edges] - num_nodes, append(positions[edges])))

    center_start = size
    center_slices = [append(row[3]) for row in pending]
    all_centers = slice(center_start, size)
    edge_start = size
    edge_slices = [append(row[4]) for row in pending]
    all_edges = slice(edge_start, size)
    groups = tuple(Bucket(shape, real, positions, group_centers, group_edges, edge_pos)
                   for (shape, real, positions, _, _, edge_pos), group_centers, group_edges
                   in zip(pending, center_slices, edge_slices, strict=True))
    return Layout(torch.from_numpy(np.concatenate(parts)), groups, all_centers, all_edges)


def materialize(layout, weights, batch_type):
    """Transfer integers once and reconstruct cutoff weights on their original device."""
    indices = layout.indices.to(device=weights.device, non_blocking=True)
    entries = []
    for bucket in layout.buckets:
        ids, positions = indices[bucket.tokens], indices[bucket.positions]
        rows, width = bucket.shape
        packed = weights.new_zeros(rows * width).index_copy(
            0, positions, weights.index_select(0, ids)).reshape(rows, width)
        entries.append((batch_type(ids, positions, packed), indices[bucket.centers],
                        indices[bucket.edges], indices[bucket.edge_positions]))
    return entries, indices[layout.centers], indices[layout.edges]


def install(trainer_module, *, layouts_for_graph=None):
    """Scope the precomputation to an exact native E113 training microbatch."""
    from orb_models.forcefield.base import AtomGraphs
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor, NodeAttentionBatch

    trainer = trainer_module.Trainer
    original_step = trainer._train_step
    original_prepare = trainer._prepare_batch
    original_metadata = LocalRecipeProcessor._metadata
    active = ContextVar("e113_cpu_sd_layout", default=None)
    owner = os.getpid()
    rank = os.environ.get("RANK", "0")
    mode = "main" if layouts_for_graph is None else "worker"
    counts = {"eligible_steps": 0, "prepared_layouts": 0, "metadata_hits": 0,
              "metadata_active_fallbacks": 0, "metadata_outside_scope": 0}

    @atexit.register
    def report_activation():
        if os.getpid() == owner:
            fields = " ".join(f"{name}={count}" for name, count in counts.items())
            print(f"E113_S_D_LAYOUT_TOTAL rank={rank} mode={mode} {fields}", flush=True)

    @wraps(original_step)
    def train_step(self, *args, **kwargs):
        model = self.config.get("model", {})
        denoising = self.config.get("denoising", {})
        rebuild = (denoising.get("enabled") and denoising.get("recompute_neighbors")
                   and denoising.get("neighbor_rebuild_mode") == "rank_device")
        if not self._strict_fp32_first_step_checked or rebuild or not matches_model_config(model):
            return original_step(self, *args, **kwargs)
        counts["eligible_steps"] += 1
        token = active.set((self, {}))
        try:
            return original_step(self, *args, **kwargs)
        finally:
            active.reset(token)

    @wraps(original_prepare)
    def prepare_batch(self, batch):
        prepared, rebuild_seconds = original_prepare(self, batch)
        state = active.get()
        if state is None or self is not state[0]:
            return prepared, rebuild_seconds
        pending = state[1]
        pending.clear()
        if (type(batch) is AtomGraphs and type(prepared) is AtomGraphs
                and batch.n_node.device.type == "cpu" and batch.n_node.dtype == torch.long):
            n = int(batch.n_node.sum())
            endpoints = ((batch.senders, prepared.senders), (batch.receivers, prepared.receivers))
            layouts = (None, None) if layouts_for_graph is None else layouts_for_graph(batch)
            if layouts is None:
                return prepared, rebuild_seconds
            for (cpu, target), layout in zip(endpoints, layouts, strict=True):
                if cpu.shape == target.shape and cpu.dtype == target.dtype and not target.is_inference():
                    if layouts_for_graph is None:
                        layout = precompute(cpu, n)
                    if layout is not None:
                        counts["prepared_layouts"] += 1
                        pending[id(target)] = (target, target._version, n, layout)
        return prepared, rebuild_seconds

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        state = active.get()
        if (state is not None and type(self) is LocalRecipeProcessor
                and (self.sequence, self.recipe, self.attention_layout) == ("SFR-DFR", "pet", "bucket32")):
            match = state[1].get(id(endpoint))
            if (match is not None and endpoint is match[0] and endpoint._version == match[1]
                    and n == match[2] and weights.device == endpoint.device
                    and weights.ndim == 1 and weights.numel() == n + endpoint.numel()):
                result = materialize(match[3], weights, NodeAttentionBatch)
                counts["metadata_hits"] += 1
                if counts["metadata_hits"] == 1:
                    print(f"E113_S_D_LAYOUT_ACTIVE rank={rank} mode={mode}", flush=True)
                return result
        counts["metadata_active_fallbacks" if state is not None else "metadata_outside_scope"] += 1
        return original_metadata(self, endpoint, n, weights)

    trainer._train_step = train_step
    trainer._prepare_batch = prepare_batch
    LocalRecipeProcessor._metadata = metadata
