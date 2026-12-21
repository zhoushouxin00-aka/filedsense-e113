"""Precompute and materialize unpadded S/D CSR neighborhood tables for E113."""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
import os
from typing import NamedTuple

import numpy as np
import torch


def matches_model_config(model: dict) -> bool:
    return (
        model.get("pet_local_sequence") == "SFR-DFR"
        and model.get("pet_block_recipe", "pet") == "pet"
        and model.get("pet_attention_layout") == "bucket32"
    )


class HostCSRLayout(NamedTuple):
    # Packed int32 tensor pinned automatically by PyTorch DataLoader pin_memory thread:
    #   [0 : N+1]                           -> row_ptr
    #   [N+1 : N+1+E]                       -> csr_edges
    #   [N+1+E : 2*N+1+E]                   -> center_order (argsort(-L_c, stable))
    #   [2*N+1+E : 3*N+2+E]                 -> quad_ptr (prefix sum of L_c^2 over c=0..N-1)
    #   [3*N+2+E : 3*N+2+E + (n_gt64 + 1)]  -> gt64_quad_ptr (prefix sum of L_c^2 over sorted 0..n_gt64-1)
    packed_ints: torch.Tensor
    n_nodes: int
    n_edges: int
    n_gt64: int
    n_gt32: int
    max_len: int
    max_len_gt64: int
    quad_total: int
    gt64_quad_total: int
    n_gt128: int = 0


@dataclass(frozen=True)
class UnpaddedCSRMetadata:
    row_ptr: torch.Tensor
    csr_edges: torch.Tensor
    center_order: torch.Tensor
    quad_ptr: torch.Tensor
    gt64_quad_ptr: torch.Tensor
    log_cutoff: torch.Tensor
    n_nodes: int
    n_edges: int
    n_gt64: int
    n_gt32: int
    max_len: int
    max_len_gt64: int
    quad_total: int
    gt64_quad_total: int
    n_gt128: int = 0


class PrefetchedCSRGraph(NamedTuple):
    graph: object
    layouts: tuple[HostCSRLayout | None, HostCSRLayout | None]
    target_proof: tuple | None = None

    @property
    def system_id(self):
        return self.graph.system_id


_ACTIVE_GRAPH_PROOFS: dict[int, tuple[object, tuple]] = {}


def lookup_graph_proof(graph: object) -> tuple | None:
    entry = _ACTIVE_GRAPH_PROOFS.get(id(graph))
    if entry is not None and entry[0] is graph:
        return entry[1]
    return None


def precompute_csr(endpoint: torch.Tensor, num_nodes: int) -> HostCSRLayout | None:
    """Build exact unpadded CSR tables and descending-degree LPT CTA schedule on CPU."""
    if (
        num_nodes < 1
        or endpoint.device.type != "cpu"
        or endpoint.ndim != 1
        or endpoint.dtype != torch.long
    ):
        return None
    centers = endpoint.numpy()
    num_edges = int(centers.size)
    if num_edges and (centers.min() < 0 or centers.max() >= num_nodes):
        return None

    degree = np.bincount(centers, minlength=num_nodes).astype(np.int32, copy=False)
    lengths = degree + np.int32(1)

    row_ptr = np.empty(num_nodes + 1, dtype=np.int32)
    row_ptr[0] = 0
    np.cumsum(degree, dtype=np.int32, out=row_ptr[1:])

    # Stable sort preserves exact canonical edge ordering per center atom.
    csr_edges = np.argsort(centers, kind="stable").astype(np.int32, copy=False)

    # Descending L_c order schedules widest neighborhoods first across GPU SMs.
    center_order = np.argsort(-lengths, kind="stable").astype(np.int32, copy=False)
    sorted_lengths = lengths[center_order]

    n_gt128 = int(np.count_nonzero(sorted_lengths > 128))
    n_gt64 = int(np.count_nonzero(sorted_lengths > 64))
    n_gt32 = int(np.count_nonzero(sorted_lengths > 32))
    max_len = int(sorted_lengths[0])
    max_len_gt64 = int(sorted_lengths[0]) if n_gt64 > 0 else 0

    lengths64 = lengths.astype(np.int64)
    sq64 = lengths64 * lengths64
    quad_total64 = int(sq64.sum())
    if quad_total64 > np.iinfo(np.int32).max:
        return None

    quad_ptr = np.empty(num_nodes + 1, dtype=np.int32)
    quad_ptr[0] = 0
    np.cumsum(sq64.astype(np.int32, copy=False), dtype=np.int32, out=quad_ptr[1:])

    gt64_quad_ptr = np.empty(n_gt64 + 1, dtype=np.int32)
    gt64_quad_ptr[0] = 0
    if n_gt64 > 0:
        gt64_sq = (sorted_lengths[:n_gt64].astype(np.int64) ** 2).astype(np.int32, copy=False)
        np.cumsum(gt64_sq, dtype=np.int32, out=gt64_quad_ptr[1:])
    gt64_quad_total = int(gt64_quad_ptr[-1])

    total_ints = (num_nodes + 1) + num_edges + num_nodes + (num_nodes + 1) + (n_gt64 + 1)
    packed = np.empty(total_ints, dtype=np.int32)
    p0 = num_nodes + 1
    p1 = p0 + num_edges
    p2 = p1 + num_nodes
    p3 = p2 + (num_nodes + 1)
    packed[0:p0] = row_ptr
    packed[p0:p1] = csr_edges
    packed[p1:p2] = center_order
    packed[p2:p3] = quad_ptr
    packed[p3:] = gt64_quad_ptr

    return HostCSRLayout(
        packed_ints=torch.from_numpy(packed),
        n_nodes=num_nodes,
        n_edges=num_edges,
        n_gt64=n_gt64,
        n_gt32=n_gt32,
        max_len=max_len,
        max_len_gt64=max_len_gt64,
        quad_total=quad_total64,
        gt64_quad_total=gt64_quad_total,
        n_gt128=n_gt128,
    )


def materialize_csr(
    layout: HostCSRLayout,
    log_cutoff: torch.Tensor,
) -> UnpaddedCSRMetadata:
    """Transfer packed int32 CSR metadata in one non-blocking DMA and slice views."""
    device_ints = layout.packed_ints.to(device=log_cutoff.device, non_blocking=True)
    n = layout.n_nodes
    e = layout.n_edges
    p0 = n + 1
    p1 = p0 + e
    p2 = p1 + n
    p3 = p2 + (n + 1)
    return UnpaddedCSRMetadata(
        row_ptr=device_ints.narrow(0, 0, n + 1),
        csr_edges=device_ints.narrow(0, p0, e),
        center_order=device_ints.narrow(0, p1, n),
        quad_ptr=device_ints.narrow(0, p2, n + 1),
        gt64_quad_ptr=device_ints.narrow(0, p3, layout.n_gt64 + 1),
        log_cutoff=log_cutoff,
        n_nodes=n,
        n_edges=e,
        n_gt64=layout.n_gt64,
        n_gt32=layout.n_gt32,
        max_len=layout.max_len,
        max_len_gt64=layout.max_len_gt64,
        quad_total=layout.quad_total,
        gt64_quad_total=layout.gt64_quad_total,
        n_gt128=layout.n_gt128,
    )


def _precompute_worker_graph_proof(graph, n_nodes: int) -> tuple | None:
    if os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower() != "tier1":
        return None
    st_dict = getattr(graph, "system_targets", None)
    nt_dict = getattr(graph, "node_targets", None)
    sf_dict = getattr(graph, "system_features", None)
    n_node = getattr(graph, "n_node", None)
    n_edge = getattr(graph, "n_edge", None)
    if (
        type(st_dict) is not dict
        or type(nt_dict) is not dict
        or type(n_node) is not torch.Tensor
        or type(n_edge) is not torch.Tensor
        or n_node.device.type != "cpu"
        or n_edge.device.type != "cpu"
    ):
        return None
    et = st_dict.get("energy")
    ft = nt_dict.get("forces")
    st = st_dict.get("stress")
    if not all(
        type(t) is torch.Tensor and t.device.type == "cpu" and t.layout == torch.strided
        for t in (et, ft, st)
    ):
        return None
    verified = []
    sig = []
    for domain, d in (("node", nt_dict), ("system", st_dict)):
        for k in sorted(d):
            v = d[k]
            if type(v) is not torch.Tensor or v.device.type != "cpu" or v.layout != torch.strided:
                return None
            if bool(torch.isinf(v).any()):
                return None
            verified.append(f"{domain}:{k}")
            sig.append((domain, k, tuple(v.shape), v.dtype))
    ce = int((~torch.isnan(et)).sum())
    cf = int((~torch.isnan(ft)).sum())
    if st.shape[-2:] == (3, 3):
        st_n = st.numel()
        cs = int((~torch.isnan(st)).sum())
    elif st.ndim == 2 and st.shape[-1] == 6:
        st_n = st.shape[0] * 9
        valid_s = ~torch.isnan(st)
        cs = int(valid_s[:, :3].sum()) + 2 * int(valid_s[:, 3:].sum())
    else:
        return None
    all_valid = (ce == et.numel()) and (cf == ft.numel()) and (cs == st_n)
    has_nopbc = True
    raw_cell = sf_dict.get("cell") if type(sf_dict) is dict else None
    cell_sig = None
    if type(raw_cell) is torch.Tensor and raw_cell.device.type == "cpu" and raw_cell.ndim == 3:
        has_nopbc = bool(torch.any(torch.all(raw_cell == 0.0, dim=(1, 2))).item())
        cell_sig = (tuple(raw_cell.shape), raw_cell.dtype)
    cpu_info = (int(n_node.numel()), int(n_nodes), int(n_edge.sum().item()), has_nopbc)
    meta_sig = (tuple(n_node.shape), n_node.dtype, tuple(n_edge.shape), n_edge.dtype, cell_sig)
    return (ce, cf, cs, all_valid, tuple(verified), tuple(sig), cpu_info, meta_sig)


def collate_csr_graphs(graphs):
    """Concatenate graphs identically to batch_graphs and precompute unpadded S/D CSR tables."""
    from orb_models.forcefield.base import batch_graphs

    graph = batch_graphs(graphs)
    n = int(graph.n_node.sum())
    layouts = tuple(
        precompute_csr(endpoint, n)
        for endpoint in (graph.senders, graph.receivers)
    )
    proof = _precompute_worker_graph_proof(graph, n)
    return PrefetchedCSRGraph(graph, layouts, proof)


def _prewarm_worker_shards(worker_id: int, *, base_init_fn, rank: int, num_workers: int) -> None:
    if base_init_fn is not None:
        base_init_fn(worker_id)
    if os.environ.get("E113_SKIP_SHARD_PREWARM") == "1":
        return
    info = torch.utils.data.get_worker_info()
    dataset = None if info is None else info.dataset
    source = getattr(dataset, "source", None)
    files = getattr(source, "files", None)
    if (
        dataset is None
        or not files
        or not hasattr(dataset, "_databases")
        or not hasattr(dataset, "_database_pid")
        or not hasattr(dataset, "_close_connections")
    ):
        return
    from orbv3_repro.data.ase_data import _connect_database

    dataset._close_connections()
    dataset._database_pid = os.getpid()
    unique_files = list(dict.fromkeys(files))
    if not unique_files:
        return
    slot = rank * max(1, num_workers) + int(worker_id)
    offset = (slot * 163) % len(unique_files)
    rotated = unique_files[offset:] + unique_files[:offset]

    def _open_one(path):
        return path, _connect_database(path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        dataset._databases = dict(pool.map(_open_one, rotated))


def install(
    trainer_module,
    *,
    active_var: ContextVar,
    use_worker_loader: bool = True,
):
    """Install worker CSR collation and GPU CSR materialization gated by active_var."""
    from orb_models.forcefield.base import AtomGraphs, batch_graphs
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
    from torch.utils.data import DataLoader

    trainer = trainer_module.Trainer
    original_init = trainer.__init__
    original_step = trainer._train_step
    original_prepare = trainer._prepare_batch
    original_metadata = LocalRecipeProcessor._metadata

    sidecars_var = ContextVar("e113_unpadded_csr_sidecars", default=None)
    prepared_var = ContextVar("e113_unpadded_csr_prepared", default=None)
    owner = os.getpid()
    rank = os.environ.get("RANK", "0")
    counts = {
        "steps": 0,
        "prepared_layouts": 0,
        "metadata_hits": 0,
        "metadata_fallbacks": 0,
        "metadata_outside_scope": 0,
    }

    @atexit.register
    def _report():
        if os.getpid() == owner:
            fields = " ".join(f"{k}={v}" for k, v in counts.items())
            print(f"E113_UNPADDED_CSR_LAYOUT rank={rank} {fields}", flush=True)

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if not use_worker_loader:
            return
        model = self.config.get("model", {})
        denoising = self.config.get("denoising", {})
        loader = self.data.train_loader
        if (
            type(loader) is not DataLoader
            or loader.collate_fn is not batch_graphs
            or loader is getattr(self.data, "validation_loader", None)
            or denoising.get("enabled")
            or not matches_model_config(model)
            or self.runtime.balanced_batching
        ):
            return
        rank_idx = int(os.environ.get("RANK", "0"))
        prewarm_init = partial(
            _prewarm_worker_shards,
            base_init_fn=loader.worker_init_fn,
            rank=rank_idx,
            num_workers=loader.num_workers,
        )
        avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
        use_pin_memory = bool(
            loader.pin_memory
            or os.environ.get("E113_MEGAKERNEL2_MODE", "none").strip().lower() == "tier1"
        )
        if avail_cpus >= 24 and loader.num_workers > 0:
            target_prefetch = max(12, loader.prefetch_factor or 2)
            self.data.train_loader = DataLoader(
                loader.dataset,
                batch_sampler=loader.batch_sampler,
                num_workers=loader.num_workers,
                collate_fn=collate_csr_graphs,
                pin_memory=use_pin_memory,
                worker_init_fn=prewarm_init,
                generator=loader.generator,
                prefetch_factor=target_prefetch,
                persistent_workers=loader.persistent_workers,
                timeout=loader.timeout,
            )
            loader = self.data.train_loader
        else:
            loader.collate_fn = collate_csr_graphs
            if use_pin_memory and not loader.pin_memory:
                loader.pin_memory = True
            if loader.num_workers > 0:
                loader.worker_init_fn = prewarm_init
        print(
            f"E113_UNPADDED_CSR_LOADER rank={rank} num_workers={loader.num_workers} prefetch={loader.prefetch_factor}",
            flush=True,
        )

    @wraps(original_step)
    def train_step(self, batches, *args, **kwargs):
        sequence = [batches] if type(batches) is PrefetchedCSRGraph else batches
        sidecars = {}
        native = batches
        if type(sequence) in (list, tuple):
            sidecars = {
                id(item.graph): item
                for item in sequence
                if type(item) is PrefetchedCSRGraph
            }
            for item in sequence:
                if type(item) is PrefetchedCSRGraph and item.target_proof is not None:
                    _ACTIVE_GRAPH_PROOFS[id(item.graph)] = (item.graph, item.target_proof)
            if sidecars:
                native = type(sequence)(
                    item.graph if type(item) is PrefetchedCSRGraph else item
                    for item in sequence
                )
        model = self.config.get("model", {})
        denoising = self.config.get("denoising", {})
        rebuild = (
            denoising.get("enabled")
            and denoising.get("recompute_neighbors")
            and denoising.get("neighbor_rebuild_mode") == "rank_device"
        )
        if rebuild or not matches_model_config(model):
            return original_step(self, native, *args, **kwargs)

        counts["steps"] += 1
        t_side = sidecars_var.set(sidecars)
        t_prep = prepared_var.set((self, {}))
        try:
            return original_step(self, native, *args, **kwargs)
        finally:
            _ACTIVE_GRAPH_PROOFS.clear()
            prepared_var.reset(t_prep)
            sidecars_var.reset(t_side)

    @wraps(original_prepare)
    def prepare_batch(self, batch):
        prepared, rebuild_seconds = original_prepare(self, batch)
        state = prepared_var.get()
        if state is None or state[0] is not self:
            return prepared, rebuild_seconds
        pending = state[1]
        pending.clear()
        if (
            type(batch) is AtomGraphs
            and type(prepared) is AtomGraphs
            and batch.n_node.device.type == "cpu"
            and batch.n_node.dtype == torch.long
            and not rebuild_seconds
        ):
            n = int(batch.n_node.sum())
            sidecars = sidecars_var.get()
            match = None if sidecars is None else sidecars.get(id(batch))
            layouts = (
                match.layouts
                if (match is not None and match.graph is batch)
                else (None, None)
            )
            endpoints = (
                (batch.senders, prepared.senders),
                (batch.receivers, prepared.receivers),
            )
            for (cpu_ep, gpu_ep), layout in zip(endpoints, layouts, strict=True):
                if (
                    cpu_ep.shape == gpu_ep.shape
                    and cpu_ep.dtype == gpu_ep.dtype
                    and not gpu_ep.is_inference()
                ):
                    if layout is None:
                        layout = precompute_csr(cpu_ep, n)
                    if layout is not None:
                        counts["prepared_layouts"] += 1
                        pending[id(gpu_ep)] = (gpu_ep, gpu_ep._version, n, layout)
        return prepared, rebuild_seconds

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        if not active_var.get():
            counts["metadata_outside_scope"] += 1
            return original_metadata(self, endpoint, n, weights)
        state = prepared_var.get()
        if (
            state is not None
            and type(self) is LocalRecipeProcessor
            and (self.sequence, self.recipe, self.attention_layout)
            == ("SFR-DFR", "pet", "bucket32")
        ):
            pending = state[1]
            match = pending.get(id(endpoint))
            if (
                match is not None
                and endpoint is match[0]
                and endpoint._version == match[1]
                and n == match[2]
                and weights.device == endpoint.device
                and weights.ndim == 1
                and weights.numel() == n + endpoint.numel()
            ):
                e = endpoint.numel()
                # Cache log_cutoff across 'S' and 'D' for the exact same weights tensor
                cache_key = ("_log_cutoff", id(weights), weights._version)
                cached = pending.get(cache_key)
                if cached is not None and cached[0] is weights:
                    log_cutoff = cached[1]
                else:
                    eps = float(self.macros[0][0].attention.epsilon)
                    cutoff_slice = weights.narrow(0, n, e)
                    log_cutoff = torch.log(torch.clamp(cutoff_slice, min=eps))
                    pending[cache_key] = (weights, log_cutoff)
                result = materialize_csr(match[3], log_cutoff)
                counts["metadata_hits"] += 1
                return result
        counts["metadata_fallbacks"] += 1
        return original_metadata(self, endpoint, n, weights)

    trainer.__init__ = init
    trainer._train_step = train_step
    trainer._prepare_batch = prepare_batch
    LocalRecipeProcessor._metadata = metadata
    return counts
