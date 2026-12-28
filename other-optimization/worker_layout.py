"""Prefetch E113's exact S/D layout in the native train collator."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import partial, wraps
import os
from typing import NamedTuple

import torch

import static_layout


def _prewarm_worker_shards(worker_id: int, *, base_init_fn, rank: int, num_workers: int) -> None:
    if base_init_fn is not None:
        base_init_fn(worker_id)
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

    with ThreadPoolExecutor(max_workers=16) as pool:
        dataset._databases = dict(pool.map(_open_one, rotated))


class WorkerLayout(NamedTuple):
    # The DataLoader pinning thread recursively visits tensors in a NamedTuple.
    indices: torch.Tensor
    buckets: tuple[static_layout.Bucket, ...]
    centers: slice
    edges: slice


class PrefetchedGraph(NamedTuple):
    graph: object
    layouts: tuple[WorkerLayout | None, WorkerLayout | None]

    @property
    def system_id(self):
        return self.graph.system_id


def collate_graphs(graphs):
    """Keep stock concatenation and derive sidecars from the resulting graph."""
    from orb_models.forcefield.base import batch_graphs

    graph = batch_graphs(graphs)
    n = int(graph.n_node.sum())
    layouts = []
    for endpoint in (graph.senders, graph.receivers):
        layout = static_layout.precompute(endpoint, n)
        layouts.append(None if layout is None else WorkerLayout(
            layout.indices, layout.buckets, layout.centers, layout.edges))
    return PrefetchedGraph(graph, tuple(layouts))


def install(trainer_module):
    """Opt in on the standard E113 train loader and unwrap before native training."""
    from orb_models.forcefield.base import batch_graphs
    from torch.utils.data import DataLoader

    trainer = trainer_module.Trainer
    original_init = trainer.__init__
    current = ContextVar("e113_worker_layout_sidecars", default=None)

    def layouts_for_graph(graph):
        sidecars = current.get()
        match = None if sidecars is None else sidecars.get(id(graph))
        return None if match is None or match.graph is not graph else match.layouts

    static_layout.install(trainer_module, layouts_for_graph=layouts_for_graph)
    original_step = trainer._train_step

    @wraps(original_step)
    def train_step(self, batches, *args, **kwargs):
        sequence = [batches] if type(batches) is PrefetchedGraph else batches
        if type(sequence) not in (list, tuple):
            return original_step(self, batches, *args, **kwargs)
        sidecars = {id(batch.graph): batch for batch in sequence if type(batch) is PrefetchedGraph}
        if not sidecars:
            return original_step(self, batches, *args, **kwargs)
        native = type(sequence)(batch.graph if type(batch) is PrefetchedGraph else batch for batch in sequence)
        token = current.set(sidecars)
        try:
            return original_step(self, native, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        model = self.config.get("model", {})
        denoising = self.config.get("denoising", {})
        loader = self.data.train_loader
        if (type(loader) is not DataLoader or loader.collate_fn is not batch_graphs
                or loader is getattr(self.data, "validation_loader", None) or denoising.get("enabled")
                or not static_layout.matches_model_config(model) or self.runtime.balanced_batching):
            return
        # The profiler rewrites Trainer.fit from source after experiment
        # installation. Bind this trainer's loader before its first iterator.
        rank_idx = int(os.environ.get("RANK", "0"))
        prewarm_init = partial(
            _prewarm_worker_shards,
            base_init_fn=loader.worker_init_fn,
            rank=rank_idx,
            num_workers=loader.num_workers,
        )
        avail_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
        if avail_cpus >= 24 and loader.num_workers > 0:
            target_prefetch = max(12, loader.prefetch_factor or 2)
            self.data.train_loader = DataLoader(
                loader.dataset,
                batch_sampler=loader.batch_sampler,
                num_workers=loader.num_workers,
                collate_fn=collate_graphs,
                pin_memory=loader.pin_memory,
                worker_init_fn=prewarm_init,
                generator=loader.generator,
                prefetch_factor=target_prefetch,
                persistent_workers=loader.persistent_workers,
                timeout=loader.timeout,
            )
            loader = self.data.train_loader
        else:
            loader.collate_fn = collate_graphs
            if loader.num_workers > 0:
                loader.worker_init_fn = prewarm_init
        print(f"E113_S_D_WORKER_LOADER rank={os.environ.get('RANK', '0')} num_workers={loader.num_workers} prefetch={loader.prefetch_factor}", flush=True)

    trainer._train_step = train_step
    trainer.__init__ = init
