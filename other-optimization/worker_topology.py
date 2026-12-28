"""Prepare exact NC graph counts and reverse-edge topology in the train worker."""

import ast
import atexit
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
import inspect
import os
from textwrap import dedent
from typing import NamedTuple

import numpy as np
import torch

import static_layout
import worker_layout


_MODES = {"nodes", "counts", "reverse"}
_NODE_SUM_HELPER = "_e113_host_node_sum"
_MISSING_REV_HELPER = "_e113_host_missing_reverse"


def packed_reverse(senders, receivers, unit_shifts, num_nodes):
    """Match the native periodic edge identity using the input edge order.

    A negative result marks an absent reverse. None leaves unsupported
    coordinates or duplicate directed identities to the stock validation.
    """
    if (num_nodes < 0 or senders.device.type != "cpu" or receivers.device.type != "cpu"
            or unit_shifts.device.type != "cpu" or senders.dtype != torch.long
            or receivers.dtype != torch.long or senders.ndim != 1 or receivers.shape != senders.shape
            or unit_shifts.shape != (senders.numel(), 3)
            or unit_shifts.dtype not in (torch.float32, torch.float64, torch.int32, torch.int64)
            or unit_shifts.requires_grad or any(value.layout != torch.strided or value.is_neg()
                                               for value in (senders, receivers, unit_shifts))):
        return None
    if not senders.numel():
        return torch.empty(0, dtype=torch.long)
    source, target, shift = senders.numpy(), receivers.numpy(), unit_shifts.numpy()
    if (min(source.min(), target.min()) < 0 or max(source.max(), target.max()) >= num_nodes
            or not np.isfinite(shift).all() or shift.min() < -(1 << 20) or shift.max() > 1 << 20):
        return None
    integers = shift.astype(np.int64, copy=False)
    if not np.array_equal(shift, integers):
        return None
    a = max(-int(integers.min()), int(integers.max()))
    m = 2 * a + 1
    if num_nodes**2 * m**3 > np.iinfo(np.int64).max:
        return None

    sx, sy, sz = integers.T
    volume = m**3
    original = (source * num_nodes + target) * volume + (sx + a) * m**2 + (sy + a) * m + (sz + a)
    wanted = (target * num_nodes + source) * volume + (a - sx) * m**2 + (a - sy) * m + (a - sz)
    order = np.argsort(original, kind="stable")
    ordered = original[order]
    if np.any(ordered[1:] == ordered[:-1]):
        return None
    indices = np.minimum(np.searchsorted(ordered, wanted), len(order) - 1)
    return torch.from_numpy(np.where(ordered[indices] == wanted, order[indices], -1))


class HostTopology(NamedTuple):
    batch: object
    nodes: int | None
    missing: int | None
    packed: torch.Tensor | None

    @property
    def graph(self):
        return self.batch.graph if hasattr(self.batch, "layouts") and hasattr(self.batch, "graph") else self.batch

    @property
    def system_id(self):
        return self.graph.system_id


def collate_graphs(samples, *, base, mode):
    batch = base(samples)
    graph = batch.graph if hasattr(batch, "layouts") and hasattr(batch, "graph") else batch
    count = graph.n_node
    if count.device.type != "cpu" or count.dtype != torch.long or count.ndim != 1:
        return HostTopology(batch, None, None, None)
    n = int(count.sum())
    if mode == "nodes" or "unit_shifts" not in graph.edge_features:
        return HostTopology(batch, n, None, None)
    indices = packed_reverse(graph.senders, graph.receivers, graph.edge_features["unit_shifts"], n)
    if indices is None:
        return HostTopology(batch, n, None, None)
    missing = int(np.count_nonzero(indices.numpy() < 0))
    return HostTopology(batch, n, missing, indices if mode == "reverse" else None)


def compile_forward(original):
    """Fallback compiler when kernel integration is not installed."""
    lines, first = inspect.getsourcelines(original)
    source = dedent("".join(lines))
    replacements = (
        ("int(n_node.sum())", "host_nodes"),
        ("reverse, valid = reverse_edges(senders, receivers, unit_shifts)",
         "if host_reverse is None:\n"
         "            reverse, valid = reverse_edges(senders, receivers, unit_shifts)\n"
         "        else:\n"
         "            signed_reverse = host_reverse.to(device=senders.device, non_blocking=True)\n"
         "            reverse, valid = signed_reverse.clamp_min(0), signed_reverse >= 0"),
        ("int((~valid).sum())", "int((~valid).sum()) if host_missing is None else host_missing"),
    )
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError(f"Expected one frozen LocalRecipeProcessor site for {before!r}")
        source = source.replace(before, after)
    tree = ast.parse(source)
    definition, = tree.body
    if (definition.decorator_list or original.__closure__ or not isinstance(definition, ast.FunctionDef)
            or [arg.arg for arg in definition.args.kwonlyargs] != ["layerwise_edges"]):
        raise ValueError("Unexpected frozen LocalRecipeProcessor forward signature")
    for argument in ("host_nodes", "host_reverse", "host_missing"):
        definition.args.kwonlyargs.append(ast.arg(arg=argument))
        definition.args.kw_defaults.append(None)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    scope = {}
    exec(compile(tree, original.__code__.co_filename, "exec"), original.__globals__, scope)
    return scope[original.__name__]


class _PatchIntegerSites(ast.NodeTransformer):
    def __init__(self):
        self.node_sums = 0
        self.missing_sums = 0

    def visit_Call(self, node):
        text = ast.unparse(node)
        if text == "int(n_node.sum())":
            self.node_sums += 1
            rep = ast.parse(f"{_NODE_SUM_HELPER}(self, n_node)", mode="eval").body
            return ast.copy_location(rep, node)
        if text == "int((~valid).sum())":
            self.missing_sums += 1
            rep = ast.parse(f"{_MISSING_REV_HELPER}(self, valid)", mode="eval").body
            return ast.copy_location(rep, node)
        return self.generic_visit(node)


class BoundTensor(NamedTuple):
    value: torch.Tensor
    version: int

    @classmethod
    def bind(cls, raw, prepared):
        if (type(raw) is not torch.Tensor or type(prepared) is not torch.Tensor
                or raw.device.type != "cpu" or not prepared.is_cuda or prepared.is_inference()
                or raw.dtype != prepared.dtype or raw.shape != prepared.shape):
            return None
        return cls(prepared, prepared._version)

    def matches(self, value):
        return value is self.value and value._version == self.version


@dataclass
class PreparedTopology:
    host: HostTopology
    nodes: BoundTensor
    reverse_input: tuple[BoundTensor | None, ...]
    matched_valid: BoundTensor | None = None

    def matches_reverse(self, senders, receivers, unit_shifts):
        return self.host.missing is not None and all(
            expected is not None and expected.matches(actual)
            for expected, actual in zip(self.reverse_input, (senders, receivers, unit_shifts), strict=True))


def install(trainer_module, *, mode="reverse"):
    """Install after optional worker_layout and before profiling or trainer construction."""
    from orb_models.forcefield import local_recipe_processor as recipe
    from orb_models.forcefield.base import AtomGraphs, batch_graphs
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
    from torch.utils.data import DataLoader

    if mode not in _MODES:
        raise ValueError(f"Unknown NC worker topology mode {mode!r}")
    trainer = trainer_module.Trainer
    original_init = trainer.__init__
    original_step = trainer._train_step
    original_prepare = trainer._prepare_batch
    original_forward = LocalRecipeProcessor.forward
    raw_forward = inspect.unwrap(original_forward)
    original_reverse_edges = recipe.reverse_edges
    forward_with_topology = compile_forward(raw_forward)
    current = ContextVar("e113_nc_worker_topology", default=None)
    active = ContextVar("e113_nc_prepared_topology", default=None)
    counts = Counter()
    kernel_sites_installed = False
    owner = os.getpid()

    @atexit.register
    def report():
        if os.getpid() != owner:
            return
        keys = ("node_hits", "missing_hits", "reverse_hits", "reverse_unpinned", "fallbacks")
        values = " ".join(f"{key}={counts[key]}" for key in keys)
        print(f"E113_WORKER_TOPOLOGY rank={os.environ.get('RANK', '0')} mode={mode} {values}", flush=True)

    def _eligible_processor(proc, topology):
        return (
            topology is not None
            and type(proc) is LocalRecipeProcessor
            and (proc.sequence, proc.recipe, proc.attention_layout) == ("SFR-DFR", "pet", "bucket32")
        )

    def host_node_sum(proc, n_node):
        topology = active.get()
        if _eligible_processor(proc, topology) and topology.nodes.matches(n_node):
            counts["node_hits"] += 1
            return topology.host.nodes
        if current.get() is not None:
            counts["fallbacks"] += 1
        return int(n_node.sum())

    def host_missing_reverse(proc, valid):
        topology = active.get()
        if (_eligible_processor(proc, topology)
                and topology.matched_valid is not None
                and topology.matched_valid.matches(valid)
                and topology.host.missing is not None):
            counts["missing_hits"] += 1
            return topology.host.missing
        return int((~valid).sum())

    @wraps(original_reverse_edges)
    def fast_reverse_edges(senders, receivers, unit_shifts):
        topology = active.get()
        if topology is not None and topology.matches_reverse(senders, receivers, unit_shifts):
            if topology.host.packed is not None:
                if topology.host.packed.is_pinned():
                    signed_reverse = topology.host.packed.to(device=senders.device, non_blocking=True)
                    reverse, valid = signed_reverse.clamp_min(0), signed_reverse >= 0
                    topology.matched_valid = BoundTensor(valid, valid._version)
                    counts["reverse_hits"] += 1
                    return reverse, valid
                counts["reverse_unpinned"] += 1
            reverse, valid = original_reverse_edges(senders, receivers, unit_shifts)
            topology.matched_valid = BoundTensor(valid, valid._version)
            return reverse, valid
        return original_reverse_edges(senders, receivers, unit_shifts)

    fast_reverse_edges._e113_worker_topology = True
    recipe.reverse_edges = fast_reverse_edges

    def apply_kernel_processor_sites(tree, first, target_function):
        nonlocal kernel_sites_installed
        patcher = _PatchIntegerSites()
        patcher.visit(tree)
        if (patcher.node_sums, patcher.missing_sums) != (1, 1):
            raise RuntimeError(
                f"Expected (1, 1) LocalRecipeProcessor integer sites, found {(patcher.node_sums, patcher.missing_sums)}"
            )
        target_function.__globals__[_NODE_SUM_HELPER] = host_node_sum
        target_function.__globals__[_MISSING_REV_HELPER] = host_missing_reverse
        kernel_sites_installed = True
        return tree

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        model = self.config.get("model", {})
        loader = self.data.train_loader
        allowed_collates = [batch_graphs, worker_layout.collate_graphs]
        try:
            import unpadded_csr_layout

            allowed_collates.append(unpadded_csr_layout.collate_csr_graphs)
        except ImportError:
            pass
        if (type(loader) is DataLoader and loader.collate_fn in tuple(allowed_collates)
                and loader is not getattr(self.data, "validation_loader", None) and loader.num_workers > 0
                and model.get("architecture") in ("direct", "conservative") and static_layout.matches_model_config(model)
                and not self.config.get("denoising", {}).get("enabled") and not self.runtime.balanced_batching):
            loader.collate_fn = partial(collate_graphs, base=loader.collate_fn, mode=mode)
            print(f"E113_WORKER_TOPOLOGY_LOADER rank={os.environ.get('RANK', '0')} mode={mode}", flush=True)

    @wraps(original_step)
    def train_step(self, batches, *args, **kwargs):
        sequence = [batches] if type(batches) is HostTopology else batches
        if type(sequence) not in (list, tuple):
            return original_step(self, batches, *args, **kwargs)
        hosts = {id(item.graph): item for item in sequence if type(item) is HostTopology}
        if not hosts:
            return original_step(self, batches, *args, **kwargs)
        native = type(sequence)(item.batch if type(item) is HostTopology else item for item in sequence)
        scope = current.set((self, hosts) if self._strict_fp32_first_step_checked else None)
        prepared_scope = active.set(None)
        try:
            return original_step(self, native, *args, **kwargs)
        finally:
            active.reset(prepared_scope)
            current.reset(scope)

    @wraps(original_prepare)
    def prepare(self, batch):
        prepared, rebuild_seconds = original_prepare(self, batch)
        state = current.get()
        if state is None or state[0] is not self:
            return prepared, rebuild_seconds
        active.set(None)
        host = state[1].get(id(batch))
        if (host is None or host.graph is not batch or host.nodes is None or rebuild_seconds
                or type(batch) is not AtomGraphs or type(prepared) is not AtomGraphs):
            return prepared, rebuild_seconds
        nodes = BoundTensor.bind(batch.n_node, prepared.n_node)
        if nodes is not None:
            reverse_inputs = ()
            if host.missing is not None:
                attrs = ((batch.senders, prepared.senders), (batch.receivers, prepared.receivers),
                         (batch.edge_features.get("unit_shifts"), prepared.edge_features.get("unit_shifts")))
                reverse_inputs = tuple(BoundTensor.bind(raw, target) for raw, target in attrs)
            active.set(PreparedTopology(host, nodes, reverse_inputs))
        return prepared, rebuild_seconds

    @wraps(original_forward)
    def forward(self, nodes, edges, senders, receivers, cutoff, n_node, unit_shifts, *, layerwise_edges=None):
        if kernel_sites_installed:
            return original_forward(self, nodes, edges, senders, receivers, cutoff, n_node, unit_shifts,
                                    layerwise_edges=layerwise_edges)
        topology = active.get()
        if (not _eligible_processor(self, topology) or not topology.nodes.matches(n_node)):
            if current.get() is not None:
                counts["fallbacks"] += 1
            return original_forward(self, nodes, edges, senders, receivers, cutoff, n_node, unit_shifts,
                                    layerwise_edges=layerwise_edges)
        counts["node_hits"] += 1
        missing = None
        packed = None
        if topology.matches_reverse(senders, receivers, unit_shifts):
            missing = topology.host.missing
            counts["missing_hits"] += 1
            if topology.host.packed is not None:
                if topology.host.packed.is_pinned():
                    packed = topology.host.packed
                    counts["reverse_hits"] += 1
                else:
                    counts["reverse_unpinned"] += 1
        return forward_with_topology(self, nodes, edges, senders, receivers, cutoff, n_node, unit_shifts,
                                     layerwise_edges=layerwise_edges, host_nodes=topology.host.nodes,
                                     host_missing=missing, host_reverse=packed)

    forward._e113_apply_topology_sites = apply_kernel_processor_sites
    raw_forward._e113_apply_topology_sites = apply_kernel_processor_sites
    trainer.__init__ = init
    trainer._train_step = train_step
    trainer._prepare_batch = prepare
    LocalRecipeProcessor.forward = forward
    return counts
