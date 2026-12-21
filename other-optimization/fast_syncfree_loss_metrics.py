"""Sync-free graph segment caching and fused valid_labels objective/metrics for Pure-TF32 MK2 Tier 1.

Active ONLY when `E113_MEGAKERNEL2_MODE=tier1`. Eliminates all 15 per-wave host-GPU
`cudaStreamSynchronize` stalls (`repeat_interleave` without `output_size`, `scatter_sum`
without `dim_size` calling `int(index.max())`, `if torch.any(nopbc_graph):`, and
`full_stress` Python-list H2D indexing) and fuses `orbv3_repro.training.valid_labels.loss`'s
~260 Python-dispatched Huber + 23 metric kernels into 3 CUDA launches per wave.
"""

from __future__ import annotations

import atexit
from collections import deque
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import os
from typing import Any

import torch


_IN_COMPONENT_PROBE: ContextVar[bool] = ContextVar("e113_mk2_in_component_probe", default=False)


@dataclass
class _CachedBatchMeta:
    n_node_ptr: int
    n_node_ver: int
    cell_ptr: int
    n_graphs: int
    n_atoms: int
    n_edges: int
    has_nopbc: bool
    node_segments: torch.Tensor | None = None
    edge_segments: torch.Tensor | None = None
    n_node_f32_clamped: torch.Tensor | None = None
    ref_energy_cache: tuple[int, int, int, int, int, torch.Tensor] | None = None

    def get_node_segments(self, n_node: torch.Tensor) -> torch.Tensor:
        seg = self.node_segments
        if seg is None or seg.device != n_node.device:
            seg = torch.arange(self.n_graphs, device=n_node.device, dtype=torch.int64).repeat_interleave(
                n_node, output_size=self.n_atoms
            )
            self.node_segments = seg
        return seg

    def get_edge_segments(self, n_edge: torch.Tensor) -> torch.Tensor:
        seg = self.edge_segments
        if seg is None or seg.device != n_edge.device:
            seg = torch.arange(self.n_graphs, device=n_edge.device, dtype=torch.int64).repeat_interleave(
                n_edge, output_size=self.n_edges
            )
            self.edge_segments = seg
        return seg

    def get_n_node_clamped(self, n_node: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if dtype == torch.float32:
            cached = self.n_node_f32_clamped
            if cached is None or cached.device != n_node.device:
                cached = n_node.clamp_min(1).to(dtype=torch.float32)
                self.n_node_f32_clamped = cached
            return cached
        return n_node.clamp_min(1).to(dtype=dtype)


_META_RING: deque[_CachedBatchMeta] = deque(maxlen=8)


def _lookup_meta(n_node: torch.Tensor, expected_atoms: int | None = None) -> _CachedBatchMeta | None:
    if type(n_node) is not torch.Tensor or not n_node.is_cuda or n_node.ndim != 1:
        return None
    ptr = n_node.data_ptr()
    ver = n_node._version
    ng = n_node.shape[0]
    for entry in reversed(_META_RING):
        if entry.n_node_ptr == ptr and entry.n_graphs == ng and entry.n_node_ver == ver:
            if expected_atoms is None or entry.n_atoms == expected_atoms:
                return entry
    return None


def _lookup_meta_by_cell(n_node: torch.Tensor, cell: torch.Tensor) -> _CachedBatchMeta | None:
    entry = _lookup_meta(n_node)
    if entry is not None and type(cell) is torch.Tensor and cell.data_ptr() == entry.cell_ptr:
        return entry
    return None


def _prep_stress_raw(s: torch.Tensor, b: int) -> torch.Tensor | None:
    if type(s) is not torch.Tensor or not s.is_cuda or s.dtype != torch.float32:
        return None
    if s.shape == (b, 3, 3):
        return s.reshape(b, 9).contiguous()
    if s.shape in ((b, 6), (b, 9)):
        return s.contiguous()
    return None


def install(trainer_module) -> None:
    from orb_models.forcefield import base, featurization_utilities, forcefield_heads, forcefield_utils, nn_util, segment_ops
    from orb_models.forcefield.kernels.unpadded_attention.unpadded_nc_attention import ensure_nc_unpadded_loaded
    from orbv3_repro.training import normalizer as repro_normalizer, valid_labels
    from orbv3_repro.training.metric_reduction import metric_count_key

    ensure_nc_unpadded_loaded()
    if getattr(trainer_module, "_e113_fast_syncfree_loss_installed", False):
        return
    trainer_module._e113_fast_syncfree_loss_installed = True

    stats = {
        "prepared_batches": 0,
        "pinned_async_batches": 0,
        "syncfree_agg": 0,
        "nopbc_skipped": 0,
        "ref_energy_cached": 0,
        "syncfree_normalizer_hits": 0,
        "fused_loss_hits": 0,
        "fused_loss_fallbacks": 0,
        "fast_window_counts": 0,
        "prefetched_batches": 0,
        "prestaged_h2d_hits": 0,
    }
    owner = os.getpid()

    @atexit.register
    def _report() -> None:
        if os.getpid() == owner:
            fields = " ".join(f"{k}={v}" for k, v in stats.items())
            print(f"E113_FAST_SYNCFREE_LOSS rank={os.getenv('RANK', '0')} {fields}", flush=True)

    # 0. Enable DataLoader pinned-memory recursion into AtomGraphs and async non-blocking H2D DMA in AtomGraphs.to
    import tree as dm_tree

    def _pin_leaf(x: Any) -> Any:
        if type(x) is torch.Tensor and x.device.type == "cpu" and not x.is_pinned():
            return x.pin_memory()
        return x

    def _pin_dict(d: Any) -> Any:
        if d is None:
            return None
        if type(d) is dict:
            return {k: _pin_leaf(v) for k, v in d.items()}
        return dm_tree.map_structure(_pin_leaf, d)

    def _atomgraphs_pin_memory(self: base.AtomGraphs) -> base.AtomGraphs:
        if type(self) is base.AtomGraphs:
            return base.AtomGraphs(
                senders=_pin_leaf(self.senders),
                receivers=_pin_leaf(self.receivers),
                n_node=_pin_leaf(self.n_node),
                n_edge=_pin_leaf(self.n_edge),
                node_features=_pin_dict(self.node_features),
                edge_features=_pin_dict(self.edge_features),
                system_features=_pin_dict(self.system_features),
                node_targets=_pin_dict(self.node_targets),
                edge_targets=_pin_dict(self.edge_targets),
                system_targets=_pin_dict(self.system_targets),
                system_id=_pin_leaf(self.system_id),
                fix_atoms=_pin_leaf(self.fix_atoms),
                tags=_pin_leaf(self.tags),
                radius=self.radius,
                max_num_neighbors=_pin_leaf(self.max_num_neighbors),
                half_supercell=self.half_supercell,
            )
        return dm_tree.map_structure(_pin_leaf, self)

    orig_atomgraphs_to = base.AtomGraphs.to
    _PRESTAGED_H2D: dict[int, tuple[base.AtomGraphs, base.AtomGraphs, torch.cuda.Event]] = {}
    _H2D_STREAMS: dict[torch.device, torch.cuda.Stream] = {}

    def _iter_atomgraphs_tensors(g: base.AtomGraphs):
        for t in (g.senders, g.receivers, g.n_node, g.n_edge, g.system_id, g.fix_atoms, g.tags, g.max_num_neighbors):
            if type(t) is torch.Tensor:
                yield t
        for d in (g.node_features, g.edge_features, g.system_features, g.node_targets, g.edge_targets, g.system_targets):
            if type(d) is dict:
                for v in d.values():
                    if type(v) is torch.Tensor:
                        yield v
            elif d is not None:
                for v in dm_tree.flatten(d):
                    if type(v) is torch.Tensor:
                        yield v

    def _all_cpu_pinned_v0(g: base.AtomGraphs) -> bool:
        saw = False
        for t in _iter_atomgraphs_tensors(g):
            saw = True
            if t.device.type != "cpu" or not t.is_pinned() or t._version != 0 or t.is_inference():
                return False
        return saw

    def _move_atomgraphs_on_current_stream(g: base.AtomGraphs, dev: torch.device) -> tuple[base.AtomGraphs, bool, bool]:
        saw_cpu = False
        all_pinned = True

        def _mv_leaf(x: Any) -> Any:
            nonlocal saw_cpu, all_pinned
            if type(x) is torch.Tensor:
                if x.device.type == "cpu":
                    saw_cpu = True
                    pinned = x.is_pinned()
                    if not pinned:
                        all_pinned = False
                    return x.to(device=dev, non_blocking=pinned)
                return x.to(device=dev)
            if hasattr(x, "to"):
                return x.to(device=dev)
            return x

        def _mv_dict(d: Any) -> Any:
            if d is None:
                return None
            if type(d) is dict:
                return {k: _mv_leaf(v) for k, v in d.items()}
            return dm_tree.map_structure(_mv_leaf, d)

        moved = base.AtomGraphs(
            senders=_mv_leaf(g.senders),
            receivers=_mv_leaf(g.receivers),
            n_node=_mv_leaf(g.n_node),
            n_edge=_mv_leaf(g.n_edge),
            node_features=_mv_dict(g.node_features),
            edge_features=_mv_dict(g.edge_features),
            system_features=_mv_dict(g.system_features),
            node_targets=_mv_dict(g.node_targets),
            edge_targets=_mv_dict(g.edge_targets),
            system_targets=_mv_dict(g.system_targets),
            system_id=_mv_leaf(g.system_id),
            fix_atoms=_mv_leaf(g.fix_atoms),
            tags=_mv_leaf(g.tags),
            radius=g.radius,
            max_num_neighbors=_mv_leaf(g.max_num_neighbors),
            half_supercell=g.half_supercell,
        )
        return moved, saw_cpu, all_pinned

    @wraps(orig_atomgraphs_to)
    def _atomgraphs_async_to(self: base.AtomGraphs, device: Any = None, dtype: Any = None) -> base.AtomGraphs:
        if dtype is not None or device is None or type(self) is not base.AtomGraphs:
            return orig_atomgraphs_to(self, device=device, dtype=dtype)
        dev = torch.device(device) if isinstance(device, str) else device
        if dev.type != "cuda":
            return orig_atomgraphs_to(self, device=dev, dtype=dtype)

        prestaged = _PRESTAGED_H2D.pop(id(self), None)
        if prestaged is not None:
            src_g, gpu_g, h2d_ev = prestaged
            if src_g is self and gpu_g.n_node.device == dev and _all_cpu_pinned_v0(self):
                cur_s = torch.cuda.current_stream(dev)
                cur_s.wait_event(h2d_ev)
                for t in _iter_atomgraphs_tensors(gpu_g):
                    if t.is_cuda:
                        t.record_stream(cur_s)
                stats["pinned_async_batches"] += 1
                stats["prestaged_h2d_hits"] += 1
                return gpu_g

        moved, saw_cpu, all_pinned = _move_atomgraphs_on_current_stream(self, dev)
        if saw_cpu and all_pinned:
            stats["pinned_async_batches"] += 1
        return moved

    # 0b. Eliminate mid-step cudaStreamSynchronize (`if sigma < 1e-6:`) and redundant sqrt launches
    #     in frozen ScalarNormalizer & SynchronizedScalarNormalizer while preserving 0-ULP bit-exact math.
    orig_scalar_norm_fwd = nn_util.ScalarNormalizer.forward
    orig_scalar_norm_inv = nn_util.ScalarNormalizer.inverse
    orig_sync_scalar_norm_fwd = repro_normalizer.SynchronizedScalarNormalizer.forward

    def _get_frozen_norm_tensors(norm_mod: Any) -> tuple[torch.Tensor, torch.Tensor, float] | None:
        bn = getattr(norm_mod, "bn", None)
        if bn is None:
            return None
        rm = getattr(bn, "running_mean", None)
        rv = getattr(bn, "running_var", None)
        if (
            type(rm) is not torch.Tensor
            or type(rv) is not torch.Tensor
            or not rm.is_cuda
            or rm.device != rv.device
            or rm.dtype not in (torch.float32, torch.float64)
            or rv.dtype != rm.dtype
            or rm.numel() != 1
            or rv.numel() != 1
        ):
            return None
        key = (rm.data_ptr(), rm._version, rv.data_ptr(), rv._version, rm.dtype)
        cached = getattr(norm_mod, "_e113_norm_tensor_cache", None)
        if cached is None or cached[0] != key:
            rm_det = rm.detach()
            sigma_gpu = torch.sqrt(rv.detach())
            sigma_f = float(torch.sqrt(rv.detach().cpu()).item())
            cached = (key, rm_det, sigma_gpu, sigma_f)
            norm_mod._e113_norm_tensor_cache = cached
        return cached[1], cached[2], cached[3]

    @wraps(orig_scalar_norm_fwd)
    def _fast_scalar_norm_fwd(self: Any, x: torch.Tensor, online: Any = None) -> torch.Tensor:
        eff_online = self.online if online is None else online
        if (
            type(x) is torch.Tensor
            and x.is_cuda
            and x.dtype in (torch.float32, torch.float64)
            and not (self.training and eff_online and x.numel() > 1)
        ):
            tensors = _get_frozen_norm_tensors(self)
            if tensors is not None and tensors[0].device == x.device:
                rm_det, sigma_gpu, sigma_f = tensors
                if sigma_f < 1e-6:
                    raise ValueError("ScalarNormalizer has ~zero std.")
                stats["syncfree_normalizer_hits"] += 1
                return (x - rm_det) / sigma_gpu
        return orig_scalar_norm_fwd(self, x, online=online)

    @wraps(orig_sync_scalar_norm_fwd)
    def _fast_sync_scalar_norm_fwd(self: Any, x: torch.Tensor, online: Any = None) -> torch.Tensor:
        eff_online = self.online if online is None else online
        if (
            type(x) is torch.Tensor
            and x.is_cuda
            and x.dtype in (torch.float32, torch.float64)
            and not (self.training and eff_online)
        ):
            tensors = _get_frozen_norm_tensors(self)
            if tensors is not None and tensors[0].device == x.device:
                rm_det, sigma_gpu, sigma_f = tensors
                if sigma_f < 1e-6:
                    raise ValueError("ScalarNormalizer has ~zero std.")
                stats["syncfree_normalizer_hits"] += 1
                return (x - rm_det) / sigma_gpu
        return orig_sync_scalar_norm_fwd(self, x, online=online)

    @wraps(orig_scalar_norm_inv)
    def _fast_scalar_norm_inv(self: Any, x: torch.Tensor) -> torch.Tensor:
        if type(x) is torch.Tensor and x.is_cuda and x.dtype in (torch.float32, torch.float64):
            tensors = _get_frozen_norm_tensors(self)
            if tensors is not None and tensors[0].device == x.device:
                rm_det, sigma_gpu, _ = tensors
                stats["syncfree_normalizer_hits"] += 1
                return x * sigma_gpu + rm_det
        return orig_scalar_norm_inv(self, x)

    nn_util.ScalarNormalizer.forward = _fast_scalar_norm_fwd
    nn_util.ScalarNormalizer.inverse = _fast_scalar_norm_inv
    repro_normalizer.SynchronizedScalarNormalizer.forward = _fast_sync_scalar_norm_fwd

    base.AtomGraphs.pin_memory = _atomgraphs_pin_memory
    hooked_hbc = False
    if getattr(orig_atomgraphs_to, "__closure__", None):
        for cell in orig_atomgraphs_to.__closure__:
            obj = cell.cell_contents
            if (
                hasattr(obj, "transfer")
                and hasattr(obj, "active")
                and getattr(obj, "graph_type", None) is base.AtomGraphs
            ):
                inner_orig = obj.transfer
                orig_atomgraphs_to = inner_orig
                obj.transfer = _atomgraphs_async_to
                hooked_hbc = True
                break
    if not hooked_hbc:
        base.AtomGraphs.to = _atomgraphs_async_to

    from unpadded_csr_layout import lookup_graph_proof as _lookup_graph_proof

    def _verify_worker_proof(raw_batch: Any) -> tuple | None:
        proof = _lookup_graph_proof(raw_batch)
        if proof is None or type(raw_batch) is not base.AtomGraphs:
            return None
        ce, cf, cs, all_valid, verified, sig, cpu_info, meta_sig = proof
        n_node = raw_batch.n_node
        n_edge = raw_batch.n_edge
        if (
            type(n_node) is not torch.Tensor
            or type(n_edge) is not torch.Tensor
            or n_node.device.type != "cpu"
            or n_edge.device.type != "cpu"
            or n_node._version != 0
            or n_edge._version != 0
        ):
            return None
        raw_cell = raw_batch.system_features.get("cell") if type(raw_batch.system_features) is dict else None
        cell_sig = None
        if type(raw_cell) is torch.Tensor and raw_cell.device.type == "cpu" and raw_cell.ndim == 3:
            if raw_cell._version != 0:
                return None
            cell_sig = (tuple(raw_cell.shape), raw_cell.dtype)
        if (tuple(n_node.shape), n_node.dtype, tuple(n_edge.shape), n_edge.dtype, cell_sig) != meta_sig:
            return None
        cur_sig = []
        for domain, d in (("node", raw_batch.node_targets), ("system", raw_batch.system_targets)):
            if type(d) is not dict:
                return None
            for k in sorted(d):
                v = d[k]
                if type(v) is not torch.Tensor or v.device.type != "cpu" or v._version != 0:
                    return None
                cur_sig.append((domain, k, tuple(v.shape), v.dtype))
        if tuple(cur_sig) != sig:
            return None
        return proof

    # 0c. Pinned async counts_for_window using worker-verified target counts + 1-step lookahead prefetch
    import sys
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    import parameter_update_stream

    _PINNED_COUNTS: dict[torch.device, torch.Tensor] = {}
    _CPU_POS_SENTINEL = torch.ones(1, dtype=torch.bool, device="cpu")
    orig_counts_for_window = valid_labels.counts_for_window

    @wraps(orig_counts_for_window)
    def _fast_counts_for_window(batches, device, *, distributed=True):
        dev = torch.device(device) if isinstance(device, str) else device
        if (
            dev.type == "cuda"
            and type(batches) in (list, tuple)
            and len(batches) >= 1
            and os.environ.get("E113_DISABLE_FAST_COUNTS", "0") != "1"
        ):
            ce_tot = 0
            cf_tot = 0
            cs_tot = 0
            all_valid = True
            ok = True
            for b in batches:
                proof = _verify_worker_proof(b)
                if proof is None:
                    ok = False
                    break
                ce, cf, cs, av, _, _, _, _ = proof
                ce_tot += ce
                cf_tot += cf
                cs_tot += cs
                all_valid = all_valid and av
            if ok:
                pin_c = _PINNED_COUNTS.get(dev)
                if pin_c is None:
                    pin_c = torch.empty(3, dtype=torch.int64, device="cpu", pin_memory=True)
                    _PINNED_COUNTS[dev] = pin_c
                pin_c[0] = ce_tot
                pin_c[1] = cf_tot
                pin_c[2] = cs_tot
                gpu_c = torch.empty(3, dtype=torch.int64, device=dev)
                gpu_c.copy_(pin_c, non_blocking=True)
                world, work = 1, None
                if distributed and dist.is_initialized():
                    world = dist.get_world_size()
                    work = dist.all_reduce(gpu_c, op=dist.ReduceOp.SUM, async_op=True)
                local_has_labels = (ce_tot + cf_tot + cs_tot) > 0
                packed_val = _CPU_POS_SENTINEL if (distributed and local_has_labels) else gpu_c
                stats["fast_window_counts"] += 1
                return {
                    "structures": gpu_c[0],
                    "force_components": gpu_c[1],
                    "stress_components": gpu_c[2],
                    "world": world,
                    "valid_labels": True,
                    "work": work,
                    "packed": packed_val,
                    "all_valid": all_valid,
                    "local_has_labels": local_has_labels,
                }
        return orig_counts_for_window(batches, device, distributed=distributed)

    valid_labels.counts_for_window = _fast_counts_for_window

    class _LookaheadLoaderIter:
        def __init__(self, raw_iter: Any) -> None:
            self._raw = raw_iter
            self._buf: deque[Any] = deque()
            self._exhausted = False

        def prefetch(self, target_count: int) -> None:
            while not self._exhausted and len(self._buf) < target_count:
                try:
                    self._buf.append(next(self._raw))
                    stats["prefetched_batches"] += 1
                except StopIteration:
                    self._exhausted = True
                    break

        def __iter__(self) -> "_LookaheadLoaderIter":
            return self

        def __next__(self) -> Any:
            if self._buf:
                return self._buf.popleft()
            if self._exhausted:
                raise StopIteration
            return next(self._raw)

    _LOADER_TO_TRAINER: dict[int, Any] = {}
    orig_trainer_init = trainer_module.Trainer.__init__
    orig_dl_iter = DataLoader.__iter__

    def _parse_cli_stop_after_steps() -> int:
        if "--stop-after-steps" in sys.argv:
            idx = sys.argv.index("--stop-after-steps")
            if idx + 1 < len(sys.argv):
                try:
                    return max(0, int(sys.argv[idx + 1]))
                except ValueError:
                    return 0
        return 0

    @wraps(orig_trainer_init)
    def _wrapped_trainer_init(self, *args, **kwargs):
        orig_trainer_init(self, *args, **kwargs)
        loader = getattr(self.data, "train_loader", None)
        if type(loader) is DataLoader and not getattr(self.runtime, "balanced_batching", False):
            cli_stop = _parse_cli_stop_after_steps()
            rt_max = int(getattr(self.runtime, "max_steps", 0) or 0)
            caps = [c for c in (cli_stop, rt_max) if c > 0]
            self._e113_mk2_stop_cap = min(caps) if caps else 0
            self._e113_mk2_active_iter = None
            _LOADER_TO_TRAINER[id(loader)] = self

    @wraps(orig_dl_iter)
    def _wrapped_dl_iter(loader_self):
        raw_it = orig_dl_iter(loader_self)
        tr = _LOADER_TO_TRAINER.get(id(loader_self))
        if tr is not None and os.environ.get("E113_DISABLE_STEP_PREFETCH", "0") != "1":
            wrapped_it = _LookaheadLoaderIter(raw_it)
            tr._e113_mk2_active_iter = wrapped_it
            return wrapped_it
        return raw_it

    def _unwrap_raw_atomgraphs(item: Any) -> base.AtomGraphs | None:
        cur = item
        if hasattr(cur, "batch") and hasattr(cur, "packed"):
            cur = cur.batch
        if hasattr(cur, "graph") and hasattr(cur, "layouts"):
            cur = cur.graph
        return cur if type(cur) is base.AtomGraphs else None

    def _pre_sync_prefetch_hook(tr) -> None:
        it = getattr(tr, "_e113_mk2_active_iter", None)
        if it is None or os.environ.get("E113_DISABLE_STEP_PREFETCH", "0") == "1":
            return
        stop_cap = int(getattr(tr, "_e113_mk2_stop_cap", 0) or 0)
        if stop_cap > 0 and (tr.state.global_step + 1) >= stop_cap:
            return
        acc = max(1, int(getattr(tr.runtime, "gradient_accumulation_steps", 1)))
        it.prefetch(acc)
        dev = tr.distributed.device
        if dev.type != "cuda" or os.environ.get("E113_ENABLE_PRESTAGE_H2D", "0") != "1":
            return
        if len(_PRESTAGED_H2D) > 8:
            _PRESTAGED_H2D.clear()
        h2d_s = _H2D_STREAMS.get(dev)
        if h2d_s is None:
            h2d_s = torch.cuda.Stream(device=dev)
            _H2D_STREAMS[dev] = h2d_s
        for item in list(it._buf)[:acc]:
            g = _unwrap_raw_atomgraphs(item)
            if g is not None and id(g) not in _PRESTAGED_H2D and _all_cpu_pinned_v0(g):
                ev = torch.cuda.Event()
                with torch.cuda.stream(h2d_s):
                    gpu_g, _, _ = _move_atomgraphs_on_current_stream(g, dev)
                    ev.record(h2d_s)
                _PRESTAGED_H2D[id(g)] = (g, gpu_g, ev)

    trainer_module.Trainer.__init__ = _wrapped_trainer_init
    DataLoader.__iter__ = _wrapped_dl_iter
    if _pre_sync_prefetch_hook not in parameter_update_stream.PRE_SYNC_HOOKS:
        parameter_update_stream.PRE_SYNC_HOOKS.append(_pre_sync_prefetch_hook)

    # 1. Record CPU (n_graphs, n_atoms, n_edges, has_nopbc) in Trainer._prepare_batch
    #    without mutating AtomGraphs or touching any GPU tensor.
    prior_prepare = trainer_module.Trainer._prepare_batch

    @wraps(prior_prepare)
    def wrapped_prepare_batch(self, raw_batch: Any):
        cpu_info = None
        verified_proof = _verify_worker_proof(raw_batch)
        if verified_proof is not None:
            cpu_info = verified_proof[6]
        elif (
            type(raw_batch) is base.AtomGraphs
            and type(raw_batch.n_node) is torch.Tensor
            and type(raw_batch.n_edge) is torch.Tensor
            and raw_batch.n_node.device.type == "cpu"
            and raw_batch.n_edge.device.type == "cpu"
        ):
            raw_cell = raw_batch.system_features.get("cell") if isinstance(raw_batch.system_features, dict) else None
            has_nopbc = True
            if type(raw_cell) is torch.Tensor and raw_cell.device.type == "cpu" and raw_cell.ndim == 3:
                has_nopbc = bool(torch.any(torch.all(raw_cell == 0.0, dim=(1, 2))).item())
            cpu_info = (
                int(raw_batch.n_node.numel()),
                int(raw_batch.n_node.sum().item()),
                int(raw_batch.n_edge.sum().item()),
                has_nopbc,
            )
        prepared, seconds = prior_prepare(self, raw_batch)
        if (
            cpu_info is not None
            and not seconds
            and type(prepared) is base.AtomGraphs
            and type(prepared.n_node) is torch.Tensor
            and prepared.n_node.is_cuda
        ):
            prep_cell = prepared.system_features.get("cell") if isinstance(prepared.system_features, dict) else None
            cell_ptr = prep_cell.data_ptr() if type(prep_cell) is torch.Tensor else 0
            _META_RING.append(
                _CachedBatchMeta(
                    n_node_ptr=prepared.n_node.data_ptr(),
                    n_node_ver=prepared.n_node._version,
                    cell_ptr=cell_ptr,
                    n_graphs=cpu_info[0],
                    n_atoms=cpu_info[1],
                    n_edges=cpu_info[2],
                    has_nopbc=cpu_info[3],
                )
            )
            stats["prepared_batches"] += 1
        return prepared, seconds

    trainer_module.Trainer._prepare_batch = wrapped_prepare_batch

    prior_train_step = trainer_module.Trainer._train_step

    @wraps(prior_train_step)
    def wrapped_train_step(self, *args, **kwargs):
        probe = bool(
            kwargs.get("record_gradient_percent", False)
            or kwargs.get("record_optimizer_attribution", False)
        )
        token = _IN_COMPONENT_PROBE.set(probe)
        try:
            return prior_train_step(self, *args, **kwargs)
        finally:
            _IN_COMPONENT_PROBE.reset(token)
            _META_RING.clear()

    trainer_module.Trainer._train_step = wrapped_train_step

    # 2. Sync-free segment_ops.aggregate_nodes (passes output_size=tensor.shape[0] and dim_size=count)
    orig_aggregate_nodes = segment_ops.aggregate_nodes

    @wraps(orig_aggregate_nodes)
    def fast_aggregate_nodes(
        tensor: torch.Tensor,
        n_node: torch.Tensor,
        reduction: str = "mean",
        deterministic: bool = False,
    ) -> torch.Tensor:
        if (
            deterministic
            or type(tensor) is not torch.Tensor
            or type(n_node) is not torch.Tensor
            or not tensor.is_cuda
            or not n_node.is_cuda
            or tensor.ndim < 1
            or n_node.ndim != 1
            or reduction not in ("sum", "mean", "max")
        ):
            return orig_aggregate_nodes(tensor, n_node, reduction=reduction, deterministic=deterministic)
        n_rows = tensor.shape[0]
        count = n_node.shape[0]
        meta = _lookup_meta(n_node, expected_atoms=n_rows)
        if meta is not None:
            segments = meta.get_node_segments(n_node)
        else:
            segments = torch.arange(count, device=tensor.device, dtype=torch.int64).repeat_interleave(
                n_node, output_size=n_rows
            )
        stats["syncfree_agg"] += 1
        if reduction == "sum":
            return segment_ops.scatter_sum(tensor, segments, dim=0, dim_size=count)
        if reduction == "mean":
            if tensor.is_floating_point():
                out = segment_ops.scatter_sum(tensor, segments, dim=0, dim_size=count)
                denom = (
                    meta.get_n_node_clamped(n_node, tensor.dtype)
                    if meta is not None
                    else n_node.clamp_min(1).to(dtype=tensor.dtype)
                )
                return out / segment_ops._broadcast(denom, out, 0)
            return segment_ops.scatter_mean(tensor, segments, dim=0, dim_size=count)
        return segment_ops.segment_max(tensor, segments, count)

    segment_ops.aggregate_nodes = fast_aggregate_nodes

    # 3. Sync-free ForceHead mean/torque removal (0 repeat_interleave sync, 0 torch.any(nopbc) sync)
    orig_remove_net = forcefield_utils.maybe_remove_net_force_and_torque

    @wraps(orig_remove_net)
    def fast_maybe_remove_net_force_and_torque(
        batch: base.AtomGraphs,
        force_pred: torch.Tensor,
        remove_mean: bool,
        remove_torque: bool,
    ) -> torch.Tensor:
        if (
            type(force_pred) is not torch.Tensor
            or not force_pred.is_cuda
            or type(batch.n_node) is not torch.Tensor
            or not batch.n_node.is_cuda
        ):
            return orig_remove_net(batch, force_pred, remove_mean, remove_torque)
        n_rows = force_pred.shape[0]
        meta = _lookup_meta(batch.n_node, expected_atoms=n_rows)
        if remove_mean:
            system_means = segment_ops.aggregate_nodes(force_pred, batch.n_node, reduction="mean")
            node_seg = (
                meta.get_node_segments(batch.n_node)
                if meta is not None
                else torch.arange(batch.n_node.shape[0], device=force_pred.device, dtype=torch.int64).repeat_interleave(
                    batch.n_node, output_size=n_rows
                )
            )
            force_pred = force_pred - torch.index_select(system_means, 0, node_seg)
        if remove_torque:
            cell = batch.system_features["cell"]
            if meta is not None and type(cell) is torch.Tensor and cell.data_ptr() == meta.cell_ptr and not meta.has_nopbc:
                stats["nopbc_skipped"] += 1
            else:
                force_pred = forcefield_utils._selectively_remove_net_torque_for_nonpbc_systems(
                    force_pred, batch.positions, cell, batch.n_node
                )
        return force_pred

    forcefield_utils.maybe_remove_net_force_and_torque = fast_maybe_remove_net_force_and_torque
    forcefield_heads.maybe_remove_net_force_and_torque = fast_maybe_remove_net_force_and_torque

    # 4. Sync-free & radix-sort-free AtomGraphs.compute_differentiable_edge_vectors
    orig_compute_edge_vecs = base.AtomGraphs.compute_differentiable_edge_vectors

    @wraps(orig_compute_edge_vecs)
    def fast_compute_differentiable_edge_vectors(
        self: base.AtomGraphs,
        use_stress_displacement: bool = True,
        use_rotation: bool = True,
    ):
        positions = self.node_features["positions"]
        senders = self.senders
        receivers = self.receivers
        if (
            type(positions) is not torch.Tensor
            or not positions.is_cuda
            or type(self.n_node) is not torch.Tensor
            or type(self.n_edge) is not torch.Tensor
            or type(senders) is not torch.Tensor
            or type(receivers) is not torch.Tensor
            or senders.ndim != 1
            or receivers.ndim != 1
            or senders.dtype not in (torch.int32, torch.int64)
            or receivers.dtype not in (torch.int32, torch.int64)
        ):
            return orig_compute_edge_vecs(self, use_stress_displacement, use_rotation)

        n_atoms = positions.shape[0]
        n_edges = senders.shape[0]
        meta = _lookup_meta(self.n_node, expected_atoms=n_atoms)
        if meta is not None and meta.n_edges == n_edges:
            node_seg = meta.get_node_segments(self.n_node)
            edge_seg = meta.get_edge_segments(self.n_edge)
        else:
            count = self.n_node.shape[0]
            node_seg = torch.arange(count, device=positions.device, dtype=torch.int64).repeat_interleave(
                self.n_node, output_size=n_atoms
            )
            edge_seg = torch.arange(count, device=positions.device, dtype=torch.int64).repeat_interleave(
                self.n_edge, output_size=n_edges
            )

        positions.requires_grad_(True)
        unit_shifts = self.edge_features["unit_shifts"].unsqueeze(1)
        cell = self.system_features["cell"]

        displacement = None
        if use_stress_displacement:
            displacement = torch.zeros_like(cell, requires_grad=True)
            symmetric_displacement = 0.5 * (displacement + displacement.transpose(-1, -2))
            positions = positions + torch.bmm(
                positions.unsqueeze(1),
                torch.index_select(symmetric_displacement, 0, node_seg),
            ).squeeze(1)
            cell = cell + torch.bmm(cell, symmetric_displacement)

        generator = None
        if use_rotation:
            generator = torch.zeros_like(cell, requires_grad=True)
            # generator is identically 0 in forward; degree-3 Taylor expansion of exp(G - G^T)
            # is exact to 0 ULP at G = 0 through 3rd-order derivatives while avoiding
            # torch.matrix_exp's host-GPU norm synchronization and Padé LU solve.
            skew = generator - generator.transpose(-2, -1)
            skew2 = torch.bmm(skew, skew)
            eye3 = torch.eye(3, device=cell.device, dtype=cell.dtype).unsqueeze(0)
            rotation = eye3 + skew + 0.5 * skew2 + (1.0 / 6.0) * torch.bmm(skew2, skew)
            positions = torch.bmm(
                positions.unsqueeze(1),
                torch.index_select(rotation, 0, node_seg),
            ).squeeze(1)
            cell = torch.bmm(cell, rotation)

        cells_repeat = torch.index_select(cell, 0, edge_seg)
        shifts = torch.bmm(unit_shifts, cells_repeat).squeeze(1)
        vectors = (
            torch.index_select(positions, 0, receivers)
            - torch.index_select(positions, 0, senders)
            + shifts
        )
        return vectors, displacement, generator

    base.AtomGraphs.compute_differentiable_edge_vectors = fast_compute_differentiable_edge_vectors

    # 5. Per-wave deduplication of frozen LinearReferenceEnergy.forward (called 3x/wave in C)
    orig_ref_fwd = forcefield_heads.LinearReferenceEnergy.forward

    @wraps(orig_ref_fwd)
    def fast_ref_energy_forward(self, atom_types: torch.Tensor, n_node: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight
        if (
            not w.requires_grad
            and self.linear.bias is None
            and type(atom_types) is torch.Tensor
            and atom_types.is_cuda
            and type(n_node) is torch.Tensor
            and n_node.is_cuda
        ):
            meta = _lookup_meta(n_node, expected_atoms=atom_types.shape[0])
            if meta is not None:
                key = (id(self), atom_types.data_ptr(), atom_types._version, w.data_ptr(), w._version)
                cached = meta.ref_energy_cache
                if cached is not None and cached[:5] == key:
                    stats["ref_energy_cached"] += 1
                    return cached[5]
                res = orig_ref_fwd(self, atom_types, n_node)
                if type(res) is torch.Tensor and not res.requires_grad:
                    meta.ref_energy_cache = (*key, res)
                return res
        return orig_ref_fwd(self, atom_types, n_node)

    forcefield_heads.LinearReferenceEnergy.forward = fast_ref_energy_forward

    # 6. Fused post-forward valid_labels.loss objective + 23 training metrics
    orig_valid_loss = valid_labels.loss

    _COUNT_E_KEYS = ("energy_loss", "primary_energy_mae", "primary_energy_mse", "energy_mae_per_atom_raw")
    _COUNT_F_KEYS_BASE = (
        "forces_loss",
        "primary_force_mae",
        "primary_force_mse",
        "non_conservative_forces_per_atom_mae",
        "non_conservative_forces_per_atom_mse",
    )
    _COUNT_S_KEYS_BASE = (
        "stress_loss",
        "primary_stress_mae",
        "primary_stress_mse",
        "non_conservative_stress_mae",
        "non_conservative_stress_mse",
        "stress_mae",
        "stress_mse",
    )

    @wraps(orig_valid_loss)
    def fast_valid_labels_loss(model, batch, counts):
        if (
            not model.training
            or not torch.is_grad_enabled()
            or torch.is_autocast_enabled("cuda")
            or _IN_COMPONENT_PROBE.get()
            or not hasattr(torch.ops.e113_unpadded_nc, "fast_valid_labels_tail_autograd")
            or type(batch.n_node) is not torch.Tensor
            or not batch.n_node.is_cuda
            or batch.n_node.dtype != torch.int64
            or batch.n_node.ndim != 1
            or batch.n_node.shape[0] < 1
        ):
            stats["fused_loss_fallbacks"] += 1
            return orig_valid_loss(model, batch, counts)

        cnt_e = counts.get("structures")
        cnt_f = counts.get("force_components")
        cnt_s = counts.get("stress_components")
        world = int(counts.get("world", 1))
        if not all(
            type(c) is torch.Tensor and c.is_cuda and c.dtype in (torch.int64, torch.float64, torch.float32) and c.numel() == 1
            for c in (cnt_e, cnt_f, cnt_s)
        ):
            stats["fused_loss_fallbacks"] += 1
            return orig_valid_loss(model, batch, counts)

        out = model(batch)
        work = counts.get("work")
        if work is not None:
            work.wait()

        all_valid = bool(counts.get("all_valid", False))
        conservative = hasattr(model, "grad_forces_name")
        b = int(batch.n_node.shape[0])
        ep = model.heads["energy"].denormalize(out["energy"], batch).reshape(-1).contiguous()
        direct_f = model.heads["forces"].denormalize(out["forces"], batch).contiguous()
        direct_s_raw = _prep_stress_raw(model.heads["stress"].denormalize(out["stress"], batch), b)
        et = batch.system_targets["energy"].reshape(-1).contiguous()
        ft = batch.node_targets["forces"].contiguous()
        st_raw = _prep_stress_raw(batch.system_targets["stress"], b)
        n_atoms = int(ft.shape[0])

        if (
            direct_s_raw is None
            or st_raw is None
            or ep.dtype != torch.float32
            or direct_f.dtype != torch.float32
            or et.dtype != torch.float32
            or ft.dtype != torch.float32
            or ep.shape != (b,)
            or et.shape != (b,)
            or direct_f.shape != (n_atoms, 3)
            or ft.shape != (n_atoms, 3)
            or n_atoms < 1
        ):
            # Model forward already ran; avoid re-running model(batch) by computing tail natively.
            stats["fused_loss_fallbacks"] += 1
            from orbv3_repro.training.pet_recipe import SE, SF, SS, full_stress

            n = batch.n_node.to(dtype=out["energy"].dtype)
            direct_s = full_stress(model.heads["stress"].denormalize(out["stress"], batch))
            st = full_stress(batch.system_targets["stress"])
            fp = out[model.grad_forces_name] if conservative else direct_f
            sp = full_stress(out[model.grad_stress_name]) if conservative else direct_s
            ef, em = valid_labels.masked_error(ep, et, all_valid)
            ef = ef / n
            ferr, fm = valid_labels.masked_error(fp, ft, all_valid)
            serr, sm = valid_labels.masked_error(sp, st, all_valid)
            dfe = valid_labels.masked_error(direct_f, ft, all_valid)[0] if conservative else ferr
            dse = valid_labels.masked_error(direct_s, st, all_valid)[0] if conservative else serr
            physical_serr = serr
            if conservative:
                vol_fb = torch.linalg.det(batch.system_features["cell"]).abs()
                serr = serr * (vol_fb / n)[:, None]
                specs = [
                    ("energy", ef / SE, em, 0.0038058995603994098, 1.0, "structures"),
                    ("forces", ferr / SE, fm, 0.010149065494398425, 1.0, "force_components"),
                    ("stress", serr / SE, sm, 0.0076117991207988196, 0.15, "stress_components"),
                    ("aux_forces", dfe / SF, fm, 0.02 / SF, 0.01, "force_components"),
                    ("aux_stress", dse / SS, sm, 0.005, 0.001, "stress_components"),
                ]
            else:
                specs = [
                    ("energy", ef / SE, em, 0.015, 0.05, "structures"),
                    ("forces", ferr / SF, fm, 0.02 / SF, 1.0, "force_components"),
                    ("stress", serr / SS, sm, 0.005, 0.10, "stress_components"),
                ]
            total, logs = ef.new_zeros(()), {}
            for name, error, mask, delta, weight, key in specs:
                values = torch.nn.functional.huber_loss(error, torch.zeros_like(error), delta=delta, reduction="none")
                total = total + weight * values.sum() * counts["world"] / counts[key].clamp_min(1).to(values.dtype)
                mean, count = valid_labels._mean(values, mask)
                logs[name + "_loss"] = weight * mean
                logs[metric_count_key(name + "_loss")] = count
            if "confidence" in out:
                total = total + out["confidence"].sum() * 0.0
            with torch.no_grad():
                for name, error, mask in [
                    ("primary_energy", ef, em),
                    ("primary_force", ferr, fm),
                    ("primary_stress", serr, sm),
                    ("non_conservative_forces_per_atom", dfe, fm),
                    ("non_conservative_stress", dse, sm),
                    ("stress", physical_serr, sm),
                ]:
                    for suffix, value in [("mae", error.abs()), ("mse", error.square())]:
                        mean, count = valid_labels._mean(value, mask)
                        logs[name + "_" + suffix] = mean
                        logs[metric_count_key(name + "_" + suffix)] = count
                forces = [("non_conservative_forces", direct_f)]
                if conservative:
                    forces.append(("forces", fp))
                for name, pred in forces:
                    err, mask = valid_labels.masked_error(pred, ft, all_valid)
                    for axis, index in zip("xyz", range(3), strict=True):
                        key = name + "_mae_" + axis
                        logs[key], logs[metric_count_key(key)] = valid_labels._mean(
                            err[:, index].abs(), None if mask is None else mask[:, index]
                        )
                    rows = None if mask is None else mask.all(dim=-1)
                    safe_target = ft if mask is None else torch.where(mask, ft, torch.zeros_like(ft))
                    cosine = torch.nn.functional.cosine_similarity(pred, safe_target, dim=-1)
                    if rows is not None:
                        cosine = torch.where(rows, cosine, cosine * 0.0)
                    key = name + "_cosine_similarity"
                    logs[key], logs[metric_count_key(key)] = valid_labels._mean(cosine, rows)
                if conservative:
                    rotation = out[model.grad_rotation_name].reshape(len(n), 9)
                    logs["rotational_grad_norm"] = (rotation.norm(dim=1) / n).mean()
                    logs[metric_count_key("rotational_grad_norm")] = len(n)
            logs["energy_mae_per_atom_raw"] = logs["primary_energy_mae"]
            logs[metric_count_key("energy_mae_per_atom_raw")] = ef.numel() if em is None else em.sum()
            valid_labels.complete_loss_metrics(logs)
            return base.ModelOutput(loss=total, log=logs)

        empty = ep.new_empty((0,))
        if conservative:
            fp = out[model.grad_forces_name].contiguous()
            sp_raw = _prep_stress_raw(out[model.grad_stress_name], b)
            vol = torch.linalg.det(batch.system_features["cell"]).abs().contiguous()
            rot_grad = out[model.grad_rotation_name].detach().reshape(b, 9).contiguous()
            if sp_raw is None or fp.shape != (n_atoms, 3) or fp.dtype != torch.float32:
                raise RuntimeError("Unexpected conservative grad_forces/grad_stress tensor shape")
        else:
            fp = empty
            sp_raw = empty
            vol = empty
            rot_grad = empty

        total, logs_f32, counts_i64 = torch.ops.e113_unpadded_nc.fast_valid_labels_tail_autograd(
            ep,
            fp,
            sp_raw,
            direct_f,
            direct_s_raw,
            et,
            ft,
            st_raw,
            batch.n_node.contiguous(),
            vol,
            rot_grad,
            cnt_e.to(dtype=torch.int64),
            cnt_f.to(dtype=torch.int64),
            cnt_s.to(dtype=torch.int64),
            world,
            conservative,
            all_valid,
        )
        if "confidence" in out:
            total = total + out["confidence"].sum() * 0.0

        stats["fused_loss_hits"] += 1

        if all_valid:
            ce_val: Any = b
            cf_val: Any = 3 * n_atoms
            cs_val: Any = 9 * b
            cfx_val: Any = n_atoms
            cfy_val: Any = n_atoms
            cfz_val: Any = n_atoms
            cfrow_val: Any = n_atoms
        else:
            ce_val = counts_i64[0]
            cf_val = counts_i64[1]
            cs_val = counts_i64[2]
            cfx_val = counts_i64[3]
            cfy_val = counts_i64[4]
            cfz_val = counts_i64[5]
            cfrow_val = counts_i64[6]

        logs: dict[str, Any] = {
            "energy_loss": logs_f32[0],
            "forces_loss": logs_f32[1],
            "stress_loss": logs_f32[2],
            "primary_energy_mae": logs_f32[5],
            "primary_energy_mse": logs_f32[6],
            "primary_force_mae": logs_f32[7],
            "primary_force_mse": logs_f32[8],
            "primary_stress_mae": logs_f32[9],
            "primary_stress_mse": logs_f32[10],
            "non_conservative_forces_per_atom_mae": logs_f32[11],
            "non_conservative_forces_per_atom_mse": logs_f32[12],
            "non_conservative_stress_mae": logs_f32[13],
            "non_conservative_stress_mse": logs_f32[14],
            "stress_mae": logs_f32[15],
            "stress_mse": logs_f32[16],
            "non_conservative_forces_mae_x": logs_f32[17],
            "non_conservative_forces_mae_y": logs_f32[18],
            "non_conservative_forces_mae_z": logs_f32[19],
            "non_conservative_forces_cosine_similarity": logs_f32[20],
            "energy_mae_per_atom_raw": logs_f32[26],
            "loss": logs_f32[27],
        }
        for k in _COUNT_E_KEYS:
            logs[metric_count_key(k)] = ce_val
        for k in _COUNT_F_KEYS_BASE:
            logs[metric_count_key(k)] = cf_val
        for k in _COUNT_S_KEYS_BASE:
            logs[metric_count_key(k)] = cs_val
        logs[metric_count_key("non_conservative_forces_mae_x")] = cfx_val
        logs[metric_count_key("non_conservative_forces_mae_y")] = cfy_val
        logs[metric_count_key("non_conservative_forces_mae_z")] = cfz_val
        logs[metric_count_key("non_conservative_forces_cosine_similarity")] = cfrow_val

        if conservative:
            logs["aux_forces_loss"] = logs_f32[3]
            logs[metric_count_key("aux_forces_loss")] = cf_val
            logs["aux_stress_loss"] = logs_f32[4]
            logs[metric_count_key("aux_stress_loss")] = cs_val
            logs["forces_mae_x"] = logs_f32[21]
            logs[metric_count_key("forces_mae_x")] = cfx_val
            logs["forces_mae_y"] = logs_f32[22]
            logs[metric_count_key("forces_mae_y")] = cfy_val
            logs["forces_mae_z"] = logs_f32[23]
            logs[metric_count_key("forces_mae_z")] = cfz_val
            logs["forces_cosine_similarity"] = logs_f32[24]
            logs[metric_count_key("forces_cosine_similarity")] = cfrow_val
            logs["rotational_grad_norm"] = logs_f32[25]
            logs[metric_count_key("rotational_grad_norm")] = b

        return base.ModelOutput(loss=total, log=logs)

    valid_labels.loss = fast_valid_labels_loss
