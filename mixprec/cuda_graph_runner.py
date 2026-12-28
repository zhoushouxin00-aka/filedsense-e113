"""Transparent Bucketed Full-Microbatch CUDA Graph Runner for E113 C-stage.

Captures the complete conservative double-backward microbatch:
    Fwd (edge vectors + encoder + 16-layer LocalRecipeProcessor + energy head)
  + B1  (autograd.grad(E, (positions, displacement, generator), create_graph=True))
  + Aux Heads + Masked PET Loss (valid_labels.loss with NaN dummy targets)
  + B2  (loss.backward() accumulating directly into persistent p.grad + DDP hooks)

Design principles (clean engineering & app-team invisibility):
  1. Single toggle in mixprec policy TOML ([cuda_graph] table), zero edits to
     upstream source/ files; installed cleanly via mixprec/install.py.
  2. All captured bucket graphs share ONE torch.cuda.graph_pool_handle() so peak
     VRAM stays ~1x activation footprint (~32-34 GB) instead of Kx.
  3. Zero-degree / isolated dummy-subgraph CSR padding (csr_bucket_pad.py) gives
     100% static shapes & static c_attn grid dims with ZERO real-dummy crosstalk
     and ZERO dummy contribution to E, forces, stress, or B2 parameter gradients.
  4. Persistent p.grad buffers (fused _foreach_zero_ replacing set_to_none=True)
     guarantee AccumulateGrad addresses remain valid across all replays.
  5. 8-GPU DDP deadlock-freedom:
       - mb0 runs under model.no_sync() (100% rank-local, zero NCCL in graph).
       - mb1 runs with DDP sync enabled; in distributed mode, all buckets in the
         active table are pre-captured SYNCHRONOUSLY across all ranks once at
         step 2 (after DDP rebuild_buckets completes), so asymmetric capture vs
         replay NEVER occurs. Outlier batches fall back cleanly to eager mb1.
  6. Automatic graceful fallback on out-of-bucket shapes, VRAM pressure,
     diagnostic/probe steps, strict_fp32_first_step, or any capture exception.
  7. Observable via E113_CUDA_GRAPH atexit counter summary.
"""
from __future__ import annotations

import atexit
from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import inspect
import os
import sys
import time
from typing import Any, Callable
import weakref

import numpy as np
import torch
import torch.distributed as dist

from .csr_bucket_pad import BucketSpec, build_padded_csr_and_dummy_edges, select_bucket
from . import sync_elim as SE


# Active StaticMicrobatchBuffers while capturing or running inside a CUDA Graph microbatch.
# Strictly None during all eager, validation, or fallback executions (zero overhead).
_ACTIVE_CG_CTX: ContextVar[StaticMicrobatchBuffers | None] = ContextVar(
    "e113_active_cg_ctx", default=None
)
# Per-step orchestration state when a Trainer._train_step is eligible for CUDA Graphs.
_CG_STEP_STATE: ContextVar[_CGStepState | None] = ContextVar(
    "e113_cg_step_state", default=None
)

_RUNTIME_GUARDS_INSTALLED = False
_TRAINER_CLASS_WRAPPED = False
_DDP_WRAP_HOOKED = False
_UNWIND_HOOKS: list[Callable[[], None]] = []
_SHARED_CAPTURE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _policy_digest(pol: Any) -> tuple[Any, ...]:
    """Deterministic structural digest of a mixprec Policy for CG bucket cache keying (P0-2)."""
    if pol is None:
        return ()
    groups = getattr(pol, "groups", None) or {}
    group_items = tuple(
        (str(k), repr(v)) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))
    )
    import dataclasses as _dc
    cg = getattr(pol, "cuda_graph", None)
    if cg is None:
        cg_key = None
    elif _dc.is_dataclass(cg):
        cg_key = tuple(
            (k, tuple(v) if isinstance(v, list) else v)
            for k, v in sorted(_dc.asdict(cg).items())
        )
    else:
        cg_key = repr(cg)
    return (
        getattr(pol, "name", None),
        bool(getattr(pol, "native_tf32", False)),
        bool(getattr(pol, "sync_elim", False)),
        bool(getattr(pol, "c_comm_sync_elim", False)),
        str(getattr(pol, "c_ddp_comm_dtype", "none")),
        getattr(pol, "c_ddp_bucket_view", None),
        getattr(pol, "c_edge_ffn_impl", None),
        getattr(pol, "c_rev_impl", None),
        getattr(pol, "c_attn_impl", None),
        getattr(pol, "c_node_ffn_impl", None),
        getattr(pol, "c_geo_impl", None),
        bool(getattr(pol, "c_sm120_swiglu", False)),
        str(getattr(pol, "c_sm120_recompute", "none")),
        bool(getattr(pol, "c_sm120_attn_proj", False)),
        bool(getattr(pol, "c_sm120_attn_fwd_b1", False)),
        bool(getattr(pol, "c_sm120_attn_b2", False)),
        bool(getattr(pol, "c_sm120_attn_recompute_dp", False)),
        bool(getattr(pol, "c_sm120_wgrad", False)),
        str(getattr(pol, "c_sm120_wgrad_fp8", "none")),
        bool(getattr(pol, "c_sm120_mxfp8_wgrad_fused", False)),
        bool(getattr(pol, "c_sm120_silu", False)),
        bool(getattr(pol, "c_sm120_sfp16_rev_edge", False)),
        str(getattr(pol, "c_sm120_sm_sched", "none")),
        str(getattr(pol, "c_sm120_sm_sched_scope", "attn")),
        int(getattr(pol, "c_sm120_sm_sched_primary_sms", 64)),
        bool(getattr(pol, "c_sm120_sm_sched_defer_b1", False)),
        str(getattr(pol, "c_sm120_act_quant", "none")),
        getattr(pol, "c_sm120_csr_scatter", None),
        getattr(pol, "c_sm120_beta1_grad_accum", None),
        cg_key,
        group_items,
    )


def _current_policy_digest() -> tuple[Any, ...]:
    from . import policy as _P

    return _policy_digest(_P.current())


def get_capture_stream(device: torch.device) -> torch.cuda.Stream | None:
    """Return the process-shared non-default CUDA stream for DDP init, Step 1, and CG capture.

    Per PyTorch's official DDP + CUDA Graph contract, constructing DistributedDataParallel
    and running the initial warmup step on the SAME non-default stream used for graph
    capture binds AccumulateGrad nodes to that stream (preventing stream-mismatch warnings
    and cudaErrorStreamCaptureIsolation during capture).
    """
    if device.type != "cuda":
        return None
    stream = _SHARED_CAPTURE_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SHARED_CAPTURE_STREAMS[device] = stream
    return stream


def hook_ddp_init_stream() -> None:
    """Wrap cli.wrap_for_training so DDP is constructed on get_capture_stream(device)."""
    global _DDP_WRAP_HOOKED
    if _DDP_WRAP_HOOKED:
        return
    try:
        from orbv3_repro import cli
    except ImportError:
        return
    orig_wrap = cli.wrap_for_training

    @wraps(orig_wrap)
    def cg_wrap_for_training(model, distributed, find_unused_parameters):
        device = getattr(distributed, "device", None)
        stream = get_capture_stream(device) if isinstance(device, torch.device) else None
        if stream is None:
            return orig_wrap(model, distributed, find_unused_parameters)
        default_stream = torch.cuda.current_stream(device)
        stream.wait_stream(default_stream)
        with torch.cuda.stream(stream):
            wrapped = orig_wrap(model, distributed, find_unused_parameters)
        default_stream.wait_stream(stream)
        return wrapped

    cli.wrap_for_training = cg_wrap_for_training
    _UNWIND_HOOKS.append(lambda: setattr(cli, "wrap_for_training", orig_wrap))
    _DDP_WRAP_HOOKED = True


# ---------------------------------------------------------------------------
# Policy TOML Schema
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CUDAGraphConfig:
    """Parsed from optional [cuda_graph] table in a mixprec policy TOML.

    Example policy TOML snippet:
        [cuda_graph]
        enabled = true
        sync_elim = true
        e_step = 1024
        n_step = 64
        e_max = 38912
        n_max = 1024
        max_buckets = 24
        warmup_iters = 3
        vram_headroom_gb = 4.0
        ddp_precapture = true
        disable_parallel_pointwise = true
        allow_c_geo_capture = true
    """
    enabled: bool = False
    sync_elim: bool = True
    e_step: int = 1024
    n_step: int = 64
    e_max: int = 38912
    n_max: int = 1024
    max_buckets: int = 24
    warmup_iters: int = 3
    vram_headroom_gb: float = 4.0
    ddp_precapture: bool = True
    disable_parallel_pointwise: bool = False
    allow_c_geo_capture: bool = True
    min_step: int = 2  # Never capture step 1 (strict_fp32_first_step + DDP bucket rebuild)

    @classmethod
    def from_toml_dict(cls, raw: dict[str, Any] | None) -> "CUDAGraphConfig":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("mixprec [cuda_graph]: must be a TOML table")
        known = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(raw.keys()) - known
        if unknown:
            raise ValueError(f"mixprec [cuda_graph]: unknown keys {sorted(unknown)}")
        cfg = cls(**raw)
        if not isinstance(cfg.enabled, bool):
            raise ValueError(f"mixprec [cuda_graph]: enabled must be bool, got {cfg.enabled!r}")
        if not isinstance(cfg.sync_elim, bool):
            raise ValueError(f"mixprec [cuda_graph]: sync_elim must be bool, got {cfg.sync_elim!r}")
        if cfg.e_step < 256 or cfg.e_step % 64 != 0:
            raise ValueError(f"e_step must be >=256 and multiple of 64, got {cfg.e_step}")
        if cfg.n_step < 16 or cfg.n_step % 16 != 0:
            raise ValueError(f"n_step must be >=16 and multiple of 16, got {cfg.n_step}")
        if cfg.e_max < cfg.e_step or cfg.n_max < cfg.n_step:
            raise ValueError(f"e_max/n_max must be >= e_step/n_step, got {cfg.e_max}/{cfg.n_max}")
        if cfg.max_buckets < 1:
            raise ValueError(f"max_buckets must be >= 1, got {cfg.max_buckets}")
        if cfg.warmup_iters < 1:
            raise ValueError(f"warmup_iters must be >= 1, got {cfg.warmup_iters}")
        if cfg.vram_headroom_gb < 0.0:
            raise ValueError(f"vram_headroom_gb must be >= 0.0, got {cfg.vram_headroom_gb}")
        if cfg.min_step < 1:
            raise ValueError(f"min_step must be >= 1, got {cfg.min_step}")
        return cfg


# ---------------------------------------------------------------------------
# Static Per-Bucket Buffers & Captured Graph Entry
# ---------------------------------------------------------------------------
@dataclass
class StaticMicrobatchBuffers:
    """Pre-allocated static CUDA tensors for one (N_b, E_b, B_g) bucket."""
    spec: BucketSpec
    # Node tensors [N_b, ...]
    positions: torch.Tensor
    atomic_numbers_onehot: torch.Tensor
    atomic_numbers: torch.Tensor
    force_targets: torch.Tensor
    node_mask: torch.Tensor        # [N_b], float32 (1.0 real, 0.0 dummy)
    # Edge tensors [E_b, ...]
    senders: torch.Tensor
    receivers: torch.Tensor
    unit_shifts: torch.Tensor
    edge_mask: torch.Tensor        # [E_b], float32 (1.0 real, 0.0 dummy)
    reverse_idx: torch.Tensor      # [E_b], int64
    reverse_valid: torch.Tensor    # [E_b], bool
    # Graph tensors [B_g, ...]
    n_node: torch.Tensor
    n_edge: torch.Tensor
    cell: torch.Tensor
    pbc: torch.Tensor              # [B_g, 3], bool
    energy_targets: torch.Tensor   # [B_g, 1], float32
    stress_targets: torch.Tensor   # [B_g, 6], float32
    graph_mask: torch.Tensor       # [B_g], float32 (1.0 real, 0.0 dummy)
    max_num_neighbors: torch.Tensor
    # Packed S & D CSR tables
    s_row_ptr: torch.Tensor
    s_csr_edges: torch.Tensor
    s_center_order: torch.Tensor
    s_quad_ptr: torch.Tensor
    s_gt64_quad_ptr: torch.Tensor
    d_row_ptr: torch.Tensor
    d_csr_edges: torch.Tensor
    d_center_order: torch.Tensor
    d_quad_ptr: torch.Tensor
    d_gt64_quad_ptr: torch.Tensor
    # PET denominator counts [3] int64 (structures, force_components, stress_components) & loss_scale
    pet_counts_packed: torch.Tensor
    loss_scale_buf: torch.Tensor
    # Host diagnostic metadata & cached log_cutoff handle during capture
    host_missing_reverse: int = 0
    reverse_verified: bool = False
    all_pbc: bool = True
    has_nonzero_cell: bool = True
    _log_cutoff_cache: tuple[int, int, torch.Tensor] | None = None


@dataclass
class CapturedEntry:
    spec: BucketSpec
    sync_mode: bool  # False = mb0 (no_sync), True = mb1 (DDP sync)
    graph: torch.cuda.CUDAGraph
    buffers: StaticMicrobatchBuffers
    capture_ms: float
    loss_out: torch.Tensor | None = None
    log_outputs: dict[str, Any] = field(default_factory=dict)


class _NoOpBackwardHandle:
    """Returned by GradScaler.scale(loss) when backward already ran inside CUDAGraph.replay()."""
    def __init__(self, loss: torch.Tensor) -> None:
        self._loss = loss

    def backward(self, *args, **kwargs) -> None:
        return None


@dataclass
class _StagedMicrobatchPlan:
    raw_batch: Any
    spec: BucketSpec
    host_rev_packed: torch.Tensor | None
    layouts: tuple[Any, Any] = (None, None)


@dataclass
class _CGStepState:
    trainer: Any
    runner: CStageCUDAGraphRunner
    sidecars: dict[int, tuple[Any, tuple[Any, Any], torch.Tensor | None]]
    pending_plan: _StagedMicrobatchPlan | None = None
    last_mb_replayed: bool = False
    replayed_loss: torch.Tensor | None = None
    mb_index: int = 0


# ---------------------------------------------------------------------------
# Helpers: synthetic valid buffers & static AtomGraphs construction
# ---------------------------------------------------------------------------
def _unique_dummy_unit_shifts(n_dummy: int) -> torch.Tensor:
    """Unique integer-valued shifts with ||vec|| >= 7.0 > 6.0 (cutoff=0, unique periodic edge keys)."""
    idx = torch.arange(n_dummy, dtype=torch.int64)
    sx = (idx & 1023).to(torch.float32) + 7.0
    sy = ((idx >> 10) & 1023).to(torch.float32)
    sz = (idx >> 20).to(torch.float32)
    return torch.stack((sx, sy, sz), dim=-1)


def initialize_synthetic_valid_buffers(buf: StaticMicrobatchBuffers) -> None:
    """Populate a freshly allocated bucket buffer with a 100% valid synthetic graph.

    Used before DDP pre-capture so warmup & graph capture run on valid CSR
    indices, valid atomic_numbers in [1..118], non-zero edge vectors (7, 0, 0)
    with cutoff=0 and smooth finite gradients, and n_node summing to spec.n_nodes.
    """
    spec = buf.spec
    nb, eb, bg = spec.n_nodes, spec.n_edges, spec.n_graphs

    # 1 minimal real node (index 0, 0 real edges) + all remaining nodes/edges as dummy
    # isolated self-loops -> exercises the exact same static CSR tier grid!
    senders_r = np.empty(0, dtype=np.int64)
    receivers_r = np.empty(0, dtype=np.int64)
    s_pad, r_pad, s_pack, d_pack = build_padded_csr_and_dummy_edges(
        senders_r, receivers_r, 1, spec
    )

    buf.positions.zero_()
    buf.atomic_numbers_onehot.zero_()
    buf.atomic_numbers_onehot[:, 0].fill_(1.0)
    buf.atomic_numbers.fill_(1)
    buf.force_targets.fill_(float("nan"))
    buf.force_targets[:1].zero_()
    buf.node_mask.zero_()
    buf.node_mask[:1].fill_(1.0)

    s_t = torch.from_numpy(s_pad)
    r_t = torch.from_numpy(r_pad)
    buf.senders.copy_(s_t, non_blocking=True)
    buf.receivers.copy_(r_t, non_blocking=True)
    buf.unit_shifts.zero_()
    if eb > 0:
        buf.unit_shifts.copy_(_unique_dummy_unit_shifts(eb), non_blocking=True)
    buf.edge_mask.zero_()
    buf.reverse_idx.zero_()
    buf.reverse_valid.fill_(False)
    buf.host_missing_reverse = eb
    buf.reverse_verified = True
    buf.all_pbc = True
    buf.has_nonzero_cell = True

    n_node_host = np.ones(bg, dtype=np.int64)
    n_node_host[bg - 1] = nb - (bg - 1)
    n_edge_host = np.zeros(bg, dtype=np.int64)
    n_edge_host[bg - 1] = eb
    n_node_t = torch.from_numpy(n_node_host)
    n_edge_t = torch.from_numpy(n_edge_host)
    buf.n_node.copy_(n_node_t, non_blocking=True)
    buf.n_edge.copy_(n_edge_t, non_blocking=True)

    eye = torch.eye(3, dtype=torch.float32, device=buf.cell.device).unsqueeze(0).expand(bg, -1, -1)
    buf.cell.copy_(eye)
    buf.pbc.fill_(True)
    buf.energy_targets.fill_(float("nan"))
    buf.energy_targets[:1].zero_()
    buf.stress_targets.fill_(float("nan"))
    buf.stress_targets[:1].zero_()
    buf.graph_mask.zero_()
    buf.graph_mask[:1].fill_(1.0)

    buf.s_row_ptr.copy_(torch.from_numpy(s_pack.row_ptr), non_blocking=True)
    buf.s_csr_edges.copy_(torch.from_numpy(s_pack.csr_edges), non_blocking=True)
    buf.s_center_order.copy_(torch.from_numpy(s_pack.center_order), non_blocking=True)
    buf.s_quad_ptr.copy_(torch.from_numpy(s_pack.quad_ptr), non_blocking=True)
    buf.s_gt64_quad_ptr.zero_()
    buf.d_row_ptr.copy_(torch.from_numpy(d_pack.row_ptr), non_blocking=True)
    buf.d_csr_edges.copy_(torch.from_numpy(d_pack.csr_edges), non_blocking=True)
    buf.d_center_order.copy_(torch.from_numpy(d_pack.center_order), non_blocking=True)
    buf.d_quad_ptr.copy_(torch.from_numpy(d_pack.quad_ptr), non_blocking=True)
    buf.d_gt64_quad_ptr.zero_()

    buf.pet_counts_packed.copy_(torch.tensor([1, 3, 9], dtype=torch.int64), non_blocking=True)
    buf.loss_scale_buf.fill_(1.0)
    buf.host_missing_reverse = eb
    # RE3-P1-1 / NEW-P1-3: stamp synthetic buffers ONLY when validated (guards nb < bg)
    from kernels.c_sm120_csr_scatter.csr_scatter_ops import (
        stamp_csr_validated,
        validate_csr_cpu_metadata,
    )
    if nb >= bg and validate_csr_cpu_metadata(n_node_t, n_edge_t, r_t, s_t, nb, eb, bg):
        stamp_csr_validated(buf.n_node, buf.n_edge, buf.receivers, buf.senders, nb, eb, bg)


def build_static_atom_graph(buf: StaticMicrobatchBuffers) -> Any:
    """Build an AtomGraphs view over static GPU bucket buffers for capture/replay.

    Uses buf.positions.detach().requires_grad_(True) (zero-copy view at the exact
    same static GPU data_ptr) so staging copies into buf.positions outside the
    graph never hit PyTorch's in-place-on-leaf-requiring-grad error.
    """
    from orb_models.forcefield.base import AtomGraphs

    positions = buf.positions.detach().requires_grad_(True)
    return AtomGraphs(
        senders=buf.senders,
        receivers=buf.receivers,
        n_node=buf.n_node,
        n_edge=buf.n_edge,
        node_features={
            "positions": positions,
            "atomic_numbers": buf.atomic_numbers,
            "atomic_numbers_embedding": buf.atomic_numbers_onehot,
        },
        edge_features={
            "unit_shifts": buf.unit_shifts,
        },
        system_features={
            "cell": buf.cell,
            "pbc": buf.pbc,
        },
        node_targets={
            "forces": buf.force_targets,
        },
        edge_targets={},
        system_targets={
            "energy": buf.energy_targets,
            "stress": buf.stress_targets,
        },
        system_id=None,
        fix_atoms=None,
        tags=None,
        radius=6.0,
        max_num_neighbors=buf.max_num_neighbors,
        half_supercell=False,
    )


def _validate_host_reverse_map(
    rev_real: np.ndarray,
    senders_np: np.ndarray,
    receivers_np: np.ndarray,
    unit_shifts_np: np.ndarray,
    e_real: int,
) -> bool:
    """P0-7: O(E) CPU verification of bounded partial-involution reverse-edge map."""
    if rev_real.ndim != 1 or rev_real.size != e_real:
        return False
    if not np.issubdtype(rev_real.dtype, np.integer):
        return False
    if e_real == 0:
        return True
    valid = rev_real >= 0
    if not bool(valid.any()):
        return True
    idx = np.nonzero(valid)[0]
    opp = rev_real[idx]
    if int(opp.min()) < 0 or int(opp.max()) >= e_real:
        return False
    if not bool(valid[opp].all()):
        return False
    if not bool((rev_real[opp] == idx).all()):
        return False
    if not bool((senders_np[opp] == receivers_np[idx]).all()):
        return False
    if not bool((receivers_np[opp] == senders_np[idx]).all()):
        return False
    if unit_shifts_np.shape[0] != e_real:
        return False
    us_f64 = np.asarray(unit_shifts_np, dtype=np.float64)
    if not bool(np.isfinite(us_f64[idx]).all() and np.isfinite(us_f64[opp]).all()):
        return False
    if not bool(np.allclose(us_f64[opp], -us_f64[idx], atol=1e-5, rtol=0.0)):
        return False
    return True


def _compute_host_reverse_packed(
    raw_batch: Any,
    n_real: int,
    cached_packed: torch.Tensor | None,
    senders_np: np.ndarray | None = None,
    receivers_np: np.ndarray | None = None,
    unit_shifts_np: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return validated int64 signed reverse-edge indices for real edges [0..E_real) on CPU."""
    e_real = int(raw_batch.senders.numel())
    if senders_np is None:
        senders_np = raw_batch.senders.detach().cpu().numpy()
    if receivers_np is None:
        receivers_np = raw_batch.receivers.detach().cpu().numpy()
    if unit_shifts_np is None:
        unit_shifts_np = raw_batch.edge_features["unit_shifts"].detach().cpu().numpy()

    if cached_packed is not None and cached_packed.numel() == e_real:
        cand = cached_packed.detach().cpu().numpy()
        if _validate_host_reverse_map(cand, senders_np, receivers_np, unit_shifts_np, e_real):
            return cand.astype(np.int64, copy=False)

    wt = sys.modules.get("worker_topology")
    if wt is not None and hasattr(wt, "packed_reverse"):
        res = wt.packed_reverse(
            raw_batch.senders,
            raw_batch.receivers,
            raw_batch.edge_features["unit_shifts"],
            n_real,
        )
        if res is not None:
            cand = res.detach().cpu().numpy()
            if _validate_host_reverse_map(cand, senders_np, receivers_np, unit_shifts_np, e_real):
                return cand.astype(np.int64, copy=False)

    # Stock CPU fallback via orb_models.forcefield.pet_processor.reverse_edges (outside capture).
    if e_real == 0:
        return np.empty(0, dtype=np.int64)
    try:
        from orb_models.forcefield.pet_processor import reverse_edges

        rev_idx, rev_valid = reverse_edges(
            raw_batch.senders.detach().cpu(),
            raw_batch.receivers.detach().cpu(),
            raw_batch.edge_features["unit_shifts"].detach().cpu(),
        )
        cand = np.where(rev_valid.numpy(), rev_idx.numpy().astype(np.int64), -1)
        if _validate_host_reverse_map(cand, senders_np, receivers_np, unit_shifts_np, e_real):
            return cand.astype(np.int64, copy=False)
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Core C-Stage CUDA Graph Runner
# ---------------------------------------------------------------------------
class CStageCUDAGraphRunner:
    """Manages shared-pool bucketed CUDA Graphs for E113 C-stage microbatches."""

    def __init__(self, cfg: CUDAGraphConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._pool = torch.cuda.graph_pool_handle() if device.type == "cuda" else None
        self._capture_stream = get_capture_stream(device)
        # Map (n_nodes, n_edges, n_graphs, sync_mode) -> CapturedEntry
        self._entries: dict[tuple[int, int, int, bool], CapturedEntry] = {}
        # Map (n_nodes, n_edges, n_graphs) -> StaticMicrobatchBuffers (shared across mb0/mb1)
        self._buffers: dict[tuple[int, int, int], StaticMicrobatchBuffers] = {}
        self._failed_keys: set[tuple[int, int, int, bool]] = set()
        self._ddp_precaptured: bool = False
        self._pool_poisoned: bool = False
        self._defer_capture_until_zero_grad: bool = False
        self._grad_params_cache: list[torch.nn.Parameter] | None = None
        # P0-9: Retain strong refs + (data_ptr, shape, dtype) signatures for captured params & grads
        self._captured_param_sigs: list[tuple[torch.nn.Parameter, int, tuple[int, ...], torch.dtype]] | None = None
        self._captured_grad_refs: list[tuple[torch.nn.Parameter, torch.Tensor, int, tuple[int, ...], torch.dtype]] | None = None
        self._counts: Counter = Counter()
        self._e_pad_sum: float = 0.0
        self._n_pad_sum: float = 0.0
        self._pad_samples: int = 0

    def is_step_eligible(self, trainer: Any, step_kwargs: dict[str, Any]) -> tuple[bool, str]:
        """Strict eligibility contract -- returns (ok, reason_if_not)."""
        if not self.cfg.enabled or getattr(self, "_detached", False):
            return False, "disabled"
        if getattr(self, "_policy_digest", None) is not None:
            from . import policy as _P

            cur_cg = getattr(_P.current(), "cuda_graph", None)
            if cur_cg is None or not getattr(cur_cg, "enabled", False):
                return False, "policy_cg_disabled"
        if trainer.distributed.device.type != "cuda":
            return False, "non_cuda"
        if not getattr(trainer, "_strict_fp32_first_step_checked", False):
            return False, "first_step_gate"
        if trainer.state.global_step + 1 < self.cfg.min_step:
            return False, "warmup_step"
        if trainer.runtime.amp_dtype != "none" or trainer.scaler.is_enabled():
            return False, "amp_or_scaler"
        if trainer.runtime.profile_performance:
            return False, "profile_performance"
        if step_kwargs.get("record_gradient_percent") or step_kwargs.get("record_optimizer_attribution"):
            return False, "diagnostic_probe"
        model_cfg = trainer.config.get("model", {})
        if model_cfg.get("architecture") != "conservative":
            return False, "non_conservative"
        if model_cfg.get("pet_attention_layout") == "bucket32":
            from . import multiscale_compat as _mc

            nw = model_cfg.get("pet_node_width", 384)
            ew = model_cfg.get("pet_edge_width", 96)
            heads = model_cfg.get("processor_heads", 8)
            if not (
                _mc.supports_unpadded_c_attention(nw, ew, heads)
                and _mc.supports_unpadded_c_attention_1q(nw, ew, heads)
            ):
                return False, "unsupported_multiscale_attention"
        if trainer.config.get("model", {}).get("loss_recipe") != "pet_efs_v1":
            return False, "non_pet_efs_v1"
        if getattr(trainer.runtime, "pet_loss_normalization", "rank-local-v1") != "global-valid-v1":
            return False, "non_global_valid_v1"
        if trainer.config.get("denoising", {}).get("enabled", False):
            return False, "denoising_enabled"
        if trainer.runtime.pet_physical_merge_factor != 1:
            return False, "physical_merge"
        if trainer.runtime.balanced_batching:
            return False, "balanced_batching"
        if getattr(trainer.distributed, "enabled", False) and int(getattr(trainer.distributed, "world_size", 1)) > 1:
            ddp_mod = getattr(trainer, "model", None)
            if getattr(ddp_mod, "gradient_as_bucket_view", False):
                return False, "ddp_gradient_as_bucket_view"
            if getattr(ddp_mod, "find_unused_parameters", False):
                return False, "ddp_find_unused_parameters"
        return True, "ok"

    def ensure_persistent_grads(self, model: torch.nn.Module) -> None:
        """Maintain persistent zeroed p.grad buffers so AccumulateGrad pointers stay fixed.

        Replaces optimizer.zero_grad(set_to_none=True) during CUDA Graph steps.
        Uses fused torch._foreach_zero_ (1-2 kernels total, ~40 us vs 630 us Python).
        Preserves the exact active-grad parameter subset from step 1 so fused_adamw_ema
        never triggers a plan rebuild and unused parameters keep p.grad is None.
        """
        self._defer_capture_until_zero_grad = False
        # P0-9: Clear stale grads on any newly frozen parameter so they never carry across steps.
        for p in model.parameters():
            if not p.requires_grad and p.grad is not None:
                p.grad = None
        if self._grad_params_cache is None or any(not p.requires_grad for p in self._grad_params_cache):
            active = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            if active:
                self._grad_params_cache = active
            else:
                self._grad_params_cache = [p for p in model.parameters() if p.requires_grad]
        cached_ids = {id(p) for p in self._grad_params_cache}
        for p in model.parameters():
            if p.requires_grad and p.grad is not None and id(p) not in cached_ids:
                self._grad_params_cache.append(p)
                cached_ids.add(id(p))
        grads: list[torch.Tensor] = []
        for p in self._grad_params_cache:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                grads.append(p.grad)
        if grads:
            torch._foreach_zero_(grads)

    def _record_captured_storage(self, model: torch.nn.Module) -> None:
        """Snapshot captured param & p.grad storage identities (retaining p.grad refs)."""
        if self._grad_params_cache is None:
            self.ensure_persistent_grads(model)
        params = list(self._grad_params_cache or [])
        self._captured_param_sigs = [
            (p, int(p.data_ptr()), tuple(p.shape), p.dtype) for p in params
        ]
        self._captured_grad_refs = [
            (p, p.grad, int(p.grad.data_ptr()), tuple(p.grad.shape), p.grad.dtype)
            for p in params
            if p.grad is not None
        ]

    def _invalidate_all_graphs(self, reason: str = "storage_mismatch") -> None:
        if self._entries:
            self._counts[f"invalidations_{reason}"] += 1
        self._entries.clear()
        self._captured_param_sigs = None
        self._captured_grad_refs = None
        # P0-8: Do NOT reset self._ddp_precaptured rank-locally! Once invalidated mid-run,
        # resetting _ddp_precaptured on one rank would cause asymmetric collective entry.

    def verify_captured_storage(self, model: torch.nn.Module) -> bool:
        """P0-9: Verify captured param/grad storage & active grad set before every replay."""
        if not self._entries:
            return True
        if self._captured_param_sigs is None or self._captured_grad_refs is None:
            self._invalidate_all_graphs("missing_sig")
            return False
        cur_params = [p for p in model.parameters() if p.requires_grad]
        cur_param_ids = {id(p) for p in cur_params}
        captured_set = {id(p) for p, _, _, _ in self._captured_param_sigs}
        for p in cur_params:
            if p.grad is not None and id(p) not in captured_set:
                self._invalidate_all_graphs("active_set")
                return False
        for p, ptr, shape, dtype in self._captured_param_sigs:
            if (not p.requires_grad) or (id(p) not in cur_param_ids):
                self._invalidate_all_graphs("param_membership")
                return False
            if (int(p.data_ptr()), tuple(p.shape), p.dtype) != (ptr, shape, dtype):
                self._invalidate_all_graphs("param_ptr")
                return False
        for p, _g_ref, g_ptr, g_shape, g_dtype in self._captured_grad_refs:
            g = p.grad
            if g is None or (int(g.data_ptr()), tuple(g.shape), g.dtype) != (g_ptr, g_shape, g_dtype):
                self._invalidate_all_graphs("grad_ptr")
                return False
        return True

    def _has_vram_headroom(self) -> bool:
        if self.device.type != "cuda":
            return False
        free_bytes, _total_bytes = torch.cuda.mem_get_info(self.device)
        return free_bytes >= int(self.cfg.vram_headroom_gb * (1024**3))

    def _allocate_buffers(self, spec: BucketSpec, atom_feat_dim: int = 118) -> StaticMicrobatchBuffers:
        key = spec.key
        if key in self._buffers:
            return self._buffers[key]
        dev = self.device
        nb, eb, bg = spec.n_nodes, spec.n_edges, spec.n_graphs
        f32 = dict(dtype=torch.float32, device=dev)
        i32 = dict(dtype=torch.int32, device=dev)
        i64 = dict(dtype=torch.int64, device=dev)
        b_t = dict(dtype=torch.bool, device=dev)
        buf = StaticMicrobatchBuffers(
            spec=spec,
            positions=torch.zeros((nb, 3), **f32),
            atomic_numbers_onehot=torch.zeros((nb, atom_feat_dim), **f32),
            atomic_numbers=torch.ones((nb,), **i64),
            force_targets=torch.full((nb, 3), float("nan"), **f32),
            node_mask=torch.zeros((nb,), **f32),
            senders=torch.zeros((eb,), **i64),
            receivers=torch.zeros((eb,), **i64),
            unit_shifts=torch.zeros((eb, 3), **f32),
            edge_mask=torch.zeros((eb,), **f32),
            reverse_idx=torch.arange(eb, **i64),
            reverse_valid=torch.zeros((eb,), **b_t),
            n_node=torch.ones((bg,), **i64),
            n_edge=torch.zeros((bg,), **i64),
            cell=torch.eye(3, **f32).unsqueeze(0).repeat(bg, 1, 1),
            pbc=torch.ones((bg, 3), **b_t),
            energy_targets=torch.full((bg, 1), float("nan"), **f32),
            stress_targets=torch.full((bg, 6), float("nan"), **f32),
            graph_mask=torch.zeros((bg,), **f32),
            max_num_neighbors=torch.tensor([120], **i64),
            s_row_ptr=torch.zeros((nb + 1,), **i32),
            s_csr_edges=torch.zeros((eb,), **i32),
            s_center_order=torch.arange(nb, **i32),
            s_quad_ptr=torch.zeros((nb + 1,), **i32),
            s_gt64_quad_ptr=torch.zeros((spec.b_gt64 + 1,), **i32),
            d_row_ptr=torch.zeros((nb + 1,), **i32),
            d_csr_edges=torch.zeros((eb,), **i32),
            d_center_order=torch.arange(nb, **i32),
            d_quad_ptr=torch.zeros((nb + 1,), **i32),
            d_gt64_quad_ptr=torch.zeros((spec.b_gt64 + 1,), **i32),
            pet_counts_packed=torch.ones((3,), **i64),
            loss_scale_buf=torch.ones((), **f32),
        )
        self._buffers[key] = buf
        return buf

    def stage_microbatch(
        self,
        raw_batch: Any,
        spec: BucketSpec,
        pet_counts_packed: torch.Tensor,
        loss_scale: float,
        *,
        host_rev_packed: torch.Tensor | None = None,
        layouts: tuple[Any, Any] = (None, None),
    ) -> StaticMicrobatchBuffers | None:
        """Pad a real CPU microbatch into static bucket buffers (non-blocking DMA).

        Guarantees:
          - Real nodes [0 : N_real) and real edges [0 : E_real) hold exact real values.
          - Dummy nodes [N_real : N_b) belong to dummy graphs [g_real : B_g) with
            >= 1 node per dummy graph, identity cell (det=1), atomic_numbers=1,
            and NaN targets (exact zero error & zero gradient in valid_labels.loss).
          - Dummy edges [E_real : E_b) are isolated self-loops on dummy nodes with
            unit_shifts=(7.0, 0.0, 0.0) -> ||vec||=7.0 > 6.0 -> exact cutoff=0.0
            and smooth finite gradients, reverse_valid=False.
        """
        atom_feat_dim = int(raw_batch.node_features["atomic_numbers_embedding"].shape[-1])
        buf = self._allocate_buffers(spec, atom_feat_dim=atom_feat_dim)
        nb, eb, bg = spec.n_nodes, spec.n_edges, spec.n_graphs
        n_real = int(raw_batch.positions.shape[0])
        e_real = int(raw_batch.senders.shape[0])
        g_real = int(raw_batch.n_node.shape[0])

        # P0-6/RE3-P1-4: validate raw metadata dtypes & shapes before np.int64 coercion/broadcast
        if (
            raw_batch.senders.ndim != 1
            or raw_batch.receivers.ndim != 1
            or raw_batch.senders.shape[0] != e_real
            or raw_batch.receivers.shape[0] != e_real
            or raw_batch.senders.dtype not in (torch.int64, torch.int32)
            or raw_batch.receivers.dtype not in (torch.int64, torch.int32)
        ):
            raise ValueError("cuda_graph_runner: invalid senders/receivers dtype or shape")
        if (
            raw_batch.n_node.ndim != 1
            or raw_batch.n_edge.ndim != 1
            or raw_batch.n_node.shape[0] != g_real
            or raw_batch.n_edge.shape[0] != g_real
            or raw_batch.n_node.dtype not in (torch.int64, torch.int32)
            or raw_batch.n_edge.dtype not in (torch.int64, torch.int32)
        ):
            raise ValueError("cuda_graph_runner: invalid n_node/n_edge dtype or shape")
        n_node_raw = raw_batch.n_node.detach().cpu().tolist()
        nn_real_sum = 0
        for v in n_node_raw:
            iv = int(v)
            if iv < 0 or iv > n_real:
                raise ValueError(f"cuda_graph_runner: invalid n_node count {iv} (expected in [0, {n_real}])")
            nn_real_sum += iv
            if nn_real_sum > n_real:
                raise ValueError(f"cuda_graph_runner: n_node sum overflow > {n_real}")
        if nn_real_sum != n_real:
            raise ValueError(f"cuda_graph_runner: invalid n_node sum={nn_real_sum}, expected={n_real}")

        n_edge_raw = raw_batch.n_edge.detach().cpu().tolist()
        ne_real_sum = 0
        for v in n_edge_raw:
            iv = int(v)
            if iv < 0 or iv > e_real:
                raise ValueError(f"cuda_graph_runner: invalid n_edge count {iv} (expected in [0, {e_real}])")
            ne_real_sum += iv
            if ne_real_sum > e_real:
                raise ValueError(f"cuda_graph_runner: n_edge sum overflow > {e_real}")
        if ne_real_sum != e_real:
            raise ValueError(f"cuda_graph_runner: invalid n_edge sum={ne_real_sum}, expected={e_real}")

        senders_np = raw_batch.senders.detach().cpu().numpy()
        receivers_np = raw_batch.receivers.detach().cpu().numpy()
        unit_shifts_np = raw_batch.edge_features["unit_shifts"].detach().cpu().numpy()
        buf.reverse_verified = False
        rev_real = _compute_host_reverse_packed(
            raw_batch,
            n_real,
            host_rev_packed,
            senders_np=senders_np,
            receivers_np=receivers_np,
            unit_shifts_np=unit_shifts_np,
        )
        if rev_real is None:
            return None

        s_lay, d_lay = layouts
        s_pre = (
            s_lay.csr_edges.detach().cpu().numpy()
            if (s_lay is not None and getattr(s_lay, "csr_edges", None) is not None)
            else None
        )
        d_pre = (
            d_lay.csr_edges.detach().cpu().numpy()
            if (d_lay is not None and getattr(d_lay, "csr_edges", None) is not None)
            else None
        )
        try:
            s_pad, r_pad, s_pack, d_pack = build_padded_csr_and_dummy_edges(
                senders_np, receivers_np, n_real, spec,
                s_csr_edges_real=s_pre, d_csr_edges_real=d_pre,
            )
        except (ValueError, RuntimeError, AssertionError):
            return None

        # Track padding statistics
        self._e_pad_sum += (eb - e_real) / max(1, e_real)
        self._n_pad_sum += (nb - n_real) / max(1, n_real)
        self._pad_samples += 1

        # Node buffers
        buf.positions.zero_()
        buf.positions[:n_real].copy_(raw_batch.positions, non_blocking=True)
        buf.atomic_numbers_onehot.zero_()
        buf.atomic_numbers_onehot[:n_real].copy_(
            raw_batch.node_features["atomic_numbers_embedding"], non_blocking=True
        )
        buf.atomic_numbers.fill_(1)
        buf.atomic_numbers[:n_real].copy_(raw_batch.atomic_numbers, non_blocking=True)
        buf.force_targets.fill_(float("nan"))
        buf.force_targets[:n_real].copy_(raw_batch.node_targets["forces"], non_blocking=True)
        buf.node_mask.zero_()
        buf.node_mask[:n_real].fill_(1.0)

        # Edge buffers
        buf.senders.copy_(torch.from_numpy(s_pad), non_blocking=True)
        buf.receivers.copy_(torch.from_numpy(r_pad), non_blocking=True)
        buf.unit_shifts.zero_()
        if e_real > 0:
            buf.unit_shifts[:e_real].copy_(raw_batch.edge_features["unit_shifts"], non_blocking=True)
        if e_real < eb:
            # Unique dummy shifts with ||vec|| >= 7.0 > 6.0 on identity cell -> exact cutoff=0.0
            buf.unit_shifts[e_real:].copy_(_unique_dummy_unit_shifts(eb - e_real), non_blocking=True)
        buf.edge_mask.zero_()
        buf.edge_mask[:e_real].fill_(1.0)

        rev_idx_host = np.zeros(eb, dtype=np.int64)
        rev_valid_host = np.zeros(eb, dtype=np.bool_)
        if e_real > 0:
            valid_mask = rev_real >= 0
            rev_valid_host[:e_real] = valid_mask
            rev_idx_host[:e_real] = np.where(valid_mask, rev_real, 0)
        buf.reverse_idx.copy_(torch.from_numpy(rev_idx_host), non_blocking=True)
        buf.reverse_valid.copy_(torch.from_numpy(rev_valid_host), non_blocking=True)
        buf.host_missing_reverse = int(eb - np.count_nonzero(rev_valid_host))
        buf.reverse_verified = True

        # Graph buffers: ensure every dummy graph slot [g_real .. bg - 1] has >= 1 node
        n_dummy_graphs = bg - g_real
        dummy_n = nb - n_real
        assert dummy_n >= n_dummy_graphs >= 1
        n_node_host = np.zeros(bg, dtype=np.int64)
        n_node_host[:g_real] = n_node_raw
        if n_dummy_graphs > 1:
            n_node_host[g_real : bg - 1] = 1
        n_node_host[bg - 1] = dummy_n - (n_dummy_graphs - 1)

        n_edge_host = np.zeros(bg, dtype=np.int64)
        n_edge_host[:g_real] = n_edge_raw
        n_edge_host[bg - 1] = eb - e_real
        if sum(int(x) for x in n_node_host.tolist()) != nb or any(int(x) < 0 for x in n_node_host.tolist()):
            raise ValueError(f"cuda_graph_runner: invalid padded n_node counts (expected sum={nb})")
        if sum(int(x) for x in n_edge_host.tolist()) != eb or any(int(x) < 0 for x in n_edge_host.tolist()):
            raise ValueError(f"cuda_graph_runner: invalid padded n_edge counts (expected sum={eb})")
        buf.n_node.copy_(torch.from_numpy(n_node_host), non_blocking=True)
        buf.n_edge.copy_(torch.from_numpy(n_edge_host), non_blocking=True)

        eye = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).expand(bg, -1, -1)
        buf.cell.copy_(eye)
        cell_raw = raw_batch.system_features["cell"]
        buf.cell[:g_real].copy_(cell_raw, non_blocking=True)
        # Match sync_elim._batches_proven_all_pbc_cpu exact torque predicate (nonzero cell per graph).
        buf.has_nonzero_cell = (
            not bool(torch.any(torch.all(cell_raw.detach().cpu() == 0.0, dim=(1, 2))).item())
            if cell_raw.numel() > 0
            else True
        )
        buf.pbc.fill_(True)
        if "pbc" in raw_batch.system_features and raw_batch.system_features["pbc"] is not None:
            pbc_raw = raw_batch.system_features["pbc"]
            buf.pbc[:g_real].copy_(pbc_raw, non_blocking=True)
            buf.all_pbc = bool(pbc_raw.detach().cpu().all().item()) if pbc_raw.numel() > 0 else True
        else:
            buf.all_pbc = True
        buf.energy_targets.fill_(float("nan"))
        buf.energy_targets[:g_real, 0].copy_(
            raw_batch.system_targets["energy"].reshape(-1), non_blocking=True
        )
        buf.stress_targets.fill_(float("nan"))
        buf.stress_targets[:g_real].copy_(raw_batch.system_targets["stress"], non_blocking=True)
        buf.graph_mask.zero_()
        buf.graph_mask[:g_real].fill_(1.0)

        # CSR tables (non-blocking DMA from contiguous int32 host arrays)
        buf.s_row_ptr.copy_(torch.from_numpy(s_pack.row_ptr), non_blocking=True)
        buf.s_csr_edges.copy_(torch.from_numpy(s_pack.csr_edges), non_blocking=True)
        buf.s_center_order.copy_(torch.from_numpy(s_pack.center_order), non_blocking=True)
        buf.s_quad_ptr.copy_(torch.from_numpy(s_pack.quad_ptr), non_blocking=True)
        buf.d_row_ptr.copy_(torch.from_numpy(d_pack.row_ptr), non_blocking=True)
        buf.d_csr_edges.copy_(torch.from_numpy(d_pack.csr_edges), non_blocking=True)
        buf.d_center_order.copy_(torch.from_numpy(d_pack.center_order), non_blocking=True)
        buf.d_quad_ptr.copy_(torch.from_numpy(d_pack.quad_ptr), non_blocking=True)

        buf.pet_counts_packed.copy_(pet_counts_packed.to(dtype=torch.int64), non_blocking=True)
        buf.loss_scale_buf.fill_(float(loss_scale))
        from kernels.c_sm120_csr_scatter.csr_scatter_ops import stamp_csr_validated
        stamp_csr_validated(buf.n_node, buf.n_edge, buf.receivers, buf.senders, nb, eb, bg)
        return buf

    def capture_or_replay(
        self,
        *,
        spec: BucketSpec,
        sync_mode: bool,
        buffers: StaticMicrobatchBuffers,
        run_microbatch_fn: Callable[[StaticMicrobatchBuffers], tuple[torch.Tensor, dict[str, Any]]],
        model: torch.nn.Module,
        distributed_enabled: bool,
    ) -> tuple[bool, torch.Tensor | None, dict[str, Any]]:
        """Replay captured graph for (spec, sync_mode), or capture if permitted.

        Returns (used_graph, loss_tensor, log_outputs).
        In distributed mode with sync_mode=True, dynamic capture mid-step is
        FORBIDDEN (must use synchronized pre-capture) to guarantee zero NCCL
        deadlocks; uncaptured buckets return (False, None, {}) for eager fallback.
        """
        # P0-8: Under multi-rank DDP, never capture/replay NCCL-collective sync_mode=True
        # graphs (avoids DDP AccumulateGrad stream-mismatch cudaErrorStreamCaptureInvalidated
        # and NCCL cross-rank collective key divergence); run mb1 eager DDP directly into the
        # same persistent p.grad buffers while capturing all no_sync microbatches!
        if distributed_enabled and sync_mode:
            self._counts["fallbacks_ddp_sync_eager"] += 1
            return False, None, {}

        if self._defer_capture_until_zero_grad:
            self._counts["fallbacks_storage_mismatch"] += 1
            return False, None, {}

        pol_digest = _current_policy_digest()
        all_pbc = bool(getattr(buffers, "all_pbc", True))
        has_nz_cell = bool(getattr(buffers, "has_nonzero_cell", True))
        full_key = (*spec.key, sync_mode, all_pbc, has_nz_cell, pol_digest)
        if self._entries and not self.verify_captured_storage(model):
            # P0-9: Never zero/rebuild persistent grads mid-accumulation! Stay eager for the
            # rest of this step and defer rebuild/re-capture until the next optimizer.zero_grad().
            self._grad_params_cache = None
            self._defer_capture_until_zero_grad = True
            self._counts["fallbacks_storage_mismatch"] += 1
            return False, None, {}
        entry = self._entries.get(full_key)
        if entry is not None:
            entry.graph.replay()
            self._counts["hits"] += 1
            return True, entry.loss_out, entry.log_outputs

        if full_key in self._failed_keys or self._pool_poisoned:
            self._counts["fallbacks_error"] += 1
            return False, None, {}

        if len(self._entries) >= self.cfg.max_buckets:
            self._counts["fallbacks_max_buckets"] += 1
            return False, None, {}

        if not self._has_vram_headroom():
            self._counts["fallbacks_vram"] += 1
            return False, None, {}

        ok = self._capture_entry(
            spec=spec,
            sync_mode=sync_mode,
            buffers=buffers,
            run_microbatch_fn=run_microbatch_fn,
            model=model,
            policy_digest=pol_digest,
        )
        if not ok:
            self._failed_keys.add(full_key)
            self._counts["fallbacks_error"] += 1
            return False, None, {}

        entry = self._entries[full_key]
        # Replay once for the real staged microbatch (capture ran on saved/restored grads).
        entry.graph.replay()
        self._counts["misses_captured"] += 1
        return True, entry.loss_out, entry.log_outputs

    def _capture_entry(
        self,
        *,
        spec: BucketSpec,
        sync_mode: bool,
        buffers: StaticMicrobatchBuffers,
        run_microbatch_fn: Callable[[StaticMicrobatchBuffers], tuple[torch.Tensor, dict[str, Any]]],
        model: torch.nn.Module,
        policy_digest: Any = None,
    ) -> bool:
        """Warmup & capture one (spec, sync_mode) microbatch graph safely.

        Preserves existing p.grad values by snapshotting and restoring around
        warmup/capture so the caller's training step sees exact gradients.
        """
        assert self._capture_stream is not None
        if self._pool_poisoned:
            return False
        t0 = time.perf_counter()
        all_trainable: list[torch.nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
        params: list[torch.nn.Parameter] = []
        saved_grads: list[torch.Tensor | None] = []
        saved_buffers: list[tuple[torch.Tensor, torch.Tensor]] = []
        prev_sync = getattr(model, "require_backward_grad_sync", None)
        capture_ok = False
        try:
            # P0-1: Snapshot EVERY trainable parameter (even if p.grad is currently None) so partial
            # load_state_dict(assign=True) or clear-only weight.grad=None never leaks warm-up grads!
            saved_grads = [None if p.grad is None else p.grad.detach().clone() for p in all_trainable]
            saved_buffers = [(b, b.detach().clone()) for b in model.buffers()]
            if self._grad_params_cache is None:
                # P0-9: Populate cache WITHOUT zeroing any existing non-zero p.grad before snapshot!
                active = [p for p in all_trainable if p.grad is not None]
                self._grad_params_cache = active if active else list(all_trainable)
            params = list(self._grad_params_cache or [])
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            if prev_sync is not None:
                model.require_backward_grad_sync = bool(sync_mode)
            torch.cuda.synchronize(self.device)
            self._capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            cg_tok = _ACTIVE_CG_CTX.set(buffers)
            try:
                with torch.cuda.stream(self._capture_stream):
                    # Warmup populates cuBLASLt plans, CUmodule cubins, and allocator blocks;
                    # once the first bucket has warmed global handles, subsequent buckets need <= 1 iter.
                    n_warm = self.cfg.warmup_iters if not self._entries else min(self.cfg.warmup_iters, 1)
                    for _ in range(n_warm):
                        buffers._log_cutoff_cache = None
                        loss_w, _logs_w = run_microbatch_fn(buffers)
                        loss_w.backward()
                    torch.cuda.current_stream(self.device).synchronize()

                    # Include any trainable parameter newly activated by warm-up in _grad_params_cache
                    # and zero ALL trainable grads before capture (not inside capture so grad_accum works!).
                    seen_ids = {id(p) for p in params}
                    for p in all_trainable:
                        if p.grad is not None and id(p) not in seen_ids:
                            params.append(p)
                            seen_ids.add(id(p))
                    self._grad_params_cache = list(params)
                    live_grads = [p.grad for p in all_trainable if p.grad is not None]
                    if live_grads:
                        torch._foreach_zero_(live_grads)

                    buffers._log_cutoff_cache = None
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._pool, stream=self._capture_stream):
                        loss_cap, logs_cap = run_microbatch_fn(buffers)
                        loss_cap.backward()
            finally:
                _ACTIVE_CG_CTX.reset(cg_tok)

            torch.cuda.current_stream(self.device).wait_stream(self._capture_stream)
            loss_out_cap = loss_cap.detach()
            log_outputs_cap = {
                k: (v.detach() if isinstance(v, torch.Tensor) else v)
                for k, v in logs_cap.items()
            }
            if not self._entries:
                self._record_captured_storage(model)
            all_pbc = bool(getattr(buffers, "all_pbc", True))
            has_nz_cell = bool(getattr(buffers, "has_nonzero_cell", True))
            entry_key = (*spec.key, sync_mode, all_pbc, has_nz_cell, _current_policy_digest() if policy_digest is None else policy_digest)
            self._entries[entry_key] = CapturedEntry(
                spec=spec,
                sync_mode=sync_mode,
                graph=g,
                buffers=buffers,
                capture_ms=(time.perf_counter() - t0) * 1000.0,
                loss_out=loss_out_cap,
                log_outputs=log_outputs_cap,
            )
            capture_ok = True
            return True
        except Exception as exc:
            rank = os.environ.get("RANK", "0")
            msg = str(exc)
            # P0-8: If capture failed mid-graph (e.g. cudaErrorStreamCaptureInvalidated or
            # beginAllocateToPool), mark the pool poisoned so we NEVER loop into OOM or
            # reuse a stuck mempool_id!
            if (
                "beginAllocateToPool" in msg
                or "StreamCapture" in msg
                or "stream capture" in msg.lower()
                or "out of memory" in msg.lower()
            ):
                self._pool_poisoned = True
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
            print(
                f"E113_CUDA_GRAPH_CAPTURE_FALLBACK rank={rank} spec={spec.key} "
                f"sync={sync_mode} pool_poisoned={self._pool_poisoned} err={type(exc).__name__}: {exc}",
                flush=True,
            )
            return False
        finally:
            if prev_sync is not None:
                model.require_backward_grad_sync = prev_sync
            # Restore exact pre-capture model buffers (e.g., running normalizers) in-place
            # so warmup/capture passes never pollute running statistics or diverge across ranks!
            for b, b_old in saved_buffers:
                b.copy_(b_old)
            # Restore exact pre-capture gradients across ALL trainable params so warm-up never leaks.
            captured_ids = {id(p) for p in params} if capture_ok else set()
            for p, sg in zip(all_trainable, saved_grads):
                if sg is not None and p.grad is not None:
                    p.grad.copy_(sg)
                elif sg is not None:
                    p.grad = sg
                elif p.grad is not None:
                    if id(p) in captured_ids:
                        p.grad.zero_()
                    else:
                        p.grad = None
            if not capture_ok:
                self._grad_params_cache = None

    def precapture_ddp_bucket_table(
        self,
        specs: list[BucketSpec],
        run_microbatch_fn: Callable[[StaticMicrobatchBuffers], tuple[torch.Tensor, dict[str, Any]]],
        model: torch.nn.Module,
        *,
        include_sync: bool = False,
    ) -> int:
        """Synchronously pre-capture canonical bucket graphs across ALL DDP ranks.

        P0-8 hardening:
          - Reduces readiness, VRAM headroom, and pool health via all_reduce(MIN) BEFORE
            every dist.barrier() so ranks NEVER diverge or deadlock.
          - Under multi-rank DDP, defaults to capturing sync_mode=False (no_sync) ONLY;
            synchronized DDP microbatches run eager DDP cleanly into persistent p.grad,
            eliminating NCCL collective capture stream-mismatch crashes & rank-key divergence.
          - Aborts the pre-capture loop immediately on any pool-poisoning / fatal error
            so a failed capture NEVER loops to OOM.
        """
        if self._ddp_precaptured:
            return len(self._entries)
        modes = (False, True) if include_sync else (False,)
        need_slots = len(modes)
        captured = 0
        for spec in specs:
            local_ready = (
                (not self._pool_poisoned)
                and (len(self._entries) + need_slots <= self.cfg.max_buckets)
                and self._has_vram_headroom()
            )
            if dist.is_initialized():
                ready_t = torch.tensor(1 if local_ready else 0, dtype=torch.int32, device=self.device)
                dist.all_reduce(ready_t, op=dist.ReduceOp.MIN)
                if int(ready_t.item()) == 0:
                    break
            elif not local_ready:
                break

            buf = None
            alloc_ok = True
            try:
                buf = self._allocate_buffers(spec)
                initialize_synthetic_valid_buffers(buf)
            except Exception:
                alloc_ok = False
            if dist.is_initialized():
                alloc_t = torch.tensor(1 if alloc_ok else 0, dtype=torch.int32, device=self.device)
                dist.all_reduce(alloc_t, op=dist.ReduceOp.MIN)
                if int(alloc_t.item()) == 0:
                    break
            elif not alloc_ok:
                break
            assert buf is not None

            abort_loop = False
            for sync_mode in modes:
                if dist.is_initialized():
                    dist.barrier()
                pol_digest = _current_policy_digest()
                pre_key = (
                    *spec.key,
                    sync_mode,
                    bool(getattr(buf, "all_pbc", True)),
                    bool(getattr(buf, "has_nonzero_cell", True)),
                    pol_digest,
                )
                ok = self._capture_entry(
                    spec=spec,
                    sync_mode=sync_mode,
                    buffers=buf,
                    run_microbatch_fn=run_microbatch_fn,
                    model=model,
                    policy_digest=pol_digest,
                )
                healthy = ok and (not self._pool_poisoned)
                if dist.is_initialized():
                    flag = torch.tensor(
                        [1 if ok else 0, 1 if (not self._pool_poisoned) else 0],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                    all_ok = int(flag[0].item()) == 1
                    all_healthy = int(flag[1].item()) == 1
                    if not all_ok:
                        self._entries.pop(pre_key, None)
                        self._failed_keys.add(pre_key)
                    if not all_healthy:
                        self._pool_poisoned = True
                        abort_loop = True
                        break
                    if all_ok:
                        captured += 1
                else:
                    if not healthy:
                        self._entries.pop(pre_key, None)
                        self._failed_keys.add(pre_key)
                        if self._pool_poisoned:
                            abort_loop = True
                            break
                    elif ok:
                        captured += 1
            if abort_loop:
                break
        self._ddp_precaptured = True
        return captured

    def report_line(self) -> str:
        avg_e = (100.0 * self._e_pad_sum / self._pad_samples) if self._pad_samples else 0.0
        avg_n = (100.0 * self._n_pad_sum / self._pad_samples) if self._pad_samples else 0.0
        fields = " ".join(
            f"{k}={self._counts[k]}"
            for k in (
                "hits",
                "misses_captured",
                "fallbacks_shape",
                "fallbacks_vram",
                "fallbacks_ddp_uncaptured",
                "fallbacks_ddp_sync_eager",
                "fallbacks_max_buckets",
                "fallbacks_error",
                "fallbacks_ineligible",
            )
        )
        return (
            f"E113_CUDA_GRAPH rank={os.environ.get('RANK', '0')} "
            f"buckets_active={len(self._entries)} {fields} "
            f"avg_e_pad_pct={avg_e:.2f} avg_n_pad_pct={avg_n:.2f}"
        )


def default_omat24_precapture_specs(cfg: CUDAGraphConfig, n_graphs_static: int = 33) -> list[BucketSpec]:
    """Canonical compact OMat24 (32-struct microbatch) bucket table for DDP pre-capture.

    Covers ~95%+ of OMat24 microbatches (N in [448..896], E in [17k..34k]) using
    just 10 (N_b, E_b) pairs (20 graph slots = 10 mb0 + 10 mb1) sharing ONE VRAM pool.
    """
    base_pairs = [
        (512, 18432),
        (512, 20480),
        (640, 20480),
        (640, 22528),
        (640, 24576),
        (768, 26624),
        (768, 28672),
        (768, 30720),
        (896, 32768),
        (896, 36864),
    ]
    specs: list[BucketSpec] = []
    seen_pairs: set[tuple[int, int]] = set()
    n_step = max(1, int(cfg.n_step))
    e_step = max(1, int(cfg.e_step))
    for raw_nb, raw_eb in base_pairs:
        nb = int(((raw_nb + n_step - 1) // n_step) * n_step)
        eb = int(((raw_eb + e_step - 1) // e_step) * e_step)
        if nb <= cfg.n_max and eb <= cfg.e_max and (nb, eb) not in seen_pairs:
            seen_pairs.add((nb, eb))
            specs.append(
                BucketSpec(
                    n_nodes=nb,
                    n_edges=eb,
                    b_gt64=int(np.ceil(nb * 0.25)),
                    b_gt32=int(np.ceil(nb * 0.85)),
                    quad_total=int(64 * eb),
                    n_graphs=n_graphs_static,
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Runtime Capture Guards (active ONLY while _ACTIVE_CG_CTX is set!)
# ---------------------------------------------------------------------------
def _install_runtime_capture_guards(cfg: CUDAGraphConfig) -> None:
    """Install static CSR / reverse-edge / single-stream / c_geo capture guards.

    Every guard checks `_ACTIVE_CG_CTX.get()` first and delegates immediately to
    the original implementation on all eager, validation, or fallback steps.
    """
    global _RUNTIME_GUARDS_INSTALLED
    if _RUNTIME_GUARDS_INSTALLED:
        return

    from orb_models.forcefield import local_recipe_processor as lrp_mod
    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor, PointwiseFFN
    from .csr_runtime import CSRMeta

    # 1. Static CSRMeta override on LocalRecipeProcessor._metadata
    orig_metadata = LocalRecipeProcessor._metadata

    @wraps(orig_metadata)
    def cg_metadata(self, endpoint, n, weights):
        buf = _ACTIVE_CG_CTX.get()
        if buf is None or (endpoint is not buf.senders and endpoint is not buf.receivers):
            return orig_metadata(self, endpoint, n, weights)
        spec = buf.spec
        e = spec.n_edges
        cached = buf._log_cutoff_cache
        if cached is not None and cached[0] == id(weights) and cached[1] == weights._version:
            log_cutoff = cached[2]
        else:
            eps = float(self.macros[0][0].attention.epsilon)
            log_cutoff = torch.log(torch.clamp(weights.narrow(0, n, e), min=eps))
            buf._log_cutoff_cache = (id(weights), weights._version, log_cutoff)
        is_s = endpoint is buf.senders
        return CSRMeta(
            row_ptr=buf.s_row_ptr if is_s else buf.d_row_ptr,
            csr_edges=buf.s_csr_edges if is_s else buf.d_csr_edges,
            center_order=buf.s_center_order if is_s else buf.d_center_order,
            quad_ptr=buf.s_quad_ptr if is_s else buf.d_quad_ptr,
            gt64_quad_ptr=buf.s_gt64_quad_ptr if is_s else buf.d_gt64_quad_ptr,
            log_cutoff=log_cutoff,
            n_nodes=spec.n_nodes,
            n_edges=spec.n_edges,
            n_gt64=spec.b_gt64,
            n_gt32=spec.b_gt32,
            max_len=128,
            max_len_gt64=128 if spec.b_gt64 > 0 else 0,
            quad_total=spec.quad_total,
            gt64_quad_total=0,
            n_gt128=0,
        )

    LocalRecipeProcessor._metadata = cg_metadata
    _UNWIND_HOOKS.append(lambda: setattr(LocalRecipeProcessor, "_metadata", orig_metadata))

    # 2. Sync-free reverse_edges & LocalRecipeProcessor integer-site helpers
    orig_reverse_edges = lrp_mod.reverse_edges
    # Locate integration.py's `_reverse_layout_is_verified` ContextVar (`current`) so
    # static CG reverse buffers preserve `verified=True` and keep the fused
    # `c_reverse_prepare_w256` / `c_reverse_transpose_w256` CUDA kernels active!
    _rev_verified_ctx_var = None
    _fn_walk = orig_reverse_edges
    while _fn_walk is not None:
        _code = getattr(_fn_walk, "__code__", None)
        _clos = getattr(_fn_walk, "__closure__", None) or ()
        if _code is not None:
            for _nm, _cl in zip(_code.co_freevars, _clos):
                if _nm == "current" and isinstance(_cl.cell_contents, ContextVar):
                    _rev_verified_ctx_var = _cl.cell_contents
                    break
        if _rev_verified_ctx_var is not None:
            break
        _fn_walk = getattr(_fn_walk, "__wrapped__", None)

    @wraps(orig_reverse_edges)
    def cg_reverse_edges(senders, receivers, unit_shifts):
        buf = _ACTIVE_CG_CTX.get()
        if (
            buf is not None
            and buf.reverse_verified
            and senders is buf.senders
            and receivers is buf.receivers
            and unit_shifts is buf.unit_shifts
        ):
            if _rev_verified_ctx_var is not None:
                snapshot = _rev_verified_ctx_var.get()
                if snapshot is not None:
                    snapshot[:] = [
                        buf.reverse_idx,
                        buf.reverse_idx._version,
                        buf.reverse_valid,
                        buf.reverse_valid._version,
                        None,
                    ]
            return buf.reverse_idx, buf.reverse_valid
        return orig_reverse_edges(senders, receivers, unit_shifts)

    lrp_mod.reverse_edges = cg_reverse_edges
    _UNWIND_HOOKS.append(lambda: setattr(lrp_mod, "reverse_edges", orig_reverse_edges))

    raw_lrp_fwd = inspect.unwrap(LocalRecipeProcessor.forward)
    lrp_globals = raw_lrp_fwd.__globals__
    if "_e113_host_node_sum" in lrp_globals:
        orig_node_sum = lrp_globals["_e113_host_node_sum"]

        def cg_node_sum(proc, n_node):
            buf = _ACTIVE_CG_CTX.get()
            if buf is not None and n_node is buf.n_node:
                return buf.spec.n_nodes
            return orig_node_sum(proc, n_node)

        lrp_globals["_e113_host_node_sum"] = cg_node_sum

    if "_e113_host_missing_reverse" in lrp_globals:
        orig_missing_rev = lrp_globals["_e113_host_missing_reverse"]

        def cg_missing_rev(proc, valid):
            buf = _ACTIVE_CG_CTX.get()
            if buf is not None and valid is buf.reverse_valid:
                return buf.host_missing_reverse
            return orig_missing_rev(proc, valid)

        lrp_globals["_e113_host_missing_reverse"] = cg_missing_rev

    # 3. Single-stream PointwiseFFN during capture (preserving live mixprec edge_override!)
    if cfg.disable_parallel_pointwise:
        orig_pw_fwd = PointwiseFFN.forward
        pw_cells: dict[str, Any] = {}
        fn = orig_pw_fwd
        while fn is not None:
            freevars = getattr(getattr(fn, "__code__", None), "co_freevars", ())
            for name, cell in zip(freevars, getattr(fn, "__closure__", None) or ()):
                if name in ("edge_override", "node_override", "node_ffn", "edge_ffn", "_unit_node_ffn", "_unit_edge_ffn"):
                    pw_cells.setdefault(name, cell)
            fn = getattr(fn, "__wrapped__", None)

        if "edge_override" in pw_cells and "node_ffn" in pw_cells and "edge_ffn" in pw_cells:
            @wraps(orig_pw_fwd)
            def cg_pointwise_fwd(self, nodes, edges):
                if _ACTIVE_CG_CTX.get() is None:
                    return orig_pw_fwd(self, nodes, edges)
                if (
                    not self.training
                    or not nodes.is_cuda
                    or edges.device != nodes.device
                    or nodes.dtype != torch.float32
                    or edges.dtype != torch.float32
                    or not torch.is_grad_enabled()
                    or torch.is_autocast_enabled("cuda")
                ):
                    return orig_pw_fwd(self, nodes, edges)
                unit_node = not isinstance(self.node_scale, torch.nn.Parameter) and not self.node_scale.requires_grad
                unit_edge = not isinstance(self.edge_scale, torch.nn.Parameter) and not self.edge_scale.requires_grad
                n_fn = pw_cells["_unit_node_ffn"].cell_contents if (unit_node and "_unit_node_ffn" in pw_cells) else pw_cells["node_ffn"].cell_contents
                e_fn = pw_cells["_unit_edge_ffn"].cell_contents if (unit_edge and "_unit_edge_ffn" in pw_cells) else pw_cells["edge_ffn"].cell_contents
                node_ov = pw_cells["node_override"].cell_contents if "node_override" in pw_cells else None
                edge_ov = pw_cells["edge_override"].cell_contents
                node_result = (
                    n_fn(self, nodes)
                    if (node_ov is None or not unit_node)
                    else node_ov(n_fn, self, nodes)
                )
                edge_result = (
                    e_fn(self, edges)
                    if (edge_ov is None or not unit_edge)
                    else edge_ov(e_fn, self, edges)
                )
                return node_result, edge_result

            PointwiseFFN.forward = cg_pointwise_fwd
            _UNWIND_HOOKS.append(lambda: setattr(PointwiseFFN, "forward", orig_pw_fwd))

    _RUNTIME_GUARDS_INSTALLED = True


# ---------------------------------------------------------------------------
# Transparent Trainer Integration (works in BOTH run_train.py & fork_policy.py)
# ---------------------------------------------------------------------------
def _extract_batch_sidecars(batches: Any) -> dict[int, tuple[Any, tuple[Any, Any], torch.Tensor | None]]:
    """Extract (raw_atom_graph, (s_layout, d_layout), host_rev_packed) before outer unwrappers strip them."""
    seq = batches if isinstance(batches, (list, tuple)) else [batches]
    out: dict[int, tuple[Any, tuple[Any, Any], torch.Tensor | None]] = {}
    for item in seq:
        host_rev = None
        layouts = (None, None)
        cur = item
        for _ in range(4):
            if hasattr(cur, "packed") and hasattr(cur, "batch"):
                host_rev = cur.packed
                cur = cur.batch
            elif hasattr(cur, "layouts") and hasattr(cur, "graph"):
                layouts = cur.layouts
                cur = cur.graph
            else:
                break
        out[id(cur)] = (cur, layouts, host_rev)
    return out


def _select_bucket_for_raw_batch(
    raw_batch: Any,
    layouts: tuple[Any, Any],
    cfg: CUDAGraphConfig,
    n_graphs_static: int,
) -> BucketSpec | None:
    """Select static BucketSpec on CPU by recomputing true degrees from current endpoints (P0-6)."""
    n_real = int(raw_batch.positions.shape[0])
    e_real = int(raw_batch.senders.shape[0])
    g_real = int(raw_batch.n_node.shape[0])
    senders_np = raw_batch.senders.detach().cpu().numpy()
    receivers_np = raw_batch.receivers.detach().cpu().numpy()
    if senders_np.ndim != 1 or receivers_np.ndim != 1 or senders_np.size != e_real or receivers_np.size != e_real:
        return None
    if e_real > 0:
        if n_real <= 0:
            return None
        if int(senders_np.min()) < 0 or int(senders_np.max()) >= n_real:
            return None
        if int(receivers_np.min()) < 0 or int(receivers_np.max()) >= n_real:
            return None
    s_len = np.bincount(senders_np, minlength=n_real).astype(np.int64) + 1
    d_len = np.bincount(receivers_np, minlength=n_real).astype(np.int64) + 1
    return select_bucket(
        n_real=n_real,
        e_real=e_real,
        n_graphs_real=g_real,
        s_gt128=int(np.count_nonzero(s_len > 128)),
        s_gt64=int(np.count_nonzero(s_len > 64)),
        s_gt32=int(np.count_nonzero(s_len > 32)),
        s_quad=int((s_len * s_len).sum()),
        d_gt128=int(np.count_nonzero(d_len > 128)),
        d_gt64=int(np.count_nonzero(d_len > 64)),
        d_gt32=int(np.count_nonzero(d_len > 32)),
        d_quad=int((d_len * d_len).sum()),
        e_step=cfg.e_step,
        n_step=cfg.n_step,
        e_max=cfg.e_max,
        n_max=cfg.n_max,
        n_graphs_static=n_graphs_static,
    )


def install_cuda_graph(trainer: Any, cfg: CUDAGraphConfig) -> CStageCUDAGraphRunner | None:
    """Attach Phase-2 bucketed CUDA Graph runner cleanly onto a constructed Trainer.

    Called automatically from mixprec/install.py's Trainer.__init__ hook when
    policy.cuda_graph.enabled is True (zero edits to user/app scripts).
    """
    existing = getattr(trainer, "_e113_cg_runner", None)
    if existing is not None:
        return existing
    if not cfg.enabled:
        return None

    if cfg.sync_elim:
        SE.install_sync_elim(trainer)
    _install_runtime_capture_guards(cfg)

    # P0-3: Unconditionally lock out beta=1 leaf grad popping whenever a CUDA Graph runner is attached!
    from kernels.c_sm120_gemm_wgrad import set_sm120_beta1_grad_accum
    set_sm120_beta1_grad_accum(False, safety_lockout=True)

    device = trainer.distributed.device
    runner = CStageCUDAGraphRunner(cfg, device)
    runner._policy_digest = _current_policy_digest()
    trainer._e113_cg_runner = runner

    # 1. Intercept optimizer.zero_grad during CG-eligible steps to keep persistent p.grad
    orig_zero_grad = trainer.optimizer.zero_grad

    @wraps(orig_zero_grad)
    def cg_zero_grad(*args, **kwargs):
        from . import policy as _P

        cur_cg = getattr(_P.current(), "cuda_graph", None)
        if getattr(runner, "_detached", False) or not runner.cfg.enabled or cur_cg is None or not getattr(cur_cg, "enabled", False):
            return orig_zero_grad(*args, **kwargs)
        st = _CG_STEP_STATE.get()
        # P0-9: Keep persistent p.grad storage intact even across eager fallback / diagnostic steps!
        if (
            (st is not None and st.trainer is trainer)
            or bool(runner._entries)
            or runner._defer_capture_until_zero_grad
        ):
            runner.ensure_persistent_grads(trainer.model)
            return None
        return orig_zero_grad(*args, **kwargs)

    trainer.optimizer.zero_grad = cg_zero_grad

    # 2. Intercept GradScaler.scale(loss) when backward already ran inside CUDAGraph.replay()
    orig_scaler_scale = trainer.scaler.scale

    @wraps(orig_scaler_scale)
    def cg_scaler_scale(outputs):
        st = _CG_STEP_STATE.get()
        if st is not None and st.trainer is trainer and st.last_mb_replayed:
            st.last_mb_replayed = False
            st.replayed_loss = None
            return _NoOpBackwardHandle(outputs)
        return orig_scaler_scale(outputs)

    trainer.scaler.scale = cg_scaler_scale

    # 3. Intercept top-level trainer.model call BEFORE DDP.forward (zero overhead on submodules!).
    # Note: In PyTorch 2.x, nn.Module.__call__ is class-bound to Module._wrapped_call_impl,
    # which dispatches to the instance attribute `self._call_impl(*args, **kwargs)`.
    # Patching `trainer.model._call_impl` intercepts `self.model(batch)` cleanly before DDP!
    orig_model_call = trainer.model._call_impl
    orig_prepare_batch = trainer._prepare_batch
    max_structs = int(trainer.config.get("data", {}).get("max_structures_per_batch", 32))
    n_graphs_static = max_structs + 1
    world_size = int(trainer.distributed.world_size) if trainer.distributed.enabled else 1
    is_multi_rank_ddp = bool(trainer.distributed.enabled and world_size > 1)

    raw_module = getattr(trainer.model, "module", None)

    def _run_static_microbatch(buf: StaticMicrobatchBuffers) -> tuple[torch.Tensor, dict[str, Any]]:
        from orbv3_repro.training.pet_recipe import PET_DENOMINATORS

        static_batch = build_static_atom_graph(buf)
        cg_counts = {
            "structures": buf.pet_counts_packed[0],
            "force_components": buf.pet_counts_packed[1],
            "stress_components": buf.pet_counts_packed[2],
            "world": world_size,
            "valid_labels": True,
            "work": None,
            "packed": buf.pet_counts_packed,
            "all_valid": False,
        }
        tok = PET_DENOMINATORS.set(cg_counts)
        try:
            # P0-8: Under multi-rank DDP, no_sync graphs MUST call raw_module directly so
            # DDP.forward()'s broadcast_buffers NCCL collective is NEVER captured inside a graph!
            if is_multi_rank_ddp and raw_module is not None:
                out = raw_module(static_batch)
            else:
                out = orig_model_call(static_batch)
        finally:
            PET_DENOMINATORS.reset(tok)
        return out.loss * buf.loss_scale_buf, dict(out.log)

    def _maybe_ddp_precapture() -> None:
        if is_multi_rank_ddp and cfg.ddp_precapture and not runner._ddp_precaptured:
            specs = default_omat24_precapture_specs(cfg, n_graphs_static=n_graphs_static)
            runner.precapture_ddp_bucket_table(
                specs, _run_static_microbatch, trainer.model, include_sync=False
            )

    runner._ddp_precapture_hook = _maybe_ddp_precapture

    def _cg_model_call(batch: Any, *args, **kwargs):
        st = _CG_STEP_STATE.get()
        if st is None or st.trainer is not trainer or args or kwargs:
            return orig_model_call(batch, *args, **kwargs)

        # P0-8: Trigger DDP canonical no_sync pre-capture inside orig_step (so
        # unpadded_attention_runtime step scope is active) and BEFORE any per-rank
        # pending_plan branch (100% rank-symmetric on Step 2 mb=0!).
        if is_multi_rank_ddp and cfg.ddp_precapture and not runner._ddp_precaptured:
            _maybe_ddp_precapture()

        sync_mode = (
            bool(getattr(trainer.model, "require_backward_grad_sync", True))
            if is_multi_rank_ddp
            else False
        )

        def _eager_call(gpu_b: Any):
            # P0-8: On multi-rank DDP no_sync microbatches, ALWAYS invoke raw_module directly
            # (never DDP.forward()) so broadcast_buffers NCCL collective count is identical
            # across all ranks whether a rank replays a CUDA Graph or falls back to eager!
            if is_multi_rank_ddp and (not sync_mode) and raw_module is not None:
                return raw_module(gpu_b)
            return orig_model_call(gpu_b)

        if st.pending_plan is None:
            st.mb_index += 1
            return _eager_call(batch)
        plan = st.pending_plan
        st.pending_plan = None
        if batch is not plan.raw_batch:
            return _eager_call(batch)

        # P0-8: On multi-rank synchronized DDP microbatches, run eager DDP directly into
        # persistent p.grad (zero NCCL collective graph divergence or stream-mismatch errors).
        if is_multi_rank_ddp and sync_mode:
            runner._counts["fallbacks_ddp_sync_eager"] += 1
            st.mb_index += 1
            gpu_batch, _ = orig_prepare_batch(plan.raw_batch)
            return orig_model_call(gpu_batch)

        from orb_models.forcefield.base import ModelOutput
        from orbv3_repro.training.pet_recipe import PET_DENOMINATORS

        pet_counts = PET_DENOMINATORS.get()
        if pet_counts is None or not pet_counts.get("valid_labels", False):
            runner._counts["fallbacks_ineligible"] += 1
            st.mb_index += 1
            gpu_batch, _ = orig_prepare_batch(plan.raw_batch)
            return _eager_call(gpu_batch)

        # Wait on async PET denominator all_reduce BEFORE graph capture/replay!
        work = pet_counts.get("work")
        if work is not None:
            work.wait()
            pet_counts["work"] = None

        # Always assemble the 3 real denominator scalars from structures/force/stress
        # (never trust pet_counts["packed"], which nc_async_step_checks overwrites with
        # a 1-element CPU bool sentinel!).
        pet_counts_3 = torch.stack(
            (
                pet_counts["structures"],
                pet_counts["force_components"],
                pet_counts["stress_components"],
            )
        ).to(dtype=torch.int64)

        stage_kw: dict[str, Any] = {"host_rev_packed": plan.host_rev_packed}
        if plan.layouts != (None, None):
            stage_kw["layouts"] = plan.layouts
        buf = runner.stage_microbatch(
            plan.raw_batch,
            plan.spec,
            pet_counts_3,
            1.0,
            **stage_kw,
        )
        if buf is None:
            runner._counts["fallbacks_shape"] += 1
            st.mb_index += 1
            gpu_batch, _ = orig_prepare_batch(plan.raw_batch)
            return _eager_call(gpu_batch)

        used, loss_out, log_out = runner.capture_or_replay(
            spec=plan.spec,
            sync_mode=sync_mode,
            buffers=buf,
            run_microbatch_fn=_run_static_microbatch,
            model=trainer.model,
            distributed_enabled=is_multi_rank_ddp,
        )
        st.mb_index += 1
        if used and loss_out is not None:
            # Clone scalar outputs so back-to-back replays of the same bucket in mb0/mb1
            # never alias if downstream metric accumulation defers host readback.
            loss_cloned = loss_out.clone()
            log_cloned = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in log_out.items()
            }
            st.last_mb_replayed = True
            st.replayed_loss = loss_cloned
            return ModelOutput(loss=loss_cloned, log=log_cloned)

        # Clean eager fallback: transfer real CPU batch to GPU and execute normally.
        gpu_batch, _ = orig_prepare_batch(plan.raw_batch)
        return _eager_call(gpu_batch)

    trainer.model._call_impl = _cg_model_call

    # 4. Intercept trainer._prepare_batch to defer H2D when a bucket matches
    @wraps(orig_prepare_batch)
    def cg_prepare_batch(raw_batch):
        st = _CG_STEP_STATE.get()
        if st is None or st.trainer is not trainer:
            return orig_prepare_batch(raw_batch)
        sidecar = st.sidecars.get(id(raw_batch))
        layouts = sidecar[1] if sidecar is not None else (None, None)
        host_rev = sidecar[2] if sidecar is not None else None
        spec = _select_bucket_for_raw_batch(raw_batch, layouts, cfg, n_graphs_static)
        if spec is None:
            runner._counts["fallbacks_shape"] += 1
            st.pending_plan = None
            return orig_prepare_batch(raw_batch)
        st.pending_plan = _StagedMicrobatchPlan(
            raw_batch=raw_batch,
            spec=spec,
            host_rev_packed=host_rev,
            layouts=layouts,
        )
        # Return CPU raw_batch so _verify_batch_targets and batch_nodes/edges run on CPU
        # with ZERO GPU syncs; actual H2D goes straight into StaticMicrobatchBuffers!
        return raw_batch, 0.0

    trainer._prepare_batch = cg_prepare_batch
    runner._orig_hooks = (orig_zero_grad, orig_scaler_scale, orig_model_call, orig_prepare_batch)

    owner = os.getpid()
    runner_ref = weakref.ref(runner)

    @atexit.register
    def _report_cg():
        r = runner_ref()
        if os.getpid() == owner and r is not None and not getattr(r, "_detached", False):
            print(r.report_line(), flush=True)

    return runner


def detach_cuda_graph_runner(trainer: Any) -> bool:
    """Detach an attached CStageCUDAGraphRunner cleanly on live CG->eager/FP32 switch (P0-2)."""
    runner = getattr(trainer, "_e113_cg_runner", None)
    if runner is None:
        return False
    orig_hooks = getattr(runner, "_orig_hooks", None)
    if orig_hooks is not None:
        orig_zero_grad, orig_scaler_scale, orig_model_call, orig_prepare_batch = orig_hooks
        opt = getattr(trainer, "optimizer", None)
        if opt is not None and hasattr(opt, "zero_grad"):
            opt.zero_grad = orig_zero_grad
        scaler = getattr(trainer, "scaler", None)
        if scaler is not None and hasattr(scaler, "scale"):
            scaler.scale = orig_scaler_scale
        model = getattr(trainer, "model", None)
        if model is not None:
            model._call_impl = orig_model_call
        trainer._prepare_batch = orig_prepare_batch
    runner._entries.clear()
    runner._failed_keys.clear()
    runner._grad_params_cache = None
    runner._captured_param_sigs = None
    runner._captured_grad_refs = None
    runner._defer_capture_until_zero_grad = False
    runner._ddp_precaptured = False
    runner._detached = True
    trainer._e113_cg_runner = None
    return True


def invalidate_cuda_graph_runner(trainer: Any, new_policy: Any) -> None:
    """Invalidate cached CUDA Graph buckets & param cache if live policy digest changed (P0-2, NEW P0-A)."""
    runner = getattr(trainer, "_e113_cg_runner", None)
    if runner is None:
        return
    new_digest = _policy_digest(new_policy)
    if getattr(runner, "_policy_digest", None) != new_digest:
        new_cg = getattr(new_policy, "cuda_graph", None)
        if new_cg is not None:
            runner.cfg = new_cg
        runner._entries.clear()
        runner._failed_keys.clear()
        runner._grad_params_cache = None
        runner._captured_param_sigs = None
        runner._captured_grad_refs = None
        runner._defer_capture_until_zero_grad = True
        runner._ddp_precaptured = False
        runner._policy_digest = new_digest


def wrap_trainer_step_cuda_graph(trainer_cls: type) -> None:
    """Wrap Trainer._train_step once to manage per-step CG sidecars & eligibility."""
    global _TRAINER_CLASS_WRAPPED
    if _TRAINER_CLASS_WRAPPED:
        return

    orig_step = trainer_cls._train_step

    @wraps(orig_step)
    def cg_train_step(self, batches, *args, **kwargs):
        runner: CStageCUDAGraphRunner | None = getattr(self, "_e113_cg_runner", None)
        if runner is None:
            return orig_step(self, batches, *args, **kwargs)
        ok, reason = runner.is_step_eligible(self, kwargs)
        # P0-8: Agree on step-level CG eligibility across ALL DDP ranks before branching!
        if self.distributed.enabled and int(self.distributed.world_size) > 1 and dist.is_initialized():
            elig_t = torch.tensor(1 if ok else 0, dtype=torch.int32, device=self.distributed.device)
            dist.all_reduce(elig_t, op=dist.ReduceOp.MIN)
            if int(elig_t.item()) == 0:
                ok = False
                if reason == "":
                    reason = "ddp_peer_ineligible"
        if not ok:
            runner._counts["fallbacks_ineligible"] += 1
            # Run Step 1 (first_step_gate) on the shared capture stream so DDP's
            # AccumulateGrad nodes are bound to the same stream used for CG capture.
            if reason == "first_step_gate" and runner._capture_stream is not None:
                device = self.distributed.device
                default_stream = torch.cuda.current_stream(device)
                runner._capture_stream.wait_stream(default_stream)
                with torch.cuda.stream(runner._capture_stream):
                    out = orig_step(self, batches, *args, **kwargs)
                default_stream.wait_stream(runner._capture_stream)
                return out
            return orig_step(self, batches, *args, **kwargs)
        sidecars = _extract_batch_sidecars(batches)
        step_state = _CGStepState(trainer=self, runner=runner, sidecars=sidecars)
        tok = _CG_STEP_STATE.set(step_state)
        try:
            return orig_step(self, batches, *args, **kwargs)
        finally:
            _CG_STEP_STATE.reset(tok)

    trainer_cls._train_step = cg_train_step
    _UNWIND_HOOKS.append(lambda: setattr(trainer_cls, "_train_step", orig_step))
    _TRAINER_CLASS_WRAPPED = True


def uninstall_cuda_graph_hooks() -> None:
    """Restore all class/module-level CUDA Graph monkey-patches idempotently."""
    global _RUNTIME_GUARDS_INSTALLED, _TRAINER_CLASS_WRAPPED, _DDP_WRAP_HOOKED
    while _UNWIND_HOOKS:
        fn = _UNWIND_HOOKS.pop()
        try:
            fn()
        except Exception:
            pass
    _RUNTIME_GUARDS_INSTALLED = False
    _TRAINER_CLASS_WRAPPED = False
    _DDP_WRAP_HOOKED = False
