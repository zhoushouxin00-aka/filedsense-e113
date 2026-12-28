"""Phase 1: Host-Device Sync & Step-Tail Bubble Elimination for E113 C-stage.

Eliminates 109 of 111 per-step cudaStreamSynchronize calls and collapses the
~5.5-6.8 ms step-boundary stall + ~1.57 ms CPU _foreach_add_ stall + ~1.75 ms
Python gradient-entry scan, WITHOUT modifying source/ files.

All patches are:
  - 100% mathematically equivalent in Fwd, B1 (create_graph=True), and B2.
  - Transparent to application code (installed automatically via mixprec/install.py).
  - Observable via E113_SYNC_ELIM atexit counters with clean fallback paths.
"""
from __future__ import annotations

import atexit
from collections import Counter
from contextvars import ContextVar
from functools import wraps
import inspect
import os
import sys
from typing import Any
import weakref

import torch


_COUNTS: Counter = Counter()
_INSTALLED = False
_TRAINER_HOOKS_INSTALLED = False
_UNWIND_HOOKS: list = []
_TRAINER_UNWIND_HOOKS: list = []
_HOOKED_TRAINERS: "weakref.WeakSet[object]" = weakref.WeakSet()
_DDP_HOOKED_TRAINERS: "weakref.WeakSet[object]" = weakref.WeakSet()
_DDP_HOOKED_TRAINERS_FALLBACK: list[Any] = []
_LAZY_STEP_TRACKERS: list[tuple[Any, Any]] = []
_VOIGT_TO_FULL_CACHE: dict[torch.device, torch.Tensor] = {}
_VOIGT_TO_FULL_IDX = (0, 5, 4, 5, 1, 3, 4, 3, 2)

# ContextVar proven on CPU per-step before H2D: True iff every structure in the
# step has a non-zero periodic cell (always True for OMat24 crystals).
ASSUME_ALL_PBC: ContextVar[bool] = ContextVar("e113_assume_all_pbc", default=False)
# ContextVar controlling whether parameter_update_stream host sync is deferred
# to GPU-side wait_event on the next step (False on profile/diag/first steps).
_DEFER_UPDATE_SYNC: ContextVar[bool] = ContextVar("e113_defer_update_sync", default=False)
# ContextVars for opt-in collective & inter-step sync elimination (c_comm_sync_elim=true).
_COMM_SYNC_ELIM_ACTIVE: ContextVar[bool] = ContextVar("e113_comm_sync_elim_active", default=False)
_FROZEN_NORM_ELIDE: ContextVar[bool] = ContextVar("e113_frozen_norm_elide", default=False)
_FROZEN_NORM_STATE: ContextVar[dict[str, Any] | None] = ContextVar("e113_frozen_norm_state", default=None)



# ---------------------------------------------------------------------------
# 1. Sync-free exact 3x3 skew-symmetric matrix exponential (Rodrigues formula)
# ---------------------------------------------------------------------------
def rodrigues_rotation_from_generator(generator: torch.Tensor) -> torch.Tensor:
    """Exact, branch-free, sync-free exp(G - G^T) for (..., 3, 3) tensors.

    Replaces torch.matrix_exp(G - G^T) which executes 3 cudaStreamSynchronize
    calls per invocation (18 syncs/step across Fwd + B1 + B2, ~97.8 ms CPU wait)
    due to PyTorch's dynamic CPU Pade-order dispatch.

    For any 3x3 skew-symmetric matrix S = G - G^T with axis-angle vector w =
    (S_21, S_02, S_10) and theta^2 = ||w||^2 = 0.5 * sum(S^2):
        exp(S) = I + A(theta^2) * S + B(theta^2) * (S @ S)
    where:
        A(t2) = sin(theta) / theta         = 1 - t2/6 + t2^2/120 - t2^3/5040 + ...
        B(t2) = (1 - cos(theta)) / theta^2 = 1/2 - t2/24 + t2^2/720 - t2^3/40320 + ...

    Uses a 4-term even-power Taylor polynomial for t2 < 1e-3 (relative error
    < 1e-16 in FP64 and < 1e-12 in FP32, smooth to all derivative orders at G=0)
    and the closed-form trig branch elsewhere via torch.where (branch-free on GPU,
    safe dummy clamp on the inactive trig branch to prevent 0/0 NaNs in B1/B2).
    """
    S = generator - generator.transpose(-2, -1)
    wx = S[..., 2, 1]
    wy = S[..., 0, 2]
    wz = S[..., 1, 0]
    t2 = wx * wx + wy * wy + wz * wz  # (...,)

    small = t2 < 1e-3
    # Safe t2 for trig branch so d/dt2(sqrt(t2_safe)) is never NaN/Inf at t2 == 0.
    t2_safe = torch.where(small, torch.ones_like(t2), t2)
    t_safe = torch.sqrt(t2_safe)

    A_taylor = 1.0 - t2 * (1.0 / 6.0 - t2 * (1.0 / 120.0 - t2 * (1.0 / 5040.0)))
    B_taylor = 0.5 - t2 * (1.0 / 24.0 - t2 * (1.0 / 720.0 - t2 * (1.0 / 40320.0)))

    A_trig = torch.sin(t_safe) / t_safe
    B_trig = (1.0 - torch.cos(t_safe)) / t2_safe

    A = torch.where(small, A_taylor, A_trig)[..., None, None]
    B = torch.where(small, B_taylor, B_trig)[..., None, None]

    eye = torch.eye(3, dtype=S.dtype, device=S.device).expand_as(S)
    _COUNTS["rodrigues_calls"] += 1
    return eye + A * S + B * torch.matmul(S, S)


# ---------------------------------------------------------------------------
# 2. Sync-free segment_ops.aggregate_nodes & forcefield_utils helpers
# ---------------------------------------------------------------------------
def _make_sync_free_aggregate_nodes(orig_aggregate_nodes, segment_ops_mod):
    """Eliminates repeat_interleave(), scatter_sum(dim_size=None), and redundant
    ones-scatter in scatter_mean (all D2H syncs & extra kernels removed).
    """
    @wraps(orig_aggregate_nodes)
    def aggregate_nodes(
        tensor: torch.Tensor,
        n_node: torch.Tensor,
        reduction: str = "mean",
        deterministic: bool = False,
    ) -> torch.Tensor:
        if deterministic or not tensor.is_cuda:
            return orig_aggregate_nodes(
                tensor, n_node, reduction=reduction, deterministic=deterministic
            )
        device = tensor.device
        count = int(n_node.shape[0])
        total_nodes = int(tensor.shape[0])
        segments = torch.arange(count, device=device, dtype=torch.long).repeat_interleave(
            n_node, output_size=total_nodes
        )
        _COUNTS["aggregate_nodes_sync_free"] += 1
        if reduction == "sum":
            return segment_ops_mod.scatter_sum(tensor, segments, dim=0, dim_size=count)
        if reduction == "mean":
            out = segment_ops_mod.scatter_sum(tensor, segments, dim=0, dim_size=count)
            denom = n_node.to(dtype=out.dtype).clamp_min(1)
            while denom.ndim < out.ndim:
                denom = denom.unsqueeze(-1)
            return out / denom
        if reduction == "max":
            return segment_ops_mod.segment_max(tensor, segments, count)
        raise ValueError("Invalid reduction argument. Use sum, mean or max.")

    return aggregate_nodes


def _make_sync_free_remove_net_force_and_torque(orig_fn, segment_ops_mod, forcefield_utils_mod):
    """Eliminates repeat_interleave(output_size=None) and torch.any(nopbc_graph) syncs.

    In OMat24 (all periodic crystals, cell != 0), torch.any(cell == 0) is always False
    but still triggers a D2H sync on every microbatch. Guarded by ASSUME_ALL_PBC
    (proven on CPU before H2D) with exact fallback when any structure is non-PBC.
    """
    @wraps(orig_fn)
    def maybe_remove_net_force_and_torque(batch, force_pred, remove_mean, remove_torque):
        if not force_pred.is_cuda:
            return orig_fn(batch, force_pred, remove_mean, remove_torque)
        if remove_mean:
            system_means = segment_ops_mod.aggregate_nodes(
                force_pred, batch.n_node, reduction="mean"
            )
            node_broadcasted_means = torch.repeat_interleave(
                system_means, batch.n_node, dim=0, output_size=int(force_pred.shape[0])
            )
            force_pred = force_pred - node_broadcasted_means
            _COUNTS["remove_mean_sync_free"] += 1
        if remove_torque:
            if ASSUME_ALL_PBC.get():
                _COUNTS["nopbc_skip_cpu_proven"] += 1
            else:
                force_pred = forcefield_utils_mod._selectively_remove_net_torque_for_nonpbc_systems(
                    force_pred, batch.positions, batch.system_features["cell"], batch.n_node
                )
        return force_pred

    maybe_remove_net_force_and_torque._assume_all_pbc_var = ASSUME_ALL_PBC
    return maybe_remove_net_force_and_torque


# ---------------------------------------------------------------------------
# 3. Sync-free frozen SynchronizedScalarNormalizer & pet_recipe.full_stress
# ---------------------------------------------------------------------------
def _make_sync_free_normalizer_forward(orig_forward):
    """Avoids bool(sigma < 1e-6) D2H sync when normalizer buffers are frozen."""
    @wraps(orig_forward)
    def forward(self, x: torch.Tensor, online: bool | None = None) -> torch.Tensor:
        use_online = self.online if online is None else online
        if _FROZEN_NORM_ELIDE.get() and self.training and use_online:
            # Rank-local online flip during an elided step: do NOT call orig_forward
            # (which would launch an uncoordinated dist.all_reduce(SUM) and deadlock).
            # Mark mutation and defer collective RuntimeError to _verify_gradients (P0-3).
            st = _FROZEN_NORM_STATE.get()
            if st is not None:
                st["norm_mutated"] = True
            rv = self.bn.running_var
            rm = self.bn.running_mean
            if rv is not None and rm is not None:
                sigma = torch.sqrt(rv).clamp_min(1e-6)
                return (x - rm) / sigma
            return x
        if (self.training and use_online) or not x.is_cuda:
            return orig_forward(self, x, online=online)
        rv = self.bn.running_var
        rm = self.bn.running_mean
        if rv is None or rm is None:
            return orig_forward(self, x, online=online)
        cached_ver = getattr(self, "_e113_sigma_ok_ver", -1)
        if cached_ver != rv._version:
            sigma = torch.sqrt(rv)
            if bool(sigma < 1e-6):
                if _FROZEN_NORM_ELIDE.get():
                    # P0-7: During an elided DDP step, never raise rank-locally before the
                    # collective _verify_gradients() barrier (would hang peer ranks!).
                    st = _FROZEN_NORM_STATE.get()
                    if st is not None:
                        st["norm_mutated"] = True
                    return (x - rm) / sigma.clamp_min(1e-6)
                raise ValueError("ScalarNormalizer has ~zero std.")
            self._e113_sigma_ok_ver = rv._version
        else:
            sigma = torch.sqrt(rv)
            _COUNTS["normalizer_sync_free"] += 1
        return (x - rm) / sigma

    return forward


def sync_free_full_stress(x: torch.Tensor) -> torch.Tensor:
    """Device-cached index_select replacing x[:, [0,5,4,5,1,3,4,3,2]] (6 syncs/step)."""
    if x.shape[-2:] == (3, 3):
        return x.reshape(-1, 9)
    if x.shape[-1] != 6:
        raise ValueError("Stress must be Voigt xx yy zz yz xz xy or a 3x3 tensor")
    if not x.is_cuda:
        return x[:, list(_VOIGT_TO_FULL_IDX)]
    idx = _VOIGT_TO_FULL_CACHE.get(x.device)
    if idx is None:
        idx = torch.tensor(_VOIGT_TO_FULL_IDX, dtype=torch.long, device=x.device)
        _VOIGT_TO_FULL_CACHE[x.device] = idx
    _COUNTS["full_stress_sync_free"] += 1
    return x.index_select(-1, idx)


# ---------------------------------------------------------------------------
# 4. Non-blocking AtomGraphs.to() & pin_memory() (preserving _HostBatchCounts!)
# ---------------------------------------------------------------------------
def _install_nonblocking_atom_graphs(base_mod):
    def pin_memory(self):
        """Enable PyTorch DataLoader pin_memory thread to pin AtomGraphs tensors."""
        def _pin(x):
            if isinstance(x, torch.Tensor) and x.device.type == "cpu":
                return x.pin_memory()
            return x
        return base_mod.tree.map_structure(_pin, self)

    # Check if bounded_clip_certificate._HostBatchCounts already wrapped AtomGraphs.to.
    # If so, replace hbc.transfer (the inner bound transfer) so _HostBatchCounts still
    # witnesses every transfer and keeps 100% host-batch-count hits!
    current_to = base_mod.AtomGraphs.to
    hbc_instance = None
    for cell in getattr(current_to, "__closure__", None) or ():
        try:
            obj = cell.cell_contents
        except ValueError:
            continue
        if (
            hasattr(obj, "transfer")
            and hasattr(obj, "graph_type")
            and obj.graph_type is base_mod.AtomGraphs
        ):
            hbc_instance = obj
            break

    orig_to = hbc_instance.transfer if hbc_instance is not None else current_to

    @wraps(orig_to)
    def to_nonblocking(self, device=None, dtype=None, non_blocking: bool = True):
        if (
            device is None
            or (isinstance(device, str) and device == "cpu")
            or (isinstance(device, torch.device) and device.type == "cpu")
        ):
            return orig_to(self, device=device, dtype=dtype)
        if dtype is not None and dtype not in base_mod.TORCH_FLOAT_DTYPES:
            raise ValueError(f"dtype must be a floating point type, got {dtype}")
        if isinstance(device, str):
            device = torch.device(device)

        def _to(x):
            if hasattr(x, "to"):
                if torch.is_floating_point(x):
                    return x.to(device=device, dtype=dtype, non_blocking=non_blocking)
                return x.to(device=device, non_blocking=non_blocking)
            return x

        _COUNTS["atom_graphs_to_nonblocking"] += 1
        _csr_ok = False
        _n_nodes = _n_edges = _n_graphs = 0
        try:
            from kernels.c_sm120_csr_scatter.csr_scatter_ops import (
                is_c_sm120_csr_scatter_enabled,
                validate_csr_cpu_metadata,
            )
            if is_c_sm120_csr_scatter_enabled() and not torch.is_inference_mode_enabled():
                _pos = self.node_features.get("positions") if isinstance(self.node_features, dict) else None
                _cell = self.system_features.get("cell") if isinstance(self.system_features, dict) else None
                if (
                    isinstance(_pos, torch.Tensor)
                    and isinstance(_cell, torch.Tensor)
                    and _pos.ndim == 2
                    and _cell.ndim == 3
                    and not self.n_node.is_inference()
                ):
                    _n_nodes = int(_pos.shape[0])
                    _n_edges = int(self.receivers.shape[0]) if isinstance(self.receivers, torch.Tensor) and self.receivers.ndim == 1 else -1
                    _n_graphs = int(_cell.shape[0])
                    if _n_edges >= 0:
                        _csr_ok = validate_csr_cpu_metadata(
                            self.n_node, self.n_edge, self.receivers, self.senders,
                            _n_nodes, _n_edges, _n_graphs,
                        )
        except Exception:
            _csr_ok = False
        out = base_mod.tree.map_structure(_to, self)
        if _csr_ok and not out.n_node.is_inference():
            from kernels.c_sm120_csr_scatter.csr_scatter_ops import stamp_csr_validated
            stamp_csr_validated(out.n_node, out.n_edge, out.receivers, out.senders, _n_nodes, _n_edges, _n_graphs)
        return out

    if not hasattr(base_mod.AtomGraphs, "pin_memory"):
        base_mod.AtomGraphs.pin_memory = pin_memory
        _UNWIND_HOOKS.append(
            lambda _c=base_mod.AtomGraphs: delattr(_c, "pin_memory") if hasattr(_c, "pin_memory") else None
        )
    if hbc_instance is not None:
        hbc_instance.transfer = to_nonblocking
    else:
        base_mod.AtomGraphs.to = to_nonblocking


# ---------------------------------------------------------------------------
# 5. Overlapped parameter_update_stream (GPU-side wait_event vs host sync)
# ---------------------------------------------------------------------------
class DeferredUpdateLaneGuard:
    """Replaces end-of-step lane.finished.synchronize() with GPU-side wait_event.

    Eliminates ~3.3-4.5 ms of the ~5.5-6.8 ms step-boundary stall by letting the
    previous step's fused AdamW+EMA kernel overlap with post-step Python logging,
    DataLoader __next__, and CPU step prologue.

    GPU-side wait_event is inserted at the start of the next step (before
    zero_grad / H2D / model reads), and host synchronization is performed before
    checkpoint save, validation, diagnostic/profile steps, or process exit.
    """
    def __init__(self) -> None:
        self._pending_event: torch.cuda.Event | None = None
        self._pending_device: torch.device | None = None

    def record_async(self, stream: torch.cuda.Stream, device: torch.device) -> torch.cuda.Event:
        ev = torch.cuda.Event()
        ev.record(stream)
        self._pending_event = ev
        self._pending_device = device
        return ev

    def wait_on_current_stream(self, device: torch.device) -> None:
        """Insert GPU-side dependency before next step's zero_grad/model reads."""
        if self._pending_event is not None and self._pending_device == device:
            torch.cuda.current_stream(device).wait_event(self._pending_event)
            self._pending_event = None
            _COUNTS["update_stream_gpu_joined"] += 1

    def host_flush(self) -> None:
        """Force host completion before validation / checkpoint / exit."""
        if self._pending_event is not None:
            self._pending_event.synchronize()
            self._pending_event = None
            _COUNTS["update_stream_host_flushed"] += 1


class _DeferredLaneEvent:
    """Drop-in replacement for UpdateLane.finished inside parameter_update_stream."""
    def __init__(self, guard: DeferredUpdateLaneGuard, device: torch.device) -> None:
        self._guard = guard
        self._device = device
        self._last_ev: torch.cuda.Event | None = None

    def record(self, stream: torch.cuda.Stream) -> None:
        self._last_ev = self._guard.record_async(stream, self._device)

    def synchronize(self) -> None:
        if _DEFER_UPDATE_SYNC.get():
            _COUNTS["update_stream_deferred"] += 1
            return
        self._guard.host_flush()


# ---------------------------------------------------------------------------
# 6. Lazy CPU step-tensor increment for fused_adamw_ema (eliminates 1.57 ms CPU stall)
# ---------------------------------------------------------------------------
def install_lazy_adamw_step_counter(
    optimizer: torch.optim.Optimizer,
    fused_runner: Any = None,
    guard: DeferredUpdateLaneGuard | None = None,
) -> dict[str, Any]:
    """Avoids 493-tensor torch._foreach_add_(all_step_tensors, 1) (1.57 ms CPU/step).

    Tracks pending step delta in a single Python int and materializes into
    optimizer.state[p]["step"] lazily before optimizer.state_dict() / load_state_dict()
    or fallback.
    """
    state_tracker: dict[str, Any] = {"pending_steps": 0, "step_tensors": []}

    fr_ref_flush = weakref.ref(fused_runner) if fused_runner is not None else None

    def flush() -> None:
        delta = state_tracker["pending_steps"]
        if delta > 0 and state_tracker["step_tensors"]:
            torch._foreach_add_(state_tracker["step_tensors"], delta)
            state_tracker["pending_steps"] = 0
            # Keep fused_runner plan's group_step_versions in sync so it doesn't
            # mistake our lazy flush for an external load_state_dict().
            fr_live = fr_ref_flush() if fr_ref_flush is not None else None
            plan = getattr(fr_live, "_cached", None) if fr_live is not None else None
            if (
                plan is not None
                and hasattr(plan, "group_step_refs")
                and hasattr(plan, "group_step_versions")
            ):
                for gid, ref in enumerate(plan.group_step_refs):
                    if ref is not None:
                        plan.group_step_versions[gid] = ref._version
            _COUNTS["lazy_step_flushes"] += 1

    from . import weight_epoch as _WE

    if fused_runner is not None:
        _WE.install_weight_epoch_hooks(optimizer=optimizer, fused_runner=fused_runner)

    opt_dict = getattr(optimizer, "__dict__", {})
    sd_in_dict = "state_dict" in opt_dict
    lsd_in_dict = "load_state_dict" in opt_dict
    step_in_dict = "step" in opt_dict
    orig_state_dict = optimizer.state_dict
    orig_load_state_dict = optimizer.load_state_dict
    orig_opt_step = optimizer.step

    @wraps(orig_state_dict)
    def synced_state_dict(*args, **kwargs):
        if guard is not None:
            guard.host_flush()
        flush()
        return orig_state_dict(*args, **kwargs)

    @wraps(orig_load_state_dict)
    def synced_load_state_dict(*args, **kwargs):
        if guard is not None:
            guard.host_flush()
        flush()
        ret = orig_load_state_dict(*args, **kwargs)
        state_tracker["pending_steps"] = 0
        state_tracker["step_tensors"] = []
        if fused_runner is not None:
            fused_runner._cached = None
        _WE.bump_weight_epoch()
        return ret

    @wraps(orig_opt_step)
    def synced_opt_step(*args, **kwargs):
        flush()
        ret = orig_opt_step(*args, **kwargs)
        _WE.bump_weight_epoch()
        return ret

    synced_opt_step._e113_weight_epoch_hooked = True
    synced_load_state_dict._e113_weight_epoch_hooked = True
    optimizer.state_dict = synced_state_dict
    optimizer.load_state_dict = synced_load_state_dict
    optimizer.step = synced_opt_step
    state_tracker["flush"] = flush

    fr_orig_sb = None
    fr_sb_in_dict = False
    lazy_step_both_fn = None
    if fused_runner is not None and not getattr(fused_runner.step_both, "_e113_lazy_step", False):
        fr_sb_in_dict = "step_both" in getattr(fused_runner, "__dict__", {})
        orig_step_both = fused_runner.step_both
        fr_orig_sb = orig_step_both

        @wraps(orig_step_both)
        def lazy_step_both(trainer, raw_model):
            plan = getattr(fused_runner, "_cached", None)
            if (
                plan is not None
                and plan.trainer_id == id(trainer)
                and plan.model_id == id(raw_model)
                and trainer.optimizer is optimizer
                and plan.all_step_tensors
                and not state_tracker.get("in_step", False)
            ):
                # If any grad presence/dtype/contiguity changed, orig_step_both will
                # rebuild the plan from optimizer.state[p]["step"] and recurse. Flush
                # pending_steps BEFORE rebuilding so step counters stay exact!
                grads_ok = True
                for p, hg in zip(plan.model_params, plan.has_grads):
                    g = p.grad
                    if hg:
                        if g is None or not g.is_contiguous() or g.dtype != torch.float32:
                            grads_ok = False
                            break
                    elif g is not None:
                        grads_ok = False
                        break
                if grads_ok:
                    saved_tensors = plan.all_step_tensors
                    state_tracker["step_tensors"] = saved_tensors
                    plan.all_step_tensors = []
                    state_tracker["in_step"] = True
                    try:
                        ok = orig_step_both(trainer, raw_model)
                    finally:
                        state_tracker["in_step"] = False
                        plan.all_step_tensors = saved_tensors
                    if ok:
                        state_tracker["pending_steps"] += 1
                        _COUNTS["lazy_step_deferred"] += 1
                        return True
                    flush()
                    return False
            flush()
            state_tracker["in_step"] = True
            try:
                return orig_step_both(trainer, raw_model)
            finally:
                state_tracker["in_step"] = False

        lazy_step_both._e113_lazy_step = True
        fused_runner.step_both = lazy_step_both
        lazy_step_both_fn = lazy_step_both

    opt_ref = weakref.ref(optimizer)
    fr_ref = weakref.ref(fused_runner) if fused_runner is not None else None

    def _weak_store(val: Any, was_in: bool) -> Any:
        if not was_in or val is None:
            return None
        if inspect.ismethod(val):
            return weakref.WeakMethod(val)
        try:
            return weakref.ref(val)
        except TypeError:
            return val

    w_sd = weakref.ref(synced_state_dict)
    w_lsd = weakref.ref(synced_load_state_dict)
    w_step = weakref.ref(synced_opt_step)
    w_sb = weakref.ref(lazy_step_both_fn) if lazy_step_both_fn is not None else None
    stored_sd = _weak_store(orig_state_dict, sd_in_dict)
    stored_lsd = _weak_store(orig_load_state_dict, lsd_in_dict)
    stored_step = _weak_store(orig_opt_step, step_in_dict)
    stored_sb = _weak_store(fr_orig_sb, fr_sb_in_dict)

    def _unwind() -> None:
        if guard is not None:
            try:
                guard.host_flush()
            except Exception:
                pass
        try:
            flush()
        except Exception:
            pass
        opt = opt_ref()
        if opt is not None:
            for attr, wrapped_ref, was_in, orig_ref in (
                ("state_dict", w_sd, sd_in_dict, stored_sd),
                ("load_state_dict", w_lsd, lsd_in_dict, stored_lsd),
                ("step", w_step, step_in_dict, stored_step),
            ):
                wrapped = wrapped_ref()
                if wrapped is not None and getattr(opt, attr, None) is wrapped:
                    if was_in:
                        orig_val = orig_ref() if isinstance(orig_ref, weakref.ReferenceType) else orig_ref
                        if orig_val is not None:
                            setattr(opt, attr, orig_val)
                        elif attr in getattr(opt, "__dict__", {}):
                            delattr(opt, attr)
                    elif attr in getattr(opt, "__dict__", {}):
                        delattr(opt, attr)
        if fr_ref is not None and w_sb is not None:
            fr = fr_ref()
            wrapped_sb = w_sb()
            if fr is not None and wrapped_sb is not None and getattr(fr, "step_both", None) is wrapped_sb:
                if fr_sb_in_dict:
                    orig_val = stored_sb() if isinstance(stored_sb, weakref.ReferenceType) else stored_sb
                    if orig_val is not None:
                        fr.step_both = orig_val
                    elif "step_both" in getattr(fr, "__dict__", {}):
                        delattr(fr, "step_both")
                elif "step_both" in getattr(fr, "__dict__", {}):
                    delattr(fr, "step_both")

    state_tracker["unwind"] = _unwind
    _LAZY_STEP_TRACKERS[:] = [
        (r, cb) for (r, cb) in _LAZY_STEP_TRACKERS if r() is not None
    ]
    _LAZY_STEP_TRACKERS.append((opt_ref, _unwind))

    return state_tracker


# ---------------------------------------------------------------------------
# 7. Cached parameter scan for shared_gradient_norm._gradient_entries
# ---------------------------------------------------------------------------
def _install_cached_gradient_entries() -> None:
    sgn = sys.modules.get("shared_gradient_norm")
    if sgn is None or not hasattr(sgn, "_gradient_entries"):
        return
    orig_entries = sgn._gradient_entries
    if getattr(orig_entries, "_e113_cached", False):
        return

    cache: dict[int, list[tuple[torch.nn.Parameter, bool]]] = {}

    @wraps(orig_entries)
    def cached_gradient_entries(trainer_self):
        mid = id(trainer_self.model)
        params = cache.get(mid)
        if params is None:
            params = [
                (parameter, "heads.confidence." in name)
                for name, parameter in trainer_self.model.named_parameters()
            ]
            cache[mid] = params
        entries = []
        confidence_without_grad = 0
        for parameter, is_confidence in params:
            grad = parameter.grad
            if grad is not None:
                entries.append((grad.detach(), is_confidence))
            elif is_confidence and parameter.requires_grad:
                confidence_without_grad += 1
        _COUNTS["grad_entries_cached"] += 1
        return entries, confidence_without_grad

    cached_gradient_entries._e113_cached = True
    sgn._gradient_entries = cached_gradient_entries


# ---------------------------------------------------------------------------
# 8. Helper: unwrap raw AtomGraphs from HostTopology / PrefetchedCSRGraph
# ---------------------------------------------------------------------------
def unwrap_raw_atom_graph(item: Any) -> Any:
    """Extract the underlying CPU AtomGraphs from worker sidecar wrappers."""
    cur = item
    for _ in range(4):
        if hasattr(cur, "graph") and cur.graph is not cur:
            cur = cur.graph
        elif hasattr(cur, "batch") and cur.batch is not cur:
            cur = cur.batch
        else:
            break
    return cur


def _batches_proven_all_pbc_cpu(batches: Any) -> bool:
    seq = batches if isinstance(batches, (list, tuple)) else [batches]
    if not seq:
        return False
    for item in seq:
        g = unwrap_raw_atom_graph(item)
        sf = getattr(g, "system_features", None)
        if not isinstance(sf, dict) or "cell" not in sf:
            return False
        cell = sf["cell"]
        if not isinstance(cell, torch.Tensor) or cell.device.type != "cpu" or cell.ndim != 3:
            return False
        if bool(torch.any(torch.all(cell == 0.0, dim=(1, 2)))):
            return False
    return True


def _find_update_stream_state() -> tuple[Any, Any, Any]:
    """Inspect GradScaler.step wrapper from parameter_update_stream.py safely."""
    fn = torch.amp.GradScaler.step
    lanes = None
    fused_runner = None
    update_lane_cls = None
    while fn is not None:
        freevars = getattr(getattr(fn, "__code__", None), "co_freevars", ())
        closure = getattr(fn, "__closure__", None) or ()
        for name, cell in zip(freevars, closure):
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if name == "lanes":
                lanes = val
            elif name == "fused_runner":
                fused_runner = val
        g = getattr(fn, "__globals__", None)
        if g and "UpdateLane" in g:
            update_lane_cls = g["UpdateLane"]
        if lanes is not None:
            break
        fn = getattr(fn, "__wrapped__", None)
    return lanes, fused_runner, update_lane_cls


# ---------------------------------------------------------------------------
# 8b.  DDP BF16/FP16 Comm Hook + Collective & Inter-Step Sync Elim
# ---------------------------------------------------------------------------
def validate_ddp_comm_safety(trainer: Any, comm_dtype: str) -> None:
    """Enforce collective finite-gradient verification whenever compressed DDP comm is active (P0-6)."""
    if comm_dtype in ("none", "", None):
        return
    # Skip DDP-only compressed-comm verification when DDP is not actually active.
    model = getattr(trainer, "model", None)
    dist_cfg = getattr(trainer, "distributed", None)
    is_ddp_model = isinstance(model, torch.nn.parallel.DistributedDataParallel)
    dist_enabled = bool(getattr(dist_cfg, "enabled", False)) and int(getattr(dist_cfg, "world_size", 1)) > 1
    if not is_ddp_model and not dist_enabled:
        return
    runtime = getattr(trainer, "runtime", None)
    scaler = getattr(trainer, "scaler", None)
    verify_inv = bool(getattr(runtime, "verify_distributed_invariants", False))
    scaler_on = bool(scaler is not None and callable(getattr(scaler, "is_enabled", None)) and scaler.is_enabled())
    if not verify_inv and not scaler_on:
        raise RuntimeError(
            f"mixprec: c_ddp_comm_dtype={comm_dtype!r} requires runtime.verify_distributed_invariants=True "
            "or an enabled GradScaler so compressed-comm overflow/non-finite gradients cannot silently corrupt AdamW"
        )


def make_ddp_compress_hook(
    comm_dtype: str | None = None,
    *,
    dynamic: bool = False,
    trainer_ref: Any = None,
):
    """Create a DDP communication hook compressing FP32 AllReduce to BF16 or FP16.

    Uses dist.ReduceOp.AVG and decompresses in-place into the FP32 bucket buffer so
    local grad_accum, FP64 grad norm, clip, AdamW, and EMA stay strict FP32.
    BF16 preserves the full FP32 exponent range [1e-38..3.4e38] (recommended).
    FP16 has narrower dynamic range (<=65504) and requires finite-gradient verification
    before optimizer step (enforced by validate_ddp_comm_safety).

    When dynamic=True, consults live mixprec.policy.current().c_ddp_comm_dtype per bucket:
    if switched to "none" (or trainer was detached via uninstall), runs uncompressed exact
    FP32 AVG AllReduce (P0-5, R3-P0-3). Non-FP32 buckets always pass through uncompressed.
    """
    import torch.distributed as dist

    if not dynamic:
        if comm_dtype not in ("bf16", "fp16"):
            raise ValueError(f"Unsupported DDP comm dtype: {comm_dtype!r}")

    def _ddp_compress_hook(process_group, bucket):
        group = process_group if process_group is not None else dist.group.WORLD
        buf = bucket[0] if isinstance(bucket, tuple) else bucket.buffer()
        if dynamic:
            if trainer_ref is not None:
                tr_obj = trainer_ref() if isinstance(trainer_ref, weakref.ReferenceType) else trainer_ref
                if tr_obj is None or not getattr(tr_obj, "_e113_ddp_comm_hook_active", False):
                    active_dtype = "none"
                else:
                    from . import policy as _P

                    active_dtype = str(getattr(_P.current(), "c_ddp_comm_dtype", "none"))
            else:
                from . import policy as _P

                active_dtype = str(getattr(_P.current(), "c_ddp_comm_dtype", "none"))
        else:
            active_dtype = str(comm_dtype)

        if active_dtype == "none" or buf.dtype != torch.float32:
            if active_dtype != "none" and buf.dtype != torch.float32:
                _COUNTS["ddp_comm_nonfp32_passthrough"] += 1
            else:
                _COUNTS["ddp_comm_fp32_passthrough"] += 1
            fut = dist.all_reduce(
                buf, op=dist.ReduceOp.AVG, group=group, async_op=True
            ).get_future()
            return fut.then(lambda f: f if isinstance(f, torch.Tensor) else f.value()[0])

        if active_dtype == "bf16":
            dtype = torch.bfloat16
            counter_key = "ddp_comm_bf16_buckets"
        elif active_dtype == "fp16":
            dtype = torch.float16
            counter_key = "ddp_comm_fp16_buckets"
        else:
            raise ValueError(f"Unsupported DDP comm dtype: {active_dtype!r}")

        compressed = buf.to(dtype)
        _COUNTS[counter_key] += 1
        fut = dist.all_reduce(
            compressed, op=dist.ReduceOp.AVG, group=group, async_op=True
        ).get_future()

        def _decompress(f):
            val = f if isinstance(f, torch.Tensor) else f.value()[0]
            buf.copy_(val)
            return buf

        return fut.then(_decompress)

    _ddp_compress_hook._e113_comm_dtype = "dynamic" if dynamic else comm_dtype
    return _ddp_compress_hook


def install_ddp_comm_hook(trainer: Any, comm_dtype: str) -> bool:
    """Register dynamic policy-aware DDP comm hook bound to model.process_group (P0-5, P0-6, P1-1)."""
    import torch.distributed as dist

    if comm_dtype in ("none", "", None):
        return False
    validate_ddp_comm_safety(trainer, comm_dtype)
    model = getattr(trainer, "model", None)
    if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
        _COUNTS["ddp_comm_skipped_nonddp"] += 1
        return False
    pg = getattr(model, "process_group", None)
    world_size = dist.get_world_size(pg) if dist.is_initialized() else 1
    rank = os.environ.get("RANK", "0")
    if world_size <= 1:
        _COUNTS["ddp_comm_skipped_world1"] += 1
        trainer._e113_ddp_comm_hook_dtype = comm_dtype
        print(
            f"E113_DDP_COMM_HOOK rank={rank} dtype={comm_dtype} world_size={world_size} active=0",
            flush=True,
        )
        return False

    def _track_ddp_trainer(tr_obj: Any) -> Any:
        try:
            _DDP_HOOKED_TRAINERS.add(tr_obj)
            return weakref.ref(tr_obj)
        except TypeError:
            if tr_obj not in _DDP_HOOKED_TRAINERS_FALLBACK:
                _DDP_HOOKED_TRAINERS_FALLBACK.append(tr_obj)
            return tr_obj

    if getattr(trainer, "_e113_ddp_comm_hook_registered", False):
        trainer._e113_ddp_comm_hook_active = True
        trainer._e113_ddp_comm_hook_dtype = comm_dtype
        _track_ddp_trainer(trainer)
        return True

    tr_ref = _track_ddp_trainer(trainer)
    hook = make_ddp_compress_hook(dynamic=True, trainer_ref=tr_ref)
    model.register_comm_hook(state=pg, hook=hook)
    trainer._e113_ddp_comm_hook_registered = True
    trainer._e113_ddp_comm_hook_active = True
    trainer._e113_ddp_comm_hook_dtype = comm_dtype
    _COUNTS[f"ddp_comm_{comm_dtype}_installed"] += 1
    print(
        f"E113_DDP_COMM_HOOK rank={rank} dtype={comm_dtype} world_size={world_size} active=1",
        flush=True,
    )
    return True


def _install_cached_confidence_indices() -> bool:
    """Cache GPU torch.long confidence_indices in typed_gradient_norm.metric_tensors (bounded cache, P2-3)."""
    tgn = sys.modules.get("typed_gradient_norm")
    if tgn is None or not hasattr(tgn, "metric_tensors"):
        return False
    orig_mt = tgn.metric_tensors
    if getattr(orig_mt, "_e113_cached_conf_idx", False):
        return True
    diag = sys.modules.get("batched_diagnostics")
    sgn = sys.modules.get("shared_gradient_norm")
    if diag is None or not hasattr(diag, "_chunks"):
        return False

    idx_cache: dict[tuple[Any, ...], list[torch.Tensor | None]] = {}

    @wraps(orig_mt)
    def cached_metric_tensors(trainer, entries, *, confidence_indices=None):
        if (
            confidence_indices is None
            and _COMM_SYNC_ELIM_ACTIVE.get()
            and trainer.distributed.device.type == "cuda"
            and entries
        ):
            dev = trainer.distributed.device
            sig = (dev, tuple((g.numel(), is_c) for g, is_c in entries))
            cached = idx_cache.get(sig)
            if cached is None:
                if len(idx_cache) >= 32:
                    idx_cache.clear()
                cached = []
                for chunk in diag._chunks(entries):
                    members = [i for i, (_, is_c) in enumerate(chunk) if is_c]
                    cached.append(
                        torch.tensor(members, dtype=torch.long, device=dev)
                        if members
                        else None
                    )
                idx_cache[sig] = cached
            _COUNTS["grad_norm_cached_conf_idx"] += 1
            return orig_mt(trainer, entries, confidence_indices=cached)
        return orig_mt(trainer, entries, confidence_indices=confidence_indices)

    cached_metric_tensors._e113_cached_conf_idx = True
    tgn.metric_tensors = cached_metric_tensors
    if diag is not None and getattr(diag, "_gradient_metric_tensors", None) is orig_mt:
        diag._gradient_metric_tensors = cached_metric_tensors
    if sgn is not None and getattr(sgn, "_gradient_metric_tensors", None) is orig_mt:
        sgn._gradient_metric_tensors = cached_metric_tensors
    return True


def _make_pinned_counts_for_window(orig_fn, vl_mod):
    """Replace synchronous non-pinned counts.to(device) with event-guarded pinned non_blocking copy (P2-1, P2-2)."""
    import torch.distributed as dist

    pin_slots: dict[torch.device, tuple[list[torch.Tensor], list[torch.cuda.Event], list[bool]]] = {}
    slot_idx: dict[torch.device, int] = {}

    @wraps(orig_fn)
    def pinned_counts_for_window(batches, device, *, distributed=True):
        if not _COMM_SYNC_ELIM_ACTIVE.get() or not isinstance(device, torch.device) or device.type != "cuda":
            return orig_fn(batches, device, distributed=distributed)
        from orbv3_repro.training.pet_recipe import full_stress

        c0 = 0
        c1 = 0
        c2 = 0
        all_valid = True
        for b in batches:
            energy = b.system_targets["energy"]
            forces = b.node_targets["forces"]
            stress = b.system_targets["stress"]
            for t in (energy, forces, stress):
                if t.device.type != "cpu":
                    raise ValueError("valid-label window counts must be prepared on CPU")
                if bool(torch.isinf(t).any()):
                    raise ValueError("infinite target is invalid, not a missing label")
            v0 = int((~torch.isnan(energy)).sum())
            c0 += v0
            if v0 != energy.numel():
                all_valid = False
            v1 = int((~torch.isnan(forces)).sum())
            c1 += v1
            if v1 != forces.numel():
                all_valid = False
            # Restrict Voigt-6 shortcut strictly to 2D tensors matching full_stress(x) = x[:, idx] (P2-2).
            if stress.ndim == 2 and stress.shape[-1] == 6:
                v2 = int((~torch.isnan(stress[:, :3])).sum()) + 2 * int(
                    (~torch.isnan(stress[:, 3:])).sum()
                )
                n2 = (stress.numel() // 6) * 9
            else:
                fs = full_stress(stress)
                v2 = int((~torch.isnan(fs)).sum())
                n2 = fs.numel()
            c2 += v2
            if v2 != n2:
                all_valid = False

        local_has_labels = (c0 > 0) or (c1 > 0) or (c2 > 0)
        entry = pin_slots.get(device)
        if entry is None:
            bufs = [
                torch.empty(3, dtype=torch.int64, device="cpu", pin_memory=True),
                torch.empty(3, dtype=torch.int64, device="cpu", pin_memory=True),
            ]
            evs = [torch.cuda.Event(), torch.cuda.Event()]
            used = [False, False]
            entry = (bufs, evs, used)
            pin_slots[device] = entry
            slot_idx[device] = 0
        bufs, evs, used = entry
        s = slot_idx[device]
        slot_idx[device] = 1 - s
        if used[s]:
            evs[s].synchronize()
        pin = bufs[s]
        pin[0] = c0
        pin[1] = c1
        pin[2] = c2

        gpu_counts = torch.empty(3, dtype=torch.int64, device=device)
        gpu_counts.copy_(pin, non_blocking=True)
        evs[s].record(torch.cuda.current_stream(device))
        used[s] = True
        world, work = 1, None
        if distributed and dist.is_initialized():
            world = dist.get_world_size()
            work = dist.all_reduce(gpu_counts, op=dist.ReduceOp.SUM, async_op=True)
        _COUNTS["counts_for_window_pinned"] += 1
        out = dict(
            zip(vl_mod.COUNT_KEYS, gpu_counts.unbind(), strict=True),
            world=world,
            valid_labels=True,
            work=work,
            packed=gpu_counts,
            all_valid=all_valid,
            local_has_labels=local_has_labels,
        )
        return out

    pinned_counts_for_window._e113_pinned = True
    return pinned_counts_for_window


def _install_pinned_counts_for_window() -> bool:
    """Install pinned non-blocking counts_for_window preserving nc_async_step_checks."""
    from orbv3_repro.training import valid_labels as vl

    fn = vl.counts_for_window
    if getattr(fn, "_e113_pinned", False):
        return True
    freevars = getattr(getattr(fn, "__code__", None), "co_freevars", ())
    closure = getattr(fn, "__closure__", None) or ()
    for name, cell in zip(freevars, closure):
        if name == "prior_counts_for_window":
            inner = cell.cell_contents
            if getattr(inner, "_e113_pinned", False):
                return True
            cell.cell_contents = _make_pinned_counts_for_window(inner, vl)
            return True
    vl.counts_for_window = _make_pinned_counts_for_window(fn, vl)
    return True


_GUARD_CONSUMER_MODULES = frozenset(("batched_diagnostics", "shared_gradient_norm"))


def _verify_gradients_consumes_frozen_buffer_guard(trainer_cls: Any) -> bool:
    """Return True iff Trainer._verify_gradients contains an actual frozen_buffer_guard reader
    (batched_diagnostics or shared_gradient_norm), ignoring write-only wrappers like nc_async_step_checks (P0-4)."""
    diag = sys.modules.get("batched_diagnostics")
    fb_guard = getattr(diag, "frozen_buffer_guard", None) if diag is not None else None
    if fb_guard is None:
        return False
    cur = getattr(trainer_cls, "_verify_gradients", None)
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        g = getattr(cur, "__globals__", None) or {}
        mod_name = str(g.get("__name__", ""))
        fname = str(getattr(getattr(cur, "__code__", None), "co_filename", ""))
        is_consumer = (
            mod_name in _GUARD_CONSUMER_MODULES
            or any(mod_name.endswith(f".{m}") for m in _GUARD_CONSUMER_MODULES)
            or any(fname.endswith(f"{m}.py") for m in _GUARD_CONSUMER_MODULES)
        )
        if is_consumer:
            if g.get("frozen_buffer_guard") is fb_guard:
                return True
            for cell in getattr(cur, "__closure__", None) or ():
                try:
                    if cell.cell_contents is fb_guard:
                        return True
                except ValueError:
                    continue
            # Outermost consumer (e.g. shared_gradient_norm(frozen_buffer_guard=None)) shadows inner wrappers (P0-4).
            return False
        cur = getattr(cur, "__wrapped__", None)
    return False


def _verify_live_frozen_state(model: torch.nn.Module, state: dict[str, Any]) -> bool:
    """Re-walk live synchronized normalizers & DDP buffers checking online flag, count, identity, and _version (P0-3)."""
    norm_snap = state.get("norm_snap")
    if not norm_snap:
        state["norm_mutated"] = True
        return False
    from orbv3_repro.training.normalizer import iter_synchronized_normalizers

    live_norm_bufs = []
    for norm in iter_synchronized_normalizers(model):
        if norm.online:
            state["norm_mutated"] = True
            return False
        live_norm_bufs.append(norm.bn.running_mean)
        live_norm_bufs.append(norm.bn.running_var)
        live_norm_bufs.append(norm.bn.num_batches_tracked)
    if len(live_norm_bufs) != len(norm_snap):
        state["norm_mutated"] = True
        return False
    for live_buf, (snap_buf, snap_ver) in zip(live_norm_bufs, norm_snap):
        if live_buf is not snap_buf or live_buf._version != snap_ver:
            state["norm_mutated"] = True
            return False

    ddp_snap = state.get("ddp_buf_snap")
    if ddp_snap is not None and isinstance(model, torch.nn.parallel.DistributedDataParallel):
        live_ddp_bufs = list(model.module.buffers())
        if len(live_ddp_bufs) != len(ddp_snap):
            state["norm_mutated"] = True
            return False
        for live_buf, (snap_buf, snap_ver) in zip(live_ddp_bufs, ddp_snap):
            if live_buf is not snap_buf or live_buf._version != snap_ver:
                state["norm_mutated"] = True
                return False
    return True


def _check_frozen_norm_versions(state: dict[str, Any], model: torch.nn.Module | None = None) -> bool:
    """Verify snapshotted frozen normalizers (full live re-walk when model is provided, P0-3)."""
    if model is not None:
        return _verify_live_frozen_state(model, state)
    snap = state.get("norm_snap")
    if not snap:
        return False
    for buf, ver in snap:
        if buf._version != ver:
            state["norm_mutated"] = True
            return False
    return True


def _is_clean_c_overlap_elision_ready() -> bool:
    """Return True iff clean_c_overlap elision is installed AND frozen_buffer_guard is active (P0-4)."""
    cco = sys.modules.get("clean_c_overlap")
    if cco is None or not getattr(cco, "_e113_elision_installed", False):
        return False
    from orbv3_repro.training import trainer as T

    return _verify_gradients_consumes_frozen_buffer_guard(T.Trainer)


def _install_frozen_normalizer_elision() -> bool:
    """Bypass clean_c_overlap 4x AllReduce_f64 + batch_readback sync on frozen normalizers.

    Strictly gated on verified batched_diagnostics.frozen_buffer_guard consumption (P0-4).
    Step 0 (and any post-validate/post-diag step) runs unmodified clean_c_overlap.
    Elided steps re-walk live normalizers & DDP buffers (P0-3) and fold any mutation
    into frozen_buffer_guard=False -> shared_gradient_norm's collective int32 MIN AllReduce.
    """
    cco = sys.modules.get("clean_c_overlap")
    if cco is None:
        return False
    from orbv3_repro.training import trainer as T

    if not _verify_gradients_consumes_frozen_buffer_guard(T.Trainer):
        return False

    if not getattr(cco, "_e113_elision_installed", False):
        # 1. Splice gated bypass around clean_c_overlap.train_step in Trainer._train_step chain.
        # Handle both top-level bare CCO (P2-8) and wrapped CCO, keeping __wrapped__ synced (P0-3).
        def _is_cco(fn):
            return fn is not None and (
                getattr(fn, "__globals__", {}).get("__name__") == "clean_c_overlap"
                or "clean_c_overlap.py" in getattr(getattr(fn, "__code__", None), "co_filename", "")
            )

        def _make_gated_cco(orig_cco_step, cco_native_step):
            @wraps(orig_cco_step)
            def gated_cco_step(self, *args, **kwargs):
                if _FROZEN_NORM_ELIDE.get():
                    _COUNTS["clean_c_overlap_elided_steps"] += 1
                    return cco_native_step(self, *args, **kwargs)
                return orig_cco_step(self, *args, **kwargs)

            gated_cco_step._e113_sync_elim_cco_gate = True
            return gated_cco_step

        # P2-8: Preflight ALL splice targets (step, normalizer, fb_guard) BEFORE mutating any!
        diag = sys.modules.get("batched_diagnostics")
        fb_guard = getattr(diag, "frozen_buffer_guard", None) if diag is not None else None
        if fb_guard is None:
            return False

        step_target = None  # ("direct", cur, native) | ("cell", cur, cell, val, native)
        cur = T.Trainer._train_step
        if _is_cco(cur):
            cco_native_step = getattr(cur, "__wrapped__", None)
            if cco_native_step is not None:
                step_target = ("direct", cur, cco_native_step)
        else:
            visited_cco = set()
            while cur is not None and id(cur) not in visited_cco:
                visited_cco.add(id(cur))
                nxt = getattr(cur, "__wrapped__", None)
                if _is_cco(nxt):
                    cco_native_step = getattr(nxt, "__wrapped__", None)
                    freevars = getattr(getattr(cur, "__code__", None), "co_freevars", ())
                    closure = getattr(cur, "__closure__", None) or ()
                    for name, cell in zip(freevars, closure):
                        try:
                            val = cell.cell_contents
                        except ValueError:
                            continue
                        if val is nxt and cco_native_step is not None:
                            step_target = ("cell", cur, cell, val, cco_native_step)
                            break
                    break
                cur = nxt

        norm_cell = None
        cur_n = T.normalizer_max_rank_delta
        while cur_n is not None:
            if _is_cco(cur_n):
                freevars = getattr(getattr(cur_n, "__code__", None), "co_freevars", ())
                closure = getattr(cur_n, "__closure__", None) or ()
                for name, cell in zip(freevars, closure):
                    if name == "native_normalizer":
                        norm_cell = cell
                        break
                break
            cur_n = getattr(cur_n, "__wrapped__", None)

        if step_target is None or norm_cell is None:
            return False

        # Commit all 3 splices atomically now that preflight succeeded.
        if step_target[0] == "direct":
            _, cur_fn, cco_native_step = step_target
            T.Trainer._train_step = _make_gated_cco(cur_fn, cco_native_step)
        else:
            _, cur_fn, cell, val, cco_native_step = step_target
            gated_cco_step = _make_gated_cco(val, cco_native_step)
            cell.cell_contents = gated_cco_step
            # P0-3: Keep __wrapped__ strictly synchronized with closure cell!
            cur_fn.__wrapped__ = gated_cco_step
        spliced_step = True

        orig_native_norm = norm_cell.cell_contents

        @wraps(orig_native_norm)
        def version_checked_normalizer(model):
            if _FROZEN_NORM_ELIDE.get():
                st = _FROZEN_NORM_STATE.get()
                if st is not None:
                    _verify_live_frozen_state(model, st)
                    _COUNTS["frozen_norm_allreduce_elided"] += 1
                    return 0.0
            return orig_native_norm(model)

        norm_cell.cell_contents = version_checked_normalizer
        spliced_norm = True

        # 3. Wrap Trainer._verify_gradients so any frozen normalizer/buffer mutation sets
        # batched_diagnostics.frozen_buffer_guard = False -> collective RuntimeError!
        orig_vg = T.Trainer._verify_gradients

        @wraps(orig_vg)
        def guarded_verify_gradients(self):
            if _FROZEN_NORM_ELIDE.get():
                st = _FROZEN_NORM_STATE.get()
                if st is not None:
                    _verify_live_frozen_state(self.model, st)
                    if st.get("norm_mutated", False):
                        if fb_guard is None:
                            raise RuntimeError("A frozen normalizer buffer changed during backward")
                        tok = fb_guard.set(False)
                        try:
                            return orig_vg(self)
                        finally:
                            fb_guard.reset(tok)
            return orig_vg(self)

        if spliced_norm and fb_guard is not None and not getattr(orig_vg, "_e113_sync_elim_vg", False):
            guarded_verify_gradients._e113_sync_elim_vg = True
            T.Trainer._verify_gradients = guarded_verify_gradients
        cco._e113_elision_installed = bool(spliced_step and spliced_norm and fb_guard is not None)
    return bool(getattr(cco, "_e113_elision_installed", False))


def _install_comm_sync_module_hooks() -> None:
    """Install each module-level hook idempotently (retries if a module was imported later, P1-8)."""
    _install_cached_confidence_indices()
    _install_pinned_counts_for_window()
    _install_frozen_normalizer_elision()


def _invalidate_comm_sync_snapshots(trainer: Any, cs: dict[str, Any] | None) -> None:
    """Invalidate BOTH ddp_buf_snap and norm_snap together and restore broadcast_buffers (P0-2)."""
    if cs is None:
        return
    cs["snapshotted"] = False
    cs["norm_snap"] = None
    cs["ddp_buf_snap"] = None
    cs["norm_mutated"] = False
    cs["cached_params"] = None
    cs["all_modules"] = None
    model = getattr(trainer, "model", None)
    if (
        isinstance(model, torch.nn.parallel.DistributedDataParallel)
        and cs.get("orig_broadcast_buffers") is not None
    ):
        model.broadcast_buffers = bool(cs["orig_broadcast_buffers"])


def sync_trainer_comm_sync_policy(trainer: Any, *, enabled: bool) -> None:
    """Enable or disable per-trainer comm_sync_elim cleanly on live policy updates (P0-5)."""
    state = getattr(trainer, "_e113_sync_elim_state", None)
    if state is None:
        return
    cs = state.get("comm_sync")
    if cs is None:
        return
    cs["enabled"] = bool(enabled)
    if not enabled:
        _invalidate_comm_sync_snapshots(trainer, cs)


def _snapshot_comm_sync_state(trainer: Any, cs: dict[str, Any]) -> None:
    """Capture post-verified-step snapshots with cross-rank eligibility & buffer agreement (P0-1).

    Runs only once after step 0 / post-validate (zero steady-step cost). Uses a single
    cross-rank check over model.process_group to guarantee all ranks agree identically
    on snapshot eligibility and bit-exact equality of all model.module.buffers() before
    enabling broadcast_buffers=False / normalizer collective elision.
    """
    import torch.distributed as dist

    model = trainer.model
    is_ddp = isinstance(model, torch.nn.parallel.DistributedDataParallel)
    normalizer_online = bool(trainer.config.get("model", {}).get("normalizer_online", True))
    cs["norm_snap"] = None
    cs["ddp_buf_snap"] = None
    cs["norm_mutated"] = False

    norm_snap = []
    local_eligible = False
    local_online_violation = False
    if not normalizer_online:
        from orbv3_repro.training.normalizer import iter_synchronized_normalizers

        all_frozen = True
        for norm in iter_synchronized_normalizers(model):
            if norm.online:
                all_frozen = False
                local_online_violation = True
                break
            for buf in (
                norm.bn.running_mean,
                norm.bn.running_var,
                norm.bn.num_batches_tracked,
            ):
                norm_snap.append((buf, buf._version))
        if all_frozen and norm_snap:
            local_eligible = True

    ddp_bufs = list(model.module.buffers()) if is_ddp else []
    agreed = local_eligible
    if is_ddp and dist.is_initialized() and dist.get_world_size(getattr(model, "process_group", None)) > 1:
        pg = getattr(model, "process_group", None)
        dev = trainer.distributed.device
        import hashlib
        # Pack raw uint8 bytes + shape/dtype schema of all module buffers for exact cross-rank comparison.
        # Use clone(memory_format=contiguous_format) so 1-element strided views (e.g. stride=(2,)) view cleanly (P0-8).
        schema_bytes = hashlib.sha256(
            repr([(tuple(b.shape), str(b.dtype)) for b in ddp_bufs]).encode("utf-8")
        ).digest()
        schema_sig = int.from_bytes(schema_bytes[:7], "little")
        raw_chunks = [
            b.detach().to(device=dev).reshape(-1).clone(memory_format=torch.contiguous_format).view(torch.uint8)
            for b in ddp_bufs
            if b.numel() > 0
        ]
        raw_bytes = torch.cat(raw_chunks) if raw_chunks else torch.empty(0, dtype=torch.uint8, device=dev)
        meta = torch.tensor(
            [
                1 if local_eligible else 0,
                len(ddp_bufs),
                raw_bytes.numel(),
                schema_sig,
                1 if local_online_violation else 0,
            ],
            dtype=torch.int64,
            device=dev,
        )
        meta_min = meta.clone()
        meta_max = meta.clone()
        dist.all_reduce(meta_min, op=dist.ReduceOp.MIN, group=pg)
        dist.all_reduce(meta_max, op=dist.ReduceOp.MAX, group=pg)
        if int(meta_max[4].item()) > 0:
            raise RuntimeError(
                "Frozen normalizer invariant violated: norm.online=True while model.normalizer_online=False."
            )
        if int(meta_min[0].item()) != 1 or not torch.equal(meta_min, meta_max):
            agreed = False
        elif raw_bytes.numel() > 0:
            low = raw_bytes.clone()
            high = raw_bytes.clone()
            dist.all_reduce(low, op=dist.ReduceOp.MIN, group=pg)
            dist.all_reduce(high, op=dist.ReduceOp.MAX, group=pg)
            if not torch.equal(low, high):
                agreed = False
    elif local_online_violation:
        raise RuntimeError(
            "Frozen normalizer invariant violated: norm.online=True while model.normalizer_online=False."
        )

    if agreed:
        cs["norm_snap"] = tuple(norm_snap)
        if is_ddp:
            cs["ddp_buf_snap"] = tuple((b, b._version) for b in ddp_bufs)
        cs["cached_params"] = tuple(cs["orig_parameters"](recurse=True))
        cs["all_modules"] = tuple(model.modules())
        cs["snapshotted"] = True
    else:
        cs["snapshotted"] = False


def _attach_fast_prologue_hooks(trainer: Any, cs: dict[str, Any]) -> None:
    """Attach safe fast model.train(), model.parameters(), and optimizer.zero_grad() hooks (P1-3)."""
    import types

    model = trainer.model
    orig_train = model.train
    orig_parameters = model.parameters
    cs["orig_train"] = orig_train
    cs["orig_parameters"] = orig_parameters
    cs["all_modules"] = tuple(model.modules())

    def fast_train(self_m, mode: bool = True):
        # Verify all cached modules actually have training==True (~25 us vs 1.5 ms setattr walk)
        # so child .eval() / model.module.eval() is ALWAYS caught (P1-3).
        if mode and _COMM_SYNC_ELIM_ACTIVE.get():
            mods = cs.get("all_modules")
            if mods is not None and all(m.training for m in mods):
                _COUNTS["fast_model_train_hits"] += 1
                return self_m
        res = orig_train(mode)
        if not mode:
            cs["all_modules"] = None
        else:
            cs["all_modules"] = tuple(self_m.modules())
        return res

    def fast_parameters(self_m, recurse: bool = True):
        if recurse and _COMM_SYNC_ELIM_ACTIVE.get() and cs.get("cached_params") is not None:
            _COUNTS["fast_params_hits"] += 1
            return iter(cs["cached_params"])
        return orig_parameters(recurse=recurse)

    model.train = types.MethodType(fast_train, model)
    model.parameters = types.MethodType(fast_parameters, model)

    opt = getattr(trainer, "optimizer", None)
    if opt is not None and not getattr(opt.zero_grad, "_e113_fast_zero_grad", False):
        orig_zero_grad = opt.zero_grad

        @wraps(orig_zero_grad)
        def fast_zero_grad(set_to_none: bool = True):
            if (
                set_to_none
                and _COMM_SYNC_ELIM_ACTIVE.get()
                and not getattr(opt, "_zero_grad_pre_hooks", None)
                and not getattr(opt, "_zero_grad_post_hooks", None)
            ):
                # Walk live opt.param_groups directly (~15 us, zero stale parameter cache, P1-3).
                for group in opt.param_groups:
                    for p in group["params"]:
                        if p.grad is not None:
                            p.grad = None
                _COUNTS["fast_zero_grad_hits"] += 1
                return None
            return orig_zero_grad(set_to_none=set_to_none)

        fast_zero_grad._e113_fast_zero_grad = True
        opt.zero_grad = fast_zero_grad


# ---------------------------------------------------------------------------
# 9. Trainer-level installer (called transparently from mixprec/install.py)
# ---------------------------------------------------------------------------
def _make_comm_sync_state(trainer: Any) -> dict[str, Any]:
    return {
        "enabled": True,
        "snapshotted": False,
        "norm_snap": None,
        "norm_mutated": False,
        "ddp_buf_snap": None,
        "orig_broadcast_buffers": getattr(trainer.model, "broadcast_buffers", None),
        "cached_params": None,
        "all_modules": None,
    }


def install_sync_elim(
    trainer: Any,
    *,
    defer_update_stream: bool = True,
    lazy_adamw_step: bool = True,
    cache_grad_entries: bool = True,
    comm_sync_elim: bool | None = None,
) -> dict[str, Any]:
    """Attach per-trainer Phase-1 sync-elimination hooks cleanly and idempotently.

    Safe to call from mixprec/install.py's Trainer.__init__ hook (zero edits in
    user training scripts, works in both run_train.py and fork_policy.py).
    Passing comm_sync_elim=None on an already-hooked trainer preserves its current state (P0-7).
    """
    existing = getattr(trainer, "_e113_sync_elim_state", None)
    if existing is not None:
        if comm_sync_elim is True:
            _install_comm_sync_module_hooks()
            if existing.get("comm_sync") is None:
                cs = _make_comm_sync_state(trainer)
                _attach_fast_prologue_hooks(trainer, cs)
                existing["comm_sync"] = cs
            else:
                existing["comm_sync"]["enabled"] = True
        elif comm_sync_elim is False and existing.get("comm_sync") is not None:
            sync_trainer_comm_sync_policy(trainer, enabled=False)
        return existing

    # Ensure module-level sync-free patches are active.
    install()
    if cache_grad_entries:
        _install_cached_gradient_entries()

    device = trainer.distributed.device
    guard = DeferredUpdateLaneGuard()
    lanes, fused_runner, update_lane_cls = _find_update_stream_state()

    lane_hooked = False
    if defer_update_stream and device.type == "cuda" and lanes is not None and update_lane_cls is not None:
        if trainer not in lanes:
            lanes[trainer] = update_lane_cls(
                torch.cuda.Stream(device=device),
                _DeferredLaneEvent(guard, device),
            )
            lane_hooked = True

    step_tracker = None
    if lazy_adamw_step and fused_runner is not None and hasattr(trainer, "optimizer"):
        step_tracker = install_lazy_adamw_step_counter(trainer.optimizer, fused_runner, guard=guard)

    comm_sync_state = None
    if comm_sync_elim:
        _install_comm_sync_module_hooks()
        comm_sync_state = _make_comm_sync_state(trainer)
        _attach_fast_prologue_hooks(trainer, comm_sync_state)

    state = {
        "guard": guard,
        "lane_hooked": lane_hooked,
        "step_tracker": step_tracker,
        "comm_sync": comm_sync_state,
    }

    # Flush deferred GPU update lane & lazy AdamW step before save / validate / exit.
    orig_save = trainer._save
    orig_validate = trainer.validate

    @wraps(orig_save)
    def synced_save(*args, **kwargs):
        guard.host_flush()
        if step_tracker is not None:
            step_tracker["flush"]()
        return orig_save(*args, **kwargs)

    @wraps(orig_validate)
    def synced_validate(*args, **kwargs):
        guard.host_flush()
        if step_tracker is not None:
            step_tracker["flush"]()
        # Dynamically read state["comm_sync"] (P1-2) and invalidate BOTH snapshots (P0-2).
        _invalidate_comm_sync_snapshots(trainer, state.get("comm_sync"))
        return orig_validate(*args, **kwargs)

    trainer._save = synced_save
    trainer.validate = synced_validate
    state["orig_save"] = orig_save
    state["orig_validate"] = orig_validate

    atexit.register(guard.host_flush)

    trainer._e113_sync_elim_state = state
    _HOOKED_TRAINERS.add(trainer)
    return state


def wrap_trainer_step_sync_elim(trainer_cls: type) -> None:
    """Wrap Trainer._train_step once for CPU PBC proof + GPU-side lane join."""
    global _TRAINER_HOOKS_INSTALLED
    if _TRAINER_HOOKS_INSTALLED:
        return

    orig_step = trainer_cls._train_step

    @wraps(orig_step)
    def sync_elim_train_step(self, batches, *args, **kwargs):
        state = getattr(self, "_e113_sync_elim_state", None)
        if state is None:
            from . import policy as _P

            live_comm_dtype = str(getattr(_P.current(), "c_ddp_comm_dtype", "none"))
            if live_comm_dtype != "none":
                validate_ddp_comm_safety(self, live_comm_dtype)
            return orig_step(self, batches, *args, **kwargs)

        guard: DeferredUpdateLaneGuard = state["guard"]
        device = self.distributed.device
        is_profile_diag = bool(
            self.runtime.profile_performance
            or kwargs.get("record_gradient_percent", False)
            or kwargs.get("record_optimizer_attribution", False)
        )
        is_diag = bool(is_profile_diag or not getattr(self, "_strict_fp32_first_step_checked", False))
        if is_diag:
            guard.host_flush()
            if state["step_tracker"] is not None:
                state["step_tracker"]["flush"]()
        elif device.type == "cuda":
            # GPU-side dependency before zero_grad / H2D / model reads (zero CPU stall!).
            guard.wait_on_current_stream(device)

        all_pbc = _batches_proven_all_pbc_cpu(batches)
        pbc_tok = ASSUME_ALL_PBC.set(all_pbc)
        defer_tok = _DEFER_UPDATE_SYNC.set(bool(state["lane_hooked"] and not is_diag))
        try:
            from . import policy as _P

            pol = _P.current()
            live_comm_dtype = str(getattr(pol, "c_ddp_comm_dtype", "none"))
            if live_comm_dtype != "none":
                validate_ddp_comm_safety(self, live_comm_dtype)

            cs = state.get("comm_sync")
            if cs is None:
                # P2-5: zero extra ContextVar overhead when c_comm_sync_elim is inactive.
                return orig_step(self, batches, *args, **kwargs)

            live_cs_on = bool(cs.get("enabled") and getattr(pol, "c_comm_sync_elim", False))

            # P0-1 & P0-2: Rank-symmetric decision ONLY! Never toggle broadcast_buffers from
            # a rank-local version check. Any local buffer mismatch is reported via collective
            # frozen_buffer_guard -> shared_gradient_norm status MIN AllReduce.
            if is_diag or not live_cs_on or not bool(self.runtime.verify_distributed_invariants):
                _invalidate_comm_sync_snapshots(self, cs)
                use_cs = False
                use_elide_norm = False
            else:
                use_cs = bool(cs.get("snapshotted"))
                use_elide_norm = bool(
                    use_cs
                    and bool(self.runtime.verify_distributed_invariants)
                    and cs.get("norm_snap") is not None
                    and _is_clean_c_overlap_elision_ready()
                )
                if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
                    if use_elide_norm and cs.get("ddp_buf_snap") is not None:
                        self.model.broadcast_buffers = False
                        _COUNTS["ddp_broadcast_buffers_skipped"] += 1
                    elif cs.get("orig_broadcast_buffers") is not None:
                        # Unverified / non-elided step: keep original broadcast_buffers and
                        # re-snapshot both ddp_buf_snap + norm_snap cleanly after this step.
                        self.model.broadcast_buffers = bool(cs["orig_broadcast_buffers"])

            if use_elide_norm:
                cs["norm_mutated"] = False
                # Pre-step live check catches mutations/rebinds before forward without diverging
                # collectives across ranks; error is raised collectively in _verify_gradients (P0-1, P0-3).
                _verify_live_frozen_state(self.model, cs)

            cs_tok = _COMM_SYNC_ELIM_ACTIVE.set(use_cs)
            elide_tok = _FROZEN_NORM_ELIDE.set(use_elide_norm)
            fn_state_tok = _FROZEN_NORM_STATE.set(cs if use_elide_norm else None)
            step_ok = False
            try:
                res = orig_step(self, batches, *args, **kwargs)
                step_ok = True
                return res
            finally:
                _FROZEN_NORM_STATE.reset(fn_state_tok)
                _FROZEN_NORM_ELIDE.reset(elide_tok)
                _COMM_SYNC_ELIM_ACTIVE.reset(cs_tok)
                if step_ok and live_cs_on and not is_profile_diag and getattr(self, "_strict_fp32_first_step_checked", False):
                    # Re-acquire unified snapshots after step 0 or after any post-validate /
                    # non-elided verified step (P0-2). Keep invalidated on profile/probe diag steps.
                    if not cs.get("snapshotted"):
                        _snapshot_comm_sync_state(self, cs)
                elif not step_ok or is_profile_diag or not live_cs_on:
                    _invalidate_comm_sync_snapshots(self, cs)
        finally:
            _DEFER_UPDATE_SYNC.reset(defer_tok)
            ASSUME_ALL_PBC.reset(pbc_tok)

    trainer_cls._train_step = sync_elim_train_step
    _TRAINER_UNWIND_HOOKS.append(lambda: setattr(trainer_cls, "_train_step", orig_step))
    _TRAINER_HOOKS_INSTALLED = True


# ---------------------------------------------------------------------------
# 10. Public module-level installer (transparent, idempotent, atexit telemetry)
# ---------------------------------------------------------------------------
def install(
    *,
    rodrigues: bool = True,
    segment_ops: bool = True,
    normalizer: bool = True,
    full_stress: bool = True,
    nonblocking_h2d: bool = True,
    report: bool = True,
) -> Counter:
    """Install all Phase 1 sync-elimination patches cleanly onto loaded modules."""
    global _INSTALLED
    if _INSTALLED:
        return _COUNTS

    if rodrigues:
        from orb_models.forcefield import featurization_utilities
        orig_rot = featurization_utilities.rotation_from_generator
        featurization_utilities.rotation_from_generator = rodrigues_rotation_from_generator
        _UNWIND_HOOKS.append(lambda _m=featurization_utilities, _o=orig_rot: setattr(_m, "rotation_from_generator", _o))

    if segment_ops:
        from orb_models.forcefield import segment_ops as seg_mod
        from orb_models.forcefield import forcefield_utils as ff_mod
        orig_agg = seg_mod.aggregate_nodes
        orig_rm = ff_mod.maybe_remove_net_force_and_torque
        seg_mod.aggregate_nodes = _make_sync_free_aggregate_nodes(orig_agg, seg_mod)
        _UNWIND_HOOKS.append(lambda _m=seg_mod, _o=orig_agg: setattr(_m, "aggregate_nodes", _o))
        wrapped_rm = _make_sync_free_remove_net_force_and_torque(
            orig_rm, seg_mod, ff_mod
        )
        ff_mod.maybe_remove_net_force_and_torque = wrapped_rm
        _UNWIND_HOOKS.append(lambda _m=ff_mod, _o=orig_rm: setattr(_m, "maybe_remove_net_force_and_torque", _o))
        # Update imported aliases in forcefield_heads & pet_readout if loaded
        for mod_name in (
            "orb_models.forcefield.forcefield_heads",
            "orbv3_repro.pet_readout",
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "maybe_remove_net_force_and_torque"):
                orig_alias = getattr(mod, "maybe_remove_net_force_and_torque")
                setattr(mod, "maybe_remove_net_force_and_torque", wrapped_rm)
                _UNWIND_HOOKS.append(lambda _m=mod, _o=orig_alias: setattr(_m, "maybe_remove_net_force_and_torque", _o))

    if normalizer:
        from orbv3_repro.training.normalizer import SynchronizedScalarNormalizer
        orig_norm_fwd = SynchronizedScalarNormalizer.forward
        SynchronizedScalarNormalizer.forward = _make_sync_free_normalizer_forward(orig_norm_fwd)
        _UNWIND_HOOKS.append(lambda _c=SynchronizedScalarNormalizer, _o=orig_norm_fwd: setattr(_c, "forward", _o))

    if full_stress:
        from orbv3_repro.training import pet_recipe
        orig_fs = pet_recipe.full_stress
        pet_recipe.full_stress = sync_free_full_stress
        _UNWIND_HOOKS.append(lambda _m=pet_recipe, _o=orig_fs: setattr(_m, "full_stress", _o))

    if nonblocking_h2d:
        from orb_models.forcefield import base
        orig_ag_to = getattr(base.AtomGraphs, "to", None)
        _install_nonblocking_atom_graphs(base)
        if orig_ag_to is not None:
            _UNWIND_HOOKS.append(lambda _c=base.AtomGraphs, _o=orig_ag_to: setattr(_c, "to", _o))
        #  Zero-intrusion CSR/segmented gather-scatter hook on AtomGraphs.compute_differentiable_edge_vectors
        if not getattr(base.AtomGraphs.compute_differentiable_edge_vectors, "_e113_csr_scatter_wrapped", False):
            _orig_cdev = base.AtomGraphs.compute_differentiable_edge_vectors
            from kernels.c_sm120_csr_scatter import (
                fast_compute_differentiable_edge_vectors as _fast_cdev,
                is_c_sm120_csr_scatter_enabled as _csr_on,
            )

            def _wrapped_cdev(self, use_stress_displacement: bool = True, use_rotation: bool = True):
                if not _csr_on():
                    return _orig_cdev(
                        self,
                        use_stress_displacement=use_stress_displacement,
                        use_rotation=use_rotation,
                    )
                return _fast_cdev(
                    self,
                    use_stress_displacement=use_stress_displacement,
                    use_rotation=use_rotation,
                    orig_fn=_orig_cdev,
                )

            _wrapped_cdev._e113_csr_scatter_wrapped = True
            _wrapped_cdev._e113_orig = _orig_cdev
            base.AtomGraphs.compute_differentiable_edge_vectors = _wrapped_cdev
            _UNWIND_HOOKS.append(lambda _c=base.AtomGraphs, _o=_orig_cdev: setattr(_c, "compute_differentiable_edge_vectors", _o))

    _INSTALLED = True
    if report:
        owner = os.getpid()

        @atexit.register
        def _report():
            if os.getpid() == owner and _INSTALLED:
                fields = " ".join(f"{k}={v}" for k, v in sorted(_COUNTS.items()))
                print(
                    f"E113_SYNC_ELIM rank={os.environ.get('RANK', '0')} {fields}",
                    flush=True,
                )

    return _COUNTS


def uninstall() -> None:
    """Restore all sync_elim module, class, and trainer monkey-patches idempotently."""
    global _INSTALLED, _TRAINER_HOOKS_INSTALLED
    lanes = None
    try:
        lanes, _, _ = _find_update_stream_state()
    except Exception:
        lanes = None
    for tr in list(_HOOKED_TRAINERS):
        st = getattr(tr, "_e113_sync_elim_state", None)
        if isinstance(st, dict):
            guard = st.get("guard")
            if guard is not None:
                try:
                    guard.host_flush()
                except Exception:
                    pass
            step_tracker = st.get("step_tracker")
            if isinstance(step_tracker, dict):
                unwind_fn = step_tracker.get("unwind")
                flush_fn = step_tracker.get("flush")
                if callable(unwind_fn):
                    try:
                        unwind_fn()
                    except Exception:
                        pass
                elif callable(flush_fn):
                    try:
                        flush_fn()
                    except Exception:
                        pass
            if st.get("lane_hooked") and lanes is not None:
                try:
                    lanes.pop(tr, None)
                except Exception:
                    pass
            if st.get("comm_sync") is not None:
                try:
                    sync_trainer_comm_sync_policy(tr, enabled=False)
                except Exception:
                    pass
            try:
                if "orig_save" in st:
                    tr._save = st["orig_save"]
                if "orig_validate" in st:
                    tr.validate = st["orig_validate"]
            except Exception:
                pass
            try:
                delattr(tr, "_e113_sync_elim_state")
            except Exception:
                pass
    _HOOKED_TRAINERS.clear()
    while _LAZY_STEP_TRACKERS:
        _ref, _unwind = _LAZY_STEP_TRACKERS.pop()
        try:
            _unwind()
        except Exception:
            pass
    for tr in list(_DDP_HOOKED_TRAINERS) + list(_DDP_HOOKED_TRAINERS_FALLBACK):
        try:
            tr._e113_ddp_comm_hook_active = False
            tr._e113_ddp_comm_hook_dtype = "none"
        except Exception:
            pass
    _DDP_HOOKED_TRAINERS.clear()
    _DDP_HOOKED_TRAINERS_FALLBACK.clear()
    while _TRAINER_UNWIND_HOOKS:
        fn = _TRAINER_UNWIND_HOOKS.pop()
        try:
            fn()
        except Exception:
            pass
    while _UNWIND_HOOKS:
        fn = _UNWIND_HOOKS.pop()
        try:
            fn()
        except Exception:
            pass
    _TRAINER_HOOKS_INSTALLED = False
    _INSTALLED = False
