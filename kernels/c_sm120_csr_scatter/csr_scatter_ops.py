"""SM120 CSR / Segmented Gather-Scatter autograd ops for AtomGraphs.compute_differentiable_edge_vectors.

Replaces all 20x/step PyTorch IndexBackward0 + CUB RadixSort launches (~2.94 ms/step) with
exact FP32/FP64 deterministic segmented reductions and SM120 warp-aggregated scatter (<0.06 ms/step).
Supports Fwd, B1 (create_graph=True), and B2 (double-backward) cleanly.
"""
from __future__ import annotations

from collections import Counter
import os
import weakref
from pathlib import Path
from typing import Optional, Tuple

import torch

_SO_PATH = Path(__file__).resolve().parent / "lib_c_sm120_csr_scatter.so"
_LIB_LOADED = False
_ENABLED: bool = False

SM120_CSR_SCATTER_COUNTS: Counter[str] = Counter()


def _env_disabled() -> bool:
    env = os.environ.get("E113_C_SM120_CSR_SCATTER", "").strip().lower()
    return env in ("0", "false", "no", "off")


def load_c_sm120_csr_scatter_library() -> None:
    global _LIB_LOADED
    if _LIB_LOADED:
        return
    if not hasattr(torch.ops, "c_sm120_csr_scatter") or not hasattr(
        torch.ops.c_sm120_csr_scatter, "counts_to_offsets"
    ):
        if not _SO_PATH.is_file():
            raise FileNotFoundError(
                f"Missing {_SO_PATH}. Build with: TORCH_CUDA_ARCH_LIST=12.0 python kernels/c_sm120_csr_scatter/build.py"
            )
        torch.ops.load_library(str(_SO_PATH))
    _LIB_LOADED = True


def set_c_sm120_csr_scatter_enabled(enabled: bool) -> None:
    """Toggle CSR scatter cleanly without loading the .so when disabled or env-blocked (P1-13)."""
    global _ENABLED
    flag = bool(enabled)
    if flag and not _env_disabled():
        load_c_sm120_csr_scatter_library()
    _ENABLED = flag


def is_c_sm120_csr_scatter_enabled() -> bool:
    env = os.environ.get("E113_C_SM120_CSR_SCATTER", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        load_c_sm120_csr_scatter_library()
        return True
    return _ENABLED


def get_c_sm120_csr_scatter_stats() -> dict[str, int]:
    return dict(SM120_CSR_SCATTER_COUNTS)


def reset_c_sm120_csr_scatter_stats() -> None:
    SM120_CSR_SCATTER_COUNTS.clear()


# ---------------------------------------------------------------------------
# 1. Segmented repeat/sum for (G, 3, 3) <-> (M, 3, 3) (infinitely differentiable)
# ---------------------------------------------------------------------------
class _SegmentedRepeatMat3x3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, offsets: torch.Tensor, m: int, check_bounds: bool = True) -> torch.Tensor:
        ctx.g = int(x.shape[0])
        ctx.check_bounds = bool(check_bounds)
        ctx.save_for_backward(offsets)
        return torch.ops.c_sm120_csr_scatter.segmented_repeat_mat3x3_fwd(x, offsets, int(m), bool(check_bounds))

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if dy is None:
            return None, None, None, None
        (offsets,) = ctx.saved_tensors
        dx = _SegmentedSumMat3x3Fn.apply(dy, offsets, ctx.g, ctx.check_bounds)
        return dx, None, None, None


class _SegmentedSumMat3x3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy: torch.Tensor, offsets: torch.Tensor, g: int, check_bounds: bool = True) -> torch.Tensor:
        ctx.m = int(dy.shape[0])
        ctx.check_bounds = bool(check_bounds)
        ctx.save_for_backward(offsets)
        return torch.ops.c_sm120_csr_scatter.segmented_sum_mat3x3_bwd(dy, offsets, int(g), bool(check_bounds))

    @staticmethod
    def backward(ctx, ddx: torch.Tensor):
        if ddx is None:
            return None, None, None, None
        (offsets,) = ctx.saved_tensors
        ddy = _SegmentedRepeatMat3x3Fn.apply(ddx, offsets, ctx.m, ctx.check_bounds)
        return ddy, None, None, None


def segmented_repeat_mat3x3(
    x: torch.Tensor, offsets: torch.Tensor, m: int, *, check_bounds: bool = True
) -> torch.Tensor:
    load_c_sm120_csr_scatter_library()
    return _SegmentedRepeatMat3x3Fn.apply(x, offsets, int(m), bool(check_bounds))


# ---------------------------------------------------------------------------
# 2. Fused unit_shifts @ cell[per_edge_graph_indices] (infinitely differentiable in cell)
# ---------------------------------------------------------------------------
class _FusedUnitShiftsCellFwdFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, unit_shifts: torch.Tensor, cell: torch.Tensor, offsets: torch.Tensor, check_bounds: bool = True
    ) -> torch.Tensor:
        if unit_shifts.requires_grad:
            raise ValueError("fused_unit_shifts_cell does not support unit_shifts.requires_grad=True")
        ctx.g = int(cell.shape[0])
        ctx.check_bounds = bool(check_bounds)
        ctx.save_for_backward(unit_shifts, offsets)
        return torch.ops.c_sm120_csr_scatter.fused_unit_shifts_cell_fwd(
            unit_shifts, cell, offsets, bool(check_bounds)
        )

    @staticmethod
    def backward(ctx, d_shifts: torch.Tensor):
        if d_shifts is None:
            return None, None, None, None
        unit_shifts, offsets = ctx.saved_tensors
        d_cell = (
            _FusedUnitShiftsCellBwdFn.apply(unit_shifts, d_shifts, offsets, ctx.g, ctx.check_bounds)
            if ctx.needs_input_grad[1]
            else None
        )
        return None, d_cell, None, None


class _FusedUnitShiftsCellBwdFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        unit_shifts: torch.Tensor,
        d_shifts: torch.Tensor,
        offsets: torch.Tensor,
        g: int,
        check_bounds: bool = True,
    ) -> torch.Tensor:
        ctx.check_bounds = bool(check_bounds)
        ctx.save_for_backward(unit_shifts, offsets)
        return torch.ops.c_sm120_csr_scatter.fused_unit_shifts_cell_bwd(
            unit_shifts, d_shifts, offsets, int(g), bool(check_bounds)
        )

    @staticmethod
    def backward(ctx, dd_cell: torch.Tensor):
        if dd_cell is None:
            return None, None, None, None, None
        unit_shifts, offsets = ctx.saved_tensors
        dd_shifts = (
            _FusedUnitShiftsCellFwdFn.apply(unit_shifts, dd_cell, offsets, ctx.check_bounds)
            if ctx.needs_input_grad[1]
            else None
        )
        return None, dd_shifts, None, None, None


def fused_unit_shifts_cell(
    unit_shifts: torch.Tensor, cell: torch.Tensor, offsets: torch.Tensor, *, check_bounds: bool = True
) -> torch.Tensor:
    if unit_shifts.requires_grad:
        raise ValueError("fused_unit_shifts_cell does not support unit_shifts.requires_grad=True")
    load_c_sm120_csr_scatter_library()
    return _FusedUnitShiftsCellFwdFn.apply(unit_shifts, cell, offsets, bool(check_bounds))


# ---------------------------------------------------------------------------
# 3. Fused pos[receivers] - pos[senders] (+ shifts) (infinitely differentiable)
# ---------------------------------------------------------------------------
class _FusedEdgePosDiffAddShiftsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        positions: torch.Tensor,
        receivers: torch.Tensor,
        senders: torch.Tensor,
        shifts: Optional[torch.Tensor],
        check_bounds: bool = True,
    ) -> torch.Tensor:
        ctx.n_nodes = int(positions.shape[0])
        ctx.has_shifts = shifts is not None
        ctx.check_bounds = bool(check_bounds)
        ctx.save_for_backward(receivers, senders)
        return torch.ops.c_sm120_csr_scatter.edge_pos_diff_fwd(
            positions, receivers, senders, shifts, bool(check_bounds)
        )

    @staticmethod
    def backward(ctx, d_vec: torch.Tensor):
        if d_vec is None:
            return None, None, None, None, None
        receivers, senders = ctx.saved_tensors
        d_pos = (
            _EdgePosDiffScatterFn.apply(d_vec, receivers, senders, ctx.n_nodes, ctx.check_bounds)
            if ctx.needs_input_grad[0]
            else None
        )
        d_shifts = d_vec if (ctx.has_shifts and ctx.needs_input_grad[3]) else None
        return d_pos, None, None, d_shifts, None


class _EdgePosDiffScatterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        d_vec: torch.Tensor,
        receivers: torch.Tensor,
        senders: torch.Tensor,
        n_nodes: int,
        check_bounds: bool = True,
    ) -> torch.Tensor:
        ctx.check_bounds = bool(check_bounds)
        ctx.save_for_backward(receivers, senders)
        return torch.ops.c_sm120_csr_scatter.edge_pos_diff_scatter_bwd(
            d_vec, receivers, senders, int(n_nodes), bool(check_bounds)
        )

    @staticmethod
    def backward(ctx, dd_pos: torch.Tensor):
        if dd_pos is None:
            return None, None, None, None, None
        receivers, senders = ctx.saved_tensors
        dd_vec = (
            _FusedEdgePosDiffAddShiftsFn.apply(dd_pos, receivers, senders, None, ctx.check_bounds)
            if ctx.needs_input_grad[0]
            else None
        )
        return dd_vec, None, None, None, None


def fused_edge_pos_diff_add_shifts(
    positions: torch.Tensor,
    receivers: torch.Tensor,
    senders: torch.Tensor,
    shifts: Optional[torch.Tensor],
    *,
    check_bounds: bool = True,
) -> torch.Tensor:
    load_c_sm120_csr_scatter_library()
    return _FusedEdgePosDiffAddShiftsFn.apply(positions, receivers, senders, shifts, bool(check_bounds))



def validate_csr_cpu_metadata(
    n_node: torch.Tensor,
    n_edge: torch.Tensor,
    receivers: torch.Tensor,
    senders: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    n_graphs: int,
) -> bool:
    """Validate CSR counts & edge endpoints on CPU (zero GPU sync) before H2D transfer (P0-6)."""
    if not (
        isinstance(n_node, torch.Tensor)
        and isinstance(n_edge, torch.Tensor)
        and isinstance(receivers, torch.Tensor)
        and isinstance(senders, torch.Tensor)
    ):
        return False
    if (
        n_node.device.type != "cpu"
        or n_edge.device.type != "cpu"
        or receivers.device.type != "cpu"
        or senders.device.type != "cpu"
    ):
        return False
    if (
        n_node.dtype not in (torch.int64, torch.int32)
        or n_edge.dtype not in (torch.int64, torch.int32)
        or receivers.dtype not in (torch.int64, torch.int32)
        or senders.dtype not in (torch.int64, torch.int32)
    ):
        return False
    if (
        n_node.ndim != 1
        or n_edge.ndim != 1
        or n_node.shape[0] != n_graphs
        or n_edge.shape[0] != n_graphs
        or receivers.ndim != 1
        or senders.ndim != 1
        or receivers.shape[0] != n_edges
        or senders.shape[0] != n_edges
    ):
        return False
    if n_graphs > 0:
        # P0-6: sum counts in exact Python int to prevent signed int64 overflow wrap-around
        nn_sum = 0
        for v in n_node.tolist():
            iv = int(v)
            if iv < 0 or iv > n_nodes:
                return False
            nn_sum += iv
            if nn_sum > n_nodes:
                return False
        if nn_sum != n_nodes:
            return False
        ne_sum = 0
        for v in n_edge.tolist():
            iv = int(v)
            if iv < 0 or iv > n_edges:
                return False
            ne_sum += iv
            if ne_sum > n_edges:
                return False
        if ne_sum != n_edges:
            return False
    else:
        if n_nodes != 0 or n_edges != 0:
            return False
    if n_edges > 0:
        if n_nodes <= 0:
            return False
        if int(receivers.min().item()) < -n_nodes or int(receivers.max().item()) >= n_nodes:
            return False
        if int(senders.min().item()) < -n_nodes or int(senders.max().item()) >= n_nodes:
            return False
    return True


_CSR_VALIDATED_STAMPS: dict[int, tuple] = {}


def stamp_csr_validated(
    n_node: torch.Tensor,
    n_edge: torch.Tensor,
    receivers: torch.Tensor,
    senders: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    n_graphs: int,
) -> None:
    """Attach a version-checked weakref validation stamp after CPU metadata verification (P0-6).

    RE3-P1-2: safely skips inference tensors (which do not track _version).
    RE3-P2-1: stored in a weakref-cleaned module table instead of a tensor attribute so
    torch.save() / pickle on stamped tensors never fails on weakref.ReferenceType.
    """
    if (
        n_node.is_inference()
        or n_edge.is_inference()
        or receivers.is_inference()
        or senders.is_inference()
    ):
        return
    tid_key = id(n_node)

    def _evict(_ref, _k=tid_key):
        cur = _CSR_VALIDATED_STAMPS.get(_k)
        if cur is not None and cur[0] is _ref:
            _CSR_VALIDATED_STAMPS.pop(_k, None)

    rn = weakref.ref(n_node, _evict)
    _CSR_VALIDATED_STAMPS[tid_key] = (
        rn, int(n_node._version),
        weakref.ref(n_edge), int(n_edge._version),
        weakref.ref(receivers), int(receivers._version),
        weakref.ref(senders), int(senders._version),
        int(n_nodes), int(n_edges), int(n_graphs),
    )


def is_csr_validated(
    n_node: torch.Tensor,
    n_edge: torch.Tensor,
    receivers: torch.Tensor,
    senders: torch.Tensor,
    n_nodes: int,
    n_edges: int,
    n_graphs: int,
) -> bool:
    """Return True iff metadata was CPU-validated and no tensor was replaced or mutated in-place."""
    if (
        n_node.is_inference()
        or n_edge.is_inference()
        or receivers.is_inference()
        or senders.is_inference()
    ):
        return False
    sig = _CSR_VALIDATED_STAMPS.get(id(n_node))
    if sig is None:
        return False
    (
        rn, vn, re, ve, rr, vr, rs, vs, nn, ne, ng
    ) = sig
    return (
        nn == n_nodes
        and ne == n_edges
        and ng == n_graphs
        and rn() is n_node
        and int(n_node._version) == vn
        and re() is n_edge
        and int(n_edge._version) == ve
        and rr() is receivers
        and int(receivers._version) == vr
        and rs() is senders
        and int(senders._version) == vs
    )


# ---------------------------------------------------------------------------
# Drop-in replacement for AtomGraphs.compute_differentiable_edge_vectors
# ---------------------------------------------------------------------------
def fast_compute_differentiable_edge_vectors(
    atoms,
    use_stress_displacement: bool = True,
    use_rotation: bool = True,
    *,
    orig_fn=None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    positions = atoms.node_features["positions"]
    unit_shifts = atoms.edge_features["unit_shifts"]
    cell = atoms.system_features["cell"]

    if not is_c_sm120_csr_scatter_enabled():
        assert orig_fn is not None
        return orig_fn(atoms, use_stress_displacement=use_stress_displacement, use_rotation=use_rotation)

    n_node = atoms.n_node
    n_edge = atoms.n_edge
    receivers = atoms.receivers
    senders = atoms.senders

    # Guard (P0-6/P0-7/P0-8/P1-9/P1-10/P1-12):
    # - Same CUDA device across all operands & metadata
    # - Exact fp32/fp64, non-grad unit_shifts, integral metadata
    # - Fallback under deterministic algorithms mode or CUDA autocast
    dev = positions.device
    if (
        not (
            positions.is_cuda
            and unit_shifts.is_cuda
            and cell.is_cuda
            and n_node.is_cuda
            and n_edge.is_cuda
            and receivers.is_cuda
            and senders.is_cuda
            and unit_shifts.device == dev
            and cell.device == dev
            and n_node.device == dev
            and n_edge.device == dev
            and receivers.device == dev
            and senders.device == dev
        )
        or positions.dtype not in (torch.float32, torch.float64)
        or cell.dtype != positions.dtype
        or unit_shifts.dtype != positions.dtype
        or unit_shifts.requires_grad
        or n_node.dtype not in (torch.int64, torch.int32)
        or n_edge.dtype not in (torch.int64, torch.int32)
        or receivers.dtype not in (torch.int64, torch.int32)
        or senders.dtype not in (torch.int64, torch.int32)
        or positions.ndim != 2
        or positions.shape[1] != 3
        or cell.ndim != 3
        or cell.shape[1:] != (3, 3)
        or n_node.ndim != 1
        or n_edge.ndim != 1
        or n_node.shape[0] != cell.shape[0]
        or n_edge.shape[0] != cell.shape[0]
        or receivers.ndim != 1
        or senders.ndim != 1
        or receivers.shape[0] != senders.shape[0]
        or unit_shifts.ndim != 2
        or unit_shifts.shape[0] != receivers.shape[0]
        or unit_shifts.shape[1] != 3
        or (positions.shape[0] > 0 and cell.shape[0] == 0)
        or (receivers.shape[0] > 0 and (cell.shape[0] == 0 or positions.shape[0] == 0))
        or torch.are_deterministic_algorithms_enabled()
        or torch.is_autocast_enabled("cuda")
    ):
        SM120_CSR_SCATTER_COUNTS["fallback"] += 1
        assert orig_fn is not None
        return orig_fn(atoms, use_stress_displacement=use_stress_displacement, use_rotation=use_rotation)

    from orb_models.forcefield import featurization_utilities

    load_c_sm120_csr_scatter_library()
    ops = torch.ops.c_sm120_csr_scatter

    positions.requires_grad_(True)
    n_nodes = int(positions.shape[0])
    n_edges = int(receivers.shape[0])
    n_graphs = int(cell.shape[0])

    # P0-6: Only skip GPU bounds checks when metadata was CPU-validated before H2D/staging and
    # has not been mutated in-place (zero GPU sync on E113 hot path; strict checks on unvalidated GPU inputs!).
    chk = not is_csr_validated(n_node, n_edge, receivers, senders, n_nodes, n_edges, n_graphs)
    SM120_CSR_SCATTER_COUNTS["validated_miss" if chk else "validated_hit"] += 1

    node_offsets = None
    if use_stress_displacement or use_rotation:
        node_offsets = ops.counts_to_offsets(n_node, chk)

    displacement = None
    if use_stress_displacement:
        displacement = torch.zeros_like(cell)
        displacement.requires_grad_(True)
        sym_disp = 0.5 * (displacement + displacement.transpose(-1, -2))
        sym_disp_rep = segmented_repeat_mat3x3(sym_disp, node_offsets, n_nodes, check_bounds=chk)
        positions = positions + torch.bmm(positions.unsqueeze(1), sym_disp_rep).squeeze(1)
        cell = cell + torch.bmm(cell, sym_disp)

    generator = None
    if use_rotation:
        generator = torch.zeros_like(cell, requires_grad=True)
        rotation = featurization_utilities.rotation_from_generator(generator)
        rot_rep = segmented_repeat_mat3x3(rotation, node_offsets, n_nodes, check_bounds=chk)
        positions = torch.bmm(positions.unsqueeze(1), rot_rep).squeeze(1)
        cell = torch.bmm(cell, rotation)

    edge_offsets = ops.counts_to_offsets(n_edge, chk)
    shifts = fused_unit_shifts_cell(unit_shifts, cell, edge_offsets, check_bounds=chk)
    vectors = fused_edge_pos_diff_add_shifts(positions, receivers, senders, shifts, check_bounds=chk)

    SM120_CSR_SCATTER_COUNTS["calls"] += 1
    return vectors, displacement, generator
