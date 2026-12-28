"""Fast GPU/vectorized periodic neighbor graph builder for E113 WBM & kappa103.

Zero-intrusion, strict-FP32-exact graph construction matching stock source/orb-models ORB-PET
(`message_graph="orb"`, radius=6.0, max_num_neighbors=120, half_supercell=False) and
accelerating `pet_candidate_graph` (`backend="ase"` -> C++ vesin cell-list).

Exports (reusable by both wbm_fast.py and kappa_batched.py):
  - compute_pbc_radius_graph_fast(...)
  - build_atom_graph_fast(...)
  - build_batched_graphs(...)
  - build_batched_rotated_graphs(...)
  - install_fast_graph(...) / uninstall_fast_graph()
"""
from __future__ import annotations

import contextlib
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@contextlib.contextmanager
def _no_autocast():
    """Disable ambient CPU/CUDA AMP autocast so graph construction math stays exact FP32/FP64."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.amp.autocast(device_type="cpu", enabled=False))
        if torch.cuda.is_available():
            stack.enter_context(torch.amp.autocast(device_type="cuda", enabled=False))
        yield

_MARGIN_CUTOFF = 5e-4
_MARGIN_IMAGE = 5e-4
_WRAP_EPS = 1e-7
_ONE_HOT_118_CPU = torch.eye(118, dtype=torch.float32)

# Cached integer lattices per (start, stop, device_str, dtype)
_LATTICE_LOCK = threading.Lock()
_LATTICE_CACHE: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

# Precomputed CPU integer lattices for N=4 ([-4..4]^3) and outer shell ([-1..1]^3)
_N4_GRID_INT = np.stack(
    np.meshgrid(np.arange(-4, 5), np.arange(-4, 5), np.arange(-4, 5), indexing="ij"),
    axis=-1,
).reshape(-1, 3).astype(np.int64)
_N4_GRID_F32 = _N4_GRID_INT.astype(np.float32)
_N4_GRID_F64 = _N4_GRID_INT.astype(np.float64)
_SHELL_27_INT = np.stack(
    np.meshgrid(np.arange(-1, 2), np.arange(-1, 2), np.arange(-1, 2), indexing="ij"),
    axis=-1,
).reshape(-1, 3).astype(np.int64)


def _get_cached_integer_lattice_readonly(
    start: int, stop: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    dev = torch.device(device)
    key = (start, stop, str(dev), dtype)
    cached = _LATTICE_CACHE.get(key)
    if cached is not None:
        return cached
    with _LATTICE_LOCK:
        cached = _LATTICE_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            n_vals = torch.arange(start, stop + 1, device=dev, dtype=dtype)
            n1, n2, n3 = torch.meshgrid(n_vals, n_vals, n_vals, indexing="ij")
            grid = torch.stack((n1, n2, n3), dim=-1).reshape(-1, 3).contiguous()
        _LATTICE_CACHE[key] = grid
        return grid


def get_cached_integer_lattice(
    start: int, stop: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return _get_cached_integer_lattice_readonly(start, stop, device, dtype).clone()


def cell_to_cellpar_batch(cells: np.ndarray) -> np.ndarray:
    """Vectorized exact equivalent of ase.geometry.cell.cell_to_cellpar for [..., 3, 3]."""
    c = np.asarray(cells, dtype=np.float64)
    single = c.ndim == 2
    if single:
        c = c[None, :, :]
    lengths = np.linalg.norm(c, axis=-1)  # [B, 3]
    a, b, d = lengths[:, 0], lengths[:, 1], lengths[:, 2]
    # Guard zero-length axes (non-periodic / molecular cells) just like ASE cell_to_cellpar
    def _angle(u: np.ndarray, v: np.ndarray, lu: np.ndarray, lv: np.ndarray) -> np.ndarray:
        denom = lu * lv
        safe = denom > 1e-16
        cos_val = np.zeros_like(denom)
        if np.any(safe):
            dot = np.einsum("bi,bi->b", u[safe], v[safe])
            cos_val[safe] = np.clip(dot / denom[safe], -1.0, 1.0)
        out = np.full_like(denom, 90.0)
        if np.any(safe):
            out[safe] = np.degrees(np.arccos(cos_val[safe]))
        return out

    alpha = _angle(c[:, 1], c[:, 2], b, d)
    beta = _angle(c[:, 0], c[:, 2], a, d)
    gamma = _angle(c[:, 0], c[:, 1], a, b)
    res = np.stack((a, b, d, alpha, beta, gamma), axis=-1)
    return res[0] if single else res


def native_allowed_offsets_cpu(
    cell_np: np.ndarray, cutoff: float = 6.0, *, check_boundary: bool = True
) -> Tuple[Optional[np.ndarray], np.ndarray, bool]:
    """Compute exact ORB find_minimal_supercell_translations(cell, cutoff, N=4) on CPU.

    Returns:
      (allowed_11x11x11_bool_or_None, unique_offsets_int64, near_boundary_bool)
    """
    if cutoff > 6.0:
        return None, np.empty((0, 3), dtype=np.int64), True
    c64 = np.asarray(cell_np, dtype=np.float64)
    # Match ORB's float32 cell distance check AND guard float64 boundary margin
    c32 = c64.astype(np.float32)
    dist32 = np.linalg.norm(_N4_GRID_F32 @ c32, axis=1)
    near_boundary = False
    if check_boundary:
        dist64 = np.linalg.norm(_N4_GRID_F64 @ c64, axis=1)
        if bool(np.any(np.abs(dist64 - (cutoff + 1e-4)) <= _MARGIN_IMAGE)):
            near_boundary = True
    mask = dist32 <= (np.float32(cutoff) + np.float32(1e-4))
    core = _N4_GRID_INT[mask]  # [M, 3]
    if core.shape[0] == 0:
        core = np.zeros((1, 3), dtype=np.int64)
    all_off = (core[:, None, :] + _SHELL_27_INT[None, :, :]).reshape(-1, 3)
    # Shift by +5 into [0..10] for O(1) deduplication and lookup table
    shifted = all_off + 5
    if bool((shifted >= 0).all() and (shifted < 11).all()):
        allowed = np.zeros((11, 11, 11), dtype=np.bool_)
        allowed[shifted[:, 0], shifted[:, 1], shifted[:, 2]] = True
        nz = np.argwhere(allowed) - 5
        return allowed, nz.astype(np.int64), near_boundary
    uniq = np.unique(all_off, axis=0)
    return None, uniq.astype(np.int64), near_boundary


def _find_minimal_supercell_fast_torch(
    cell: torch.Tensor, cutoff: float, N: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cached-lattice exact match to featurization_utilities.find_minimal_supercell_translations."""
    if cutoff > 6.0 and N == 4:
        from orb_models.forcefield import featurization_utilities as feat_util
        return feat_util.find_minimal_supercell_translations(cell, cutoff, N=N)
    integer_offsets = get_cached_integer_lattice(-N, N, cell.device, cell.dtype)
    translations = integer_offsets.mm(cell)
    dist = translations.norm(dim=1)
    cutoff_offsets = integer_offsets[dist <= cutoff + 1e-4]
    central = _get_cached_integer_lattice_readonly(-1, 1, cell.device, cell.dtype)
    all_offsets = (cutoff_offsets.unsqueeze(1) + central.unsqueeze(0)).reshape(-1, 3)
    unique_offsets = torch.unique(all_offsets, dim=0)
    return unique_offsets.mm(cell), unique_offsets


def _unwrap_orb_compute_pbc(fn):
    seen = set()
    cur = fn
    while getattr(cur, "_fast_graph_wrapper", False) is True:
        if id(cur) in seen or len(seen) >= 64:
            raise RuntimeError("Cyclic ORB compute_pbc_radius_graph wrapper chain detected")
        seen.add(id(cur))
        cur = getattr(cur, "_orig_compute_pbc", None)
        if cur is None:
            raise RuntimeError("ORB compute_pbc_radius_graph wrapper missing _orig_compute_pbc")
    return cur


def _native_compute_pbc_fn(orig_override=None):
    """Return the true original unpatched ORB compute_pbc_radius_graph (never recurses)."""
    if orig_override is not None:
        return _unwrap_orb_compute_pbc(orig_override)
    from orb_models.forcefield import featurization_utilities as feat_util

    orig = _ORIG_COMPUTE_PBC
    if orig is not None:
        return _unwrap_orb_compute_pbc(orig)
    cur = feat_util.compute_pbc_radius_graph
    if getattr(cur, "_fast_graph_wrapper", False) is True:
        return _unwrap_orb_compute_pbc(cur)
    if cur is compute_pbc_radius_graph_fast:
        raise RuntimeError("ORB compute_pbc_radius_graph hook state corrupted (missing original)")
    return cur


def _check_pbc_supported(pbc_np: np.ndarray) -> None:
    """Match stock source/orb-models atomic_system.py: reject mixed PBC axes."""
    if bool(np.any(pbc_np)) and not bool(np.all(pbc_np)):
        raise NotImplementedError(
            "Mixed periodic boundary conditions (some axes True, some False) are not supported."
        )


def _compute_pbc_radius_graph_knn_exact(
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    radius: float,
    max_number_neighbors: int,
    *,
    edge_method: Optional[str] = None,
    n_workers: int = 1,
    half_supercell: Optional[bool] = None,
    float_dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None,
    _orig_fn=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact cached-lattice fallback matching stock source/orb-models compute_pbc_radius_graph."""
    from orb_models.forcefield import featurization_utilities as feat_util

    pbc_np = pbc.detach().cpu().numpy() if isinstance(pbc, torch.Tensor) else np.asarray(pbc, dtype=np.bool_)
    _check_pbc_supported(pbc_np)

    natoms = int(positions.shape[0])
    eff_half = (natoms >= 5000) if half_supercell is None else bool(half_supercell)
    native_fn = _native_compute_pbc_fn(_orig_fn)

    if eff_half or (edge_method is not None and edge_method not in ("knn_brute_force", "knn_scipy")):
        return native_fn(
            positions=positions,
            cell=cell,
            pbc=pbc,
            radius=radius,
            max_number_neighbors=max_number_neighbors,
            edge_method=edge_method,
            n_workers=n_workers,
            half_supercell=half_supercell,
            float_dtype=float_dtype,
            device=device,
        )

    dev = feat_util.get_device(device)
    positions = positions.to(float_dtype)
    cell = cell.to(float_dtype)
    if natoms == 0:
        return (
            torch.empty((2, 0), dtype=torch.long, device=dev),
            torch.empty((0, 3), dtype=float_dtype, device=dev),
            torch.empty((0, 3), dtype=float_dtype, device=dev),
        )

    is_periodic = bool(torch.any(cell != 0) and bool(np.all(pbc_np)))
    eff_method = edge_method or feat_util.get_default_edge_method(dev, natoms, is_periodic)
    if eff_method != "knn_brute_force":
        return native_fn(
            positions=positions,
            cell=cell,
            pbc=pbc,
            radius=radius,
            max_number_neighbors=max_number_neighbors,
            edge_method=eff_method,
            n_workers=n_workers,
            half_supercell=half_supercell,
            float_dtype=float_dtype,
            device=dev,
        )

    positions = positions.to(dev)
    cell = cell.to(dev)
    if is_periodic:
        translations, integer_offsets = _find_minimal_supercell_fast_torch(cell, float(radius))
        supercell_positions = (positions.unsqueeze(1) + translations.unsqueeze(0)).transpose(0, 1).reshape(-1, 3)
    else:
        supercell_positions = positions
        integer_offsets = torch.zeros((1, 3), device=dev, dtype=float_dtype)

    n_sc = int(supercell_positions.shape[0])
    k = min(max_number_neighbors + 1, n_sc)
    pos_f64 = positions.to(torch.float64)
    sc_f64 = supercell_positions.to(torch.float64)

    max_elems = 64_000_000  # 512 MiB cap for FP64 distance matrix (P1-8)
    if natoms * n_sc <= max_elems:
        distances = torch.cdist(pos_f64, sc_f64)
        distances, sc_recv = torch.topk(distances, k=k, largest=False, sorted=True)
    else:
        chunk_rows = max(1, max_elems // max(1, n_sc))
        dist_chunks = []
        recv_chunks = []
        for start in range(0, natoms, chunk_rows):
            d_c = torch.cdist(pos_f64[start:start + chunk_rows], sc_f64)
            d_k, r_k = torch.topk(d_c, k=k, largest=False, sorted=True)
            dist_chunks.append(d_k)
            recv_chunks.append(r_k)
        distances = torch.cat(dist_chunks, dim=0)
        sc_recv = torch.cat(recv_chunks, dim=0)

    distances = distances.to(float_dtype)
    within = distances[:, 1:] < (radius + 1e-6)
    num_nbr = within.sum(-1)
    sc_recv = sc_recv[:, 1:][within]
    senders = torch.repeat_interleave(torch.arange(natoms, device=dev), num_nbr)
    vectors = supercell_positions[sc_recv] - positions[senders]
    receivers = sc_recv % natoms
    per_edge_offsets = integer_offsets[sc_recv // natoms]
    return torch.stack((senders, receivers), dim=0), vectors, per_edge_offsets


def compute_pbc_radius_graph_fast(
    *,
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    radius: float = 6.0,
    max_number_neighbors: int = 120,
    edge_method: Optional[str] = None,
    n_workers: int = 1,
    device: Optional[torch.device] = None,
    half_supercell: Optional[bool] = None,
    float_dtype: torch.dtype = torch.float32,
    use_vesin: bool = True,
    _orig_fn=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast exact periodic neighbor graph builder (C++ vesin + exact native supercell filter).

    Matches stock source/orb-models ORB `compute_pbc_radius_graph` set-identically (and exact FP32
    vectors) across arbitrary triclinic, tiny-cell (|shift|>1), zero-edge, and large
    supercell crystals, with automatic exact GPU knn_brute_force fallback on boundary/cap ties.
    """
    with _no_autocast():
        return _compute_pbc_radius_graph_fast_impl(
            positions=positions,
            cell=cell,
            pbc=pbc,
            radius=radius,
            max_number_neighbors=max_number_neighbors,
            edge_method=edge_method,
            n_workers=n_workers,
            device=device,
            half_supercell=half_supercell,
            float_dtype=float_dtype,
            use_vesin=use_vesin,
            _orig_fn=_orig_fn,
        )


def _compute_pbc_radius_graph_fast_impl(
    *,
    positions: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    radius: float = 6.0,
    max_number_neighbors: int = 120,
    edge_method: Optional[str] = None,
    n_workers: int = 1,
    device: Optional[torch.device] = None,
    half_supercell: Optional[bool] = None,
    float_dtype: torch.dtype = torch.float32,
    use_vesin: bool = True,
    _orig_fn=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from orb_models.forcefield import featurization_utilities as feat_util

    pbc_np = pbc.detach().cpu().numpy() if isinstance(pbc, torch.Tensor) else np.asarray(pbc, dtype=np.bool_)
    _check_pbc_supported(pbc_np)

    dev = feat_util.get_device(device)
    rad = float(radius)
    natoms = int(positions.shape[0])
    if natoms == 0:
        return (
            torch.empty((2, 0), dtype=torch.long, device=dev),
            torch.empty((0, 3), dtype=float_dtype, device=dev),
            torch.empty((0, 3), dtype=float_dtype, device=dev),
        )

    eff_half = (natoms >= 5000) if half_supercell is None else bool(half_supercell)

    can_vesin = (
        use_vesin
        and (dev.type == "cpu")
        and not eff_half
        and rad <= 6.0
        and float_dtype == torch.float32
        and (edge_method in (None, "knn_brute_force", "knn_scipy"))
    )
    if can_vesin:
        cell_np = cell.detach().cpu().numpy().astype(np.float64, copy=False)
        pos_np = positions.detach().cpu().numpy().astype(np.float64, copy=False)
        det_abs = abs(float(np.linalg.det(cell_np))) if np.isfinite(cell_np).all() else 0.0
        if (
            bool(np.all(pbc_np))
            and np.isfinite(cell_np).all()
            and np.isfinite(pos_np).all()
            and float(np.max(np.abs(pos_np))) <= 500.0
            and float(np.max(np.abs(cell_np))) <= 1000.0
            and det_abs > max(1e-8, float(natoms))
            and float(np.linalg.cond(cell_np)) <= 1000.0
        ):
            pos_f32 = pos_np.astype(np.float32)
            cell_f32 = cell_np.astype(np.float32)
            pos_q64 = pos_f32.astype(np.float64)
            cell_q64 = cell_f32.astype(np.float64)
            allowed, _, near_img_boundary = native_allowed_offsets_cpu(
                cell_q64, cutoff=rad, check_boundary=True
            )
            if allowed is not None and not near_img_boundary:
                try:
                    import vesin
                    nl = vesin.NeighborList(cutoff=rad + _MARGIN_CUTOFF, full_list=True)
                    i_idx, j_idx, shifts = nl.compute(
                        points=pos_q64, box=cell_q64, periodic=True, quantities="ijS"
                    )
                    i_idx = np.asarray(i_idx, dtype=np.int64)
                    j_idx = np.asarray(j_idx, dtype=np.int64)
                    shifts = np.asarray(shifts, dtype=np.int64)
                    if i_idx.shape[0] > 0:
                        s_idx = shifts + 5
                        in_box = ((s_idx >= 0) & (s_idx < 11)).all(axis=1)
                        s_clip = np.clip(s_idx, 0, 10)
                        keep_img = in_box & allowed[s_clip[:, 0], s_clip[:, 1], s_clip[:, 2]]
                        if not bool(keep_img.all()):
                            i_idx = i_idx[keep_img]
                            j_idx = j_idx[keep_img]
                            shifts = shifts[keep_img]
                    if i_idx.shape[0] == 0:
                        return (
                            torch.empty((2, 0), dtype=torch.long, device=dev),
                            torch.empty((0, 3), dtype=float_dtype, device=dev),
                            torch.empty((0, 3), dtype=float_dtype, device=dev),
                        )
                    u_off_np, inv_idx = np.unique(shifts, axis=0, return_inverse=True)
                    u_off_t = torch.as_tensor(u_off_np, dtype=torch.float32, device=dev)
                    pos_dev = positions.to(device=dev, dtype=torch.float32)
                    cell_dev = cell.to(device=dev, dtype=torch.float32)
                    u_trans_t = u_off_t.mm(cell_dev)
                    sc_pos_t = pos_dev[torch.as_tensor(j_idx, dtype=torch.long, device=dev)] + u_trans_t[torch.as_tensor(inv_idx, dtype=torch.long, device=dev)]
                    diff_f64 = (sc_pos_t.to(torch.float64) - pos_dev[torch.as_tensor(i_idx, dtype=torch.long, device=dev)].to(torch.float64)).cpu().numpy()
                    dist_f64 = np.linalg.norm(diff_f64, axis=1)
                    if not bool(np.any(dist_f64 <= 1e-12)) and not bool(np.any(np.abs(dist_f64 - (rad + 1e-6)) <= 1e-4)):
                        keep_rad = dist_f64.astype(np.float32) < np.float32(rad + 1e-6)
                        i_idx = i_idx[keep_rad]
                        j_idx = j_idx[keep_rad]
                        shifts = shifts[keep_rad]
                        dist_f64 = dist_f64[keep_rad]
                        sc_pos_t = sc_pos_t[torch.as_tensor(keep_rad, dtype=torch.bool, device=dev)]
                        counts = np.bincount(i_idx, minlength=natoms)
                        if int(counts.max(initial=0)) < max_number_neighbors:
                            order = np.lexsort(
                                (shifts[:, 2], shifts[:, 1], shifts[:, 0], j_idx, dist_f64, i_idx)
                            )
                            i_idx = i_idx[order]
                            j_idx = j_idx[order]
                            shifts_f32 = shifts[order].astype(np.float32)
                            edge_index = torch.as_tensor(
                                np.stack((i_idx, j_idx), axis=0), dtype=torch.long, device=dev
                            )
                            shifts_t = torch.as_tensor(shifts_f32, dtype=torch.float32, device=dev)
                            ord_t = torch.as_tensor(order, dtype=torch.long, device=dev)
                            vectors_t = sc_pos_t[ord_t] - pos_dev[edge_index[0]]
                            return edge_index, vectors_t, shifts_t
                except Exception:
                    pass

    return _compute_pbc_radius_graph_knn_exact(
        positions=positions,
        cell=cell,
        pbc=pbc,
        radius=rad,
        max_number_neighbors=max_number_neighbors,
        edge_method=edge_method,
        n_workers=n_workers,
        half_supercell=half_supercell,
        float_dtype=float_dtype,
        device=dev,
        _orig_fn=_orig_fn,
    )


def _map_to_pbc_cell_np(positions: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Bit-exact FP64 equivalent of featurization_utilities.map_to_pbc_cell on CPU."""
    pos64 = torch.from_numpy(np.ascontiguousarray(positions, dtype=np.float64))
    cell64 = torch.from_numpy(np.ascontiguousarray(cell, dtype=np.float64))
    frac = torch.linalg.solve(cell64.T, pos64.T).T % 1.0
    return (frac @ cell64).numpy()


def _wrap_and_map_rotations_np(
    orig_pos: np.ndarray, orig_cell: np.ndarray, rotations: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact equivalent of R x (rotate -> ASE wrap_positions -> FP32 -> map_to_pbc_cell)."""
    from ase.geometry import wrap_positions

    n_rot = int(rotations.shape[0])
    n_atoms = int(orig_pos.shape[0])
    wrapped_f32 = np.empty((n_rot, n_atoms, 3), dtype=np.float32)
    cells_r = np.empty((n_rot, 3, 3), dtype=np.float64)
    pbc_true = (True, True, True)
    for r_idx in range(n_rot):
        rt = rotations[r_idx].T
        c_r = orig_cell @ rt
        p_r = orig_pos @ rt
        cells_r[r_idx] = c_r
        w_ase = wrap_positions(p_r, c_r, pbc=pbc_true)
        # Exact atomic_system.py:154-159: map_to_pbc_cell runs in FP64 BEFORE float32 cast!
        pos64_t = torch.from_numpy(np.ascontiguousarray(w_ase, dtype=np.float64))
        cell64_t = torch.from_numpy(np.ascontiguousarray(c_r, dtype=np.float64))
        frac = torch.linalg.solve(cell64_t.T, pos64_t.T).T % 1.0
        wrapped_f32[r_idx] = (frac @ cell64_t).to(torch.float32).numpy()
    return wrapped_f32, cells_r


def build_atom_graph_fast(
    atoms,
    system_config,
    *,
    wrap: bool = True,
    edge_method: Optional[str] = None,
    max_num_neighbors: Optional[int] = None,
    system_id: Optional[int] = None,
    half_supercell: Optional[bool] = None,
    device: Optional[torch.device] = None,
    output_dtype: Optional[torch.dtype] = None,
    graph_construction_dtype: Optional[torch.dtype] = None,
    use_vesin: bool = True,
):
    """Fast drop-in replacement for atomic_system.ase_atoms_to_atom_graphs."""
    with _no_autocast():
        return _build_atom_graph_fast_impl(
            atoms,
            system_config,
            wrap=wrap,
            edge_method=edge_method,
            max_num_neighbors=max_num_neighbors,
            system_id=system_id,
            half_supercell=half_supercell,
            device=device,
            output_dtype=output_dtype,
            graph_construction_dtype=graph_construction_dtype,
            use_vesin=use_vesin,
        )


def _build_atom_graph_fast_impl(
    atoms,
    system_config,
    *,
    wrap: bool = True,
    edge_method: Optional[str] = None,
    max_num_neighbors: Optional[int] = None,
    system_id: Optional[int] = None,
    half_supercell: Optional[bool] = None,
    device: Optional[torch.device] = None,
    output_dtype: Optional[torch.dtype] = None,
    graph_construction_dtype: Optional[torch.dtype] = None,
    use_vesin: bool = True,
):
    from orb_models.forcefield import atomic_system as atomic
    from orb_models.forcefield import featurization_utilities as feat_util
    from orb_models.forcefield.base import AtomGraphs

    dev = feat_util.get_device(device)
    out_dtype = torch.get_default_dtype() if output_dtype is None else output_dtype
    gc_dtype = torch.get_default_dtype() if graph_construction_dtype is None else graph_construction_dtype
    pbc_np = np.asarray(atoms.pbc, dtype=np.bool_)
    _check_pbc_supported(pbc_np)

    info = atoms.info or {}
    has_custom = bool(atoms.constraints) or any(
        info.get(k) is not None
        for k in (
            "node_features", "edge_features", "graph_features",
            "node_targets", "edge_targets", "graph_targets", "system_id",
        )
    )
    if out_dtype == torch.float64 or gc_dtype != torch.float32 or system_config.message_graph != "orb" or has_custom:
        return atomic.ase_atoms_to_atom_graphs(
            atoms,
            system_config=system_config,
            wrap=wrap,
            edge_method=edge_method,
            max_num_neighbors=max_num_neighbors,
            system_id=system_id,
            half_supercell=half_supercell,
            device=dev,
            output_dtype=out_dtype,
            graph_construction_dtype=gc_dtype,
        )

    cap = max_num_neighbors or system_config.max_num_neighbors
    nums = np.asarray(atoms.numbers, dtype=np.int64)
    n_atoms = int(nums.shape[0])
    pos_np = np.asarray(atoms.positions, dtype=np.float64)
    cell_np = np.asarray(atoms.cell.array, dtype=np.float64)
    lattice_np = cell_to_cellpar_batch(cell_np)

    if wrap and bool(np.any(cell_np != 0.0) and np.any(pbc_np)):
        if bool(np.all(pbc_np)) and abs(float(np.linalg.det(cell_np))) > 1e-12:
            pos_np = _map_to_pbc_cell_np(pos_np, cell_np)
        else:
            pos_np = feat_util.map_to_pbc_cell(
                torch.from_numpy(pos_np), torch.from_numpy(cell_np)
            ).numpy()

    pos_t = torch.from_numpy(pos_np)
    cell_t = torch.from_numpy(cell_np)
    pbc_t = torch.from_numpy(pbc_np)
    edge_index, edge_vectors, unit_shifts = compute_pbc_radius_graph_fast(
        positions=pos_t,
        cell=cell_t,
        pbc=pbc_t,
        radius=float(system_config.radius),
        max_number_neighbors=int(cap),
        edge_method=edge_method,
        half_supercell=half_supercell,
        float_dtype=gc_dtype,
        device=dev,
        use_vesin=use_vesin,
    )
    senders, receivers = edge_index[0], edge_index[1]

    atomic_numbers = torch.as_tensor(nums, dtype=torch.long, device=dev)
    custom_nf = atoms.info.get("node_features", {})
    if "atomic_numbers_embedding" in custom_nf:
        emb = custom_nf["atomic_numbers_embedding"].to(device=dev, dtype=out_dtype)
    else:
        emb = torch.nn.functional.one_hot(atomic_numbers, num_classes=118).to(dtype=out_dtype)

    node_feats = {
        **custom_nf,
        "positions": pos_t.to(device=dev, dtype=out_dtype),
        "atomic_numbers": atomic_numbers,
        "atomic_numbers_embedding": emb,
        "atom_identity": torch.arange(n_atoms, dtype=torch.long, device=dev),
    }
    edge_feats = {
        **atoms.info.get("edge_features", {}),
        "vectors": edge_vectors.to(dtype=out_dtype),
        "unit_shifts": unit_shifts.to(dtype=out_dtype),
    }
    graph_feats = {
        **atoms.info.get("graph_features", {}),
        "cell": torch.as_tensor(cell_np, dtype=out_dtype, device=dev).unsqueeze(0),
        "pbc": torch.as_tensor(pbc_np, dtype=torch.bool, device=dev).unsqueeze(0),
        "lattice": torch.as_tensor(lattice_np, dtype=out_dtype, device=dev).unsqueeze(0),
    }
    fix_t = atomic.ase_fix_atoms_to_tensor(atoms)
    if fix_t is not None:
        fix_t = fix_t.to(device=dev)
    tags_arr = atoms.get_tags()
    tags_t = (
        torch.zeros((n_atoms,), dtype=out_dtype, device=dev)
        if tags_arr is None
        else torch.as_tensor(tags_arr, dtype=out_dtype, device=dev)
    )
    return AtomGraphs(
        senders=senders,
        receivers=receivers,
        n_node=torch.tensor([n_atoms], dtype=torch.long, device=dev),
        n_edge=torch.tensor([int(senders.shape[0])], dtype=torch.long, device=dev),
        node_features=node_feats,
        edge_features=edge_feats,
        system_features=graph_feats,
        node_targets={},
        edge_targets={},
        system_targets={},
        fix_atoms=fix_t,
        tags=tags_t,
        radius=system_config.radius,
        max_num_neighbors=torch.tensor([cap], dtype=torch.long, device=dev),
        system_id=(
            torch.tensor([int(system_id)], dtype=torch.long, device=dev)
            if system_id is not None
            else None
        ),
    )


def build_batched_graphs(
    atoms_list: Sequence[Any],
    system_config,
    *,
    device: Optional[torch.device] = None,
    max_num_neighbors: Optional[int] = None,
    wrap: bool = True,
    edge_method: Optional[str] = None,
    half_supercell: Optional[bool] = False,
    use_vesin: bool = True,
):
    """Build a single batched AtomGraphs from a list of ASE Atoms (reusable by kappa103 & WBM)."""
    from orb_models.forcefield.base import batch_graphs

    if not atoms_list:
        raise ValueError("build_batched_graphs requires at least one structure")
    graphs = [
        build_atom_graph_fast(
            atoms,
            system_config=system_config,
            wrap=wrap,
            edge_method=edge_method,
            max_num_neighbors=max_num_neighbors,
            half_supercell=half_supercell,
            device=device,
            use_vesin=use_vesin,
        )
        for atoms in atoms_list
    ]
    if len(graphs) == 1:
        return graphs[0]
    return batch_graphs(graphs)


def _try_shared_rotations_cpu(
    base_calc, atoms, rotations: np.ndarray
) -> Optional[Dict[str, Any]]:
    """Compute vectorized 42-rotation topology & coordinates on CPU with ZERO atoms.copy().

    Returns None if any exact native-parity guard triggers (cutoff boundary, neighbor cap,
    image-selection boundary, skew/large cell, wrapping ambiguity, non-PBC, custom features),
    signaling caller to use exact native fallback for this structure.
    """
    pbc_np = np.asarray(atoms.pbc, dtype=np.bool_)
    _check_pbc_supported(pbc_np)
    if not bool(np.all(pbc_np)):
        return None

    n_atoms = len(atoms)
    if n_atoms == 0:
        return None

    config = base_calc.system_config
    cap = base_calc.max_num_neighbors or config.max_num_neighbors
    eff_half = (n_atoms >= 5000) if base_calc.half_supercell is None else bool(base_calc.half_supercell)
    if (
        config.message_graph != "orb"
        or config.radius != 6.0
        or cap != 120
        or base_calc.edge_method not in (None, "knn_brute_force")
        or eff_half
        or base_calc.model.pair_repulsion is not False
        or torch.get_default_dtype() != torch.float32
    ):
        return None

    try:
        import vesin
    except ImportError:
        return None

    orig_pos = np.asarray(atoms.positions, dtype=np.float64)
    orig_cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if not (np.isfinite(orig_pos).all() and np.isfinite(orig_cell).all()):
        return None
    det_abs = abs(float(np.linalg.det(orig_cell)))
    if float(np.max(np.abs(orig_cell))) > 40.0 or det_abs <= max(1e-8, float(n_atoms)):
        return None
    if float(np.linalg.cond(orig_cell)) > 20.0:
        return None
    info = atoms.info
    if info:
        for key in (
            "node_features", "edge_features", "graph_features",
            "node_targets", "edge_targets", "graph_targets", "system_id",
        ):
            if info.get(key) is not None:
                return None
    if atoms.constraints:
        return None

    allowed, _, near_img_boundary = native_allowed_offsets_cpu(
        orig_cell, cutoff=6.0, check_boundary=True
    )
    if allowed is None or near_img_boundary:
        return None

    canonical = _map_to_pbc_cell_np(orig_pos, orig_cell)
    can_q64 = canonical.astype(np.float32).astype(np.float64)
    cell_q64 = orig_cell.astype(np.float32).astype(np.float64)

    nl = vesin.NeighborList(cutoff=6.0 + _MARGIN_CUTOFF, full_list=True)
    i_idx, j_idx, shifts = nl.compute(
        points=can_q64, box=cell_q64, periodic=True, quantities="ijS"
    )
    i_idx = np.asarray(i_idx, dtype=np.int64)
    j_idx = np.asarray(j_idx, dtype=np.int64)
    shifts = np.asarray(shifts, dtype=np.int64)

    if i_idx.shape[0] > 0:
        dist = np.linalg.norm(
            can_q64[j_idx] - can_q64[i_idx] + shifts @ cell_q64, axis=1
        )
        if bool(np.any(dist <= 1e-4)) or bool(np.any(np.abs(dist - 6.0) <= _MARGIN_CUTOFF)):
            return None
        keep = dist < 6.0
        i_idx = i_idx[keep]
        j_idx = j_idx[keep]
        shifts = shifts[keep]
        dist = dist[keep]
        if int(np.bincount(i_idx, minlength=n_atoms).max(initial=0)) >= cap:
            return None
        order = np.lexsort((shifts[:, 2], shifts[:, 1], shifts[:, 0], j_idx, dist, i_idx))
        i_idx = i_idx[order]
        j_idx = j_idx[order]
        shifts = shifts[order]

    # Exact per-rotation ASE wrap + FP32 cast + map_to_pbc_cell (fixes P0-2!)
    n_rot = int(rotations.shape[0])
    wrapped_r, cells_r = _wrap_and_map_rotations_np(orig_pos, orig_cell, rotations)
    canonical_r = np.einsum("ni,rji->rnj", canonical, rotations)
    cells_t = np.swapaxes(cells_r, 1, 2)
    offsets_r = np.swapaxes(
        np.linalg.solve(cells_t, np.swapaxes(canonical_r - wrapped_r.astype(np.float64), 1, 2)), 1, 2
    )
    rounded_r = np.rint(offsets_r)
    if not np.allclose(offsets_r, rounded_r, rtol=0.0, atol=1e-5):
        return None
    int_off_r = rounded_r.astype(np.int64)
    lattice_r = cell_to_cellpar_batch(cells_r)  # [R, 6]

    # Exact integer image filtering across all R rotations simultaneously
    n_base_edges = int(i_idx.shape[0])
    if n_base_edges > 0:
        shifts_r = shifts[None, :, :] + int_off_r[:, j_idx, :] - int_off_r[:, i_idx, :]  # [R, E, 3]
        idx_r = shifts_r + 5
        in_box = ((idx_r >= 0) & (idx_r < 11)).all(axis=2)
        clip_r = np.clip(idx_r, 0, 10)
        keep_r = in_box & allowed[clip_r[:, :, 0], clip_r[:, :, 1], clip_r[:, :, 2]]  # [R, E]
        counts_r = keep_r.sum(axis=1).astype(np.int64)  # [R]
        total_e = int(counts_r.sum())
        excluded = n_rot * n_base_edges - total_e
        if excluded == 0:
            # Fast path: all R rotations keep all base edges
            senders_flat = np.tile(i_idx, n_rot)
            receivers_flat = np.tile(j_idx, n_rot)
            shifts_flat = shifts_r.reshape(-1, 3)
        else:
            r_ids, e_ids = np.nonzero(keep_r)
            senders_flat = i_idx[e_ids]
            receivers_flat = j_idx[e_ids]
            shifts_flat = shifts_r[r_ids, e_ids]
    else:
        counts_r = np.zeros((n_rot,), dtype=np.int64)
        excluded = 0
        senders_flat = np.empty((0,), dtype=np.int64)
        receivers_flat = np.empty((0,), dtype=np.int64)
        shifts_flat = np.empty((0, 3), dtype=np.int64)

    nums = np.asarray(atoms.numbers, dtype=np.int64)
    tags = atoms.get_tags()
    tags_np = np.zeros((n_atoms,), dtype=np.float32) if tags is None else np.asarray(tags, dtype=np.float32)

    return dict(
        n_rot=n_rot,
        n_atoms=n_atoms,
        numbers=nums,
        tags=tags_np,
        positions_r=wrapped_r.astype(np.float32),      # [R, N, 3]
        cells_r=cells_r.astype(np.float32),            # [R, 3, 3]
        lattice_r=lattice_r.astype(np.float32),        # [R, 6]
        senders_local=senders_flat,                    # [E_tot]
        receivers_local=receivers_flat,                # [E_tot]
        shifts_flat=shifts_flat.astype(np.float32),    # [E_tot, 3]
        n_edge_r=counts_r,                             # [R]
        excluded_edges=excluded,
    )


def build_batched_rotated_graphs(
    base_calc,
    structures: Sequence[Any],
    rotations: np.ndarray,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[Optional[Any], List[int], List[Tuple[int, Any]], Dict[str, int]]:
    """Build ONE pre-batched GPU AtomGraphs for all non-empty rotations of `structures`.

    Returns:
      (nonempty_batch_or_None, nonempty_flat_indices, empty_singleton_pairs, stats_dict)
    where flat index `s * R + r` corresponds to structure `s`, rotation `r`.
    """
    from orb_models.forcefield import atomic_system as atomic
    from orb_models.forcefield.base import AtomGraphs, batch_graphs

    dev = torch.device(base_calc.device if device is None else device)
    rot_f64 = np.asarray(rotations, dtype=np.float64)
    n_rot = int(rot_f64.shape[0])
    cap = int(base_calc.max_num_neighbors or base_calc.system_config.max_num_neighbors)

    stats = dict(
        fast_geometries=0,
        fallback_geometries=0,
        fast_rotations=0,
        fallback_rotations=0,
        excluded_edges=0,
        zero_edge_rotations=0,
    )

    # Fast-packed parts to assemble in ONE GPU transfer + ONE batched sort
    pos_parts: List[np.ndarray] = []
    num_parts: List[np.ndarray] = []
    tag_parts: List[np.ndarray] = []
    id_parts: List[np.ndarray] = []
    cell_parts: List[np.ndarray] = []
    lat_parts: List[np.ndarray] = []
    n_node_parts: List[np.ndarray] = []
    n_edge_parts: List[np.ndarray] = []
    send_parts: List[np.ndarray] = []
    recv_parts: List[np.ndarray] = []
    shift_parts: List[np.ndarray] = []
    edge_graph_parts: List[np.ndarray] = []
    fast_nonempty_flat_indices: List[int] = []

    fallback_nonempty_graphs: List[Tuple[int, Any]] = []
    empty_singletons: List[Tuple[int, Any]] = []

    node_offset = 0
    graph_offset = 0

    for s_idx, atoms in enumerate(structures):
        base_flat = s_idx * n_rot
        packed = _try_shared_rotations_cpu(base_calc, atoms, rot_f64)
        if packed is not None:
            stats["fast_geometries"] += 1
            stats["fast_rotations"] += n_rot
            stats["excluded_edges"] += int(packed["excluded_edges"])
            n_atoms = packed["n_atoms"]
            n_edge_r = packed["n_edge_r"]
            nums = packed["numbers"]
            tags = packed["tags"]
            atom_id = np.arange(n_atoms, dtype=np.int64)

            if bool((n_edge_r > 0).all()):
                # Common case (~99.99%): all R rotations non-empty -> zero per-rotation loop!
                pos_parts.append(packed["positions_r"].reshape(-1, 3))
                num_parts.append(np.tile(nums, n_rot))
                tag_parts.append(np.tile(tags, n_rot))
                id_parts.append(np.tile(atom_id, n_rot))
                cell_parts.append(packed["cells_r"])
                lat_parts.append(packed["lattice_r"])
                n_node_parts.append(np.full((n_rot,), n_atoms, dtype=np.int64))
                n_edge_parts.append(n_edge_r)

                rot_node_offsets = node_offset + np.arange(n_rot, dtype=np.int64) * n_atoms
                edge_rot_offsets = np.repeat(rot_node_offsets, n_edge_r)
                send_parts.append(packed["senders_local"] + edge_rot_offsets)
                recv_parts.append(packed["receivers_local"] + edge_rot_offsets)
                shift_parts.append(packed["shifts_flat"])
                edge_graph_parts.append(
                    np.repeat(graph_offset + np.arange(n_rot, dtype=np.int64), n_edge_r)
                )
                fast_nonempty_flat_indices.extend(range(base_flat, base_flat + n_rot))
                node_offset += n_rot * n_atoms
                graph_offset += n_rot
            else:
                # Split zero-edge rotations into isolated singletons (exact GraphBatcher semantics)
                e_cursor = 0
                for r_idx in range(n_rot):
                    ne = int(n_edge_r[r_idx])
                    if ne == 0:
                        stats["zero_edge_rotations"] += 1
                        num_t = torch.from_numpy(nums.copy())
                        g_empty = AtomGraphs(
                            senders=torch.empty((0,), dtype=torch.long),
                            receivers=torch.empty((0,), dtype=torch.long),
                            n_node=torch.tensor([n_atoms], dtype=torch.long),
                            n_edge=torch.tensor([0], dtype=torch.long),
                            node_features=dict(
                                positions=torch.from_numpy(packed["positions_r"][r_idx].copy()),
                                atomic_numbers=num_t,
                                atomic_numbers_embedding=_ONE_HOT_118_CPU[num_t],
                                atom_identity=torch.arange(n_atoms, dtype=torch.long),
                            ),
                            edge_features=dict(
                                vectors=torch.empty((0, 3), dtype=torch.float32),
                                unit_shifts=torch.empty((0, 3), dtype=torch.float32),
                            ),
                            system_features=dict(
                                cell=torch.from_numpy(packed["cells_r"][r_idx:r_idx + 1].copy()),
                                pbc=torch.ones((1, 3), dtype=torch.bool),
                                lattice=torch.from_numpy(packed["lattice_r"][r_idx:r_idx + 1].copy()),
                            ),
                            node_targets={},
                            edge_targets={},
                            system_targets={},
                            fix_atoms=None,
                            tags=torch.from_numpy(tags.copy()),
                            radius=6.0,
                            max_num_neighbors=torch.tensor([cap], dtype=torch.long),
                            system_id=None,
                        ).to(device=dev, dtype=torch.float32)
                        empty_singletons.append((base_flat + r_idx, g_empty))
                    else:
                        pos_parts.append(packed["positions_r"][r_idx])
                        num_parts.append(nums)
                        tag_parts.append(tags)
                        id_parts.append(atom_id)
                        cell_parts.append(packed["cells_r"][r_idx:r_idx + 1])
                        lat_parts.append(packed["lattice_r"][r_idx:r_idx + 1])
                        n_node_parts.append(np.array([n_atoms], dtype=np.int64))
                        n_edge_parts.append(np.array([ne], dtype=np.int64))
                        send_parts.append(packed["senders_local"][e_cursor:e_cursor + ne] + node_offset)
                        recv_parts.append(packed["receivers_local"][e_cursor:e_cursor + ne] + node_offset)
                        shift_parts.append(packed["shifts_flat"][e_cursor:e_cursor + ne])
                        edge_graph_parts.append(np.full((ne,), graph_offset, dtype=np.int64))
                        fast_nonempty_flat_indices.append(base_flat + r_idx)
                        node_offset += n_atoms
                        graph_offset += 1
                    e_cursor += ne
        else:
            # Exact native fallback for boundary / skew / non-PBC / custom-feature structures
            stats["fallback_geometries"] += 1
            stats["fallback_rotations"] += n_rot
            orig_pos = np.asarray(atoms.positions, dtype=np.float64)
            orig_cell = np.asarray(atoms.cell.array, dtype=np.float64)
            pbc_np = np.asarray(atoms.pbc, dtype=np.bool_)
            _check_pbc_supported(pbc_np)
            eff_half_fb = (len(atoms) >= 5000) if base_calc.half_supercell is None else bool(base_calc.half_supercell)
            can_batched_fb = (
                dev.type == "cuda"
                and torch.get_default_dtype() == torch.float32
                and base_calc.system_config.message_graph == "orb"
                and base_calc.system_config.radius == 6.0
                and not eff_half_fb
                and base_calc.edge_method in (None, "knn_brute_force")
                and 0 < len(atoms) <= 256
                and bool(np.all(pbc_np))
                and np.isfinite(orig_pos).all()
                and np.isfinite(orig_cell).all()
                and abs(float(np.linalg.det(orig_cell))) > 1e-8
                and not atoms.constraints
                and not any(
                    (atoms.info or {}).get(k) is not None
                    for k in ("node_features", "edge_features", "graph_features",
                              "node_targets", "edge_targets", "graph_targets", "system_id")
                )
            )
            used_batched_fb = False
            if can_batched_fb:
                allowed_fb, uniq_off_fb, near_img_fb = native_allowed_offsets_cpu(
                    orig_cell, cutoff=6.0, check_boundary=True
                )
                n_atoms = int(orig_pos.shape[0])
                if (
                    not near_img_fb
                    and uniq_off_fb.shape[0] > 0
                    and (8 * n_rot * int(uniq_off_fb.shape[0]) * n_atoms * n_atoms) <= 512 * 1024 * 1024
                ):
                    wrapped_r, cells_r = _wrap_and_map_rotations_np(orig_pos, orig_cell, rot_f64)
                    with _no_autocast():
                        cells_r_gpu = torch.as_tensor(cells_r.astype(np.float32), device=dev)
                        # Verify ALL R rotated FP32 cells select the EXACT same minimal supercell mask!
                        n4_gpu = _get_cached_integer_lattice_readonly(-4, 4, dev, torch.float32)
                        d_rot_f32 = torch.stack(
                            [n4_gpu.mm(cells_r_gpu[r_i]).norm(dim=-1) for r_i in range(n_rot)], dim=0
                        )
                        mask_rot = d_rot_f32 <= (6.0 + 1e-4)
                        # Also verify rot 0 matches uniq_off_fb (identical supercell set!)
                        if bool((mask_rot == mask_rot[0:1]).all().item()):
                            _, off0_gpu = _find_minimal_supercell_fast_torch(cells_r_gpu[0], 6.0)
                            if (8 * n_rot * int(off0_gpu.shape[0]) * n_atoms * n_atoms) <= 512 * 1024 * 1024:
                                lattice_r = cell_to_cellpar_batch(cells_r)
                                pos_r_gpu = torch.as_tensor(wrapped_r, dtype=torch.float32, device=dev)
                                off_gpu = off0_gpu
                                trans_r = torch.stack([off_gpu.mm(cells_r_gpu[r_i]) for r_i in range(n_rot)], dim=0)
                                used_batched_fb = True
                    if used_batched_fb:
                        # Supercell positions: [R, K, N, 3] -> [R, K*N, 3] (exact native layout!)
                        sc_r = (pos_r_gpu.unsqueeze(1) + trans_r.unsqueeze(2)).reshape(n_rot, -1, 3)
                        dists_r = torch.cdist(pos_r_gpu.double(), sc_r.double())                # [R, N, K*N]
                        k_top = min(cap + 1, int(sc_r.shape[1]))
                        dists_r, sc_recv_r = torch.topk(dists_r, k=k_top, largest=False, sorted=True)
                        within_r = dists_r[:, :, 1:].float() < (6.0 + 1e-6)                     # [R, N, k-1]
                        n_edge_r_gpu = within_r.sum(dim=(1, 2))                                 # [R]
                        n_edge_r_list = n_edge_r_gpu.cpu().tolist()
                        nums_t = torch.as_tensor(np.asarray(atoms.numbers, dtype=np.int64), device=dev)
                        tags_arr = atoms.get_tags()
                        tags_t = (
                            torch.zeros((n_atoms,), dtype=torch.float32, device=dev)
                            if tags_arr is None
                            else torch.as_tensor(tags_arr, dtype=torch.float32, device=dev)
                        )
                        emb_1 = torch.nn.functional.one_hot(nums_t, num_classes=118).to(torch.float32)
                        lat_r_gpu = torch.as_tensor(lattice_r.astype(np.float32), device=dev)
                        atom_id_1 = torch.arange(n_atoms, dtype=torch.long, device=dev)
                        for r_idx in range(n_rot):
                            w_mask = within_r[r_idx]
                            ne = n_edge_r_list[r_idx]
                            if ne == 0:
                                stats["zero_edge_rotations"] += 1
                                g = AtomGraphs(
                                    senders=torch.empty((0,), dtype=torch.long, device=dev),
                                    receivers=torch.empty((0,), dtype=torch.long, device=dev),
                                    n_node=torch.tensor([n_atoms], dtype=torch.long, device=dev),
                                    n_edge=torch.tensor([0], dtype=torch.long, device=dev),
                                    node_features=dict(
                                        positions=pos_r_gpu[r_idx], atomic_numbers=nums_t,
                                        atomic_numbers_embedding=emb_1, atom_identity=atom_id_1,
                                    ),
                                    edge_features=dict(
                                        vectors=torch.empty((0, 3), dtype=torch.float32, device=dev),
                                        unit_shifts=torch.empty((0, 3), dtype=torch.float32, device=dev),
                                    ),
                                    system_features=dict(
                                        cell=cells_r_gpu[r_idx:r_idx + 1],
                                        pbc=torch.ones((1, 3), dtype=torch.bool, device=dev),
                                        lattice=lat_r_gpu[r_idx:r_idx + 1],
                                    ),
                                    node_targets={}, edge_targets={}, system_targets={},
                                    fix_atoms=None, tags=tags_t, radius=6.0,
                                    max_num_neighbors=torch.tensor([cap], dtype=torch.long, device=dev),
                                    system_id=None,
                                )
                                empty_singletons.append((base_flat + r_idx, g))
                            else:
                                num_nbr = w_mask.sum(dim=-1)
                                sc_recv = sc_recv_r[r_idx, :, 1:][w_mask]
                                senders = torch.repeat_interleave(atom_id_1, num_nbr)
                                vectors = sc_r[r_idx][sc_recv] - pos_r_gpu[r_idx][senders]
                                receivers = sc_recv % n_atoms
                                shifts = off_gpu[sc_recv // n_atoms]
                                g = AtomGraphs(
                                    senders=senders, receivers=receivers,
                                    n_node=torch.tensor([n_atoms], dtype=torch.long, device=dev),
                                    n_edge=torch.tensor([ne], dtype=torch.long, device=dev),
                                    node_features=dict(
                                        positions=pos_r_gpu[r_idx], atomic_numbers=nums_t,
                                        atomic_numbers_embedding=emb_1, atom_identity=atom_id_1,
                                    ),
                                    edge_features=dict(vectors=vectors, unit_shifts=shifts),
                                    system_features=dict(
                                        cell=cells_r_gpu[r_idx:r_idx + 1],
                                        pbc=torch.ones((1, 3), dtype=torch.bool, device=dev),
                                        lattice=lat_r_gpu[r_idx:r_idx + 1],
                                    ),
                                    node_targets={}, edge_targets={}, system_targets={},
                                    fix_atoms=None, tags=tags_t, radius=6.0,
                                    max_num_neighbors=torch.tensor([cap], dtype=torch.long, device=dev),
                                    system_id=None,
                                )
                                fallback_nonempty_graphs.append((base_flat + r_idx, g))
            if not used_batched_fb:
                for r_idx, rot in enumerate(rot_f64):
                    a = atoms.copy()
                    a.calc = None
                    a.positions = orig_pos @ rot.T
                    a.set_cell(orig_cell @ rot.T, scale_atoms=False, apply_constraint=False)
                    a.wrap()
                    g = build_atom_graph_fast(
                        a,
                        system_config=base_calc.system_config,
                        max_num_neighbors=base_calc.max_num_neighbors,
                        edge_method=base_calc.edge_method,
                        half_supercell=base_calc.half_supercell,
                        device=dev,
                        use_vesin=False,
                    )
                    if int(g.senders.shape[0]) == 0:
                        stats["zero_edge_rotations"] += 1
                        empty_singletons.append((base_flat + r_idx, g))
                    else:
                        fallback_nonempty_graphs.append((base_flat + r_idx, g))

    fast_batch = None
    if fast_nonempty_flat_indices:
        with _no_autocast():
            pos_all = np.concatenate(pos_parts, axis=0)
            num_all = np.concatenate(num_parts, axis=0)
            tag_all = np.concatenate(tag_parts, axis=0)
            id_all = np.concatenate(id_parts, axis=0)
            cell_all = np.concatenate(cell_parts, axis=0)
            lat_all = np.concatenate(lat_parts, axis=0)
            n_node_all = np.concatenate(n_node_parts, axis=0)
            n_edge_all = np.concatenate(n_edge_parts, axis=0)
            send_all = np.concatenate(send_parts, axis=0)
            recv_all = np.concatenate(recv_parts, axis=0)
            shift_all = np.concatenate(shift_parts, axis=0)
            edge_graph_all = np.concatenate(edge_graph_parts, axis=0)
            n_graphs = int(n_node_all.shape[0])

            # Single H2D transfer for the entire packed super-batch
            pos_gpu = torch.as_tensor(pos_all, dtype=torch.float32, device=dev)
            num_gpu = torch.as_tensor(num_all, dtype=torch.long, device=dev)
            tag_gpu = torch.as_tensor(tag_all, dtype=torch.float32, device=dev)
            id_gpu = torch.as_tensor(id_all, dtype=torch.long, device=dev)
            cell_gpu = torch.as_tensor(cell_all, dtype=torch.float32, device=dev)
            lat_gpu = torch.as_tensor(lat_all, dtype=torch.float32, device=dev)
            pbc_gpu = torch.ones((n_graphs, 3), dtype=torch.bool, device=dev)
            n_node_gpu = torch.as_tensor(n_node_all, dtype=torch.long, device=dev)
            n_edge_gpu = torch.as_tensor(n_edge_all, dtype=torch.long, device=dev)
            send_gpu = torch.as_tensor(send_all, dtype=torch.long, device=dev)
            recv_gpu = torch.as_tensor(recv_all, dtype=torch.long, device=dev)
            shift_gpu = torch.as_tensor(shift_all, dtype=torch.float32, device=dev)
            eg_gpu = torch.as_tensor(edge_graph_all, dtype=torch.long, device=dev)

            # Exact native FP32 contraction via unique_offsets.mm(cell) table gather.
            u_shifts_np, shift_inv_np = np.unique(
                np.rint(shift_all).astype(np.int64), axis=0, return_inverse=True
            )
            u_cnt = int(u_shifts_np.shape[0])
            if u_cnt < 27:
                pad_np = np.zeros((27, 3), dtype=np.float32)
                pad_np[:u_cnt] = u_shifts_np.astype(np.float32)
                u_shifts_gpu = torch.as_tensor(pad_np, device=dev)
            else:
                u_shifts_gpu = torch.as_tensor(u_shifts_np.astype(np.float32), device=dev)
            shift_inv_gpu = torch.as_tensor(shift_inv_np.astype(np.int64), device=dev)
            # Exact N=3, M>=27 SGEMM per graph matching native ORB unique_integer_offsets.mm(cell) bit-for-bit!
            trans_ug = torch.stack([u_shifts_gpu.mm(cell_gpu[g])[:u_cnt] for g in range(n_graphs)], dim=1)
            cell_shift = trans_ug[shift_inv_gpu, eg_gpu]
            vec_gpu = (pos_gpu[recv_gpu] + cell_shift) - pos_gpu[send_gpu]

            # ONE batched GPU sort across ALL rotations & structures (2 argsort launches total!)
            # Because send_gpu is globally unique & monotonic per (graph, sender), sorting by
            # dist_f64 (stable) then send_gpu (stable) matches per-rotation ordered_graph() bit-for-bit!
            dist_f64 = vec_gpu.double().norm(dim=-1)
            order = torch.argsort(dist_f64, stable=True)
            order = order[torch.argsort(send_gpu[order], stable=True)]
            send_gpu = send_gpu[order]
            recv_gpu = recv_gpu[order]
            vec_gpu = vec_gpu[order]
            shift_gpu = shift_gpu[order]

        # One-hot atomic number embedding directly on GPU (avoids 118*N H2D transfer!)
        emb_gpu = torch.nn.functional.one_hot(num_gpu, num_classes=118).to(torch.float32)

        fast_batch = AtomGraphs(
            senders=send_gpu,
            receivers=recv_gpu,
            n_node=n_node_gpu,
            n_edge=n_edge_gpu,
            node_features=dict(
                positions=pos_gpu,
                atomic_numbers=num_gpu,
                atomic_numbers_embedding=emb_gpu,
                atom_identity=id_gpu,
            ),
            edge_features=dict(
                vectors=vec_gpu,
                unit_shifts=shift_gpu,
            ),
            system_features=dict(
                cell=cell_gpu,
                pbc=pbc_gpu,
                lattice=lat_gpu,
            ),
            node_targets={},
            edge_targets={},
            system_targets={},
            fix_atoms=None,
            tags=tag_gpu,
            radius=6.0,
            max_num_neighbors=torch.full((n_graphs,), cap, dtype=torch.long, device=dev),
            system_id=None,
        )

    # Combine fast_batch and any fallback non-empty graphs
    if fast_batch is not None and not fallback_nonempty_graphs:
        return fast_batch, fast_nonempty_flat_indices, empty_singletons, stats
    if fast_batch is None and not fallback_nonempty_graphs:
        return None, [], empty_singletons, stats
    if fast_batch is None:
        fb_indices = [idx for idx, _ in fallback_nonempty_graphs]
        fb_graphs = [g for _, g in fallback_nonempty_graphs]
        combined = fb_graphs[0] if len(fb_graphs) == 1 else batch_graphs(fb_graphs)
        return combined, fb_indices, empty_singletons, stats

    # Merge fast_batch + fallback graphs via batch_graphs
    all_indices = list(fast_nonempty_flat_indices) + [idx for idx, _ in fallback_nonempty_graphs]
    all_graphs = [fast_batch] + [g for _, g in fallback_nonempty_graphs]
    return batch_graphs(all_graphs), all_indices, empty_singletons, stats


# -----------------------------------------------------------------------------
# Reversible global hook for ORB-PET featurization & pet_candidate_graph
# (cleanly usable by both wbm_fast.py and kappa_batched.py!)
# -----------------------------------------------------------------------------
_HOOK_LOCK = threading.Lock()
_ORIG_COMPUTE_PBC = None
_ORIG_PET_CANDIDATE = None
_INSTALLED_ORB_WRAPPER = None
_INSTALLED_PET_WRAPPER = None
_ORB_HOOK_REFS = 0
_PET_HOOK_REFS = 0


def _vesin_available() -> bool:
    try:
        import vesin  # noqa: F401
        return True
    except ImportError:
        return False


def _make_pet_candidate_wrapper(orig_pet):
    def _fast_pet_candidate_graph(atoms, positions, cell, index, vectors, shifts, backend="ase"):
        """Drop-in accelerated pet_candidate_graph replacing slow ASE neighbor_list with C++ vesin."""
        eff_backend = "vesin" if (backend == "ase" and _vesin_available()) else backend
        return orig_pet(atoms, positions, cell, index, vectors, shifts, backend=eff_backend)

    _fast_pet_candidate_graph._fast_graph_wrapper = True  # type: ignore[attr-defined]
    _fast_pet_candidate_graph._orig_pet_candidate = orig_pet  # type: ignore[attr-defined]
    return _fast_pet_candidate_graph


def _make_orb_compute_pbc_wrapper(orig_compute_pbc):
    def _wrapped_compute_pbc_radius_graph(*args, **kwargs):
        # R2-P0-1: explicitly forward closure-captured orig_compute_pbc (immune to reload/uninstall races!)
        return compute_pbc_radius_graph_fast(*args, _orig_fn=orig_compute_pbc, **kwargs)

    _wrapped_compute_pbc_radius_graph._fast_graph_wrapper = True  # type: ignore[attr-defined]
    _wrapped_compute_pbc_radius_graph._orig_compute_pbc = orig_compute_pbc  # type: ignore[attr-defined]
    return _wrapped_compute_pbc_radius_graph


def install_fast_graph(
    *, patch_orb: bool = True, patch_pet_candidate: bool = True
) -> Dict[str, bool]:
    """Install refcounted reversible fast periodic graph hooks into orb_models & orbv3_repro."""
    global _ORIG_COMPUTE_PBC, _ORIG_PET_CANDIDATE, _INSTALLED_ORB_WRAPPER, _INSTALLED_PET_WRAPPER
    global _ORB_HOOK_REFS, _PET_HOOK_REFS
    installed = dict(orb=False, pet_candidate=False)
    with _HOOK_LOCK:
        if patch_orb:
            from orb_models.forcefield import featurization_utilities as feat_util
            if _ORB_HOOK_REFS == 0 or feat_util.compute_pbc_radius_graph is not _INSTALLED_ORB_WRAPPER:
                cur_fn = feat_util.compute_pbc_radius_graph
                true_orig = _unwrap_orb_compute_pbc(cur_fn) if getattr(cur_fn, "_fast_graph_wrapper", False) is True else cur_fn
                _ORIG_COMPUTE_PBC = true_orig
                _INSTALLED_ORB_WRAPPER = _make_orb_compute_pbc_wrapper(true_orig)
                feat_util.compute_pbc_radius_graph = _INSTALLED_ORB_WRAPPER
            _ORB_HOOK_REFS += 1
            installed["orb"] = True
        if patch_pet_candidate:
            try:
                from orbv3_repro import foundation
                if _PET_HOOK_REFS == 0 or foundation.pet_candidate_graph is not _INSTALLED_PET_WRAPPER:
                    cur_pet = foundation.pet_candidate_graph
                    _pet_seen = set()
                    while getattr(cur_pet, "_fast_graph_wrapper", False) is True:
                        if id(cur_pet) in _pet_seen or len(_pet_seen) >= 64:
                            raise RuntimeError("Cyclic PET candidate graph wrapper chain detected")
                        _pet_seen.add(id(cur_pet))
                        cur_pet = getattr(cur_pet, "_orig_pet_candidate")
                    _ORIG_PET_CANDIDATE = cur_pet
                    _INSTALLED_PET_WRAPPER = _make_pet_candidate_wrapper(cur_pet)
                    foundation.pet_candidate_graph = _INSTALLED_PET_WRAPPER
                _PET_HOOK_REFS += 1
                installed["pet_candidate"] = True
            except Exception:
                pass
    return installed


def uninstall_fast_graph(
    *, unpatch_orb: bool = True, unpatch_pet_candidate: bool = True, force: bool = False
) -> None:
    """Decrement refcounts and restore original functions ONLY if we still own the slot (R2-P0-1)."""
    global _ORIG_COMPUTE_PBC, _ORIG_PET_CANDIDATE, _INSTALLED_ORB_WRAPPER, _INSTALLED_PET_WRAPPER
    global _ORB_HOOK_REFS, _PET_HOOK_REFS
    with _HOOK_LOCK:
        if unpatch_orb and _ORB_HOOK_REFS > 0:
            _ORB_HOOK_REFS = 0 if force else (_ORB_HOOK_REFS - 1)
            if _ORB_HOOK_REFS == 0:
                if _ORIG_COMPUTE_PBC is not None:
                    from orb_models.forcefield import featurization_utilities as feat_util
                    if feat_util.compute_pbc_radius_graph is _INSTALLED_ORB_WRAPPER:
                        feat_util.compute_pbc_radius_graph = _ORIG_COMPUTE_PBC
                _ORIG_COMPUTE_PBC = None
                _INSTALLED_ORB_WRAPPER = None
        if unpatch_pet_candidate and _PET_HOOK_REFS > 0:
            _PET_HOOK_REFS = 0 if force else (_PET_HOOK_REFS - 1)
            if _PET_HOOK_REFS == 0:
                if _ORIG_PET_CANDIDATE is not None:
                    try:
                        from orbv3_repro import foundation
                        if foundation.pet_candidate_graph is _INSTALLED_PET_WRAPPER:
                            foundation.pet_candidate_graph = _ORIG_PET_CANDIDATE
                    except Exception:
                        pass
                _ORIG_PET_CANDIDATE = None
                _INSTALLED_PET_WRAPPER = None


@contextlib.contextmanager
def fast_graph_context(*, patch_orb: bool = True, patch_pet_candidate: bool = True):
    """Refcounted context manager safe under nested & concurrent use."""
    inst = install_fast_graph(patch_orb=patch_orb, patch_pet_candidate=patch_pet_candidate)
    try:
        yield inst
    finally:
        uninstall_fast_graph(
            unpatch_orb=bool(inst["orb"]),
            unpatch_pet_candidate=bool(inst["pet_candidate"]),
        )

def build_kappa_graphs_fast(calc: Any, structures: Sequence[Any]) -> List[Any]:
    """`kappa_batched` `graph_builder(calc, chunk) -> list[AtomGraphs]` adapter.

    Builds per-structure AtomGraphs in exact input order using vectorized periodic
    neighbor lists (`build_atom_graph_fast`) while preserving `n_node`, geometry,
    PBC, and calculator graph configuration.
    """
    return [
        build_atom_graph_fast(
            atoms,
            system_config=calc.system_config,
            max_num_neighbors=getattr(calc, "max_num_neighbors", None),
            edge_method=getattr(calc, "edge_method", None),
            half_supercell=getattr(calc, "half_supercell", None),
            device=getattr(calc, "device", None),
        )
        for atoms in structures
    ]
