"""Unified NC -> C unpadded load-balancing lineage for strict-FP32 E113 training.

Lineage design ("一脉相承"):
1. Base layer (`UnpaddedCostModel` + `UnpaddedNCPlanner`):
   - Replaces legacy bucket32 non-additive padded features with exact per-structure
     additive unpadded operator features (atoms n_s, directed edges E_s, 32-key-tile
     attention work Q_tile_s, and CSR quadratic entries Q_csr_s).
   - Packs individual structures (no artificial adjacent-pair constraint) into fixed
     per-rank quotas via Longest-Processing-Time (LPT) greedy initialization followed
     by multi-round vectorized 2-opt min-max makespan & spread refinement and
     anti-monotone physical rank-offset matching.
2. Derived C layer (`UnpaddedCPlanner(UnpaddedNCPlanner)`):
   - Directly inherits `UnpaddedNCPlanner`'s single-wave unpadded cost basis and
     `pack_wave` min-max solver to pack Wave 1 and Wave 2.
   - Extends the base NC strategy with:
     (a) Double-backward (F + B1 + B2) calibrated cost weights including CSR P/dP/dL,
     (b) Per-wave double-backward unpadded activation VRAM ceiling guard, and
     (c) Two-wave (W1 + W2) anti-monotone complementary rank permutation plus joint
         2-wave cumulative-makespan fine-swap refinement prior to DDP all_reduce.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from graph_features import CAPS

RANKS = np.arange(8, dtype=np.int64)
LOWER_BOUNDS = np.concatenate(([1], CAPS[:-1] + 1)).astype(np.float64)
TILE32_CAPS = (np.ceil(CAPS / 32.0) * 32.0).astype(np.float64)


def extract_unpadded_structure_features(
    atoms: np.ndarray,
    edges: np.ndarray,
    counts: np.ndarray,
    maxima: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive exact additive unpadded features (n, E, Q_tile32, Q_csr) from FeatureCache.

    For each structure s and direction d in {S, D}, exact token sum across bins is:
      sum_b counts[s, d, b] * L_bar[s, d, b] == atoms[s] + edges[s].
    Constraining L_bar[s, d, b] in [LOWER_BOUNDS[b], maxima[s, d, b]] via exact linear
    interpolation recovers exact token-sum-consistent per-bin mean lengths.
    """
    n_f = atoms.astype(np.float64)
    e_f = edges.astype(np.float64)
    m = len(n_f)
    cnt = counts.reshape(m, 2, len(CAPS)).astype(np.float64)
    mx = maxima.reshape(m, 2, len(CAPS)).astype(np.float64)

    active = cnt > 0
    lo = np.where(active, LOWER_BOUNDS[None, None, :], 0.0)
    hi = np.where(active, np.maximum(mx, lo), 0.0)

    sum_lo = (cnt * lo).sum(axis=-1)  # [m, 2]
    sum_hi = (cnt * hi).sum(axis=-1)  # [m, 2]
    target = (n_f + e_f)[:, None]     # [m, 2]

    denom = np.maximum(sum_hi - sum_lo, 1e-9)
    theta = np.clip((target - sum_lo) / denom, 0.0, 1.0)[:, :, None]
    l_bar = lo + theta * (hi - lo)    # [m, 2, 16]

    # Exact 32-key-tile padded width for each bin's actual maxima (32 for b=0, 64 for b=1, ...)
    tile_w = np.where(active, np.ceil(hi / 32.0) * 32.0, 0.0)
    q_tile = (cnt * l_bar * tile_w).sum(axis=(1, 2))
    q_csr = (cnt * (l_bar * l_bar)).sum(axis=(1, 2))
    return n_f, e_f, q_tile, q_csr


def _anti_monotone_assign(
    batch_loads: np.ndarray,
    quotas: np.ndarray,
    rank_offsets: np.ndarray,
) -> np.ndarray:
    """Assign heavier batches to faster ranks (smaller rank_offsets) within equal-quota groups.

    Returns permutation `perm` of 0..7 such that physical rank `r` receives batch `perm[r]`,
    minimizing max_r (batch_loads[perm[r]] + rank_offsets[r]).
    """
    perm = np.arange(len(quotas), dtype=np.int64)
    for q in np.unique(quotas):
        grp = np.flatnonzero(quotas == q)
        if len(grp) <= 1:
            continue
        # Fastest ranks (smallest offset) get heaviest batches (largest load)
        ranks_fast_to_slow = grp[np.argsort(rank_offsets[grp], kind="stable")]
        batches_heavy_to_light = grp[np.argsort(-batch_loads[grp], kind="stable")]
        perm[ranks_fast_to_slow] = batches_heavy_to_light
    return perm


class UnpaddedNCPlanner:
    """Base unpadded load-balancing strategy (NC single-wave min-max makespan solver)."""

    def __init__(self, calibration: dict | Path, architecture: str = "direct"):
        raw = (
            json.loads(Path(calibration).read_text())
            if isinstance(calibration, (str, Path))
            else dict(calibration)
        )
        if raw.get("schema") != "e113-unpadded-lineage-calibration-v1":
            raise ValueError("Expected schema 'e113-unpadded-lineage-calibration-v1'")
        self.raw_calibration = raw
        self.architecture = architecture
        self.conservative = architecture == "conservative"

        phase_key = "c" if self.conservative else "nc"
        cfg = raw[phase_key]
        self.beta_0 = float(cfg["beta_0_ms"])
        self.beta_n = float(cfg["beta_atoms_ms"])
        self.beta_e = float(cfg["beta_edges_ms"])
        self.beta_q_tile = float(cfg["beta_q_tile_ms"])
        self.beta_q_csr = float(cfg.get("beta_q_csr_ms", 0.0))
        self.rank_offsets = np.asarray(cfg["rank_offsets_ms"], dtype=np.float64)
        self.max_atoms_per_rank = int(cfg.get("max_atoms_per_rank", 1_000_000))
        self.swap_rounds = int(cfg.get("swap_rounds", 28))
        if self.rank_offsets.shape != (8,) or not np.isfinite(self.rank_offsets).all():
            raise ValueError("Invalid 8-rank hardware offsets in calibration")

    def structure_costs(
        self,
        atoms: np.ndarray,
        edges: np.ndarray,
        counts: np.ndarray,
        maxima: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute additive per-structure GPU cost (ms) and activation memory estimate (bytes)."""
        n_f, e_f, q_tile, q_csr = extract_unpadded_structure_features(
            atoms, edges, counts, maxima
        )
        cost_ms = (
            self.beta_n * n_f
            + self.beta_e * e_f
            + self.beta_q_tile * q_tile
            + self.beta_q_csr * q_csr
        )
        # Unpadded activation bytes proxy (used cleanly by C subclass memory guard; 0 overhead)
        mem_bytes = 4.0 * (16384.0 * n_f + 6144.0 * e_f + (384.0 * q_csr if self.conservative else 0.0))
        return cost_ms, mem_bytes

    def pack_wave(
        self,
        ids: np.ndarray,
        atoms: np.ndarray,
        costs: np.ndarray,
        mem_bytes: np.ndarray,
        *,
        mem_limit_bytes: float = np.inf,
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        """Pack individual structures into 8 fixed-quota rank buckets minimizing max - min load."""
        m = len(ids)
        world = 8
        if m < world:
            raise ValueError("A wave requires at least one structure per rank")
        base_q, extra = divmod(m, world)
        quotas = np.array([base_q + (r < extra) for r in range(world)], dtype=np.int64)

        # Stage A: Singleton LPT (Longest Processing Time first) greedy initialization
        order = np.argsort(-costs, kind="stable")
        buckets: list[list[int]] = [[] for _ in range(world)]
        loads = np.full(world, self.beta_0, dtype=np.float64)
        atom_sums = np.zeros(world, dtype=np.int64)
        mem_sums = np.zeros(world, dtype=np.float64)
        counts_r = np.zeros(world, dtype=np.int64)

        for idx in order.tolist():
            c_val = float(costs[idx])
            a_val = int(atoms[idx])
            m_val = float(mem_bytes[idx])
            best_r = -1
            best_key = (np.inf, np.inf, 99)
            for r in range(world):
                if counts_r[r] >= quotas[r]:
                    continue
                if atom_sums[r] + a_val > self.max_atoms_per_rank:
                    continue
                if mem_sums[r] + m_val > mem_limit_bytes:
                    continue
                key = (loads[r], int(counts_r[r]), r)
                if key < best_key:
                    best_key = key
                    best_r = r
            if best_r < 0:
                # Relax soft memory guard only if strictly needed for feasibility, keep atom cap
                for r in range(world):
                    if counts_r[r] < quotas[r] and atom_sums[r] + a_val <= self.max_atoms_per_rank:
                        key = (loads[r], int(counts_r[r]), r)
                        if key < best_key:
                            best_key = key
                            best_r = r
            if best_r < 0:
                raise ValueError("Wave exceeds per-rank atom budget across all eligible ranks")
            buckets[best_r].append(idx)
            loads[best_r] += c_val
            atom_sums[best_r] += a_val
            mem_sums[best_r] += m_val
            counts_r[best_r] += 1

        pos_arrays = [np.asarray(b, dtype=np.int64) for b in buckets]

        # Stage B: Multi-round vectorized 2-opt min-max & variance swap refinement
        for _ in range(self.swap_rounds):
            r_hi = int(np.argmax(loads))
            r_lo = int(np.argmin(loads))
            gap = float(loads[r_hi] - loads[r_lo])
            if gap <= 1e-4:
                break

            improved = False
            # Try (heaviest, lightest) first, then top-2 vs bottom-2 pairs if stuck
            hi_candidates = np.argsort(-loads, kind="stable")[:2]
            lo_candidates = np.argsort(loads, kind="stable")[:2]
            for rh in hi_candidates.tolist():
                for rl in lo_candidates.tolist():
                    if rh == rl:
                        continue
                    pair_gap = float(loads[rh] - loads[rl])
                    if pair_gap <= 1e-4 or len(pos_arrays[rh]) == 0 or len(pos_arrays[rl]) == 0:
                        continue
                    idx_h = pos_arrays[rh]
                    idx_l = pos_arrays[rl]
                    delta = costs[idx_h][:, None] - costs[idx_l][None, :]  # [Qh, Ql]
                    valid = (delta > 1e-6) & (delta < pair_gap - 1e-6)
                    if not np.any(valid):
                        continue

                    if np.isfinite(mem_limit_bytes):
                        dm = mem_bytes[idx_h][:, None] - mem_bytes[idx_l][None, :]
                        valid &= (mem_sums[rh] - dm <= mem_limit_bytes) & (
                            mem_sums[rl] + dm <= mem_limit_bytes
                        )
                    da = atoms[idx_h][:, None] - atoms[idx_l][None, :]
                    valid &= (atom_sums[rh] - da <= self.max_atoms_per_rank) & (
                        atom_sums[rl] + da <= self.max_atoms_per_rank
                    )
                    if not np.any(valid):
                        continue

                    residual = np.where(valid, np.abs(pair_gap - 2.0 * delta), np.inf)
                    flat_best = int(np.argmin(residual))
                    if not np.isfinite(residual.ravel()[flat_best]):
                        continue
                    i_h, i_l = divmod(flat_best, len(idx_l))
                    sw_h = int(idx_h[i_h])
                    sw_l = int(idx_l[i_l])
                    d_cost = float(costs[sw_h] - costs[sw_l])
                    d_atom = int(atoms[sw_h] - atoms[sw_l])
                    d_mem = float(mem_bytes[sw_h] - mem_bytes[sw_l])

                    pos_arrays[rh][i_h] = sw_l
                    pos_arrays[rl][i_l] = sw_h
                    loads[rh] -= d_cost
                    loads[rl] += d_cost
                    atom_sums[rh] -= d_atom
                    atom_sums[rl] += d_atom
                    mem_sums[rh] -= d_mem
                    mem_sums[rl] += d_mem
                    improved = True
                    break
                if improved:
                    break
            if not improved:
                break

        return pos_arrays, loads, quotas, mem_sums

    def _finalize_slots(
        self,
        ids: np.ndarray,
        pos_arrays: list[np.ndarray],
        perm: np.ndarray,
    ) -> list[list[int]]:
        slots: list[list[int]] = []
        for r in range(8):
            chosen_positions = np.sort(pos_arrays[int(perm[r])])
            slots.append(ids[chosen_positions].tolist())
        return slots

    def assign(self, windows, lookup):
        if len(windows) != 1:
            raise ValueError("UnpaddedNCPlanner expects 1 wave per optimizer step")
        ids = np.asarray(windows[0], dtype=np.int64)
        atoms, edges, counts, maxima = (np.asarray(v, dtype=np.int64) for v in lookup(ids))
        costs, mem_bytes = self.structure_costs(atoms, edges, counts, maxima)
        pos_arrays, loads, quotas, _ = self.pack_wave(ids, atoms, costs, mem_bytes)
        perm = _anti_monotone_assign(loads, quotas, self.rank_offsets)
        return (self._finalize_slots(ids, pos_arrays, perm),)


class UnpaddedCPlanner(UnpaddedNCPlanner):
    """Derived C-stage unpadded balancer built directly on UnpaddedNCPlanner.

    Adds double-backward VRAM ceiling guard, 2-wave (W1 + W2) anti-monotone
    complementary pairing, and joint 2-wave cumulative-makespan fine swaps.
    """

    def __init__(self, calibration: dict | Path, architecture: str = "conservative"):
        if architecture != "conservative":
            raise ValueError("UnpaddedCPlanner is strictly for conservative C stage")
        super().__init__(calibration, architecture="conservative")
        c_cfg = self.raw_calibration["c"]
        self.mem_limit_bytes = float(c_cfg.get("wave_activation_limit_bytes", 48.0 * (1024.0**3)))
        self.joint_swap_rounds = int(c_cfg.get("joint_swap_rounds", 24))

    def assign(self, windows, lookup):
        if len(windows) != 2:
            raise ValueError("UnpaddedCPlanner expects 2 microbatch waves per optimizer step")

        packed = []
        for raw_ids in windows:
            ids = np.asarray(raw_ids, dtype=np.int64)
            atoms, edges, counts, maxima = (np.asarray(v, dtype=np.int64) for v in lookup(ids))
            costs, mem_bytes = self.structure_costs(atoms, edges, counts, maxima)
            pos_arrays, loads, quotas, mem_sums = self.pack_wave(
                ids, atoms, costs, mem_bytes, mem_limit_bytes=self.mem_limit_bytes
            )
            packed.append((ids, atoms, costs, mem_bytes, pos_arrays, loads, quotas, mem_sums))

        (ids1, atoms1, costs1, mem1, pos1, loads1, quotas1, msums1) = packed[0]
        (ids2, atoms2, costs2, mem2, pos2, loads2, quotas2, msums2) = packed[1]

        # Step 1: Map Wave 1 batches against hardware rank_offsets (heaviest W1 -> fastest GPU)
        perm1 = _anti_monotone_assign(loads1, quotas1, self.rank_offsets)
        pos1 = [pos1[int(perm1[r])].copy() for r in range(8)]
        loads1 = loads1[perm1].copy()
        atoms1_r = np.array([int(atoms1[p].sum()) for p in pos1], dtype=np.int64)
        msums1 = msums1[perm1].copy()

        # Step 2: Complementary Wave 2 pairing against (loads1 + rank_offsets)!
        # Physical rank r already carries effective load (loads1[r] + rank_offsets[r]), so
        # _anti_monotone_assign assigns lightest W2 batch to heaviest W1+offset rank!
        eff1 = loads1 + self.rank_offsets
        perm2 = _anti_monotone_assign(loads2, quotas2, eff1)
        pos2 = [pos2[int(perm2[r])].copy() for r in range(8)]
        loads2 = loads2[perm2].copy()
        atoms2_r = np.array([int(atoms2[p].sum()) for p in pos2], dtype=np.int64)
        msums2 = msums2[perm2].copy()

        # Step 3: Joint W1 + W2 cumulative-makespan fine-swap refinement
        # Directly minimizes cumulative 2-wave spread max_r(L1+L2+off) - min_r(L1+L2+off)!
        cum_loads = loads1 + loads2 + self.rank_offsets
        waves_state = [
            (atoms1, costs1, mem1, pos1, loads1, atoms1_r, msums1),
            (atoms2, costs2, mem2, pos2, loads2, atoms2_r, msums2),
        ]

        for _ in range(self.joint_swap_rounds):
            rh = int(np.argmax(cum_loads))
            rl = int(np.argmin(cum_loads))
            gap = float(cum_loads[rh] - cum_loads[rl])
            if gap <= 1e-4:
                break

            best_move = None
            best_res = gap
            for w_idx, (at_w, co_w, me_w, po_w, lo_w, ar_w, ms_w) in enumerate(waves_state):
                idx_h = po_w[rh]
                idx_l = po_w[rl]
                if len(idx_h) == 0 or len(idx_l) == 0:
                    continue
                delta = co_w[idx_h][:, None] - co_w[idx_l][None, :]
                valid = (delta > 1e-6) & (delta < gap - 1e-6)
                if not np.any(valid):
                    continue
                dm = me_w[idx_h][:, None] - me_w[idx_l][None, :]
                valid &= (ms_w[rh] - dm <= self.mem_limit_bytes) & (
                    ms_w[rl] + dm <= self.mem_limit_bytes
                )
                da = at_w[idx_h][:, None] - at_w[idx_l][None, :]
                valid &= (ar_w[rh] - da <= self.max_atoms_per_rank) & (
                    ar_w[rl] + da <= self.max_atoms_per_rank
                )
                if not np.any(valid):
                    continue
                res = np.where(valid, np.abs(gap - 2.0 * delta), np.inf)
                flat = int(np.argmin(res))
                val = float(res.ravel()[flat])
                if val < best_res - 1e-6:
                    ih, il = divmod(flat, len(idx_l))
                    best_res = val
                    best_move = (w_idx, ih, il)

            if best_move is None:
                break
            w_idx, ih, il = best_move
            at_w, co_w, me_w, po_w, lo_w, ar_w, ms_w = waves_state[w_idx]
            swh = int(po_w[rh][ih])
            swl = int(po_w[rl][il])
            dc = float(co_w[swh] - co_w[swl])
            da = int(at_w[swh] - at_w[swl])
            dm = float(me_w[swh] - me_w[swl])

            po_w[rh][ih] = swl
            po_w[rl][il] = swh
            lo_w[rh] -= dc
            lo_w[rl] += dc
            cum_loads[rh] -= dc
            cum_loads[rl] += dc
            ar_w[rh] -= da
            ar_w[rl] += da
            ms_w[rh] -= dm
            ms_w[rl] += dm

        identity_perm = np.arange(8, dtype=np.int64)
        return (
            self._finalize_slots(ids1, pos1, identity_perm),
            self._finalize_slots(ids2, pos2, identity_perm),
        )


def create_unpadded_planner(calibration: dict | Path, architecture: str):
    if architecture == "direct":
        return UnpaddedNCPlanner(calibration, architecture="direct")
    if architecture == "conservative":
        return UnpaddedCPlanner(calibration, architecture="conservative")
    raise ValueError(f"Unsupported architecture {architecture!r}")
