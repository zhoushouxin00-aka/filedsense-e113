"""Static CSR Bucket Selector & Isolated Dummy-Subgraph Padder for E113 CUDA Graphs.

Maps variable-size OMat24 microbatches (N_real, E_real, S/D CSR layouts) onto a
compact static 2D bucket (N_b, E_b, B_gt64, B_gt32, Q_b) such that:
  1. Every kernel in the 16-layer C-stage backbone (c_bf16c_attn, c_b2_precise,
     c_fast_blocks, encoder, heads, B1, B2) sees 100% STATIC tensor shapes AND
     100% STATIC launch grid dimensions (n_gt128=0, n_gt64=B_gt64, n_gt32=B_gt32,
     n_nodes=N_b, n_edges=E_b, quad_total=Q_b).
  2. Dummy nodes [N_real, N_b) and dummy edges [E_real, E_b) form a 100% isolated
     disconnected subgraph (dummy self-loop edges on dummy nodes, cutoff=0 via
     unit_shifts=(7,0,0), finite log_cutoff=log(eps), reverse[e]=e, valid=False).
  3. Every edge e in [0, E_b) appears in EXACTLY ONE CSR window (zero unvisited
     edges -> zero risk of uninitialized memory in grad_qkv/context/grad_bias).
  4. Real atoms with L_c <= 32 may be safely promoted into w64 (L <= 64) if the
     w32 slot overflows (exact in c_attn_fwd/b1/b2), keeping avg E-padding <2.5%
     and avg N-padding <7% with ~100% hit rate across OMat24 batches.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class BucketSpec:
    """Static shape & CSR grid contract for one captured CUDA Graph bucket."""
    n_nodes: int          # Static N_b (multiple of n_step, e.g. 64)
    n_edges: int          # Static E_b (multiple of e_step, e.g. 1024)
    b_gt64: int           # Static n_gt64 (w128 CTA count = b_gt64, n_gt128 = 0)
    b_gt32: int           # Static n_gt32 (w64 CTA count = b_gt32 - b_gt64, w32 = n_nodes - b_gt32)
    quad_total: int       # Static Q_b (P_saved / dP / dL buffer length = Q_b * 8)
    n_graphs: int         # Static B_g (e.g. max_structures_per_batch = 32, +1 dummy graph = 33)

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.n_nodes, self.n_edges, self.n_graphs)


class PaddedCSRPack(NamedTuple):
    """Host-side packed int32 CSR arrays ready for single non-blocking H2D DMA."""
    row_ptr: np.ndarray        # [N_b + 1], int32
    csr_edges: np.ndarray      # [E_b], int32
    center_order: np.ndarray   # [N_b], int32
    quad_ptr: np.ndarray       # [N_b + 1], int32
    n_promoted_w32: int        # Diagnostic: real w32 atoms promoted to w64


def _plan_dummy_edge_nodes(
    *,
    dummy_e: int,
    dummy_n: int,
    n_real: int,
    s_gt64: int,
    s_gt32: int,
    d_gt64: int,
    d_gt32: int,
    b_gt64: int,
    b_gt32: int,
    n_b: int,
) -> tuple[int, int] | None:
    """Compute feasible (n_w32_edge_dummies, n_w64_edge_dummies) for BOTH S and D.

    Returns None iff no assignment of dummy edges (<=31 edges/node in w32 or
    <=63 edges/node in w64) satisfies all tier capacities for both S and D.
    Sharing this exact planner between select_bucket() and
    build_padded_csr_and_dummy_edges() guarantees zero assertion mismatches.
    """
    if b_gt64 < max(s_gt64, d_gt64):
        return None
    w64_cap = b_gt32 - b_gt64
    w32_cap = n_b - b_gt32
    if w64_cap < 0 or w32_cap < 0:
        return None

    # Free w32 dummy slots available across BOTH S and D without forcing extra promotion.
    free_w32_s = max(0, w32_cap - (n_real - s_gt32))
    free_w32_d = max(0, w32_cap - (n_real - d_gt32))
    w32_edge_cap = min(free_w32_s, free_w32_d)

    # Prefer placing dummy edges in w32 (cheap 32-wide CTAs) up to w32_edge_cap,
    # spilling any remainder into w64 (63 edges/node). If that consumes too many
    # dummy nodes (leaving insufficient zero-degree dummies), fall back to compact
    # w64 packing (0 w32 edge dummies, ceil(dummy_e / 63) w64 edge dummies).
    candidates: list[tuple[int, int]] = []
    if dummy_e == 0:
        candidates.append((0, 0))
    else:
        n_w32 = min(w32_edge_cap, (dummy_e + 30) // 31)
        rem = max(0, dummy_e - 31 * n_w32)
        n_w64 = (rem + 62) // 63 if rem > 0 else 0
        candidates.append((n_w32, n_w64))
        if n_w32 > 0:
            candidates.append((0, (dummy_e + 62) // 63))

    for n_w32, n_w64 in candidates:
        if n_w32 > w32_cap or (n_w32 + n_w64) > dummy_n:
            continue
        if (31 * n_w32 + 63 * n_w64) < dummy_e:
            continue
        d_zero = dummy_n - n_w32 - n_w64
        feasible = True
        for o_gt64, o_gt32 in ((s_gt64, s_gt32), (d_gt64, d_gt32)):
            r_w128 = o_gt64
            r_w64 = o_gt32 - o_gt64
            r_w32 = n_real - o_gt32
            free_t0 = b_gt64 - r_w128
            kept_r_w32 = min(r_w32, w32_cap - n_w32)
            promoted_r_w32 = r_w32 - kept_r_w32
            need_d32_zero = w32_cap - kept_r_w32 - n_w32
            mid_pool = r_w64 + promoted_r_w32 + n_w64
            # Excess mid_pool items (all L <= 64) may safely promote into spare w128 slots!
            prom_t0 = max(0, mid_pool - w64_cap)
            need_d128_zero = free_t0 - prom_t0
            if (
                free_t0 < 0
                or need_d32_zero < 0
                or need_d128_zero < 0
                or (need_d128_zero + need_d32_zero) > d_zero
            ):
                feasible = False
                break
        if feasible:
            return n_w32, n_w64
    return None


def select_bucket(
    *,
    n_real: int,
    e_real: int,
    n_graphs_real: int,
    s_gt128: int,
    s_gt64: int,
    s_gt32: int,
    s_quad: int,
    d_gt128: int,
    d_gt64: int,
    d_gt32: int,
    d_quad: int,
    e_step: int = 1024,
    n_step: int = 64,
    e_max: int = 38912,
    n_max: int = 1024,
    n_graphs_static: int = 33,
) -> BucketSpec | None:
    """Choose the tightest static BucketSpec that fits BOTH S and D CSR layouts.

    Returns None when the microbatch exceeds static bounds (triggers clean eager
    fallback; e.g., if max_len > 128 or E > e_max or N > n_max).
    """
    if s_gt128 > 0 or d_gt128 > 0:
        return None
    if n_real < 1 or e_real < 0 or n_graphs_real < 1 or n_graphs_real >= n_graphs_static:
        return None

    e_b = max(e_step, int(math.ceil(max(e_real, 1) / e_step) * e_step))
    if e_b > e_max:
        return None

    dummy_e = e_b - e_real
    # Each dummy graph slot [n_graphs_real .. n_graphs_static - 1] must own >= 1
    # dummy node so n_node[g] >= 1 everywhere (preventing 0/0 in ef/n and vol/n).
    n_dummy_graphs = n_graphs_static - n_graphs_real
    dummy_n_for_e = max(n_dummy_graphs, (dummy_e + 62) // 63 if dummy_e > 0 else 1)

    req_quad = max(s_quad, d_quad)
    # Worst-case quad contribution of dummy nodes: dummy_e edges grouped <= 63/node
    # -> at most ceil(dummy_e/63) * 64^2 + dummy_n_total.
    dummy_quad_bound = (
        (dummy_e // 63) * 4096
        + (((dummy_e % 63) + 1) ** 2 if (dummy_e % 63) else 0)
        + n_max
    )

    cand_n = int(math.ceil((n_real + dummy_n_for_e) / n_step) * n_step)
    q_b = int(64 * e_b)
    if req_quad + dummy_quad_bound > q_b:
        return None

    while cand_n <= n_max:
        b_gt64 = int(math.ceil(cand_n * 0.25))
        b_gt32 = int(math.ceil(cand_n * 0.85))
        dummy_n = cand_n - n_real
        if dummy_n >= n_dummy_graphs and _plan_dummy_edge_nodes(
            dummy_e=dummy_e,
            dummy_n=dummy_n,
            n_real=n_real,
            s_gt64=s_gt64,
            s_gt32=s_gt32,
            d_gt64=d_gt64,
            d_gt32=d_gt32,
            b_gt64=b_gt64,
            b_gt32=b_gt32,
            n_b=cand_n,
        ) is not None:
            return BucketSpec(
                n_nodes=cand_n,
                n_edges=e_b,
                b_gt64=b_gt64,
                b_gt32=b_gt32,
                quad_total=q_b,
                n_graphs=n_graphs_static,
            )
        cand_n += n_step
    return None


def build_padded_csr_and_dummy_edges(
    senders_real: np.ndarray,
    receivers_real: np.ndarray,
    n_real: int,
    spec: BucketSpec,
    *,
    s_csr_edges_real: np.ndarray | None = None,
    d_csr_edges_real: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, PaddedCSRPack, PaddedCSRPack]:
    """Construct static-padded senders/receivers and S/D CSR tables on CPU.

    Dummy edges e in [E_real, E_b) are self-loops (c_d, c_d) on dummy nodes
    c_d in [N_real, N_b), so BOTH S and D layouts have identical dummy degrees
    and zero real-dummy crosstalk.
    """
    if senders_real.ndim != 1 or receivers_real.ndim != 1 or senders_real.size != receivers_real.size:
        raise ValueError("senders_real and receivers_real must be 1D arrays of equal length")
    if not (np.issubdtype(senders_real.dtype, np.integer) and np.issubdtype(receivers_real.dtype, np.integer)):
        raise ValueError("senders_real and receivers_real must have integer dtype")
    e_real = int(senders_real.size)
    n_b, e_b = spec.n_nodes, spec.n_edges
    if n_real < 0 or n_real > n_b or e_real < 0 or e_real > e_b:
        raise ValueError(f"Real graph (n={n_real}, e={e_real}) exceeds bucket ({n_b}, {e_b})")
    if e_real > 0:
        if n_real == 0:
            raise ValueError("Non-empty edge list with n_real=0")
        if int(senders_real.min()) < 0 or int(senders_real.max()) >= n_real:
            raise ValueError("senders_real contains out-of-range node index")
        if int(receivers_real.min()) < 0 or int(receivers_real.max()) >= n_real:
            raise ValueError("receivers_real contains out-of-range node index")
    dummy_e = e_b - e_real
    dummy_n = n_b - n_real

    def _real_degrees(ep: np.ndarray) -> tuple[np.ndarray, int, int]:
        deg = np.bincount(ep, minlength=n_real).astype(np.int32, copy=False)
        lengths = deg + 1
        if n_real > 0 and int(lengths.max()) > 128:
            raise ValueError(f"Real node neighborhood length {int(lengths.max())} > 128 (unsupported by w128 kernel)")
        g64 = int(np.count_nonzero(lengths > 64))
        g32 = int(np.count_nonzero(lengths > 32))
        return deg, g64, g32

    s_deg_r, s_g64, s_g32 = _real_degrees(senders_real)
    d_deg_r, d_g64, d_g32 = _real_degrees(receivers_real)

    plan = _plan_dummy_edge_nodes(
        dummy_e=dummy_e,
        dummy_n=dummy_n,
        n_real=n_real,
        s_gt64=s_g64,
        s_gt32=s_g32,
        d_gt64=d_g64,
        d_gt32=d_g32,
        b_gt64=spec.b_gt64,
        b_gt32=spec.b_gt32,
        n_b=n_b,
    )
    if plan is None:
        raise RuntimeError(f"BucketSpec {spec} cannot absorb {dummy_e} dummy edges for n_real={n_real}")
    n_w32_edge, n_w64_edge = plan

    dummy_deg = np.zeros(dummy_n, dtype=np.int32)
    rem = dummy_e
    cursor = dummy_n - 1  # fill from the tail of dummy nodes backward
    # First fill w32-compatible dummy nodes (<= 31 edges -> L <= 32)
    for _ in range(n_w32_edge):
        if rem <= 0 or cursor < 0:
            break
        take = min(rem, 31)
        dummy_deg[cursor] = take
        rem -= take
        cursor -= 1
    # Fill w64-compatible dummy nodes (<= 63 edges -> L <= 64)
    for _ in range(n_w64_edge):
        if rem <= 0 or cursor < 0:
            break
        take = min(rem, 63)
        dummy_deg[cursor] = take
        rem -= take
        cursor -= 1
    if rem != 0:
        raise RuntimeError(f"BucketSpec {spec} leftover dummy edges rem={rem}")

    # Materialize padded senders & receivers (dummy edges are self-loops (c_d, c_d))
    senders_pad = np.empty(e_b, dtype=np.int64)
    receivers_pad = np.empty(e_b, dtype=np.int64)
    senders_pad[:e_real] = senders_real
    receivers_pad[:e_real] = receivers_real
    if dummy_e > 0:
        dummy_owners = np.repeat(np.arange(n_real, n_b, dtype=np.int64), dummy_deg)
        senders_pad[e_real:] = dummy_owners
        receivers_pad[e_real:] = dummy_owners

    def _pack_one(
        ep_pad: np.ndarray,
        deg_real: np.ndarray,
        pre_csr_real: np.ndarray | None,
    ) -> PaddedCSRPack:
        deg_all = np.empty(n_b, dtype=np.int32)
        deg_all[:n_real] = deg_real
        deg_all[n_real:] = dummy_deg
        lengths = deg_all + np.int32(1)

        row_ptr = np.empty(n_b + 1, dtype=np.int32)
        row_ptr[0] = 0
        np.cumsum(deg_all, dtype=np.int32, out=row_ptr[1:])
        def _valid_pre_csr(pre: np.ndarray | None) -> bool:
            if pre is None or pre.ndim != 1 or pre.size != e_real:
                return False
            if not np.issubdtype(pre.dtype, np.integer):
                return False
            if e_real == 0:
                return True
            if int(pre.min()) < 0 or int(pre.max()) >= e_real:
                return False
            seen = np.zeros(e_real, dtype=np.bool_)
            seen[pre] = True
            if not bool(seen.all()):
                return False
            if e_real > 1:
                grouped_ep = ep_pad[:e_real][pre]
                diff_ep = np.diff(grouped_ep)
                if bool((diff_ep < 0).any()):
                    return False
                same_ep = diff_ep == 0
                if bool(same_ep.any()) and bool((pre[:-1][same_ep] >= pre[1:][same_ep]).any()):
                    return False
            return True

        if _valid_pre_csr(pre_csr_real):
            # Verified zero-argsort O(E) path: all dummy endpoints >= n_real and are non-decreasing!
            csr_edges = np.empty(e_b, dtype=np.int32)
            if e_real > 0:
                csr_edges[:e_real] = pre_csr_real
            if dummy_e > 0:
                csr_edges[e_real:] = np.arange(e_real, e_b, dtype=np.int32)
        else:
            csr_edges = np.argsort(ep_pad, kind="stable").astype(np.int32, copy=False)

        # Partition real & dummy nodes into exact static tier slots:
        #   Tier 0 (w128): [0 : b_gt64)
        #   Tier 1 (w64) : [b_gt64 : b_gt32)
        #   Tier 2 (w32) : [b_gt32 : n_b)
        real_ids = np.arange(n_real, dtype=np.int32)
        real_lens = lengths[:n_real]
        r_order = real_ids[np.argsort(-real_lens, kind="stable")]
        r_lens_sorted = lengths[r_order]
        n_r128 = int(np.count_nonzero(r_lens_sorted > 64))
        n_r64_tot = int(np.count_nonzero(r_lens_sorted > 32))

        r_w128 = r_order[:n_r128]
        r_w64 = r_order[n_r128:n_r64_tot]
        r_w32 = r_order[n_r64_tot:]

        dummy_ids = np.arange(n_real, n_b, dtype=np.int32)
        # P0-5: Slice dummy tiers directly from planner counts (tail-first filling order)
        # so a partially filled final w64 dummy (<32 edges) is never misclassified into w32.
        boundary = dummy_n - n_w32_edge
        d_w32_edges = dummy_ids[boundary:]
        d_w64 = dummy_ids[boundary - n_w64_edge : boundary]
        d_zero = dummy_ids[: boundary - n_w64_edge]

        # Tier 2 (w32) capacity = n_b - b_gt32
        w32_cap = n_b - spec.b_gt32
        keep_r_w32 = min(int(r_w32.size), max(0, w32_cap - int(d_w32_edges.size)))
        promoted_r_w32 = r_w32[keep_r_w32:]
        kept_r_w32 = r_w32[:keep_r_w32]
        need_d32_zero = w32_cap - int(kept_r_w32.size) - int(d_w32_edges.size)
        assert 0 <= need_d32_zero <= int(d_zero.size), (
            f"w32 slot mismatch: need={need_d32_zero}, d_zero={d_zero.size}"
        )
        tier2 = np.concatenate([kept_r_w32, d_w32_edges, d_zero[:need_d32_zero]])
        d_zero_rem = d_zero[need_d32_zero:]

        # Mid pool (all L <= 64): r_w64 + promoted_r_w32 + d_w64.
        # Overflow beyond w64_cap promotes cleanly into spare Tier 0 (w128) slots!
        w64_cap = spec.b_gt32 - spec.b_gt64
        mid_pool = np.concatenate([r_w64, promoted_r_w32, d_w64])
        prom_t0 = max(0, int(mid_pool.size) - w64_cap)
        promoted_to_w128 = mid_pool[:prom_t0]
        kept_in_w64 = mid_pool[prom_t0:]

        # Tier 0 (w128): r_w128 + promoted_to_w128 + zero-degree dummies
        need_d128_zero = spec.b_gt64 - int(r_w128.size) - prom_t0
        assert 0 <= need_d128_zero <= int(d_zero_rem.size), (
            f"w128 slot mismatch: need_d128_zero={need_d128_zero}, rem={d_zero_rem.size}"
        )
        tier0 = np.concatenate([r_w128, promoted_to_w128, d_zero_rem[:need_d128_zero]])
        d_zero_w64 = d_zero_rem[need_d128_zero:]

        # Tier 1 (w64): kept_in_w64 + remaining d_zero
        tier1 = np.concatenate([kept_in_w64, d_zero_w64])
        assert int(tier0.size) == spec.b_gt64
        assert int(tier1.size) == w64_cap
        assert int(tier2.size) == w32_cap

        center_order = np.concatenate([tier0, tier1, tier2]).astype(np.int32, copy=False)

        sq = lengths.astype(np.int64) ** 2
        quad_ptr = np.empty(n_b + 1, dtype=np.int32)
        quad_ptr[0] = 0
        np.cumsum(sq.astype(np.int32, copy=False), dtype=np.int32, out=quad_ptr[1:])
        assert int(quad_ptr[-1]) <= spec.quad_total, (
            f"quad_ptr overflow: {quad_ptr[-1]} > {spec.quad_total}"
        )

        return PaddedCSRPack(
            row_ptr=row_ptr,
            csr_edges=csr_edges,
            center_order=center_order,
            quad_ptr=quad_ptr,
            n_promoted_w32=int(promoted_r_w32.size),
        )

    s_pack = _pack_one(senders_pad, s_deg_r, s_csr_edges_real)
    d_pack = _pack_one(receivers_pad, d_deg_r, d_csr_edges_real)
    return senders_pad, receivers_pad, s_pack, d_pack
