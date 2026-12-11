"""Rank allocation from exact graph shapes and shared historical timing fits.

NC widens same-host placement of complete microbatches. C keeps a complementary
second wave fixed while choosing a first-wave swap. New C batches have no exact
previous timings, so the history arm uses a frozen shape-to-residual fit.
"""

from heapq import heappop, heappush
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from graph_features import CAPS

RANKS = np.arange(8)
IDENTITY = RANKS.copy()
NC_NEW_RANKS = np.array((1, 3, 4, 5))
EPS = 1e-8


def swap_maps(ranks):
    result = [IDENTITY.copy()]
    for a, b in combinations(ranks, 2):
        move = IDENTITY.copy()
        move[[a, b]] = [b, a]
        result.append(move)
    return np.asarray(result)


WAVE2_SWAPS = swap_maps(RANKS)


def stats(values):
    peak = values.max(axis=-1)
    return np.stack((peak, peak - np.median(values, axis=-1), peak - values.mean(axis=-1)), axis=-1)


def history_forecast(features, fit):
    scaled = np.clip((features - fit["mean"]) / fit["scale"], -4., 4.)
    basis = np.concatenate((scaled, scaled**2), axis=-1)
    estimate = (basis - fit["basis_mean"]) @ np.asarray(fit["weights"])
    return np.clip(estimate, -fit["limit_ms"], fit["limit_ms"])


def exact_features(atoms, edges, counts, widths, conservative):
    tokens = (counts * widths).sum(axis=-1)
    scores = (counts * widths**2).sum(axis=-1)
    work = 256 * (104 * atoms + 15 * edges + 2 * tokens) + scores
    activations = 256 * (4 * atoms + 6 * edges + 4 * tokens) + (8 * scores if conservative else 0)
    return np.stack((work, activations, edges, scores), axis=-1)


def initial_groups(atoms, edges, counts):
    """Accumulate pair costs before any cross-rank assignment."""
    widths = np.tile(CAPS, 2)
    padded = counts @ widths
    cells = counts @ (widths**2)
    return 256 * (104 * atoms + 15 * edges + 2 * padded) + cells


def greedy(cost, quotas):
    """Fill fixed quotas in cost order with deterministic least-loaded ties."""
    slots = [[] for _ in RANKS]
    heap = [(0, 0, int(rank)) for rank in RANKS if quotas[rank]]
    totals = [0] * len(RANKS)
    for item in np.argsort(-cost, kind="stable"):
        total, occupancy, rank = heappop(heap)
        slots[rank].append(int(item))
        totals[rank] = total + int(cost[item])
        if occupancy + 1 < quotas[rank]:
            heappush(heap, (totals[rank], occupancy + 1, rank))
    return slots, totals


def choose_pair_swap(group_slots, cost, atoms, edges, counts, widths, conservative):
    """One bounded exact-bucket refinement of the highest-scoring rank loads."""
    quota = group_slots.shape[1]
    if not quota:
        return group_slots
    batch_atoms, batch_edges = (value[group_slots].sum(axis=1) for value in (atoms, edges))
    local_counts, local_widths = counts[group_slots], widths[group_slots]
    batch_counts, batch_widths = local_counts.sum(axis=1), local_widths.max(axis=1)
    original = exact_features(batch_atoms, batch_edges, batch_counts, batch_widths, conservative)
    avg = np.maximum(original.mean(axis=0), 1)
    scale = np.array((1., .995 if conservative else .97, .96, .92 if conservative else .89)) / avg
    quality = (original * scale).max(axis=-1)
    heavy = set(np.argsort(-quality, kind="stable")[:2])
    rank_pairs = np.array([p for p in combinations(RANKS, 2) if any(rank in heavy for rank in p)])
    a, b = rank_pairs.T
    shortlist = np.linspace(0, quota - 1, min(quota, 6), dtype=np.int64)
    positions = np.argsort(cost[group_slots], axis=1, kind="stable")[:, shortlist]
    indices = np.take_along_axis(group_slots, positions, axis=1)

    def removed(value, total):
        return total[:, None] - value[indices]

    # The maximum remaining width is normally the original maximum. Only
    # removing its first contributor requires the next largest bucket width.
    largest = local_widths.argmax(axis=1)
    second = np.partition(local_widths, -2, axis=1)[:, -2] if quota > 1 else np.zeros_like(batch_widths)
    left_width = np.where(positions[..., None] == largest[:, None], second[:, None], batch_widths[:, None])
    left_atoms = removed(atoms, batch_atoms)
    left_edges = removed(edges, batch_edges)
    left_counts = batch_counts[:, None] - counts[indices]
    aa = exact_features(left_atoms[a, :, None] + atoms[indices[b, None, :]],
                        left_edges[a, :, None] + edges[indices[b, None, :]],
                        left_counts[a, :, None] + counts[indices[b, None, :]],
                        np.maximum(left_width[a, :, None], widths[indices[b, None, :]]), conservative)
    bb = exact_features(left_atoms[b, None, :] + atoms[indices[a, :, None]],
                        left_edges[b, None, :] + edges[indices[a, :, None]],
                        left_counts[b, None, :] + counts[indices[a, :, None]],
                        np.maximum(left_width[b, None, :], widths[indices[a, :, None]]), conservative)
    unchanged = (RANKS[None] != a[:, None]) & (RANKS[None] != b[:, None])
    other_peak = np.where(unchanged, quality[None], -np.inf).max(axis=1)
    peak = np.maximum(np.maximum((aa * scale).max(axis=-1), (bb * scale).max(axis=-1)),
                      other_peak[:, None, None])
    individual_spread = ((original[:, :2] / avg[:2] - 1) ** 2).sum(axis=-1)
    other_spread = (unchanged * individual_spread[None]).sum(axis=1)
    spread = (((aa[..., :2] / avg[:2] - 1) ** 2 + (bb[..., :2] / avg[:2] - 1) ** 2).sum(axis=-1)
              + other_spread[:, None, None])
    risk = np.maximum(aa[..., 1:3], bb[..., 1:3])
    peak = np.where((risk <= original[:, 1:3].max(axis=0)).all(axis=-1), peak, np.inf)
    choices = np.lexsort((spread.ravel(), peak.ravel()))
    k, p, q = np.unravel_index(choices[0], peak.shape)
    if (peak[k, p, q], spread[k, p, q]) < (quality.max(), individual_spread.sum()):
        left, right = a[k], b[k]
        l, r = positions[left, p], positions[right, q]
        group_slots[left, l], group_slots[right, r] = group_slots[right, r], group_slots[left, l]
    return group_slots


class Wave:
    def __init__(self, ids, lookup, conservative):
        ids = np.asarray(ids, dtype=np.int64)
        atoms, edges, counts, widths = (np.asarray(item, dtype=np.int64) for item in lookup(ids))
        width = len(CAPS) * 2
        if atoms.shape != ids.shape or edges.shape != ids.shape or len(ids) < len(RANKS):
            raise ValueError("A wave needs complete graph costs and at least one structure per rank")
        counts, widths = counts.reshape(len(ids), width), widths.reshape(len(ids), width)
        if (atoms <= 0).any() or (edges < 0).any() or (counts < 0).any() or (widths < 0).any():
            raise ValueError("Missing or negative exact graph metadata")
        if not np.array_equal(counts.reshape(-1, 2, len(CAPS)).sum(axis=-1),
                              np.broadcast_to(atoms[:, None], (len(ids), 2))):
            raise ValueError("Each S/D graph histogram must cover exactly the structure's nodes")
        regular, extra = divmod(len(ids), len(RANKS))
        self.quotas = regular + (RANKS < extra)
        singles = self.quotas % 2
        paired = len(ids) - int(singles.sum())
        score = initial_groups(atoms, edges, counts)
        costs = score[:paired].reshape(-1, 2).sum(axis=1)
        slots, totals = greedy(costs, self.quotas // 2)
        if not extra and not singles.any():
            group_slots = np.asarray(slots)
            active = (counts > 0).any(axis=0)
            paired_counts = counts[:, active].reshape(-1, 2, int(active.sum())).sum(axis=1)
            paired_widths = widths[:, active].reshape(-1, 2, int(active.sum())).max(axis=1)
            slots = choose_pair_swap(group_slots, costs,
                                     atoms[:paired].reshape(-1, 2).sum(axis=1),
                                     edges[:paired].reshape(-1, 2).sum(axis=1),
                                     paired_counts, paired_widths, conservative).tolist()
        positions = [[position for i in sorted(slot) for position in (2 * i, 2 * i + 1)] for slot in slots]
        # A partial rank with an odd prescribed quota needs precisely one
        # singleton. Keep the paired prefix intact and balance the rest by
        # the same graph score, never by atom count alone.
        eligible = sorted((int(i) for i in RANKS if singles[i]), key=lambda i: (totals[i], i))
        for rank, tail in zip(eligible, paired + np.argsort(-score[paired:], kind="stable"), strict=True):
            positions[rank].append(int(tail))
        self.slots = [ids[slot].tolist() for slot in positions]
        batch_atoms = np.array([atoms[slot].sum() for slot in positions])
        batch_edges = np.array([edges[slot].sum() for slot in positions])
        batch_counts = np.stack([counts[slot].sum(axis=0) for slot in positions])
        batch_widths = np.stack([widths[slot].max(axis=0) for slot in positions])
        self.orb = exact_features(batch_atoms, batch_edges, batch_counts, batch_widths, conservative)
        count = batch_counts.reshape(-1, 2, len(CAPS))
        size = batch_widths.reshape(-1, 2, len(CAPS))
        tokens = (count * size).sum(axis=-1)
        cells = (count * size**2).sum(axis=-1)
        dense = batch_atoms[:, None] * size.max(axis=-1)
        bins = (count > 0).sum(axis=-1)
        self.directional = np.column_stack((batch_atoms, batch_edges, tokens.sum(axis=1), cells.sum(axis=1),
                                            tokens, cells, dense, bins))
        self.memory = np.column_stack((self.orb[:, :2], batch_atoms, dense,
                                       count.max(axis=-1) * size.max(axis=-1)))


def complement(first, second):
    shape = np.stack((first.orb[:, :2], second.orb[:, :2]))
    loads = (shape / np.maximum(shape.mean(axis=(0, 1)), 1)) @ np.array((.55, .45))
    start = IDENTITY.copy()
    reverse = start.copy()
    for size in np.unique(second.quotas):
        group = RANKS[second.quotas == size]
        reverse[group[np.argsort(loads[0, group], kind="stable")]] = group[np.argsort(-loads[1, group], kind="stable")]
    swaps = WAVE2_SWAPS[(second.quotas[WAVE2_SWAPS] == second.quotas).all(axis=-1)]
    for turn in range(7):
        options = start[swaps]
        if turn == 0:
            options = np.concatenate((options, reverse[None]))
        reference = stats(loads[0] + loads[1, start])
        projected = stats(loads[0] + loads[1, options])
        good = np.flatnonzero((projected <= reference + EPS).all(axis=-1)
                              & (projected[:, 1:] < reference[1:] - EPS).any(axis=-1))
        if not len(good):
            break
        candidates = projected[good]
        choice = np.lexsort((good, candidates[:, 0], candidates[:, 1:].sum(axis=-1),
                             candidates[:, 1:].max(axis=-1)))[0]
        start = options[good[choice]]
    return start


class Planner:
    """One immutable predictor policy for both strict-FP32 training variants."""

    def __init__(self, calibration_path, architecture):
        raw = json.loads(Path(calibration_path).read_text())
        if raw.get("schema") != 1 or architecture not in ("direct", "conservative"):
            raise ValueError("Unexpected placement calibration or architecture")
        self.conservative = architecture == "conservative"
        if self.conservative:
            models = [row["waves"] for row in raw["c"]]
            self.beta = np.array([[row["beta"] for row in waves] for waves in models])
            self.offset = np.array([[row["offset_ms"] for row in waves] for waves in models])
            self.history = [[row["history"] for row in waves] for waves in models]
            self.c_options = swap_maps(RANKS[1:])
            if self.beta.shape != (4, 2, 12) or self.offset.shape != (4, 2, 7):
                raise ValueError("Expected four calibrated C stage models")
        else:
            self.beta = np.array([row["beta"][:3] for row in raw["nc"]])
            self.offset = np.array([row["offset_ms"][:3] for row in raw["nc"]])
            if self.beta.shape != (10, 3, 4) or self.offset.shape != (10, 3, 8):
                raise ValueError("Expected ten calibrated NC service models")
            shifts = self.offset[..., :, None] - self.offset[..., None, :]
            stable = ((shifts >= .25).all(axis=(0, 1)) | (shifts <= -.25).all(axis=(0, 1)))
            np.fill_diagonal(stable, True)
            options = np.asarray([(0, *rest) for rest in permutations(RANKS[1:])])
            safe = stable[RANKS, options].all(axis=1)
            widened = (options[:, NC_NEW_RANKS] != NC_NEW_RANKS).any(axis=1)
            self.nc_options = options[safe & widened]
            self.nc_base = options[safe & ~widened]
        if not np.isfinite(self.beta).all() or not np.isfinite(self.offset).all():
            raise ValueError("Placement calibration contains non-finite values")

    def nc_assign(self, wave):
        shape = wave.orb - wave.orb[1:].mean(axis=0)
        work = self.beta @ shape.T
        layout = IDENTITY
        for choices in (self.nc_base, self.nc_options):
            options = choices[(wave.quotas[choices] == wave.quotas).all(axis=-1)]
            if not len(options):
                continue
            reference = stats(work[..., layout] + self.offset)
            forecast = work[..., layout[options]] + self.offset[..., None, :]
            gain = reference[..., None, :] - stats(forecast)
            good = (gain >= -EPS).all(axis=(0, 1, 3)) & (gain[..., 0] > .05).all(axis=(0, 1))
            if good.any():
                choice = np.argmax(np.where(good, gain[..., 0].mean(axis=(0, 1)), -np.inf))
                layout = layout[options[choice]]
        return layout

    def predict_history(self, features):
        return np.asarray([[history_forecast(inputs, fit)
                            for inputs, fit in zip(features, model, strict=True)]
                           for model in self.history])

    def c_assign(self, first, second, wave2):
        observed = np.stack((first.directional[1:], second.directional[wave2[1:]]))
        mean = observed.mean(axis=1, keepdims=True)
        shape = (observed - mean) / np.maximum(mean, 1)
        geometry = np.einsum("wrf,mwf->mwr", shape, self.beta)
        history = self.predict_history(shape)
        allowed = (first.quotas[self.c_options] == first.quotas).all(axis=-1)
        mem2 = second.memory[wave2]
        allowed &= ((first.memory[self.c_options] + mem2).max(axis=1)
                    <= (first.memory + mem2).max(axis=0)).all(axis=-1)
        maps = self.c_options[:, 1:] - 1

        def forecasts(contribution):
            w1 = contribution[:, 0, maps] + self.offset[:, 0, None, :]
            w2 = contribution[:, 1] + self.offset[:, 1]
            return stats(np.stack((w1, w1 + w2[:, None]), axis=1))

        pure = forecasts(geometry)
        with_history = forecasts(geometry + history)
        geom_gain = pure[..., :1, :] - pure
        hist_gain = with_history[..., :1, :] - with_history
        allowed &= (geom_gain >= -EPS).all(axis=(0, 1, 3)) & (hist_gain >= -EPS).all(axis=(0, 1, 3))
        gain = hist_gain[:, 1, :, 0].min(axis=0)
        return self.c_options[np.argmax(np.where(allowed & (gain > EPS), gain, 0.))]

    def assign(self, windows, lookup):
        waves = tuple(Wave(window, lookup, self.conservative) for window in windows)
        if len(waves) != (2 if self.conservative else 1):
            raise ValueError("Unexpected number of microbatches")
        if self.conservative:
            first, second = waves
            wave2 = complement(first, second)
            wave1 = self.c_assign(first, second, wave2)
            mapping = (wave1, wave2)
        else:
            mapping = (self.nc_assign(waves[0]),)
        return tuple([wave.slots[int(rank)] for rank in move]
                     for wave, move in zip(waves, mapping, strict=True))
