"""Deterministic atom/edge-budget batching with explicit DDP balancing."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import random

import numpy as np
from torch.utils.data import Sampler


def _full_batch_resume_contract(sampler) -> str:
    """Guard cursor interpretation; dataset contents are checked by Trainer fingerprint."""
    fields = ("world_size", "logical_world_size", "shuffle", "max_structures", "max_atoms",
              "max_edges", "max_num_neighbors")
    return json.dumps({"kind": type(sampler).__name__,
                      "sampling_mode": getattr(sampler, "sampling_mode", "in-memory-permutation"),
                      "cursor": "completed-loader-batches-v1",
                      **{key: getattr(sampler, key) for key in fields}}, sort_keys=True)


def logical_rank_interval(rank: int, world_size: int, logical_world_size: int) -> tuple[int, int]:
    if logical_world_size < world_size:
        raise ValueError("logical batch world size must cover every physical rank")
    return rank * logical_world_size // world_size, (rank + 1) * logical_world_size // world_size


def _seeded_integer(*values: int) -> int:
    payload = ":".join(str(value) for value in values).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _affine_permutation_parameters(length: int, seed: int) -> tuple[int, int]:
    """Return O(1)-memory parameters for a bijection over ``range(length)``."""
    if length < 1:
        return 1, 0
    offset = _seeded_integer(seed, 0) % length
    multiplier = (_seeded_integer(seed, 1) % length) or 1
    while math.gcd(multiplier, length) != 1:
        multiplier = (multiplier + 1) % length or 1
    return multiplier, offset


def _split_tail_batches(
    batches: Sequence[Sequence[int]], target_count: int
) -> list[list[int]]:
    """Split existing valid batches to an exact rank count without duplication."""
    output = [list(batch) for batch in batches]
    while len(output) < target_count:
        largest = max(range(len(output)), key=lambda index: len(output[index]))
        batch = output[largest]
        if len(batch) < 2:
            raise RuntimeError(
                f"tail has only {sum(map(len, output))} samples for "
                f"world_size={target_count}; cannot rebalance without padding"
            )
        split = len(batch) // 2
        output[largest : largest + 1] = [batch[:split], batch[split:]]
    return output


@dataclass(frozen=True)
class _Cursor:
    shard: int
    sample: int


class AtomBudgetBatchSampler(Sampler[list[int]]):
    """Pack structures under structure, atom, and estimated-edge budgets.

    Edge cost is estimated as ``num_atoms * max_num_neighbors``. This is an
    upper-budget proxy, not a claim about the exact graph edge count. Actual node
    and edge counts remain training metrics.

    Batches are formed globally and then sharded by batch across ranks. If the
    global number of batches is not divisible by ``world_size``, the behavior is
    explicit: error, drop tail batches, pad by repeating leading batches, or
    split the final batches into one smaller batch per rank without duplication.
    """

    def __init__(
        self,
        structure_sizes: Sequence[int],
        *,
        max_structures: int,
        max_atoms: int,
        max_edges: int = 0,
        max_num_neighbors: int = 20,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        balance_policy: str = "error",
        logical_world_size: int = 0,
        require_full_batches: bool = False,
    ) -> None:
        if len(structure_sizes) == 0:
            raise ValueError("structure_sizes cannot be empty")
        if any(size < 1 for size in structure_sizes):
            raise ValueError("all structures must contain at least one atom")
        if max_structures < 1 or max_atoms < 1:
            raise ValueError("batch budgets must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("rank must satisfy 0 <= rank < world_size")
        if balance_policy not in {"error", "drop", "pad", "rebalance"}:
            raise ValueError("balance_policy must be error, drop, pad, or rebalance")
        self.structure_sizes = tuple(int(size) for size in structure_sizes)
        self.max_structures = max_structures
        self.max_atoms = max_atoms
        self.max_edges = max_edges
        self.max_num_neighbors = max_num_neighbors
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.logical_world_size = logical_world_size
        self.balance_policy = balance_policy
        self.require_full_batches = bool(require_full_batches)
        if self.require_full_batches and balance_policy != "drop":
            raise ValueError("full batches require drop balance policy")
        self.epoch = 0
        self.start_batch = 0
        self.last_balance_adjustment = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_start_batch(self, batch_index: int) -> None:
        if batch_index < 0:
            raise ValueError("start batch cannot be negative")
        self.start_batch = batch_index

    def state_dict(self) -> dict[str, int | str]:
        return {
            "epoch": self.epoch,
            "start_batch": self.start_batch,
            "seed": self.seed,
            "balance_policy": self.balance_policy,
            **({"logical_world_size": self.logical_world_size} if self.logical_world_size else {}),
            **({"require_full_batches": True, "full_batch_resume_contract": _full_batch_resume_contract(self)}
               if self.require_full_batches else {}),
        }

    def load_state_dict(self, state: dict[str, int | str]) -> None:
        if bool(state.get("require_full_batches", False)) != self.require_full_batches:
            raise ValueError("full batch policy differs from checkpoint")
        if self.require_full_batches and state.get("full_batch_resume_contract") != _full_batch_resume_contract(self):
            raise ValueError("full batch resume contract differs from checkpoint")
        if int(state.get("logical_world_size", 0)) != self.logical_world_size:
            raise ValueError("logical batch world size differs from checkpoint")
        if int(state["seed"]) != self.seed:
            raise ValueError("sampler seed differs from checkpoint")
        if str(state["balance_policy"]) != self.balance_policy:
            raise ValueError("sampler balance policy differs from checkpoint")
        self.set_epoch(int(state["epoch"]))
        self.set_start_batch(int(state["start_batch"]))

    def _fits(self, batch: list[int], candidate: int, atoms: int) -> bool:
        size = self.structure_sizes[candidate]
        if len(batch) + 1 > self.max_structures:
            return False
        if atoms + size > self.max_atoms:
            return False
        if self.max_edges > 0:
            estimated_edges = (atoms + size) * self.max_num_neighbors
            if estimated_edges > self.max_edges:
                return False
        return True

    def global_batches(self) -> list[list[int]]:
        order = list(range(len(self.structure_sizes)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)

        batches: list[list[int]] = []
        batch: list[int] = []
        atoms = 0
        for index in order:
            size = self.structure_sizes[index]
            if size > self.max_atoms:
                raise ValueError(
                    f"structure {index} has {size} atoms, over max_atoms={self.max_atoms}"
                )
            if self.max_edges > 0 and size * self.max_num_neighbors > self.max_edges:
                raise ValueError(
                    f"structure {index} estimated edges exceed max_edges={self.max_edges}"
                )
            if batch and not self._fits(batch, index, atoms):
                if self.require_full_batches and len(batch) != self.max_structures:
                    raise ValueError("atom/edge budget splits a required full training batch")
                batches.append(batch)
                batch = []
                atoms = 0
            batch.append(index)
            atoms += size
        if batch and (not self.require_full_batches or len(batch) == self.max_structures):
            batches.append(batch)
        return batches

    def balanced_global_batches(self) -> list[list[int]]:
        batches = self.global_batches()
        remainder = len(batches) % (self.logical_world_size or self.world_size)
        self.last_balance_adjustment = 0
        if remainder == 0:
            return batches
        if self.balance_policy == "error":
            raise RuntimeError(
                f"{len(batches)} global batches are not divisible by world_size="
                f"{(self.logical_world_size or self.world_size)}; select balance_policy='drop' or 'pad', or change "
                "the batch budget"
            )
        if self.balance_policy == "drop":
            self.last_balance_adjustment = -remainder
            return batches[:-remainder]
        if self.balance_policy == "rebalance":
            self.last_balance_adjustment = (self.logical_world_size or self.world_size) - remainder
            return batches[:-remainder] + _split_tail_batches(
                batches[-remainder:], (self.logical_world_size or self.world_size)
            )
        padding = (self.logical_world_size or self.world_size) - remainder
        self.last_balance_adjustment = padding
        return batches + [list(batches[i % len(batches)]) for i in range(padding)]

    def local_batches(self) -> list[list[int]]:
        batches = self.balanced_global_batches()
        if not self.logical_world_size:
            return batches[self.rank :: self.world_size]
        lo, hi = logical_rank_interval(self.rank, self.world_size, self.logical_world_size)
        result = []
        for start in range(0, len(batches), self.logical_world_size):
            group = batches[start:start + self.logical_world_size]
            if any(len(b) != self.max_structures for b in group):
                raise ValueError("logical batching requires complete fixed-size microbatches")
            result.append([i for b in group[lo:hi] for i in b])
        return result

    def __iter__(self) -> Iterator[list[int]]:
        batches = self.local_batches()
        if self.start_batch > len(batches):
            raise ValueError(
                f"start_batch={self.start_batch} exceeds local batch count={len(batches)}"
            )
        yield from batches[self.start_batch :]

    def __len__(self) -> int:
        global_count = len(self.global_batches())
        remainder = global_count % (self.logical_world_size or self.world_size)
        if remainder:
            if self.balance_policy == "drop":
                global_count -= remainder
            elif self.balance_policy == "pad":
                global_count += (self.logical_world_size or self.world_size) - remainder
            elif self.balance_policy == "rebalance":
                global_count += (self.logical_world_size or self.world_size) - remainder
            else:
                return math.ceil(global_count / (self.logical_world_size or self.world_size))
        return global_count // (self.logical_world_size or self.world_size)


class StreamingShardBatchSampler(Sampler[list[int]]):
    """Bounded-memory shard sampler with exact cursor-based resume.

    Only the current shard's atom-count array is resident. Shard order is
    deterministically shuffled, and an affine bijection supplies an O(1)-memory
    within-shard permutation. Global batches are packed first and then assigned
    one-per-rank in groups of ``world_size``.
    """

    STATE_SCHEMA_VERSION = 3
    SAMPLING_MODES = {"shard_sequential", "global_permutation"}

    def __init__(
        self,
        shard_lengths: Sequence[int],
        shard_size_loader: Callable[[int], Sequence[int]],
        *,
        max_structures: int,
        max_atoms: int,
        max_edges: int = 0,
        max_num_neighbors: int = 20,
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        balance_policy: str = "error",
        logical_world_size: int = 0,
        require_full_batches: bool = False,
        sampling_mode: str = "shard_sequential",
    ) -> None:
        if not shard_lengths:
            raise ValueError("shard_lengths cannot be empty")
        if any(length < 0 for length in shard_lengths):
            raise ValueError("shard lengths cannot be negative")
        if sum(shard_lengths) < 1:
            raise ValueError("at least one shard sample is required")
        if max_structures < 1 or max_atoms < 1:
            raise ValueError("batch budgets must be positive")
        if not 0 <= rank < world_size:
            raise ValueError("rank must satisfy 0 <= rank < world_size")
        if balance_policy not in {"error", "drop", "pad", "rebalance"}:
            raise ValueError("balance_policy must be error, drop, pad, or rebalance")
        if sampling_mode not in self.SAMPLING_MODES:
            raise ValueError(
                "sampling_mode must be shard_sequential or global_permutation"
            )
        self.shard_lengths = tuple(int(length) for length in shard_lengths)
        cumulative = 0
        offsets = []
        for length in self.shard_lengths:
            offsets.append(cumulative)
            cumulative += length
        self.shard_offsets = tuple(offsets)
        self.shard_size_loader = shard_size_loader
        self.max_structures = int(max_structures)
        self.max_atoms = int(max_atoms)
        self.max_edges = int(max_edges)
        self.max_num_neighbors = int(max_num_neighbors)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.logical_world_size = int(logical_world_size)
        self.balance_policy = balance_policy
        self.require_full_batches = bool(require_full_batches)
        if self.require_full_batches and balance_policy != "drop":
            raise ValueError("full batches require drop balance policy")
        self.sampling_mode = sampling_mode
        if self.require_full_batches and sampling_mode != "global_permutation":
            raise ValueError("full streaming batches require global_permutation")
        self.sample_count = cumulative
        self.epoch = 0
        self.shard_cursor = 0
        self.sample_cursor = 0
        self.last_balance_adjustment = 0
        self._cached_shard: int | None = None
        self._cached_sizes: tuple[int, ...] | None = None
        self._cached_order_epoch: int | None = None
        self._cached_order: tuple[int, ...] | None = None
        self._all_structure_sizes: np.ndarray | None = None
        self._cached_global_order_epoch: int | None = None
        self._cached_global_order: np.ndarray | None = None
        self._cached_global_plan_epoch: int | None = None
        self._cached_global_plan: tuple[int, tuple[int, ...]] | None = None
        self._pending_cursors: deque[_Cursor] = deque()

    def set_epoch(self, epoch: int) -> None:
        epoch = int(epoch)
        if epoch != self.epoch:
            self.epoch = epoch
            self.shard_cursor = 0
            self.sample_cursor = 0
            self._pending_cursors.clear()
            self._clear_cache()

    def reset_cursor(self) -> None:
        self.shard_cursor = 0
        self.sample_cursor = 0
        self._pending_cursors.clear()
        self._clear_cache()

    def state_dict(self) -> dict[str, int | str]:
        return {
            "schema_version": self.STATE_SCHEMA_VERSION,
            "epoch": self.epoch,
            "seed": self.seed,
            "shard_cursor": self.shard_cursor,
            "sample_cursor": self.sample_cursor,
            "world_size": self.world_size,
            "balance_policy": self.balance_policy,
            **({"logical_world_size": self.logical_world_size} if self.logical_world_size else {}),
            **({"require_full_batches": True, "full_batch_resume_contract": _full_batch_resume_contract(self)}
               if self.require_full_batches else {}),
            "sampling_mode": self.sampling_mode,
            "cursor_semantics": (
                "completed-training-groups-global-permutation-v1"
                if self.sampling_mode == "global_permutation"
                else "completed-training-groups-v2"
            ),
        }

    def load_state_dict(self, state: dict[str, int | str]) -> None:
        schema_version = int(state.get("schema_version", 0))
        if schema_version not in {1, 2, self.STATE_SCHEMA_VERSION}:
            raise ValueError("unsupported streaming sampler state")
        if schema_version < self.STATE_SCHEMA_VERSION:
            if self.sampling_mode != "shard_sequential":
                raise ValueError(
                    "legacy streaming sampler state cannot initialize global mixing"
                )
        else:
            if str(state.get("sampling_mode", "")) != self.sampling_mode:
                raise ValueError("sampler sampling mode differs from checkpoint")
            expected_semantics = (
                "completed-training-groups-global-permutation-v1"
                if self.sampling_mode == "global_permutation"
                else "completed-training-groups-v2"
            )
            if str(state.get("cursor_semantics", "")) != expected_semantics:
                raise ValueError("unsupported streaming sampler cursor semantics")
        if bool(state.get("require_full_batches", False)) != self.require_full_batches:
            raise ValueError("full batch policy differs from checkpoint")
        if self.require_full_batches and state.get("full_batch_resume_contract") != _full_batch_resume_contract(self):
            raise ValueError("full batch resume contract differs from checkpoint")
        if int(state.get("logical_world_size", 0)) != self.logical_world_size:
            raise ValueError("logical batch world size differs from checkpoint")
        if int(state["seed"]) != self.seed:
            raise ValueError("sampler seed differs from checkpoint")
        if int(state["world_size"]) != self.world_size:
            raise ValueError("sampler world size differs from checkpoint")
        if str(state["balance_policy"]) != self.balance_policy:
            raise ValueError("sampler balance policy differs from checkpoint")
        shard_cursor = int(state["shard_cursor"])
        sample_cursor = int(state["sample_cursor"])
        if not 0 <= shard_cursor <= len(self.shard_lengths):
            raise ValueError("invalid checkpoint shard cursor")
        if sample_cursor < 0:
            raise ValueError("invalid checkpoint sample cursor")
        self.epoch = int(state["epoch"])
        self.shard_cursor = shard_cursor
        self.sample_cursor = sample_cursor
        self._pending_cursors.clear()
        self._clear_cache()

    def commit_batch(self) -> None:
        """Advance the checkpoint cursor after one local train step completes.

        DataLoader may request batches ahead of training when workers prefetch.
        Iteration therefore queues emitted global-group cursors, while this
        explicit acknowledgement advances only the state safe to checkpoint.
        """
        if not self._pending_cursors:
            raise RuntimeError("no emitted streaming batch is available to commit")
        cursor = self._pending_cursors.popleft()
        self.shard_cursor = cursor.shard
        self.sample_cursor = cursor.sample

    def _clear_cache(self) -> None:
        self._cached_shard = None
        self._cached_sizes = None
        self._cached_order_epoch = None
        self._cached_order = None
        self._cached_global_order_epoch = None
        self._cached_global_order = None
        self._cached_global_plan_epoch = None
        self._cached_global_plan = None

    def _global_sizes(self) -> np.ndarray:
        """Load the compact atom-count index once (about 4 MiB per 1M rows)."""
        if self._all_structure_sizes is None:
            arrays = [
                np.asarray(self.shard_size_loader(shard), dtype=np.int32)
                for shard in range(len(self.shard_lengths))
            ]
            for shard, sizes in enumerate(arrays):
                if len(sizes) != self.shard_lengths[shard]:
                    raise ValueError(
                        f"shard {shard} metadata has {len(sizes)} samples, "
                        f"expected {self.shard_lengths[shard]}"
                    )
                if len(sizes) and bool(np.any(sizes < 1)):
                    raise ValueError(f"shard {shard} has a non-positive atom count")
            self._all_structure_sizes = np.concatenate(arrays)
        return self._all_structure_sizes

    def _global_order(self) -> np.ndarray:
        """Return one deterministic, full-dataset, no-replacement permutation."""
        if self._cached_global_order_epoch != self.epoch:
            if self.shuffle:
                generator = np.random.default_rng(
                    _seeded_integer(self.seed, self.epoch, 43)
                )
                order = generator.permutation(self.sample_count)
            else:
                order = np.arange(self.sample_count, dtype=np.int64)
            self._cached_global_order_epoch = self.epoch
            self._cached_global_order = order
        assert self._cached_global_order is not None
        return self._cached_global_order

    def _shard_order(self) -> tuple[int, ...]:
        # O(number of shards), never O(number of structures).
        if self._cached_order_epoch != self.epoch:
            order = list(range(len(self.shard_lengths)))
            if self.shuffle:
                random.Random(_seeded_integer(self.seed, self.epoch, 17)).shuffle(
                    order
                )
            self._cached_order_epoch = self.epoch
            self._cached_order = tuple(order)
        assert self._cached_order is not None
        return self._cached_order

    def _sizes(self, shard: int) -> tuple[int, ...]:
        if self._cached_shard != shard:
            sizes = tuple(int(value) for value in self.shard_size_loader(shard))
            if len(sizes) != self.shard_lengths[shard]:
                raise ValueError(
                    f"shard {shard} metadata has {len(sizes)} samples, "
                    f"expected {self.shard_lengths[shard]}"
                )
            if any(size < 1 for size in sizes):
                raise ValueError(f"shard {shard} has a non-positive atom count")
            self._cached_shard = shard
            self._cached_sizes = sizes
        assert self._cached_sizes is not None
        return self._cached_sizes

    def _normalize_cursor(self, cursor: _Cursor) -> _Cursor:
        if self.sampling_mode == "global_permutation":
            if cursor.shard == len(self.shard_lengths) and cursor.sample == 0:
                return cursor
            if cursor.shard != 0 or not 0 <= cursor.sample <= self.sample_count:
                raise ValueError("invalid global-permutation sampler cursor")
            if cursor.sample == self.sample_count:
                return _Cursor(len(self.shard_lengths), 0)
            return cursor
        shard_cursor = cursor.shard
        sample_cursor = cursor.sample
        while shard_cursor < len(self.shard_lengths):
            actual_shard = self._shard_order()[shard_cursor]
            length = self.shard_lengths[actual_shard]
            if sample_cursor < length:
                break
            if sample_cursor > length:
                raise ValueError("sample cursor exceeds current shard length")
            shard_cursor += 1
            sample_cursor = 0
        return _Cursor(shard_cursor, sample_cursor)

    def _sample(self, cursor: _Cursor) -> tuple[int, int, _Cursor]:
        cursor = self._normalize_cursor(cursor)
        if self.sampling_mode == "global_permutation":
            if cursor.shard >= len(self.shard_lengths):
                raise StopIteration
            global_index = int(self._global_order()[cursor.sample])
            size = int(self._global_sizes()[global_index])
            return global_index, size, _Cursor(0, cursor.sample + 1)
        order = self._shard_order()
        if cursor.shard >= len(order):
            raise StopIteration
        shard = order[cursor.shard]
        length = self.shard_lengths[shard]
        if self.shuffle:
            permutation_seed = _seeded_integer(self.seed, self.epoch, shard, 29)
            multiplier, offset = _affine_permutation_parameters(
                length, permutation_seed
            )
            local_index = (multiplier * cursor.sample + offset) % length
        else:
            local_index = cursor.sample
        size = self._sizes(shard)[local_index]
        global_index = self.shard_offsets[shard] + local_index
        return global_index, size, _Cursor(cursor.shard, cursor.sample + 1)

    def _fits(self, structures: int, atoms: int, candidate_atoms: int) -> bool:
        if structures + 1 > self.max_structures:
            return False
        if atoms + candidate_atoms > self.max_atoms:
            return False
        if self.max_edges > 0:
            return (
                (atoms + candidate_atoms) * self.max_num_neighbors
                <= self.max_edges
            )
        return True

    def _next_global_batch(
        self, cursor: _Cursor
    ) -> tuple[list[int], _Cursor] | None:
        cursor = self._normalize_cursor(cursor)
        if cursor.shard >= len(self.shard_lengths):
            return None
        batch: list[int] = []
        atoms = 0
        while True:
            try:
                index, size, next_cursor = self._sample(cursor)
            except StopIteration:
                return (batch, cursor) if batch else None
            if size > self.max_atoms:
                raise ValueError(
                    f"structure {index} has {size} atoms, "
                    f"over max_atoms={self.max_atoms}"
                )
            if self.max_edges > 0 and size * self.max_num_neighbors > self.max_edges:
                raise ValueError(
                    f"structure {index} estimated edges exceed "
                    f"max_edges={self.max_edges}"
                )
            if batch and not self._fits(len(batch), atoms, size):
                return batch, cursor
            batch.append(index)
            atoms += size
            cursor = next_cursor

    def _iter_rebalanced_groups(self, start: _Cursor):
        """Keep one group in reserve so a small final tail can borrow samples.

        Only splits existing batches: no padding, duplication or budget increase.
        Training's drop route is unchanged. Cursors follow the emitted samples.
        """
        width = self.logical_world_size or self.world_size
        cursor = self._normalize_cursor(start)
        pending = None
        pending_start = cursor
        pending_end = cursor
        while True:
            group = []
            group_start = cursor
            for _ in range(width):
                item = self._next_global_batch(cursor)
                if item is None:
                    break
                batch, cursor = item
                group.append(batch)
            if not group:
                if pending is not None:
                    yield pending, pending_end
                return
            if len(group) == width:
                if pending is not None:
                    yield pending, pending_end
                pending, pending_start, pending_end = group, group_start, cursor
                continue
            original_count = len(group)
            if sum(map(len, group)) >= width:
                if pending is not None:
                    yield pending, pending_end
                yield _split_tail_batches(group, width), cursor
            else:
                if pending is None:
                    raise RuntimeError("validation dataset has too few samples to rebalance")
                merged = _split_tail_batches(pending + group, 2 * width)
                middle = pending_start
                for _ in range(sum(map(len, merged[:width]))):
                    _, _, middle = self._sample(middle)
                yield merged[:width], middle
                yield merged[width:], cursor
            self.last_balance_adjustment = width - original_count
            return

    def _iter_from(self, start: _Cursor, *, update_state: bool) -> Iterator[list[int]]:
        if self.balance_policy == "rebalance" and not self.logical_world_size:
            self.last_balance_adjustment = 0
            for group, end in self._iter_rebalanced_groups(start):
                if update_state:
                    self._pending_cursors.append(end)
                yield group[self.rank]
            return
        cursor = self._normalize_cursor(start)
        first_batches: list[list[int]] = []
        self.last_balance_adjustment = 0
        while True:
            group: list[list[int]] = []
            for _ in range((self.logical_world_size or self.world_size)):
                next_batch = self._next_global_batch(cursor)
                if next_batch is None:
                    break
                batch, cursor = next_batch
                if self.require_full_batches and len(batch) != self.max_structures:
                    if self._normalize_cursor(cursor).shard >= len(self.shard_lengths):
                        self.last_balance_adjustment = -(len(group) + 1)
                        return
                    raise ValueError("atom/edge budget splits a required full training batch")
                group.append(batch)
                if len(first_batches) < (self.logical_world_size or self.world_size):
                    first_batches.append(list(batch))
            if not group:
                return
            if len(group) < (self.logical_world_size or self.world_size):
                if self.balance_policy == "error":
                    raise RuntimeError(
                        f"tail has {len(group)} global batches for world_size="
                        f"{(self.logical_world_size or self.world_size)}; select balance_policy='drop', 'pad', "
                        "or 'rebalance'"
                    )
                if self.balance_policy == "drop":
                    self.last_balance_adjustment = -len(group)
                    return
                if self.balance_policy == "rebalance":
                    original_count = len(group)
                    group = _split_tail_batches(group, (self.logical_world_size or self.world_size))
                    self.last_balance_adjustment = (self.logical_world_size or self.world_size) - original_count
                else:
                    padding = (self.logical_world_size or self.world_size) - len(group)
                    if not first_batches:
                        raise RuntimeError("cannot pad an empty streaming dataset")
                    group.extend(
                        list(first_batches[index % len(first_batches)])
                        for index in range(padding)
                    )
                    self.last_balance_adjustment = padding
            # A full-width terminal group can still end with a short microbatch.
            # Drop only that exhausted-dataset tail, never a budget-split batch.
            if ((self.logical_world_size or self.require_full_batches) and self.balance_policy == "drop"
                    and len(group) == (self.logical_world_size or self.world_size)
                    and all(len(b) == self.max_structures for b in group[:-1])
                    and len(group[-1]) < self.max_structures
                    and self._normalize_cursor(cursor).shard >= len(self.shard_lengths)):
                self.last_balance_adjustment = -len(group)
                return
            if self.require_full_batches and any(len(b) != self.max_structures for b in group):
                raise ValueError("atom/edge budget splits a required full training batch")
            if update_state:
                # DataLoader workers can prefetch several emitted batches. Queue
                # the cursor here; Trainer commits it only after the associated
                # optimizer step has completed.
                self._pending_cursors.append(cursor)
            if self.logical_world_size:
                if any(len(b) != self.max_structures for b in group):
                    raise ValueError("logical batching requires complete fixed-size microbatches")
                lo, hi = logical_rank_interval(self.rank, self.world_size, self.logical_world_size)
                yield [i for b in group[lo:hi] for i in b]
            else:
                yield group[self.rank]
            if len(group) < (self.logical_world_size or self.world_size):
                return
            if self._normalize_cursor(cursor).shard >= len(self.shard_lengths):
                return

    def __iter__(self) -> Iterator[list[int]]:
        self._pending_cursors.clear()
        yield from self._iter_from(
            _Cursor(self.shard_cursor, self.sample_cursor), update_state=True
        )

    def _ordered_sizes(self, shard: int) -> np.ndarray:
        sizes = np.asarray(self._sizes(shard), dtype=np.int64)
        if not self.shuffle or len(sizes) < 2:
            return sizes
        permutation_seed = _seeded_integer(self.seed, self.epoch, shard, 29)
        multiplier, offset = _affine_permutation_parameters(
            len(sizes), permutation_seed
        )
        order = (
            multiplier * np.arange(len(sizes), dtype=np.int64) + offset
        ) % len(sizes)
        return sizes[order]

    def _count_empty_start(
        self,
        sizes: np.ndarray,
        atom_capacity: int,
        history_limit: int,
    ) -> tuple[int, int, int, tuple[int, ...]]:
        """Count completed batches and retain the final cross-shard carry."""
        length = len(sizes)
        if length == 0:
            return 0, 0, 0, ()
        prefix = np.empty(length + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(sizes, dtype=np.int64, out=prefix[1:])
        starts = np.arange(length, dtype=np.int64)
        atom_ends = np.searchsorted(
            prefix,
            prefix[:-1] + atom_capacity,
            side="right",
        ) - 1
        next_positions = np.minimum(
            np.minimum(atom_ends, starts + self.max_structures),
            length,
        )
        if bool(np.any(next_positions <= starts)):
            index = int(np.flatnonzero(next_positions <= starts)[0])
            raise ValueError(
                f"structure in fast batch count exceeds atom/edge budget at "
                f"ordered position {index}"
            )

        jump = np.empty(length + 1, dtype=np.int64)
        jump[:-1] = next_positions
        jump[-1] = length
        levels = [jump]
        for _ in range(1, length.bit_length()):
            previous = levels[-1]
            levels.append(previous[previous])

        final_start = 0
        completed = 0
        for level, destinations in reversed(list(enumerate(levels))):
            destination = int(destinations[final_start])
            if destination < length:
                final_start = destination
                completed += 1 << level
        carry = sizes[final_start:]
        carry_count = len(carry)
        carry_atoms = int(carry.sum(dtype=np.int64))
        total_completed = completed
        if carry_count == self.max_structures or carry_atoms == atom_capacity:
            total_completed += 1
            carry_count = 0
            carry_atoms = 0

        def advance(steps: int) -> int:
            position = 0
            level = 0
            while steps:
                if steps & 1:
                    position = int(levels[level][position])
                steps >>= 1
                level += 1
            return position

        recent: list[int] = []
        first = max(0, total_completed - history_limit)
        start = advance(first)
        for batch_index in range(first, total_completed):
            end = advance(batch_index + 1)
            recent.append(end - start)
            start = end
        return total_completed, carry_count, carry_atoms, tuple(recent)

    def fast_global_batch_plan(self) -> tuple[int, tuple[int, ...]]:
        """Count exact batches and retain tail sizes with O(one shard) memory."""
        atom_capacity = self.max_atoms
        if self.max_edges > 0:
            atom_capacity = min(
                atom_capacity, self.max_edges // self.max_num_neighbors
            )
        if atom_capacity < 1:
            raise ValueError("edge budget cannot contain one atom")

        if self.sampling_mode == "global_permutation":
            if (
                self._cached_global_plan_epoch == self.epoch
                and self._cached_global_plan is not None
            ):
                return self._cached_global_plan
            sizes = self._global_sizes()[self._global_order()]
            if bool(np.any(sizes > atom_capacity)):
                position = int(np.flatnonzero(sizes > atom_capacity)[0])
                raise ValueError(
                    f"structure at global-permutation position {position} exceeds "
                    f"atom/edge batch capacity={atom_capacity}"
                )
            if self.require_full_batches:
                count = len(sizes) // self.max_structures
                complete = sizes[:count * self.max_structures].reshape(count, self.max_structures)
                if bool(np.any(complete.sum(axis=1) > atom_capacity)):
                    raise ValueError("atom/edge budget splits a required full training batch")
                result = count, (self.max_structures,) * min(count, max(2, 2 * self.world_size))
                self._cached_global_plan_epoch = self.epoch
                self._cached_global_plan = result
                return result
            prefix = np.empty(len(sizes) + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=prefix[1:])
            position = 0
            completed = 0
            recent: deque[int] = deque(maxlen=max(2, 2 * self.world_size))
            while position < len(sizes):
                atom_end = int(
                    np.searchsorted(
                        prefix,
                        prefix[position] + atom_capacity,
                        side="right",
                    )
                    - 1
                )
                end = min(atom_end, position + self.max_structures, len(sizes))
                if end <= position:
                    raise ValueError(
                        "global-permutation batch plan cannot fit one structure"
                    )
                recent.append(end - position)
                completed += 1
                position = end
            result = completed, tuple(recent)
            self._cached_global_plan_epoch = self.epoch
            self._cached_global_plan = result
            return result

        completed = 0
        carry_count = 0
        carry_atoms = 0
        recent: list[int] = []

        history_limit = max(2, 2 * self.world_size)

        def record(batch_structures: Sequence[int]) -> None:
            recent.extend(int(value) for value in batch_structures)
            del recent[:-history_limit]

        for shard in self._shard_order():
            sizes = self._ordered_sizes(shard)
            if bool(np.any(sizes > atom_capacity)):
                local_index = int(np.flatnonzero(sizes > atom_capacity)[0])
                raise ValueError(
                    f"structure in shard {shard} at ordered position {local_index} "
                    f"exceeds atom/edge batch capacity={atom_capacity}"
                )
            cursor = 0
            while carry_count and cursor < len(sizes):
                size = int(sizes[cursor])
                if (
                    carry_count + 1 > self.max_structures
                    or carry_atoms + size > atom_capacity
                ):
                    completed += 1
                    record([carry_count])
                    carry_count = 0
                    carry_atoms = 0
                    break
                carry_count += 1
                carry_atoms += size
                cursor += 1
                if (
                    carry_count == self.max_structures
                    or carry_atoms == atom_capacity
                ):
                    completed += 1
                    record([carry_count])
                    carry_count = 0
                    carry_atoms = 0
                    break
            if cursor == len(sizes):
                continue
            (
                shard_completed,
                carry_count,
                carry_atoms,
                shard_recent,
            ) = self._count_empty_start(
                sizes[cursor:], atom_capacity, history_limit
            )
            completed += shard_completed
            record(shard_recent)
        if carry_count > 0:
            completed += 1
            record([carry_count])
        return completed, tuple(recent)

    def fast_global_batch_count(self) -> int:
        """Count the exact greedy batches with O(one shard) working memory."""
        return self.fast_global_batch_plan()[0]

    def __len__(self) -> int:
        global_count, recent = self.fast_global_batch_plan()
        remainder = global_count % (self.logical_world_size or self.world_size)
        if remainder:
            if self.balance_policy == "drop":
                global_count -= remainder
            elif self.balance_policy == "pad":
                global_count += (self.logical_world_size or self.world_size) - remainder
            elif self.balance_policy == "rebalance":
                width = self.logical_world_size or self.world_size
                if (sum(recent[-remainder:]) < width
                    and (self.logical_world_size or global_count <= width
                         or sum(recent[-(width + remainder):]) < 2 * width)):
                    raise RuntimeError(
                        f"tail has only {sum(recent[-remainder:])} samples for "
                        f"world_size={(self.logical_world_size or self.world_size)}; cannot rebalance without "
                        "padding"
                    )
                global_count += (self.logical_world_size or self.world_size) - remainder
            else:
                raise RuntimeError(
                    f"tail has {remainder} global batches for world_size="
                    f"{(self.logical_world_size or self.world_size)}; select balance_policy='drop', 'pad', "
                    "or 'rebalance'"
                )
        return global_count // (self.logical_world_size or self.world_size)
