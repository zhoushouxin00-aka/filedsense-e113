"""Plan complete optimizer updates without dropping or repeating structures."""

from functools import wraps


def wave_layout(samples, world, structures, accumulation):
    """Return the number of regular microbatches and the final microbatch sizes."""
    if min(world, structures, accumulation) < 1 or samples < world * accumulation:
        raise ValueError("A complete optimizer update needs a sample per rank and microbatch")
    capacity = world * structures
    updates, remaining = divmod(samples, capacity * accumulation)
    if not remaining:
        return updates * accumulation, ()

    tail_waves = accumulation
    if remaining < world * accumulation:
        # A tiny tail cannot fill all ranks in this update. Redistribute
        # the preceding update and the tail across two complete updates.
        updates -= 1
        remaining += capacity * accumulation
        tail_waves += accumulation
    if remaining < world * tail_waves:
        raise ValueError("The final updates cannot give every rank a nonempty microbatch")

    tail = []
    for later in range(tail_waves - 1, -1, -1):
        width = min(capacity, remaining - world * later)
        tail.append(width)
        remaining -= width
    return updates * accumulation, tuple(tail)


def validate_pilot_window(regular, tail, accumulation, source, count, *, include_tail=False):
    """Check an optimizer window whose starting cursor can be set directly."""
    full_updates = regular // accumulation
    available = (regular + len(tail)) // accumulation if include_tail else full_updates
    if min(source, count) < 1 or source > full_updates + 1 or source + count - 1 > available:
        raise ValueError(f"Pilot window {source}–{source + count - 1} exceeds available updates {available}")


def _windows(regular, tail, capacity, resume):
    """Yield complete sampler cursor intervals, including after a mid-epoch resume."""
    boundary = regular * capacity
    if resume < boundary and resume % capacity:
        raise ValueError("Resume cursor is not on a full-epoch microbatch boundary")
    for begin in range(resume, boundary, capacity):
        yield begin, begin + capacity
    for width in tail:
        end = boundary + width
        if resume < end:
            if resume > boundary:
                raise ValueError("Resume cursor is inside a full-epoch tail microbatch")
            yield boundary, end
        boundary = end


def _assign_partial(indices, costs, world):
    """Keep tail quotas within one structure and use atom counts to balance them."""
    base_quota, extra = divmod(len(indices), world)
    quotas = [base_quota + (rank < extra) for rank in range(world)]
    slots = [[] for _ in range(world)]
    totals = [0] * world
    order = sorted(range(len(indices)), key=lambda index: (-costs[index], index))
    for index in order:
        rank = min(
            (rank for rank in range(world) if len(slots[rank]) < quotas[rank]),
            key=lambda rank: (totals[rank], len(slots[rank]), rank),
        )
        slots[rank].append(index)
        totals[rank] += costs[index]
    return [[indices[index] for index in sorted(slot)] for slot in slots]


def install(config, world, assign_pairs, *, owners=None, mode_name=None):
    """Enable full-epoch balancing on the native streaming training sampler."""
    from orbv3_repro.data.sampler import StreamingShardBatchSampler, _Cursor

    data, runtime = config["data"], config["runtime"]
    if (
        runtime.get("pet_loss_normalization") != "global-valid-v1"
        or runtime.get("balanced_batching", False)
        or config["model"].get("loss_recipe") != "pet_efs_v1"
        or data.get("train_sampling_mode") != "global_permutation"
        or data.get("logical_batch_world_size")
        or data.get("require_full_train_batches")
        or config["distributed"].get("batch_balance_policy") != "rebalance"
    ):
        raise ValueError("Full-epoch balancing requires native global-valid EFS and rebalance")
    accumulation = runtime["gradient_accumulation_steps"]
    original_iter = StreamingShardBatchSampler._iter_from
    original_length = StreamingShardBatchSampler.__len__
    if getattr(original_iter, "_e113_fixed_balance", False):
        raise RuntimeError("Fixed balance already installed")

    def layout(sampler):
        if (
            sampler.sampling_mode != "global_permutation"
            or sampler.world_size != world
            or sampler.logical_world_size
            or sampler.require_full_batches
            or sampler.balance_policy != "rebalance"
            or sampler.max_structures != data["max_structures_per_batch"]
            or sampler.max_structures % 2
        ):
            raise ValueError("Unexpected full-epoch training sampler topology")
        if owners is not None and owners.shape != (sampler.sample_count,):
            raise ValueError("Rank layout size differs from the training sampler")
        return wave_layout(sampler.sample_count, world, sampler.max_structures, accumulation)

    @wraps(original_length)
    def length(self):
        if not self.shuffle:
            return original_length(self)
        regular, tail = layout(self)
        return regular + len(tail)

    @wraps(original_iter)
    def reassigned(self, start, *, update_state):
        if not self.shuffle:
            yield from original_iter(self, start, update_state=update_state)
            return
        regular, tail = layout(self)
        cursor = self._normalize_cursor(start)
        if cursor.shard == len(self.shard_lengths):
            return
        order = self._global_order()
        sizes = self._global_sizes()
        capacity = world * self.max_structures
        max_atoms = self.max_atoms
        if self.max_edges > 0:
            max_atoms = min(max_atoms, self.max_edges // self.max_num_neighbors)
        for begin, end in _windows(regular, tail, capacity, cursor.sample):
            window = order[begin:end]
            if owners is None:
                indices, costs = window.tolist(), sizes[window].tolist()
                assign = assign_pairs if len(indices) == capacity else _assign_partial
                slots = assign(indices, costs, world)
                batch = slots[self.rank]
            else:
                wave_owners = owners[begin:end]
                base, extra = divmod(len(window), world)
                if int(wave_owners.max()) >= world:
                    raise ValueError("Rank layout contains an invalid owner")
                quotas = [base + (rank < extra) for rank in range(world)]
                if [int((wave_owners == rank).sum()) for rank in range(world)] != quotas:
                    raise ValueError("Rank layout changed the full-epoch rank quotas")
                batch = window[wave_owners == self.rank].tolist()
            if int(sizes[batch].sum()) > max_atoms:
                raise ValueError("Full-epoch balance exceeds a rank batch budget")
            if update_state:
                self._pending_cursors.append(_Cursor(0, end))
            yield batch

    reassigned._e113_fixed_balance = True
    StreamingShardBatchSampler._iter_from = reassigned
    StreamingShardBatchSampler.__len__ = length
    mode = mode_name or ("atoms-full-epoch" if owners is None else "t16-t17-full-epoch")
    print(f"Fixed-cardinality E113 balancing: {mode}", flush=True)
