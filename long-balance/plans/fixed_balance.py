"""Opt-in fixed-cardinality reassignment of the native E113 rank batches."""
from __future__ import annotations

from functools import wraps
import json
import os
from pathlib import Path
import tomllib


def assign_pairs(indices, costs, world):
    """Equal quotas, indivisible adjacent pairs, deterministic largest-first packing."""
    if world < 1 or not indices or len(indices) % (2 * world) or len(costs) != len(indices):
        raise ValueError("Expected one full even rank batch per rank")
    quota = len(indices) // (2 * world)
    groups = [int(costs[i]) + int(costs[i + 1]) for i in range(0, len(costs), 2)]
    if min(groups) <= 0:
        raise ValueError("Invalid graph cost")
    order = sorted(range(len(groups)), key=lambda i: (-groups[i], i))
    slots = [[] for _ in range(world)]
    totals = [0] * world
    for group in order:
        rank = min((r for r in range(world) if len(slots[r]) < quota),
                   key=lambda r: (totals[r], len(slots[r]), r))
        slots[rank].append(group)
        totals[rank] += groups[group]
    # Move the most expensive tail toward the lightest rank in a few bounded
    # swaps. Both groups keep their original pair order and both quotas stay fixed.
    for _ in range(world):
        light = min(range(world), key=totals.__getitem__)
        heavy = max(range(world), key=totals.__getitem__)
        gap = totals[heavy] - totals[light]
        if gap <= 1:
            break
        pair = min(((abs(gap - 2 * (groups[a] - groups[b])), a, b)
                    for a in slots[heavy] for b in slots[light]
                    if 0 < groups[a] - groups[b] < gap), default=None)
        if pair is None:
            break
        _, a, b = pair
        slots[heavy][slots[heavy].index(a)] = b
        slots[light][slots[light].index(b)] = a
        delta = groups[a] - groups[b]
        totals[heavy] -= delta
        totals[light] += delta
    return [[int(indices[i]) for p in sorted(slot) for i in (2*p, 2*p+1)]
            for slot in slots]


def _loaded_costs(path):
    if not path:
        raise ValueError("Set E113_FIXED_BALANCE_COSTS for graph-cost mode")
    with Path(path).open() as f:
        rows = json.load(f)["structures"]
    return {int(i): int(info["score"]) for i, info in rows.items()}



def _load_plan(path, config, *, world):
    if not path:
        raise ValueError("Set E113_FIXED_BALANCE_PLAN for orb-exact mode")
    with Path(path).open() as f:
        plan = json.load(f)
    required = {
        "world": world, "seed": config["runtime"]["seed"],
        "structures": config["data"]["max_structures_per_batch"],
        "accumulation": config["runtime"]["gradient_accumulation_steps"],
        "architecture": config["model"]["architecture"],
        "edge_width": config["model"]["pet_edge_width"],
    }
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("Precomputed graph plan shape/seed must match this E113 run")
    schema = plan["schema"]
    if schema == 1:
        source = {str(plan["epoch"]): {"windows": plan["windows"]}}
    elif schema == 2:
        source = plan["epochs"]
    else:
        raise ValueError(f"Unsupported graph plan schema {schema}")
    quota = plan["structures"]
    span = quota * world
    epochs = {}
    for epoch_key, epoch_data in source.items():
        epoch = int(epoch_key)
        indices = {}
        for p, row in epoch_data["windows"].items():
            position = int(p)
            original, slots = row["original"], row["slots"]
            if (position < 0 or position % span or len(original) != span
                    or len(set(original)) != len(original) or len(slots) != world
                    or any(len(rank_slot) != quota for rank_slot in slots)):
                raise ValueError("Invalid full window in precomputed graph plan")
            pairs = lambda slot: zip(slot[::2], slot[1::2], strict=True)
            if sorted(pairs(original)) != sorted(p for slot in slots for p in pairs(slot)):
                raise ValueError("Precomputed graph plan changes the structure or pair identity")
            indices[position] = original, slots
        if schema == 2 and set(indices) != set(range(0, len(indices) * span, span)):
            raise ValueError(f"Non-contiguous graph plan positions in epoch {epoch}")
        epochs[epoch] = indices
    if schema == 2:
        if not epochs or set(epochs) != set(range(len(epochs))):
            raise ValueError("Expected contiguous epochs starting at zero")
        lengths = [len(epochs[epoch]) for epoch in range(len(epochs))]
        full = plan["sample_count"] // span
        accum = plan["accumulation"]
        if (any(n != full or n % accum for n in lengths[:-1])
                or not 0 < lengths[-1] <= full
                or sum(lengths) != plan["through_step"] * accum):
            raise ValueError("Graph plan does not cover the declared optimizer steps")
    return plan["sample_count"], epochs


def install(config_path):
    """Attach the planner to the original training sampler only."""
    mode = os.environ.get("E113_FIXED_BALANCE", "")
    if not mode:
        return
    modes = ("atoms", "orb-cost", "orb-exact", "atoms-full-epoch", "t16-t17-full-epoch", "unpadded-full-epoch")
    if mode not in modes:
        raise ValueError(f"E113_FIXED_BALANCE must be one of {', '.join(modes)}")
    with Path(config_path).open("rb") as f:
        config = tomllib.load(f)
    world = int(os.environ["WORLD_SIZE"])
    if mode in ("atoms-full-epoch", "t16-t17-full-epoch", "unpadded-full-epoch"):
        from full_epoch import install as install_full_epoch

        owners = None
        if mode in ("t16-t17-full-epoch", "unpadded-full-epoch"):
            from t16_t17_layout import read_layout

            directory = os.environ.get("E113_FULL_EPOCH_LAYOUT")
            if not directory:
                raise ValueError(f"Set E113_FULL_EPOCH_LAYOUT for {mode} mode")
            owners = read_layout(directory, config, world)
        install_full_epoch(config, world, assign_pairs, owners=owners, mode_name=mode)
        return
    data = config["data"]
    runtime = config["runtime"]
    distributed = config["distributed"]
    if (runtime.get("pet_loss_normalization") != "global-valid-v1"
            or runtime.get("balanced_batching", False)
            or config["model"].get("loss_recipe") != "pet_efs_v1"
            or data.get("train_sampling_mode") != "global_permutation"
            or data.get("logical_batch_world_size")
            or not data.get("require_full_train_batches")
            or distributed.get("batch_balance_policy") != "drop"):
        raise ValueError("The fixed planner requires native E113 global-valid EFS and full batches")
    from orbv3_repro.data.sampler import StreamingShardBatchSampler

    graph_costs = _loaded_costs(os.environ.get("E113_FIXED_BALANCE_COSTS")) if mode == "orb-cost" else {}
    exact_plan = (
        _load_plan(os.environ.get("E113_FIXED_BALANCE_PLAN"), config, world=world)
        if mode == "orb-exact" else None
    )
    original = StreamingShardBatchSampler._iter_from
    if getattr(original, "_e113_fixed_balance", False):
        raise RuntimeError("Fixed balance already installed")

    @wraps(original)
    def reassigned(self, start, *, update_state):
        baseline = original(self, start, update_state=update_state)
        if not (update_state and self.shuffle and self.require_full_batches):
            yield from baseline
            return
        if self.sampling_mode != "global_permutation" or self.world_size != world or self.logical_world_size:
            raise ValueError("Unexpected training sampler topology")
        width = self.max_structures
        order = self._global_order()
        sizes = self._global_sizes()
        position = start.sample
        for local_batch in baseline:
            window = order[position:position + width * self.world_size]
            lo = self.rank * width
            if list(window[lo:lo+width]) != local_batch or len(local_batch) != width:
                raise ValueError("Reassignment would change the optimizer window sample set")
            if exact_plan is not None:
                expected_size, assignments = exact_plan
                if self.sample_count != expected_size:
                    raise ValueError("Precomputed graph plan uses a different dataset size")
                plan_row = assignments.get(self.epoch, {}).get(position)
                if plan_row is not None:
                    expected, slots = plan_row
                    if window.tolist() != expected:
                        raise ValueError("Epoch/window identity differs from precomputed ORB plan")
                    position += width * self.world_size
                    yield slots[self.rank].copy()
                    continue
            if mode == "orb-cost":
                missing = [int(i) for i in window if int(i) not in graph_costs]
                if missing:
                    # Untimed warmup/validation windows can fall outside a
                    # precomputed profiling cost table. Use consistent units
                    # across the entire window when that happens.
                    costs = sizes[window]
                else:
                    costs = [graph_costs[int(i)] for i in window]
            else:
                costs = sizes[window]
            slots = assign_pairs(window.tolist(), costs, self.world_size)
            position += width * self.world_size
            yield slots[self.rank]

    reassigned._e113_fixed_balance = True
    StreamingShardBatchSampler._iter_from = reassigned
    print(f"Fixed-cardinality E113 balancing: {mode}", flush=True)
