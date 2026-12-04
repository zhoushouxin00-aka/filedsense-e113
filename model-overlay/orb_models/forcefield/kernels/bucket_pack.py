"""Connect attention token packing to the frozen S and D metadata producer."""

import atexit
from contextvars import ContextVar
from functools import wraps
import os


def configure_bucket_pack(trainer_module, *, collect):
    from .attention_pack_op import native_attention_pack

    if collect:
        from .workload import install_collection

        workload = install_collection(trainer_module)

        def observe(projected, edges, edge_ids, positions, width):
            return workload.run("attention_pack", native_attention_pack,
                                (projected, edges, edge_ids, positions), (width,))

        return observe

    from orb_models.forcefield.local_recipe_processor import LocalRecipeProcessor
    from .attention_pack_op import attention_pack, prepare_attention_pack

    current = ContextVar("e113_attention_pack_layout", default=None)
    counts = {"plans": 0, "uses": 0}
    process = os.getpid()
    original_forward = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata

    @wraps(original_forward)
    def processor_forward(self, *args, **kwargs):
        eligible = (type(self) is LocalRecipeProcessor and self.training
                    and self.recipe == "pet" and self.attention_layout == "bucket32")
        token = current.set({} if eligible else None)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        result = original_metadata(self, endpoint, n, weights)
        entries = current.get()
        if entries is not None:
            for group, centers, edge_ids, positions in result[0]:
                entries[id(edge_ids), id(positions)] = (
                    edge_ids, positions, edge_ids._version, positions._version,
                    len(centers), group.weights.size(1), endpoint.numel(), None,
                )
        return result

    @atexit.register
    def report():
        if os.getpid() == process:
            fields = " ".join(f"{name}={value}" for name, value in counts.items())
            print(f"E113_ATTENTION_PACK rank={os.environ.get('RANK', '0')} {fields}", flush=True)

    def pack(projected, edges, edge_ids, positions, width):
        entries = current.get()
        key = id(edge_ids), id(positions)
        entry = None if entries is None else entries.get(key)
        plan = None
        if entry is not None:
            ids, slots, id_version, slot_version, rows, original_width, num_edges, plan = entry
            if (ids is not edge_ids or slots is not positions
                    or (ids._version, slots._version) != (id_version, slot_version)
                    or (len(projected), width, len(edges)) != (rows, original_width, num_edges)):
                plan = None
            elif plan is None:
                plan = prepare_attention_pack(rows, width, num_edges, ids, slots, verified=True)
                if plan is not None:
                    entries[key] = (*entry[:-1], plan)
                    counts["plans"] += 1
        if plan is not None:
            counts["uses"] += 1
        return attention_pack(projected, edges, edge_ids, positions, width, plan=plan)

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    return pack
