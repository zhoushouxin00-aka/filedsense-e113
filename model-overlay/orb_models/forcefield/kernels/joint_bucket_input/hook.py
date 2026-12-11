"""Attach the NC joint-input plan to the existing local attention producer."""

from collections import Counter
from contextvars import ContextVar
from functools import wraps

from .ops import begin_joint_input, prepare_from_metadata


def configure_joint_bucket_inputs(active, *, custom_center_vjp=False, retain_center_view=False):
    """Return a per-call lookup for the existing NC bucket-loop builder.

    The caller's `active` context must be scoped to strict, checked NC
    training. The returned link replaces only the local edge residual and
    each pack call. None means run the original loop and its original residual.
    """
    from orb_models.forcefield.local_recipe_processor import LocalAttention, LocalRecipeProcessor

    current = ContextVar("e113_joint_bucket_inputs", default=None)
    original_forward = LocalRecipeProcessor.forward
    original_metadata = LocalRecipeProcessor._metadata
    counts = Counter()

    @wraps(original_forward)
    def processor_forward(self, *args, **kwargs):
        eligible = (active.get() and type(self) is LocalRecipeProcessor and self.training
                    and self.sequence == "SFR-DFR" and self.recipe == "pet"
                    and self.attention_kernel == "sdpa" and self.attention_layout == "bucket32"
                    and self.num_gnn_blocks == 16 and self.edge_width == 256)
        layers = frozenset(macro[0] for macro in self.macros[1:]) if eligible else ()
        token = current.set((layers, {}) if layers and all(type(layer) is LocalAttention for layer in layers) else None)
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            current.reset(token)

    @wraps(original_metadata)
    def metadata(self, endpoint, n, weights):
        result = original_metadata(self, endpoint, n, weights)
        scope = current.get()
        if scope is not None and weights.is_cuda:
            plan = prepare_from_metadata(result, verified=True)
            if plan is not None:
                scope[1][id(result)] = result, plan
                counts["plans"] += 1
        return result

    def lookup(layer, edges, metadata_result):
        scope = current.get()
        saved = None if scope is None else scope[1].get(id(metadata_result))
        if saved is None or saved[0] is not metadata_result or layer not in scope[0]:
            # The initial edges also feed later G blocks and the first R skip.
            # Preserve the old fan-in at that shared input.
            counts["fallbacks"] += 1
            return None
        link = begin_joint_input(edges, saved[1], verified_private_input=True,
                                 custom_center_vjp=custom_center_vjp, retain_center_view=retain_center_view)
        counts["calls" if link is not None else "fallbacks"] += 1
        return link

    LocalRecipeProcessor.forward = processor_forward
    LocalRecipeProcessor._metadata = metadata
    return lookup, counts
