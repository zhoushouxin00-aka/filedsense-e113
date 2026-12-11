"""Conservative logical force-loss groups for physical batch packing."""
import torch
from orb_models.forcefield import base
from orb_models.forcefield.loss import _conditional_huber_force_loss
from orbv3_repro.training.losses import LOGICAL_FORCE_GROUP_SIZE

def install_logical_conservative_force_reduction():
    import orb_models.forcefield.conservative_regressor as cr
    original = cr.forces_loss_function
    if getattr(original, "_orbv3_logical_conservative", False):
        return
    def grouped(**kw):
        out = original(**kw)
        group = int(LOGICAL_FORCE_GROUP_SIZE.get())
        if not kw["training"] or not group or len(kw["n_node"]) == group:
            return out
        if group < 1 or len(kw["n_node"]) % group:
            raise ValueError("incomplete conservative logical force group")
        if kw["fix_atoms"] is not None and bool(kw["fix_atoms"].any()):
            raise ValueError("logical conservative force grouping does not support fixed atoms")
        if not kw["loss_type"].startswith("condhuber_"):
            raise ValueError("logical conservative force grouping requires conditional Huber")
        counts = kw["n_node"].reshape(-1, group).sum(1).tolist()
        target = kw["normalizer"](kw["raw_target"].squeeze(-1), online=False)
        pred = kw["pred"].squeeze(-1)
        delta = float(kw["loss_type"].split("_")[1])
        loss = torch.stack([_conditional_huber_force_loss(p, y, delta)
                           for p, y in zip(pred.split(counts), target.split(counts), strict=True)]).mean()
        return base.ModelOutput(loss=loss, log={**out.log, kw["name"]+"_loss":loss})
    grouped._orbv3_logical_conservative = True
    cr.forces_loss_function = grouped
