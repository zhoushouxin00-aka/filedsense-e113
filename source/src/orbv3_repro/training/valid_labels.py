"""Pointwise PET objective with explicit valid labels and one count collective.

The training denominator covers the complete optimizer window on every rank.
DDP averages gradients, hence each local loss contribution includes world_size.
Validation uses local denominators and reduces metric sums/counts only at the end.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.nn import functional as F

from orb_models.forcefield import base
from .metric_reduction import metric_count_key

COUNT_KEYS = ("structures", "force_components", "stress_components")
LOSS_KEYS = ("energy_loss", "forces_loss", "stress_loss", "aux_forces_loss", "aux_stress_loss")


def counts_for_window(batches, device, *, distributed=True):
    """Count on CPU before H2D; submit a single packed asynchronous SUM."""
    from .pet_recipe import full_stress
    counts = torch.zeros(3, dtype=torch.int64)
    all_valid = True
    for b in batches:
        targets = (b.system_targets['energy'], b.node_targets['forces'],
                   full_stress(b.system_targets['stress']))
        for index, target in enumerate(targets):
            if target.device.type != 'cpu':
                raise ValueError('valid-label window counts must be prepared on CPU')
            if torch.isinf(target).any():
                raise ValueError('infinite target is invalid, not a missing label')
            valid_count = (~torch.isnan(target)).sum()
            counts[index] += valid_count
            all_valid = all_valid and int(valid_count) == target.numel()
    counts = counts.to(device=device)
    world, work = 1, None
    if distributed and dist.is_initialized():
        world = dist.get_world_size()
        work = dist.all_reduce(counts, op=dist.ReduceOp.SUM, async_op=True)
    return dict(zip(COUNT_KEYS, counts.unbind(), strict=True), world=world,
                valid_labels=True, work=work, packed=counts, all_valid=all_valid)


def masked_error(prediction, target, all_valid=False):
    if all_valid:
        return prediction - target, None
    # Only target NaNs mean missing. Do not hide a nonfinite model prediction.
    mask = ~torch.isnan(target)
    safe_target = torch.where(mask, target, torch.zeros_like(target))
    error = torch.where(mask, prediction - safe_target, prediction * 0.)
    return error, mask


def _mean(values, mask):
    if mask is None:
        return values.mean(), values.numel()
    count = mask.sum()
    return values.sum() / count.clamp_min(1).to(values.dtype), count


def complete_loss_metrics(metrics):
    """The multi-task total has no single label count: sum reduced term means."""
    metrics['loss'] = sum(metrics.get(key, 0.) for key in LOSS_KEYS)
    return metrics


def loss(model, batch, counts):
    from .pet_recipe import SE, SF, SS, full_stress
    out = model(batch)
    # Work.wait inserts a stream dependency on NCCL, after launching forward.
    work = counts.get('work')
    if work is not None:
        work.wait()
    all_valid = counts.get('all_valid', False)
    conservative = hasattr(model, 'grad_forces_name')
    n = batch.n_node.to(dtype=out['energy'].dtype)
    ep = model.heads['energy'].denormalize(out['energy'], batch).reshape(-1)
    direct_f = model.heads['forces'].denormalize(out['forces'], batch)
    direct_s = full_stress(model.heads['stress'].denormalize(out['stress'], batch))
    ft, st = batch.node_targets['forces'], full_stress(batch.system_targets['stress'])
    fp = out[model.grad_forces_name] if conservative else direct_f
    sp = full_stress(out[model.grad_stress_name]) if conservative else direct_s
    ef, em = masked_error(ep, batch.system_targets['energy'].reshape(-1), all_valid)
    ef = ef / n
    ferr, fm = masked_error(fp, ft, all_valid)
    serr, sm = masked_error(sp, st, all_valid)
    dfe = masked_error(direct_f, ft, all_valid)[0] if conservative else ferr
    dse = masked_error(direct_s, st, all_valid)[0] if conservative else serr
    physical_serr = serr
    if conservative:
        vol = torch.linalg.det(batch.system_features['cell']).abs()
        serr = serr * (vol/n)[:, None]
        specs = [('energy', ef/SE, em, .0038058995603994098, 1., 'structures'),
                 ('forces', ferr/SE, fm, .010149065494398425, 1., 'force_components'),
                 ('stress', serr/SE, sm, .0076117991207988196, .15, 'stress_components'),
                 ('aux_forces', dfe/SF, fm, .02/SF, .01, 'force_components'),
                 ('aux_stress', dse/SS, sm, .005, .001, 'stress_components')]
    else:
        specs = [('energy', ef/SE, em, .015, .05, 'structures'),
                 ('forces', ferr/SF, fm, .02/SF, 1., 'force_components'),
                 ('stress', serr/SS, sm, .005, .10, 'stress_components')]
    total, logs = ef.new_zeros(()), {}
    for name, error, mask, delta, weight, key in specs:
        values = F.huber_loss(error, torch.zeros_like(error), delta=delta, reduction='none')
        total = total + weight * values.sum() * counts['world'] / counts[key].clamp_min(1).to(values.dtype)
        # Metrics use per-term local means/counts, never the backprop scale.
        mean, count = _mean(values, mask)
        logs[name+'_loss'] = weight*mean
        logs[metric_count_key(name+'_loss')] = count
    if 'confidence' in out:
        total = total + out['confidence'].sum()*0.
    with torch.no_grad():
        for name, error, mask in [('primary_energy', ef, em), ('primary_force', ferr, fm),
                                 ('primary_stress', serr, sm),
                                 ('non_conservative_forces_per_atom', dfe, fm),
                                 ('non_conservative_stress', dse, sm), ('stress', physical_serr, sm)]:
            for suffix, value in [('mae', error.abs()), ('mse', error.square())]:
                mean, count = _mean(value, mask)
                logs[name+'_'+suffix] = mean
                logs[metric_count_key(name+'_'+suffix)] = count
        forces = [('non_conservative_forces', direct_f)]
        if conservative:
            forces.append(('forces', fp))
        for name, pred in forces:
            err, mask = masked_error(pred, ft, all_valid)
            for axis, index in zip('xyz', range(3), strict=True):
                key = name+'_mae_'+axis
                logs[key], logs[metric_count_key(key)] = _mean(err[:, index].abs(), None if mask is None else mask[:, index])
            rows = None if mask is None else mask.all(dim=-1)
            safe_target = ft if mask is None else torch.where(mask, ft, torch.zeros_like(ft))
            cosine = F.cosine_similarity(pred, safe_target, dim=-1)
            if rows is not None:
                cosine = torch.where(rows, cosine, cosine*0.)
            key = name+'_cosine_similarity'
            logs[key], logs[metric_count_key(key)] = _mean(cosine, rows)
        if conservative:
            rotation = out[model.grad_rotation_name].reshape(len(n), 9)
            logs['rotational_grad_norm'] = (rotation.norm(dim=1)/n).mean()
            logs[metric_count_key('rotational_grad_norm')] = len(n)
    logs['energy_mae_per_atom_raw'] = logs['primary_energy_mae']
    logs[metric_count_key('energy_mae_per_atom_raw')] = ef.numel() if em is None else em.sum()
    complete_loss_metrics(logs)
    return base.ModelOutput(loss=total, log=logs)
