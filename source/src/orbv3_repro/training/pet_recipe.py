"""Fixed PET EFS objective in physical units, on ORB predictions and heads."""
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from orb_models.forcefield import base
from .metric_reduction import metric_count_key

PET_DENOMINATORS=ContextVar('pet_denominators',default=None)
SE=0.7373145837052804
SF=2.819273232281288
SS=0.054621378929797154


def statistics(config):
    p=Path(config.reference_path)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=config.reference_sha256:
        raise ValueError('PET statistics hash mismatch')
    s=json.loads(p.read_text())
    assert s['train_count']==1009850
    return s


def install_fixed_statistics(model,config):
    s=statistics(config)
    refs=s['allscaip_per_atom']['element_references']
    ref=model.heads['energy'].reference.linear.weight
    with torch.no_grad():
        ref.zero_();ref.reshape(-1)[:len(refs)]=ref.new_tensor(refs)
        for name,module in model.named_modules():
            if hasattr(module,'bn') and hasattr(module,'online'):
                scale=SE if name=='heads.energy.normalizer' else SF if 'forces' in name else SS
                module.online=False;module.bn.running_mean.zero_();module.bn.running_var.fill_(scale**2)
                module.bn.num_batches_tracked.zero_()
    ref.requires_grad_(False)


def full_stress(x):
    if x.shape[-2:]==(3,3):
        return x.reshape(-1,9)
    if x.shape[-1]!=6:
        raise ValueError('Stress must be Voigt xx yy zz yz xz xy or a 3x3 tensor')
    return x[:,[0,5,4,5,1,3,4,3,2]]


def loss(model,batch):
    counts = PET_DENOMINATORS.get()
    if counts is not None and counts.get("valid_labels", False):
        from .valid_labels import loss as valid_loss
        return valid_loss(model, batch, counts)
    out=model(batch)
    c=hasattr(model,'grad_forces_name')
    n=batch.n_node.to(dtype=out['energy'].dtype)
    ep=model.heads['energy'].denormalize(out['energy'],batch).reshape(-1)
    et=batch.system_targets['energy'].reshape(-1)
    ef=(ep-et)/n
    direct_f=model.heads['forces'].denormalize(out['forces'],batch)
    direct_s=full_stress(model.heads['stress'].denormalize(out['stress'],batch))
    ft=batch.node_targets['forces'];st=full_stress(batch.system_targets['stress'])
    fp=out[model.grad_forces_name] if c else direct_f
    sp=full_stress(out[model.grad_stress_name]) if c else direct_s
    ferr=fp-ft;serr=sp-st
    if c:
        vol=torch.linalg.det(batch.system_features['cell']).abs()
        serr=serr*(vol/n)[:,None]
        specs=[('energy',ef/SE,0.0038058995603994098,1.,'structures'),('forces',ferr/SE,0.010149065494398425,1.,'force_components'),('stress',serr/SE,0.0076117991207988196,.15,'stress_components'),('aux_forces',(direct_f-ft)/SF,.02/SF,.01,'force_components'),('aux_stress',(direct_s-st)/SS,.005,.001,'stress_components')]
    else:
        specs=[('energy',ef/SE,.015,.05,'structures'),('forces',ferr/SF,.02/SF,1.,'force_components'),('stress',serr/SS,.005,.10,'stress_components')]
    counts=PET_DENOMINATORS.get();logs={};total=ef.new_zeros(())
    for name,error,delta,weight,key in specs:
        values=F.huber_loss(error,torch.zeros_like(error),delta=delta,reduction='none')
        value=values.mean() if counts is None else values.sum()*counts['world']/counts[key].to(dtype=values.dtype)
        weighted=weight*value;total=total+weighted
        logs[name+'_loss']=weighted
    # Confidence is retained for native checkpoint compatibility but explicitly unsupervised.
    if 'confidence' in out:
        total=total+out['confidence'].sum()*0.
    for name,err in [('primary_energy_mae',ef),('primary_force_mae',ferr),('primary_stress_mae',serr)]:
        logs[name]=err.abs().mean();logs[metric_count_key(name)]=err.numel()
    with torch.no_grad():
        for name,err in [('primary_energy',ef),('primary_force',ferr),('primary_stress',serr),
                         ('non_conservative_forces_per_atom',direct_f-ft),
                         ('non_conservative_stress',direct_s-st),('stress',sp-st)]:
            logs[name+'_mse']=err.square().mean();logs[metric_count_key(name+'_mse')]=err.numel()
            if not name.startswith('primary_'):
                logs[name+'_mae']=err.abs().mean();logs[metric_count_key(name+'_mae')]=err.numel()
        forces=[('non_conservative_forces',direct_f)]
        if c: forces.append(('forces',fp))
        for name,pred in forces:
            for axis,index in zip('xyz',range(3)):
                key=name+'_mae_'+axis
                logs[key]=(pred-ft)[:,index].abs().mean();logs[metric_count_key(key)]=len(ft)
            key=name+'_cosine_similarity'
            logs[key]=F.cosine_similarity(pred,ft,dim=-1).mean();logs[metric_count_key(key)]=len(ft)
        if c:
            # Same matrix-generator Frobenius norm / atom count as PET. The
            # conservative forward already computes this; no added loss term.
            rotation=out[model.grad_rotation_name].reshape(len(n),9)
            logs['rotational_grad_norm']=(rotation.norm(dim=1)/n).mean()
            logs[metric_count_key('rotational_grad_norm')]=len(n)
    logs['energy_mae_per_atom_raw']=ef.abs().mean()
    logs[metric_count_key('energy_mae_per_atom_raw')]=len(n)
    logs['loss']=total
    return base.ModelOutput(loss=total,log=logs)


def accumulation_counts(batches,device):
    count=torch.tensor([sum(len(b.n_node) for b in batches),sum(int(b.n_node.sum()) for b in batches)],dtype=torch.float64,device=device)
    # Match metatrain.normalized_accumulation exactly: rank-local logical
    # means, followed by DDP's existing mean over ranks. Validation separately
    # aggregates metric numerators/counts globally.
    return dict(structures=count[0],force_components=3*count[1],stress_components=9*count[0],world=1)


def merge_physical_batches(batches, factor):
    """Coalesce existing rank-local windows, preserving sample order and targets.

    Random augmentation and worker sampling have already run. The sampler's
    logical microbatch/GA, optimizer window, epoch tail and cursor stay intact.
    PET_DENOMINATORS still counts the full original rank-local update window.
    """
    if type(factor) is not int or factor < 1:
        raise ValueError("Physical merge factor must be a positive integer")
    if factor == 1:
        return batches
    if any(batch.positions.device.type != 'cpu' for batch in batches):
        raise ValueError("Coalesce before device transfer")
    return [base.batch_graphs(list(batches[i:i+factor]))
            for i in range(0, len(batches), factor)]
