"""Frozen PET/e10 model and execution semantics inside the ORB training host.

No PET architecture Trainer is constructed or called. The frozen PET model and small
math/data helpers are dependencies; ORB owns DDP, fit loop, optimizer stepping,
validation scheduling, checkpoint selection and the ASE database reader.
"""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import copy, math, time
import torch
from torch import nn
from torch.utils.data import DistributedSampler, ConcatDataset
from metatensor.learn.data._namedtuple import namedtuple
from metatomic.torch import systems_to_torch
from metatrain.pet.model import PET
from metatrain.utils.data import DatasetInfo, CollateFn, CombinedDataLoader, build_train_dataloaders, build_val_dataloaders, unpack_batch
from metatrain.utils.data.lmdb_dataset import _target_tensor_map
from metatrain.utils.data.readers.ase import expose_calculator_results
from metatrain.utils.data.target_info import get_energy_target_info,get_generic_target_info
from metatrain.utils.augmentation import O3Augmenter
from metatrain.utils.additive import get_remove_additive_transform
from metatrain.utils.scaler import get_remove_scale_transform
from metatrain.utils.neighbor_lists import get_requested_neighbor_lists,get_system_with_neighbor_lists_transform
from metatrain.utils.transfer import batch_to
from metatrain.utils.loss import LossAggregator
from metatrain.utils.normalized_accumulation import pointwise_counts,normalized_loss,PointwiseLossAccumulator
from metatrain.utils.evaluate_model import evaluate_model
from metatrain.utils.per_atom import average_by_num_atoms
from metatrain.utils.metrics import MAEAccumulator,RMSEAccumulator,VectorMetricsAccumulator,get_selected_metric
from orb_models.forcefield.base import ModelOutput
from orb_models.forcefield.atomic_system import SystemConfig
from orbv3_repro.data.ase_data import DeterministicAseDatabaseDataset,_resolve_source,DataBundle
from orbv3_repro.training.trainer import Trainer
from orbv3_repro.training.checkpoint import unwrap_model


class OrbPETDataset(DeterministicAseDatabaseDataset):
    """ORB opens and indexes ASE databases; frozen PET formats target metadata."""
    def __init__(self,path,options):
        super().__init__('omat24',_resolve_source(Path(path)),system_config=SystemConfig(8.,1000000),target_config=None,augmentations=[],base_seed=42,dtype=torch.float64)
        self.options=options
        self.sample_class=namedtuple('Sample',['system']+list(options))
    def __getitem__(self,index):
        # Deliberately bypass ORB's per-sample seeded SO3 __getitem__. Native O3
        # draws from the worker stream once per collated batch below.
        atoms=self._row(index).toatoms();expose_calculator_results(atoms)
        values=[systems_to_torch(atoms,dtype=torch.float64)]
        values.extend(_target_tensor_map(atoms,index,key,options) for key,options in self.options.items())
        return self.sample_class._make(values)
    def get_num_atoms(self,index):return int(self.source.structure_sizes[index])
    def get_all_atom_counts(self):return self.source.structure_sizes


@dataclass
class PETBatch:
    systems: list
    targets: dict
    extra: dict
    factors: dict | None = None
    @property
    def n_node(self):return torch.tensor([len(s) for s in self.systems],dtype=torch.long)
    @property
    def n_edge(self):return torch.tensor([len(s.get_neighbor_list(s.known_neighbor_lists()[0]).samples) for s in self.systems],dtype=torch.long)
    def to(self,device):
        s,t,e=batch_to(self.systems,self.targets,self.extra,dtype=torch.float32,device=device)
        return PETBatch(s,t,e,self.factors)


class LoaderView:
    def __init__(self,loaders,collate,shuffle):
        self.combined=CombinedDataLoader(loaders,shuffle=shuffle)
        self.collate_fn=collate
    def __len__(self):return len(self.combined)
    def __iter__(self):
        # Sticky exhaustion is required: CombinedDataLoader resets on exhaustion.
        return (PETBatch(*unpack_batch(batch)) for batch in self.combined)


class SamplerGroup:
    def __init__(self,samplers):self.samplers=samplers;self.epoch=0
    def set_epoch(self,epoch):
        self.epoch=epoch
        for s in self.samplers:s.set_epoch(epoch)
    def state_dict(self):return dict(epoch=self.epoch,start_batch=0,contract='e10-per-shard-distributed-seed0')
    def set_start_batch(self,index):
        if index:raise ValueError('PET bridge exact mid-epoch worker/RNG resume is not implemented; no silent restart')


def target_info(options):
    return {k:(get_energy_target_info(k,v,bool(v['forces']),bool(v['stress'])) if v['quantity']=='energy' else get_generic_target_info(k,v)) for k,v in options.items()}


def initialize_native(config,train_datasets,device,parent=None,parent_sha256=None):
    """Exact frozen constructor and fixed normalization, without PET Trainer."""
    from metatrain.composition import train_or_load_composition_model
    from metatrain.scaler import train_or_load_scaler
    architecture=config['architecture'];hypers=architecture['model'];training=architecture['training']
    assert not hypers['zbl'] and not hypers['long_range']['enable'] and not hypers['system_conditioning']
    info=DatasetInfo('angstrom',architecture['atomic_types'],target_info(config['training_set'][0]['targets']))
    if parent is None:
        model=PET(hypers,info)
    else:
        import hashlib
        from metatrain.pet.modules.finetuning import apply_finetuning_strategy
        with Path(parent).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==parent_sha256
        model=PET.load_checkpoint(torch.load(parent,map_location='cpu',weights_only=False),'finetune').restart(info)
        assert model.hypers==hypers
        model=apply_finetuning_strategy(model,training['finetune'],apply_inherit_heads=True)
    model.to(device=device,dtype=torch.float32)
    model.additive_models.to(dtype=torch.float64);model.scaler.to(dtype=torch.float64)
    # The fixed-weight helper uses the composition/scaler initializer only;
    # there is no architecture training loop or fitted data-dependent baseline.
    assert isinstance(training['atomic_baseline'],dict) and isinstance(training['fixed_scaling_weights'],dict)
    train_or_load_composition_model(model.additive_models[0],training['atomic_baseline'],train_datasets,[],training['batch_size'],False)
    train_or_load_scaler(model.scaler,train_datasets,list(model.additive_models),training['batch_size'],False,training['fixed_scaling_weights'],training['per_structure_targets'])
    return model


def loaders(model,training,train_datasets,val_datasets,distributed,fingerprint):
    targets=model.dataset_info.targets
    model.additive_models[0].weights_to(device='cpu',dtype=torch.float64)
    additive=copy.deepcopy(model.additive_models.to(dtype=torch.float64,device='cpu'))
    model.additive_models.to(distributed.device);model.additive_models[0].weights_to(device=distributed.device,dtype=torch.float64)
    model.scaler.scales_to(device='cpu',dtype=torch.float64)
    scaler=copy.deepcopy(model.scaler.to(dtype=torch.float64,device='cpu'))
    model.scaler.to(distributed.device);model.scaler.scales_to(device=distributed.device,dtype=torch.float64)
    base=[get_system_with_neighbor_lists_transform(get_requested_neighbor_lists(model)),get_remove_additive_transform(additive,targets),get_remove_scale_transform(scaler)]
    train_collate=CollateFn(target_keys=list(targets),callables=[O3Augmenter(targets,{}).apply_random_augmentations,*base])
    val_collate=CollateFn(target_keys=list(targets),callables=base)
    ts=[DistributedSampler(d,num_replicas=distributed.world_size,rank=distributed.rank,shuffle=True,drop_last=True) for d in train_datasets]
    vs=[DistributedSampler(d,num_replicas=distributed.world_size,rank=distributed.rank,shuffle=False,drop_last=False) for d in val_datasets]
    tl,epoch_samplers=build_train_dataloaders(train_datasets,ts,train_collate,training['batch_size'],None,0,training['num_workers'])
    vl=build_val_dataloaders(val_datasets,vs,val_collate,training['batch_size'],None,training['num_workers'])
    train_view=LoaderView(tl,train_collate,True);val_view=LoaderView(vl,val_collate,False)
    # These dummy generators are checkpoint metadata only: native DataLoaders
    # intentionally use the global worker-seeding RNG, not these generators.
    return DataBundle(ConcatDataset(train_datasets),ConcatDataset(val_datasets),SamplerGroup(epoch_samplers),SamplerGroup(vs),train_view,val_view,torch.Generator(),torch.Generator(),dict(fingerprint=fingerprint),None,None)


class PETLossHost(nn.Module):
    def __init__(self,pet,training):
        super().__init__();self.pet=pet;self.training_hypers=training
        self.loss_fn=LossAggregator(targets=pet.dataset_info.targets,config=training['loss'])
    def evaluate(self,batch,is_training):
        # Native validation keeps PET.training=True: normalization is removed in
        # the collator, so eval-only additive/scaling must not run here.
        self.pet.train()
        prediction=evaluate_model(self.pet,batch.systems,{k:self.pet.dataset_info.targets[k] for k in batch.targets},is_training=is_training)
        prediction=average_by_num_atoms(prediction,batch.systems,self.training_hypers['per_structure_targets'])
        targets=average_by_num_atoms(batch.targets,batch.systems,self.training_hypers['per_structure_targets'])
        prediction=self.pet.scaler.apply_scales(batch.systems,prediction,remove=False,use_per_target_scales=False,use_per_property_scales=True)
        return prediction,targets
    def loss(self,batch):
        prediction,targets=self.evaluate(batch,True)
        value=normalized_loss(self.loss_fn,prediction,targets,batch.extra,batch.factors)
        if torch.distributed.is_initialized():
            value=value+0.*sum(p.sum() for p in self.parameters() if p.requires_grad)
        return ModelOutput(loss=value,log=dict(loss=value))


class E10EMA(nn.Module):
    """Native per-state lerp, including float buffers, with ORB checkpoint API."""
    def __init__(self,model,decay):
        super().__init__();self.module=copy.deepcopy(model);self.decay=decay
        self.register_buffer('n_averaged',torch.tensor(1,dtype=torch.long))
    @torch.no_grad()
    def update_parameters(self,model):
        source=model.state_dict()
        for name,value in self.module.state_dict().items():
            if value.is_floating_point():value.lerp_(source[name].detach().to(value.device),1.-self.decay)
        self.n_averaged.add_(1)


class PETExecutionTrainer(Trainer):
    """ORB fit/DDP/checkpoint loop, with explicitly transplanted PET semantics."""
    pet_e10_execution=True
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.ema_model=E10EMA(unwrap_model(self.model),self.runtime.ema_decay)
    def restore(self,payload):
        raise ValueError('Exact native worker-state resume needs an explicit reviewed epoch recovery; disabled')
    def _train_step(self,batches,*,data_wait_seconds=0.,**diagnostics):
        assert 0<len(batches)<=self.runtime.gradient_accumulation_steps
        assert not any(diagnostics.values()),'Optional gradient probes not implemented for this bridge'
        raw=unwrap_model(self.model);self.model.train();self.optimizer.zero_grad(set_to_none=True)
        counts=[pointwise_counts(raw.loss_fn,b.targets) for b in batches]
        totals={k:sum(c[k] for c in counts) for k in raw.loss_fn.losses}
        started=time.perf_counter();loss_value=0.
        for i,(cpu,row) in enumerate(zip(batches,counts,strict=True)):
            cpu.factors={k:row[k]/v if v else 0. for k,v in totals.items()}
            batch=cpu.to(self.distributed.device)
            sync=self.model.no_sync() if self.distributed.enabled and i+1<len(batches) else nullcontext()
            with sync:
                output=self.model(batch)
                if not torch.isfinite(output.loss):raise FloatingPointError('nonfinite PET bridge loss')
                output.loss.backward();loss_value+=float(output.loss.detach())
        self._verify_gradients()
        assert all(p.dtype==torch.float32 and (p.grad is None or p.grad.dtype==torch.float32) for p in raw.pet.backend.parameters()),'PET backend must stay FP32'
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.runtime.gradient_clip_norm)
        self.optimizer.step()
        if self.scheduler is not None:self.scheduler.step()
        self.ema_model.update_parameters(raw)
        if self.distributed.device.type=='cuda':torch.cuda.synchronize(self.distributed.device)
        return dict(loss=loss_value/len(batches),gradient_norm_before_clip=float(norm),batch_nodes=sum(int(b.n_node.sum()) for b in batches),batch_edges=sum(int(b.n_edge.sum()) for b in batches),end_to_end_step_seconds=time.perf_counter()-started+data_wait_seconds)
    def validate(self):
        host=self.ema_model.module;host.pet.train()
        mae=MAEAccumulator();rmse=RMSEAccumulator();vector=VectorMetricsAccumulator()
        pointwise=PointwiseLossAccumulator(host.loss_fn)
        needs_grad=any(t.gradients for t in host.pet.dataset_info.targets.values())
        with torch.set_grad_enabled(needs_grad):
            for cpu in self.data.validation_loader:
                batch=cpu.to(self.distributed.device);prediction,targets=host.evaluate(batch,False)
                pointwise.update(prediction,targets,batch.extra)
                scaled=[host.pet.scaler.apply_scales(batch.systems,x,remove=False,use_per_target_scales=True,use_per_property_scales=False) for x in (prediction,targets)]
                mae.update(*scaled,batch.extra);rmse.update(*scaled,batch.extra);vector.update(*scaled)
        options=dict(not_per_atom=['positions_gradients']+host.training_hypers['per_structure_targets'],is_distributed=self.distributed.enabled,device=self.distributed.device)
        result=rmse.finalize(**options);result.update(mae.finalize(**options));result.update(vector.finalize(is_distributed=self.distributed.enabled,device=self.distributed.device))
        result['historical_all_mae_product']=get_selected_metric(result,'mae_prod')
        force_key = 'energy_positions_gradients MAE' if needs_grad else 'non_conservative_forces MAE (per atom)'
        stress_key = 'energy_strain_gradients MAE (per atom)' if needs_grad else 'non_conservative_stress MAE'
        result['native_mae_product'] = result['energy MAE (per atom)'] * result[force_key] * result[stress_key]
        result['primary_energy_mae'] = result['energy MAE (per atom)']
        result['primary_force_mae'] = result[force_key]
        result['primary_stress_mae'] = result[stress_key]
        result['loss']=pointwise.finalize(self.distributed.device,self.distributed.enabled)
        result.update(weights_source_ema=1.,ema_updates=float(self.ema_model.n_averaged-1))
        self.model.train();return result
