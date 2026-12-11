"""Explicit, checked full-checkpoint migration between 24 and 32 ranks.

The caller must first pass native strict source loading and the task's target
dataset/config transition checks. No scientific state is reset. Rank-local RNG
streams are deliberately derived, not claimed identical across world sizes.
"""
from pathlib import Path
import copy
import hashlib
import json
import random
import numpy as np
import torch


def _same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def _flat(value, prefix=''):
    out = {}
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict): out.update(_flat(item, name))
        else: out[name] = item
    return out


def _seed(identity, domain):
    return int.from_bytes(hashlib.sha256((identity+'|'+domain).encode()).digest()[:8], 'little') % (2**63-1)


def migrate_checkpoint_world(payload, *, source_path, expected_source_sha256,
                             expected_source_config_hash, expected_source_data_fingerprint,
                             target_config, target_world, target_contract,
                             allowed_config_changes=None):
    """Return an independent rank-state envelope plus an audit receipt.

    Model/optimizer/EMA/scheduler/scaler/trainer/config/hash/data fingerprint
    objects are retained unchanged. Only rank_states and provenance are replaced.
    allowed_config_changes maps an explicit dotted path to [old_value,new_value].
    It never permits model/optimizer/denoising or scientific runtime changes.
    """
    if target_world not in (24, 32): raise ValueError('Only authorized 24/32 transitions are supported')
    path = Path(source_path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
    if h.hexdigest() != expected_source_sha256: raise ValueError('Source checkpoint SHA mismatch')
    if payload['config_hash'] != expected_source_config_hash: raise ValueError('Source config hash mismatch')
    if payload['data_fingerprint'] != expected_source_data_fingerprint: raise ValueError('Source data fingerprint mismatch')
    source_config = payload['config']
    for key in ('model', 'optimizer', 'denoising'):
        if not _same(source_config[key], target_config[key]): raise ValueError(f'Scientific {key} config changed')
    for key in ('seed','epochs','gradient_clip_norm','ema_decay','amp_dtype','compile_model','logical_force_group_size'):
        if source_config['runtime'].get(key) != target_config['runtime'].get(key):
            raise ValueError(f'Scientific runtime {key} changed')
    for key in ('max_structures_per_batch','max_atoms_per_batch','max_edges_per_batch','train_sampling_mode','train_fraction','train_split','max_num_neighbors'):
        if source_config['data'].get(key) != target_config['data'].get(key):
            raise ValueError(f'Training data config {key} changed')
    sf, tf = _flat(source_config), _flat(target_config)
    differences = {k:[sf.get(k),tf.get(k)] for k in sf.keys() | tf.keys() if not _same(sf.get(k),tf.get(k))}
    allowed = allowed_config_changes or {}
    for key, values in differences.items():
        if key not in allowed or not _same(list(allowed[key]),values):
            raise ValueError(f'Unapproved config transition: {key}')
    ranks = {int(s['rank']):s for s in payload['rank_states']}
    source_world = len(ranks)
    if len(payload['rank_states']) != source_world: raise ValueError('Duplicate source rank states')
    if source_world not in (24,32) or source_world == target_world or set(ranks) != set(range(source_world)):
        raise ValueError('Requires complete source ranks and an actual24/32 world transition')
    original = ranks[0]['sampler'];cursor = int(original['sample_cursor']);epoch = int(original['epoch'])
    if cursor != int(payload['trainer_state']['batch_in_epoch'])*2048 or epoch != int(payload['trainer_state']['epoch']):
        raise ValueError('Checkpoint is not at a full optimizer-update cursor')
    for state in ranks.values():
        required={'rank','rng','sampler','train_generator','validation_generator','training_metric_window','balanced_packing_contract'}
        if not required.issubset(state): raise ValueError('Incomplete source rank state')
        if 'world_migration_rng_seed' in state: raise ValueError('Source still contains an unconsumed migration marker')
        if not {'python','numpy','torch_cpu','torch_cuda'}.issubset(state['rng']): raise ValueError('Incomplete source RNG state')
        if not _same(state['balanced_packing_contract'],ranks[0]['balanced_packing_contract']): raise ValueError('Source packing contracts differ between ranks')
        sampler = state['sampler']
        if not _same(sampler,original): raise ValueError('Source sampler states differ between ranks')
        if sampler['sampling_mode']!='global_permutation' or sampler['world_size']!=source_world or sampler.get('logical_world_size')!=source_world:
            raise ValueError('Source sampler identity/world mismatch')
        contract=state.get('balanced_packing_contract')
        if not contract or contract['global_batch_size']!=2048 or contract['world_size']!=source_world or contract['force_group_size']!=2:
            raise ValueError('Source packing contract is not complete GB2048 force2')
        if not _same(state.get('training_metric_window'),ranks[0].get('training_metric_window')):
            raise ValueError('Cannot preserve a rank-local unequal metric window as a global window')
    if (target_contract['global_batch_size']!=2048 or target_contract['world_size']!=target_world
            or target_contract['force_group_size']!=2 or target_contract['schema']!=2
            or target_contract['algorithm']!='pair-lpt-v2-global-weight'):
        raise ValueError('Wrong target packing contract')
    expected_budget={'atoms':2000,'edges':240000,'attention':500000,'structures':64}
    if target_contract['budget']!=expected_budget: raise ValueError('Unauthorized target budget')
    if target_config['data'].get('logical_batch_world_size')!=target_world or target_config['runtime'].get('balanced_global_batch_size')!=2048:
        raise ValueError('Target config does not express explicit GB2048 and identity ranks')
    out=dict(payload);out['rank_states']=[];provenance=copy.deepcopy(payload.get('provenance',{}))
    receipt={'schema':1,'policy':'sha-step-cursor-world-rank-derived-v1','source_sha256':expected_source_sha256,
             'source_world':source_world,'target_world':target_world,'global_step':int(payload['trainer_state']['global_step']),
             'global_sample_cursor':cursor,'epoch':epoch,'config_changes':differences,'target_contract':target_contract,
             'exact_preserved':['model_and_normalizer_buffers','optimizer','ema_model','scheduler','scaler','trainer_state','global_sampler_order_seed_epoch_cursor','global_metric_window'],
             'derived':['python_rng','numpy_rng','torch_cpu_rng','torch_cuda_rng','train_generator','validation_generator'],
             'not_bitwise_cross_world':['future_online_normalizer_trajectory','future_optimizer_trajectory','rank_local_rng_streams'],
             'rank_derivations':[]}
    for rank in range(target_world):
        identity=f'{expected_source_sha256}|{receipt["global_step"]}|{cursor}|{source_world}|{target_world}|{rank}'
        seed=_seed(identity,'rng');train_seed=_seed(identity,'train_generator');val_seed=_seed(identity,'validation_generator')
        state=copy.deepcopy(ranks[0]);state['rank']=rank
        state['sampler']['world_size']=target_world;state['sampler']['logical_world_size']=target_world
        state['rng']={'python':random.Random(seed).getstate(),'numpy':np.random.RandomState(seed%(2**32)).get_state(),
                      'torch_cpu':torch.Generator().manual_seed(seed).get_state(),'torch_cuda':[]}
        state['train_generator']=torch.Generator().manual_seed(train_seed).get_state()
        state['validation_generator']=(torch.Generator().manual_seed(val_seed).get_state() if ranks[0]['validation_generator'] is not None else None)
        state['balanced_packing_contract']=copy.deepcopy(target_contract)
        state['world_migration_rng_seed']=seed
        out['rank_states'].append(state)
        receipt['rank_derivations'].append({'rank':rank,'rng_seed':seed,'train_generator_seed':train_seed,'validation_generator_seed':val_seed})
    provenance['world_migration']=receipt;out['provenance']=provenance
    return out,receipt
