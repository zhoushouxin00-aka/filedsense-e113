"""Fixed-set synchronous EMA validation, isolated from the training process state."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from fractions import Fraction


def kappa_steps(epoch_steps, interval: float) -> set[int]:
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError('kappa interval must be positive and finite')
    if not epoch_steps or any(type(n) is not int or n < 1 for n in epoch_steps):
        raise ValueError('kappa needs exact positive optimizer-step counts per epoch')
    result = set(); target = Fraction(str(interval)); stride = target
    while target <= len(epoch_steps):
        epoch = (target.numerator - 1) // target.denominator
        fraction = target - epoch
        result.add(sum(epoch_steps[:epoch]) + math.ceil(fraction * epoch_steps[epoch]))
        target += stride
    return result


from orbv3_repro.kappa_contract import read_contract


def _stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait()


def validate_kappa(trainer, epoch: float):
    """All ranks participate. Only subprocesses load ASE/phonon evaluation code.

    Small collectives poll child status, so idle ranks do not sit in one long
    NCCL collective during a slow material. Infrastructure errors fail the
    validation; protocol-defined invalid predictions keep their SRME=2 penalty.
    """
    import torch
    import torch.distributed as dist
    from orbv3_repro.pair_repulsion import pair_repulsion_record
    from orbv3_repro.provenance import atomic_write_json
    ctx = trainer.distributed; step = trainer.state.global_step
    started = time.monotonic()
    contract, selection = read_contract(trainer.runtime.kappa_validation_contract)
    root = Path(contract['output_root']) / f'step-{step:08d}'
    snapshot = trainer.checkpoints.directory / 'kappa' / f'step-{step:08d}.pt'
    error = None
    if ctx.is_primary:
        try:
            if trainer.ema_model is None:
                raise ValueError('kappa validation requires EMA')
            root.mkdir(parents=True, exist_ok=True)
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            payload = {'schema_version': 1, 'ema_model': trainer.ema_model.module.state_dict(),
                'trainer_state': {'global_step': step}, 'config': trainer.config,
                'config_hash': trainer.config_hash, 'data_fingerprint': trainer.data.manifest["fingerprint"],
                'evaluation_only': True, 'epoch': epoch}
            pair = pair_repulsion_record(trainer.ema_model.module)
            if pair is not None:
                payload['pair_repulsion'] = pair; payload['schema_version'] = 2
            temporary = snapshot.with_suffix('.tmp')
            torch.save(payload, temporary); os.replace(temporary, snapshot)
        except Exception as exc:
            error = repr(exc)
    error = ctx.broadcast_from_primary(error)
    if error: raise RuntimeError('kappa snapshot failed: ' + error)
    # The trainer waits here, but its caching allocator survives the wait.
    # Release only unused blocks before independent CUDA workers are spawned.
    # Keep all model/optimizer/EMA tensors and all numerical state intact.
    memory = {'rank': ctx.rank, 'device': str(ctx.device), 'error': None}
    try:
        if ctx.device.type == 'cuda':
            with torch.cuda.device(ctx.device):
                torch.cuda.synchronize(ctx.device)
                memory['before'] = {
                    'allocated': torch.cuda.memory_allocated(ctx.device),
                    'reserved': torch.cuda.memory_reserved(ctx.device),
                    'free': torch.cuda.mem_get_info(ctx.device)[0],
                }
                torch.cuda.empty_cache()
                memory['after'] = {
                    'allocated': torch.cuda.memory_allocated(ctx.device),
                    'reserved': torch.cuda.memory_reserved(ctx.device),
                    'free': torch.cuda.mem_get_info(ctx.device)[0],
                }
    except Exception as exc:
        memory['error'] = repr(exc)
    records = [memory]
    if ctx.enabled:
        records = [None] * ctx.world_size
        dist.all_gather_object(records, memory)
    # This collective also ensures every rank released its cache before spawn.
    errors = [r['error'] for r in records if r['error']]
    if errors:
        raise RuntimeError('pre-kappa CUDA handoff failed: ' + '; '.join(errors))
    error = None
    if ctx.is_primary:
        try:
            atomic_write_json(root / 'cuda-handoff.json', {'step': step, 'ranks': records})
        except Exception as exc:
            error = repr(exc)
    error = ctx.broadcast_from_primary(error)
    if error:
        raise RuntimeError('pre-kappa memory record failed: ' + error)
    # Interleave nodes so 3x4 GPUs evaluate eight materials as 3/3/2 workers.
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", ctx.world_size))
    if ctx.world_size % local_world:
        raise ValueError("inhomogeneous kappa topology")
    nodes = ctx.world_size // local_world
    worker_order = [node * local_world + local for local in range(local_world) for node in range(nodes)]
    worker_index = worker_order.index(ctx.rank)
    ids = selection['material_ids'][worker_index::ctx.world_size]
    process = None; stream = None; local_error = None
    try:
        if ids:
            env = os.environ.copy()
            for key in list(env):
                if key.startswith('WANDB_') or key in ('RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
                    env.pop(key, None)
            env.update(OMP_NUM_THREADS='24', MKL_NUM_THREADS='24', OPENBLAS_NUM_THREADS='24',
                WANDB_MODE='disabled', NVIDIA_TF32_OVERRIDE='0', MBD_AUTO_DOWNLOAD_FILES='false',
                MBD_CACHE_DIR=contract['mbd_cache'])
            env['PYTHONPATH'] = os.pathsep.join(contract['python_paths'])
            stream = (root / f'worker-{ctx.rank}.log').open('w')
            process = subprocess.Popen([contract['python'], '-m', 'orbv3_repro.evaluation.kappa_mini_worker',
                '--contract', trainer.runtime.kappa_validation_contract, '--checkpoint', str(snapshot),
                '--output', str(root), '--device', str(ctx.device), '--materials', *ids],
                env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    except Exception as exc:
        local_error = repr(exc)
    try:
        while True:
            code = process.poll() if process is not None else 0
            if code not in (None, 0): local_error = f'rank {ctx.rank} worker exit {code}; see {root}'
            if time.monotonic() - started > contract['timeout_seconds']:
                local_error = f'kappa validation exceeded {contract["timeout_seconds"]}s; see {root}'
            state = {'done': code is not None, 'error': local_error}
            states = [state]
            if ctx.enabled:
                states = [None] * ctx.world_size; dist.all_gather_object(states, state)
            failures = [s['error'] for s in states if s['error']]
            if failures: raise RuntimeError('; '.join(failures))
            if all(s['done'] for s in states): break
            time.sleep(1)
    finally:
        if process is not None: _stop(process)
        if stream is not None: stream.close()
    metrics = {}; error = None
    if ctx.is_primary:
        try:
            rows = [json.loads((root / f'{mid}.json').read_text()) for mid in selection['material_ids']]
            digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
            for row in rows:
                if row['checkpoint_sha256'] != digest: raise ValueError('kappa checkpoint identity mismatch')
                mid = row['material_id']; metrics[f'kappa/srme/{mid}'] = row['srme']
                metrics[f'kappa/penalty/{mid}'] = row['penalty']
                metrics[f'kappa/material_seconds/{mid}'] = row['seconds']
                if row['kappa_W_mK'] is not None: metrics[f'kappa/conductivity_W_mK/{mid}'] = row['kappa_W_mK']
            for group in ('low', 'high'):
                members = [r['material_id'] for r in selection['rows'] if r['selection_group'] == f'baseline_relative_{group}_error']
                metrics[f'kappa/{group}_srme_mean'] = sum(metrics[f'kappa/srme/{mid}'] for mid in members) / 4
            metrics['kappa/srme_mean'] = sum(r['srme'] for r in rows) / 8
            metrics['kappa/penalty_count'] = sum(r['penalty'] for r in rows)
            metrics['kappa/wall_seconds'] = time.monotonic()-started
            metrics['epoch'] = epoch
            atomic_write_json(root/'summary.json', {'step':step, 'epoch':epoch, 'snapshot':str(snapshot),
                'checkpoint_sha256':digest, 'selection_sha256':contract['selection_sha256'], 'metrics':metrics,
                'scope':'Fixed selected 8 materials; not the full 103-material benchmark'})
        except Exception as exc: error = repr(exc)
    error = ctx.broadcast_from_primary(error)
    if error: raise RuntimeError('kappa result validation failed: '+error)
    return ctx.broadcast_from_primary(metrics)
