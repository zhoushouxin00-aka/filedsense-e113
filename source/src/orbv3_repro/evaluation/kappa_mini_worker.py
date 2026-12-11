"""Isolated fixed-material phonon validation worker; never initializes W&B/DDP."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',required=True);p.add_argument('--materials',nargs='+',required=True)
    args=p.parse_args()
    from orbv3_repro.training.kappa_validation import read_contract
    contract,selection=read_contract(args.contract)
    if not set(args.materials).issubset(selection['material_ids']): raise ValueError('unexpected material')
    for key in ('dataset','reference'):
        if hashlib.sha256(Path(contract[key]['path']).read_bytes()).hexdigest()!=contract[key]['sha256']:
            raise ValueError(key+' hash changed')
    import torch
    # Libraries may touch the current CUDA device during relaxation even when
    # model tensors are explicitly placed on another device.
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(24);torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from orbv3_repro.evaluation.checkpoint import load_evaluation_model
    from run_matbench_kappa import guarded_computation,GuardedStandardKappaAdapter
    from matbench_discovery.phonons.pipeline import load_phonondb_atoms,KappaSettings
    from matbench_discovery.phonons import read_kappa_json
    from matbench_discovery.metrics.phonons import calc_kappa_metrics_from_dfs,SRME_CENSORED
    from matbench_discovery.enums import MbdKey
    from pymatviz.enums import Key
    import pandas as pd
    from threadpoolctl import threadpool_info
    loaded=load_evaluation_model(args.checkpoint,device=args.device,matmul_precision='highest')
    if loaded.weights_source!='ema':raise ValueError('EMA required')
    atoms=load_phonondb_atoms(contract['dataset']['path'],dry_run=False)
    reference=read_kappa_json(contract['reference']['path'])
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    settings=KappaSettings(**contract['settings'])
    def encode(x):
        if hasattr(x,'tolist'):return x.tolist()
        raise TypeError(type(x).__name__)
    for mid in args.materials:
        started=time.monotonic()
        computation=guarded_computation(atoms=atoms[mid],calculator=loaded.calculator,settings=settings,
            adapter=GuardedStandardKappaAdapter(),log_file=str(out/(mid+'-relax.log')))
        # Environment/OOM/backend failures are not model-quality penalties.
        error=computation.error or ''
        if any(s in error.lower() for s in ('out of memory','cuda error','cublas','cusolver','no space left','filenotfound','modulenotfound','importerror','permissionerror')):
            raise RuntimeError(error)
        (out/(mid+'-prediction.json')).write_text(json.dumps(computation.result,default=encode)+'\n')
        frame=pd.DataFrame.from_dict({mid:computation.result},orient='index')
        scored=calc_kappa_metrics_from_dfs(frame,reference.loc[[mid]])
        row=scored.loc[mid];srme=float(row[Key.srme])
        if not math.isfinite(srme) or not 0<=srme<=2:raise ValueError('invalid SRME')
        conductivity=row[MbdKey.kappa_tot_avg]
        import numpy as np
        conductivity=float(np.asarray(conductivity).reshape(-1)[0])
        result={'material_id':mid,'checkpoint_sha256':loaded.checkpoint_sha256,'checkpoint_step':loaded.checkpoint_step,
            'selection_sha256':contract['selection_sha256'],'srme':srme,'penalty':int(bool(row[SRME_CENSORED])),
            'kappa_W_mK':conductivity if math.isfinite(conductivity) else None,
            'seconds':time.monotonic()-started,'protocol_error':computation.error,
            'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),
            'threadpools':threadpool_info(),'dtype':'float32','matmul_precision':'highest','tf32':False}
        dest=out/(mid+'.json');temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n');temp.replace(dest)
        print(json.dumps({k:result[k] for k in ('material_id','srme','penalty','seconds')}),flush=True)

if __name__=='__main__':main()
