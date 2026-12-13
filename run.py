"""Repeatable Orin pilot. Designed to stop before training if calibration fails."""
import argparse
import datetime as dt
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import numpy as np
import rail_analysis
import rank_model
import worlds


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def check(d):
    bounds = dict(max_normal_error=1e-4, max_tangent_error=1e-4,
                  max_store_energy_error=1e-4, first_echo_error=1e-5,
                  max_oracle_error=1e-4, matched_prefix_gap=0)
    print('calibration',d,flush=True)
    for key,val in bounds.items():
        if key in d and not (0<=d[key]<=val):
            raise RuntimeError(f'failed control {key} {d[key]} exceeds {val}')


def run(args):
    if not re.fullmatch('[A-Za-z0-9_-]+',args.run):
        raise ValueError('Choose a new run ID')
    start = time.monotonic()
    root = Path('results')/args.run
    root.mkdir(parents=True,exist_ok=False)
    import torch
    from sequence_models import train_evaluate
    torch.set_num_threads(2)
    info = dict(revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                start_utc=dt.datetime.now(dt.timezone.utc).isoformat(),args=vars(args),
                python=sys.version, numpy=np.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), arch=platform.machine())
    print('starting',info,flush=True)
    write(root/'run.json',info)
    data = {}
    out = dict(controls={},rails={},rank={})
    for offset,(name,n,delays) in enumerate([('train',args.pairs,[1,2,3,4]),
                                             ('dev',args.dev_pairs,[5,6,7,8])]):
        raw,ctrl = worlds.twins(args.data_seed+offset,n,delays)
        check(ctrl)
        out['controls'][name] = ctrl
        data[name] = raw
        np.savez_compressed(root/(name+'.npz'),**raw)
        write(root/'pilot.json',out)
    raw,ctrl = worlds.rails(args.data_seed+2,args.rail_pairs)
    check(ctrl)
    out['controls']['rails'] = ctrl
    np.savez_compressed(root/'rails.npz',**raw)
    rng = np.random.default_rng(args.data_seed+3)
    for sd in (0.,.003,.025,.10):
        noisy = {key:raw[key]+sd*rng.normal(size=raw[key].shape) for key in ('before','after')}
        z = rail_analysis.evaluate(dict(**noisy,incompatible=raw['incompatible']))
        out['rails'][str(sd)] = z
        print('rails',sd,z['accuracy'],z['auroc'],z['all_pairs_pass_fraction'],flush=True)
    write(root/'pilot.json',out)
    for sd in (0.,.0001,.001,.01):
        v = data['dev']['trace'].astype(float).copy()
        if sd:
            # Measurement noise is confined to the context. Score the clean future.
            v[:,:19] += sd*rng.normal(size=v[:,:19].shape)
        z = rank_model.evaluate(dict(trace=v,k=data['dev']['k']))
        out['rank'][str(sd)] = z
        print('rank',sd,z['order_accuracy'],z['blind_ar_mse'],z['blind_ratio_mse'],flush=True)
    out['elapsed_s_before_training'] = time.monotonic()-start
    write(root/'pilot.json',out)
    for seed in args.seeds:
        training = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        summary = train_evaluate(data['train'],data['dev'],seed=seed,device='cuda',
                                 epochs=args.epochs,outdir=root)
        summary.update(seconds=time.monotonic()-training,
                       torch_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        for model,scores in summary['models'].items():
            tf = scores['teacher_forced']
            echo_mse = (tf['hidden_first_echo_mse']+tf['damper_at_twin_echo_mse'])/2
            if echo_mse+1e-6 < summary['matched_first_echo_mse_floor']:
                raise RuntimeError('Failed indistinguishability bound')
            print('blind six',seed,model,scores['rollout_last_six']['overall_mse'],flush=True)
        write(root/f'seed-{seed}.json',summary)
    complete = dict(elapsed_s=time.monotonic()-start, seeds=args.seeds,
                    total_impacts=sum(d['impacts'] for d in out['controls'].values()))
    write(root/'complete.json',complete)
    print('COMPLETE',complete,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--pairs',type=int,default=4096)
    p.add_argument('--dev-pairs',type=int,default=1024)
    p.add_argument('--rail-pairs',type=int,default=512)
    p.add_argument('--data-seed',type=int,default=1729)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,23,37])
    p.add_argument('--epochs',type=int,default=15)
    run(p.parse_args())
