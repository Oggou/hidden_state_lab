"""Fresh paired worlds. Frozen neural checkpoints and noise-aware modal identification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from rank_model import _forecast
from sequence_models import Predictor, _predict
from stable_rank import forecast
from worlds import twins


def predict(net,scale,prefix):
    # Allocate the target length for the model, keeping all future values blank.
    x = np.zeros((len(prefix),25),np.float32)
    x[:,:19] = prefix/scale
    v = torch.as_tensor(x,device='cuda').unsqueeze(-1)
    return _predict(net,v,18).squeeze(-1).cpu().numpy().astype(float)*scale


def run(a):
    start = time.monotonic()
    dest = Path('results')/a.run
    dest.mkdir(parents=True,exist_ok=False)
    parent = Path('results')/a.base
    seeds = json.loads((parent/'complete.json').read_text())['seeds']
    report = dict(config=vars(a),pid=os.getpid(),seeds=seeds,models={},scores={},
                  revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    print('START',report)
    nets = {}
    for kind in ('gru','mlp'):
        for seed in seeds:
            path = parent/f'{kind}-{seed}.pt'
            ckpt = torch.load(path,map_location='cpu',weights_only=True)
            net = Predictor(kind)
            net.load_state_dict(ckpt['state_dict'],strict=True)
            nets[path.stem] = net.cuda().eval(),float(ckpt['scale'])
            report['models'][path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
    raw,ctrl = twins(a.seed,a.pairs,[5,6,7,8])
    print('controls',ctrl)
    if ctrl['matched_prefix_gap'] or ctrl['first_echo_error']>1e-5:
        raise RuntimeError(ctrl)
    report['controls'] = ctrl
    y = raw['trace'].astype(float)
    # Reuse standardised perturbations across noise levels, independently across rows.
    eps = np.random.default_rng(a.seed+1).standard_normal(y[:,:19].shape)
    archive = dict(**raw,epsilon=eps)
    for sd in (0.,.0001,.001,.01,.03,.1):
        x = y[:,:19] + sd*eps
        order,pred = forecast(x,sd)
        naive,ar,ratio = _forecast(x)
        predictions = dict(stable=pred,ar=ar,first_ratio=ratio)
        for key,(net,scale) in nets.items():
            predictions[key] = predict(net,scale,x)
        k = raw['k']
        scores = {}
        for key,guess in predictions.items():
            loss = ((guess-y[:,19:])**2).mean(axis=1)
            if not np.isfinite(loss).all():
                raise ArithmeticError(key)
            archive[key+'_'+str(sd)] = loss
            scores[key] = dict(mse=float(loss.mean()),median=float(np.median(loss)),
                               hidden_mse=float(loss[k>0].mean()),damper_mse=float(loss[k==0].mean()))
        for name,r in [('stable',order),('ar',naive)]:
            scores[name].update(order_accuracy=float((r==k).mean()),
                                false_positive_rate=float((r[k==0]>0).mean()),
                                hidden_order_accuracy=float((r[k>0]==k[k>0]).mean()))
        for kind in ('gru','mlp'):
            # Mean of losses, not an ensemble of predictions.
            scores[kind+'_mean_mse'] = float(np.mean([scores[f'{kind}-{s}']['mse'] for s in seeds]))
        report['scores'][str(sd)] = scores
        print(sd,'accuracy',scores['stable']['order_accuracy'],'stable',scores['stable']['mse'],
              'ar',scores['ar']['mse'],'gru',scores['gru_mean_mse'],'mlp',scores['mlp_mean_mse'])
    np.savez_compressed(dest/'noise.npz',**archive)
    (dest/'noise.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    done = dict(elapsed_s=time.monotonic()-start,box2d_impacts=ctrl['impacts'])
    (dest/'complete.json').write_text(json.dumps(done,indent=2)+'\n')
    print('COMPLETE',done)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--base',default='pilot01')
    parser.add_argument('--pairs',type=int,default=1024)
    parser.add_argument('--seed',type=int,default=5921)
    args = parser.parse_args()
    if not args.run.isalnum() or not args.base.isalnum():
        raise ValueError('Use alphanumeric run names')
    run(args)
