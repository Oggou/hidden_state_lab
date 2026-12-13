"""Examiner. Generate only the permitted training observations."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from blind_worlds import TRAIN_FAMILIES, generate


def make(dest, seed):
    dest.mkdir(parents=True,exist_ok=False)
    share = dest/'readings'
    share.mkdir()
    start = time.monotonic()
    sd = .01
    audit = dict(seed=seed,sd=sd,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    for phase,per,base in [('fit',4096,0),('value',1024,100)]:
        xs = []
        audit[phase] = {}
        for j,f in enumerate(TRAIN_FAMILIES):
            x,report = generate(seed+base+j,per,f)
            xs.append(x)
            audit[phase][f] = report
            print(phase,f,report,flush=True)
        x = np.concatenate(xs)
        rng = np.random.default_rng(seed+base+9)
        x += rng.normal(0,sd,x.shape).astype('f')
        rng.shuffle(x)
        np.save(share/(phase+'.npy'),x,allow_pickle=False)
    audit['seconds'] = time.monotonic()-start
    (dest/'prepare.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('PREPARED',audit['seconds'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--seed',type=int,default=221703)
    a = p.parse_args()
    if not a.run.isalnum(): raise ValueError('Use a new alphanumeric run ID')
    make(Path('results')/a.run,a.seed)
