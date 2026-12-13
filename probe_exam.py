"""Follow-up, using fresh boards and a two-contact prospective state test."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from blind_exam import worlds,sha,dump
from blind_wire import send,read


def run(path,obs):
    n = len(obs)
    assert obs.shape==(n,4,19)
    count = np.full((3,n,4),4)
    dim = np.ones_like(count)
    attempts,accepted = np.zeros_like(count),np.zeros_like(count)
    events = []
    p,b = np.indices((3,n))
    with subprocess.Popen([sys.executable,'-Bu','state_probe.py'],cwd=path,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            send(child.stdin,obs[:,:,:5])
            for step in range(16):
                rec = read(child.stdout)
                assert rec.shape==(3,n,7)
                events.append(rec)
                lane,active,cand = [rec[...,j].astype(int) for j in range(3)]
                assert np.all((lane>=0)&(lane<4))
                ix = p,b,lane
                np.testing.assert_array_equal(active,dim[ix])
                t = count[ix]
                assert t.max()<=16
                readings = obs[b[:,:,None],lane[:,:,None],t[:,:,None]+[1,2]]
                send(child.stdin,readings)
                cost = ((rec[...,3:].reshape(3,n,2,2)-readings[:,:,None,:])**2).sum(axis=3)
                success = (cand>active)&(cost[:,:,0]-cost[:,:,1]>4*.01**2*(cand-active))
                attempts[ix] += cand>active
                accepted[ix] += success
                dim[ix] = np.where(success,cand,active)
                count[ix] += 2
                if (step+1)%4==0: print('locked contacts',16+2*(step+1),flush=True)
            child.stdin.close()
            pred,summary = read(child.stdout),read(child.stdout)
            assert child.wait(timeout=45)==0
        except BaseException:
            if child.poll() is None: child.terminate()
            raise
    for slot,expected in [(0,count),(1,dim),(3,attempts),(4,accepted)]:
        np.testing.assert_array_equal(summary[...,slot],expected)
    assert np.all(count.sum(axis=2)==48) and (count[1]==12).all()
    assert pred.shape==(3,n,4,2,6)
    return dict(pred=pred,summary=summary,events=np.stack(events,axis=2))


def main(a):
    start = time.monotonic()
    dest = Path('results')/a.run
    dest.mkdir(exist_ok=False)
    w = dest/'worker'
    w.mkdir()
    for name in ('online_modes.py','state_probe.py','blind_wire.py'):
        shutil.copyfile(name,w/name)
    config = dict(args=vars(a),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  sha={p.name:sha(p) for p in w.iterdir()},policies=['challenge','uniform','yoked'],
                  endpoints=['false state additions on fresh dampers','validated vs unrestricted MSE on unfamiliar uniform',
                             'challenge minus uniform MSE on unfamiliar worlds'],noise=.01,budget=48)
    dump(dest/'design.json',config)
    print('PROBE',config,flush=True)
    data,info = worlds(a.seed,a.blocks)
    np.savez_compressed(dest/'examiner.npz',**data)
    dump(dest/'engine.json',info)
    result = run(w,data['measured'][:,:,:19])
    lock = dest/'locked.npz'
    np.savez_compressed(lock,**result)
    dump(dest/'locks.json',{lock.name:sha(lock)})
    print('COMMITTED',sha(lock),flush=True)
    d = result['summary']
    error = ((result['pred']-data['clean'][None,:,:,None,19:])**2).mean(axis=-1)
    n = a.blocks*128
    report = {}
    for group,sl in [('unseen',slice(0,n)),('familiar',slice(n,n+128)),('negative',slice(n+128,None))]:
        scores = {}
        for i,name in enumerate(config['policies']):
            scores[name] = dict(validated_mse=float(error[i,sl,:,0].mean()),
                                unrestricted_mse=float(error[i,sl,:,1].mean()),
                                expanded=float((d[i,sl,:,1]>1).mean()),
                                proposed=float((d[i,sl,:,3]>0).mean()),
                                mean_approved_dimension=float(d[i,sl,:,1].mean()))
            print(group,name,scores[name],flush=True)
        report[group] = scores
    report['families_uniform'] = {}
    for family in np.unique(data['family'][:n]):
        k = data['family'][:n]==family
        report['families_uniform'][str(family)] = dict(validated_mse=float(error[1,:n,:,0][k].mean()),
             unrestricted_mse=float(error[1,:n,:,1][k].mean()),expanded=float((d[1,:n,:,1][k]>1).mean()))
    x = error[:,:n].mean(axis=2)
    rng = np.random.default_rng(915)
    idx = rng.integers(0,n,(3000,n))
    for key,delta in [('challenge_minus_uniform',x[0,:,0]-x[1,:,0]),
                      ('validated_minus_unrestricted_uniform',x[1,:,0]-x[1,:,1]),
                      ('challenge_minus_uniform_unrestricted',x[0,:,1]-x[1,:,1])]:
        report[key] = dict(mean=float(delta.mean()),ci95=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist())
        print(key,report[key],flush=True)
    dump(dest/'scores.json',report)
    end = dict(impacts=len(data['clean'])*4*24,seconds=time.monotonic()-start,
               tests=int(d[...,3].sum()),promotions=int(d[...,4].sum()))
    dump(dest/'complete.json',end)
    print('COMPLETE',end,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--seed',type=int,default=1549019)
    p.add_argument('--blocks',type=int,default=6)
    a = p.parse_args()
    if not a.run.isalnum() or not 1<=a.blocks<=24: raise ValueError('Bad configuration')
    main(a)
