"""Examiner: own the worlds, reveal only paid observations, lock forecasts before scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from blind_wire import read,send
from blind_worlds import generate,TRAIN_FAMILIES,EVAL_ONLY_FAMILIES

POLICIES = ('gain','variance','uniform','random','yoked','challenge')
PROTOCOL = dict(warm=4,lanes=4,budget=48,limit=18,noise=.01,policies=POLICIES,
                primary='mean per-reading Gaussian log loss, gain minus uniform, unseen boards',
                expansion='adaptive minus fixed full state, uniform allocation on unseen boards',
                secondary='clean MSE; paired bootstrap whole boards, average training seeds first')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def worlds(seed,blocks):
    observations,labels = [],[]
    info = {}
    # A uniform random permutation across lanes, independently within each panel.
    for i,(name,fams,n) in enumerate([('unseen',EVAL_ONLY_FAMILIES,128*blocks),
                         ('familiar',TRAIN_FAMILIES,128),('negative',('damper',),128)]):
        rng = np.random.default_rng(seed+i*100+70)
        kind = rng.permutation(np.resize(np.array(fams),n*4))
        clean = np.empty((n*4,25),np.float32)
        info[name] = {}
        for j,family in enumerate(fams):
            ix = kind==family
            clean[ix],report = generate(seed+i*100+j,int(ix.sum()),family)
            info[name][family] = report
        observations.append(clean.reshape(n,4,25))
        labels.append(kind.reshape(n,4))
    clean = np.concatenate(observations)
    measured = clean + np.random.default_rng(seed+400).normal(0,.01,clean.shape).astype('f')
    return dict(clean=clean,measured=measured,family=np.concatenate(labels)),info


def interact(folder,model,observations):
    # No measurement for hits 19..24 is passed even to the IPC driver.
    n = len(observations)
    assert observations.shape==(n,4,19)
    p = len(POLICIES)
    count = np.full((p,n,4),4)
    panel,board = np.indices((p,n))
    events = []
    with subprocess.Popen([sys.executable,'-Bu','blind_play.py',model],cwd=folder,
                           stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            send(child.stdin,observations[:,:,:5])
            for _ in range(32):
                packet = read(child.stdout)
                if packet.shape!=(p,n,12) or np.any(packet[...,8:]<=0):
                    raise RuntimeError('Bad action packet')
                events.append(packet)
                action = packet[:,:,0].astype(int)
                assert np.all(action==packet[:,:,0]) and action.min()>=0 and action.max()<4
                count[panel,board,action] += 1
                hit = count[panel,board,action]
                if hit.max()>18:
                    raise RuntimeError('Illegal contact')
                send(child.stdin,observations[board,action,hit])
            child.stdin.close()
            summary,mu,var,classic = [read(child.stdout) for _ in range(4)]
            if child.wait(timeout=45):
                raise RuntimeError('Worker failed')
        except BaseException:
            if child.poll() is None: child.terminate()
            raise
    assert summary.shape==(p,n,4,6) and mu.shape==var.shape==(p,n,4,4,6)
    assert classic.shape==(p,n,4,6) and np.min(var)>0
    assert np.all(summary[...,0]==count) and np.all(count.sum(axis=2)==48)
    assert np.all(count[2]==12)
    np.testing.assert_array_equal(count[4],np.roll(count[0].reshape(-1,128,4),1,axis=1).reshape(n,4))
    return dict(summary=summary,mu=mu,var=var,classic=classic,
                events=np.stack(events,axis=2).astype(np.float32))


def main(a):
    src = Path('results')/a.base/'readings'
    dest = Path('results')/a.run
    frozen = json.loads((src/'frozen.json').read_text())
    assert sha('blind_net.py')==frozen['hashes']['blind_net.py']
    work = dest/'worker'
    dest.mkdir(exist_ok=False)
    work.mkdir()
    for name in ('blind_net.py','blind_play.py','blind_wire.py','blind_classic.py'):
        shutil.copyfile(name,work/name)
    for m in frozen['models']:
        path = work/m['checkpoint']
        shutil.copyfile(src/path.name,path)
        assert sha(path)==m['sha256']
    start = time.monotonic()
    info = dict(protocol=PROTOCOL,config=vars(a),revision=subprocess.check_output(
                ['git','rev-parse','HEAD'],text=True).strip(),pid=os.getpid(),
                freeze_sha=sha(src/'frozen.json'),player_files={p.name:sha(p) for p in work.iterdir()})
    dump(dest/'design.json',info)
    print('LOCKED',info['revision'],info['pid'],a.run,a.blocks,flush=True)
    data,gen = worlds(a.seed,a.blocks)
    np.savez_compressed(dest/'examiner.npz',**data)
    dump(dest/'engine.json',gen)
    print('TEST WORLDS',data['clean'].shape,flush=True)
    commits = {}
    for m in frozen['models']:
        out = interact(work,m['checkpoint'],data['measured'][:,:,:19])
        file = dest/('locked-'+str(m['seed'])+'.npz')
        np.savez_compressed(file,**out)
        commits[file.name] = sha(file)
        dump(dest/'locks.json',commits)
        print('LOCKED FORECASTS',m['seed'],commits[file.name],flush=True)
    end = dict(seconds=time.monotonic()-start,boards=len(data['clean']),
               impacts=int(np.prod(data['clean'].shape[:2]))*24,models=len(commits))
    dump(dest/'complete.json',end)
    print('COMPLETE',end,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--base',default='blind01')
    p.add_argument('--seed',type=int,default=903115)
    p.add_argument('--blocks',type=int,default=6)
    a = p.parse_args()
    if not a.run.isalnum() or not a.base.isalnum() or not 1<=a.blocks<=24:
        raise ValueError('Bad configuration')
    main(a)
