"""Sequential contact acquisition with an explicit model bank. Only the examiner sees the future."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np

from worlds import twins

LANES = 4
LIMIT = 18
BUDGETS = (16,24,32,36)
POLICIES = ('uniform','longest','random','variance','forecast_gain')


def normalise(logw):
    x = np.exp(logw - logw.max(axis=-1,keepdims=True))
    return x / x.sum(axis=-1,keepdims=True)


def logsumexp(x):
    y = x.max(axis=-1)
    return y+np.log(np.exp(x-y[...,None]).sum(axis=-1))


def hypotheses(u0, y1, sd):
    """Known launch speed, uniform c prior, 0.5 prior mass on damper.
    Integrate c on a midpoint grid within five sensor SD of the first hit.
    """
    grid = 21
    u0 = u0.ravel()[:,None]
    y1 = y1.ravel()[:,None]
    center, width = y1/u0,5*sd/abs(u0)
    low, high = np.maximum(.35,center-width),np.minimum(.85,center+width)
    if np.any(low>=high):
        raise ValueError('First observation too far outside integration grid')
    c = low+(high-low)*(np.arange(grid)+.5)/grid
    # For delay k the scalar recurrence holds from t=k+1 onward.
    bank = np.zeros((len(u0),9,grid,25))
    bank[:,:,:,0] = u0[:,None,:]
    for t in range(1,25):
        bank[:,:,:,t] = c[:,None]*bank[:,:,:,t-1]
        for k in range(1,min(t,9)):
            bank[:,k,:,t] += bank[:,k,:,t-k-1]-c*bank[:,k,:,t-k]
    logw = np.broadcast_to(-.5*((y1-u0*c)/sd)**2,(9,len(u0),grid)).copy()
    logw[0] += np.log(8.)
    return bank.reshape(len(u0),-1,25),logw.transpose(1,0,2).reshape(len(u0),-1)


class Agent:
    def __init__(self, policy, bank, first_logw, sd, seed):
        self.policy = policy
        self.bank = bank
        self.logw = first_logw.copy()
        self.sd = sd
        self.rng = np.random.default_rng(seed)
        self.hits = np.ones(len(bank),dtype=int)
        self.rows = np.arange(0,len(bank),LANES)
        self.utility = np.zeros(len(bank))
        self.refresh(np.arange(len(bank)))

    def refresh(self, ids):
        if self.policy not in ('variance','forecast_gain'):
            return
        t = self.hits[ids]+1
        y = self.bank[ids,:,t]
        w = normalise(self.logw[ids])
        centered = y - (y*w).sum(axis=1,keepdims=True)
        var = (centered**2*w).sum(axis=1)
        if self.policy=='variance':
            self.utility[ids] = var
        else:
            # Reduction in six-target MSE for a linear posterior mean update.
            cov = np.einsum('nh,nht->nt',w*centered,self.bank[ids,:,19:])
            self.utility[ids] = (cov**2).mean(axis=1)/(var+self.sd**2)

    def choose(self):
        if self.policy=='uniform':
            score = -self.hits.astype(float)
        elif self.policy=='longest':
            score = self.hits.astype(float)
        elif self.policy=='random':
            score = self.rng.random(len(self.hits))
        else:
            score = self.utility.copy()
        score[self.hits>=LIMIT] = -np.inf
        return self.rows+score.reshape(-1,LANES).argmax(axis=1)

    def update(self,ids,readings):
        self.hits[ids] += 1
        predicted = self.bank[ids,:,self.hits[ids]]
        self.logw[ids] -= .5*((predicted-readings[:,None])/self.sd)**2
        self.refresh(ids)

    def predict(self):
        w = normalise(self.logw)
        mu = np.einsum('nh,nht->nt',w,self.bank[:,:,19:])
        return mu,self.logw.copy()


def score(agent,clean,measured,sd):
    mu, logw = agent.predict()
    mse = ((mu-clean[:,19:])**2).mean(axis=1)
    err = (agent.bank[:,:,19:]-measured[:,None,19:])/sd
    lp = logsumexp(logw-.5*(err**2).sum(axis=-1))-logsumexp(logw)
    nll = np.log(sd*np.sqrt(2*np.pi))-lp/6
    return np.stack([x.reshape(-1,LANES).mean(axis=1) for x in (nll,mse)],axis=-1)


def experiment(seed, boards, delays, sd):
    rng = np.random.default_rng(seed+1)
    raw,ctrl = twins(seed,boards*LANES,delays)
    if ctrl['matched_prefix_gap'] or ctrl['first_echo_error']>1e-5:
        raise RuntimeError(ctrl)
    # Use exactly one randomly selected member per pair. No cross-lane twins.
    select = np.arange(0,len(raw['trace']),2)+rng.integers(0,2,boards*LANES)
    clean = raw['trace'][select].astype(float)
    measured = clean.copy()
    measured[:,1:] += sd*rng.normal(size=measured[:,1:].shape)
    bank, logw = hypotheses(clean[:,0],measured[:,1],sd)
    archive = dict(clean=clean,measured=measured,k=raw['k'][select],c=raw['c'][select])
    result = dict(controls=ctrl,delays=delays,boards=boards,seed=seed,by_budget={})
    for policy in POLICIES:
        a = Agent(policy,bank,logw,sd,seed+2)
        actions = []
        for paid in range(LANES+1,max(BUDGETS)+1):
            ids = a.choose()
            actions.append(ids%LANES)
            t = a.hits[ids]+1
            if np.any(t>LIMIT):
                raise RuntimeError('Held-out measurement requested')
            a.update(ids,measured[ids,t])
            if paid in BUDGETS:
                if not np.all(a.hits.reshape(-1,LANES).sum(axis=1)==paid):
                    raise RuntimeError('Unequal budget')
                archive[f'{policy}_{paid}'] = score(a,clean,measured,sd)
        archive[policy+'_actions'] = np.array(actions,dtype=np.int8).T
    # Paired, whole-board intervals. No tuning or winner selection in this loop.
    resample = rng.integers(0,boards,(2000,boards))
    for paid in BUDGETS:
        metrics = {}
        ref = archive[f'uniform_{paid}']
        for policy in POLICIES:
            x = archive[f'{policy}_{paid}']
            d = x-ref
            ci = np.quantile(d[resample].mean(axis=1),[.025,.975],axis=0)
            metrics[policy] = dict(nll=float(x[:,0].mean()),mse=float(x[:,1].mean()),
                            nll_delta_vs_uniform=float(d[:,0].mean()),nll_delta_ci95=ci[:,0].tolist(),
                            mse_delta_vs_uniform=float(d[:,1].mean()),mse_delta_ci95=ci[:,1].tolist())
        result['by_budget'][str(paid)] = metrics
        print('budget',paid,'nll',{p:round(m['nll'],4) for p,m in metrics.items()},flush=True)
    return archive,result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--boards',type=int,default=512)
    p.add_argument('--sd',type=float,default=.01)
    p.add_argument('--seed',type=int,default=8103)
    args = p.parse_args()
    if not args.run.isalnum() or not 1<=args.boards<=2048 or args.sd<=0:
        raise ValueError('invalid configuration')
    dest = Path('results')/args.run
    dest.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    report = dict(config=vars(args),pid=os.getpid(),primary_budget=24,
                  primary='forecast_gain minus uniform, measured-future NLL, mixed delays',
                  revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    print('START',report,flush=True)
    for i,(name,delays) in enumerate([('mixed',list(range(1,9))),('long',list(range(5,9)))]):
        print(name,flush=True)
        data,report[name] = experiment(args.seed+i*10,args.boards,delays,args.sd)
        np.savez_compressed(dest/(name+'.npz'),**data)
        (dest/'active.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    done = dict(elapsed_s=time.monotonic()-start,
                box2d_impacts=sum(report[t]['controls']['impacts'] for t in ['mixed','long']))
    (dest/'complete.json').write_text(json.dumps(done,indent=2)+'\n')
    print('COMPLETE',done)
