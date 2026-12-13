"""Post-hoc sensitivity checks. No training, retuning or changes to recorded actions."""
import json
from pathlib import Path
import hashlib
import numpy as np
from online_modes import estimate


def diagnose(run):
    root = Path('results')/run
    n = json.loads((root/'design.json').read_text())['args']['blocks']*128
    expected = json.loads((root/'locks.json').read_text())['locked.npz']
    assert hashlib.sha256((root/'locked.npz').read_bytes()).hexdigest()==expected
    with np.load(root/'examiner.npz') as raw, np.load(root/'locked.npz') as trial:
        obs = raw['measured'][:n,:,:13].reshape(-1,13)
        y = raw['clean'][:n,:,19:].reshape(-1,6)
        fam = raw['family'][:n]
        pred = trial['pred'][:,:n]
        trace = trial['events'][:,:n]
        stats = trial['summary']
        dim = stats[1,:n,:,1].ravel()
        assert (stats[1,:n,:,0]==12).all()
        assert np.all(stats[1,n+128:,:,1]==1)
        assert np.all(stats[1,n+128:,:,3]==0)
        assert np.isfinite(pred).all()
        print(run,'boards',n,'controls',int(stats[1,n+128:,:,1].size))
    truth = y.reshape(n,4,6)
    loss = ((pred-truth[None,:,:,None,:])**2).mean(axis=-1)
    def compare(a,b):
        a,b = a.mean(axis=1),b.mean(axis=1)
        q = int(.99*n)
        return dict(avg=[a.mean(),b.mean()],median=[np.median(a),np.median(b)],
                    win_tie_loss=[np.mean(a<b-1e-10),np.mean(abs(a-b)<=1e-10),np.mean(a>b+1e-10)],
                    drop_top_1pc_both_joint=np.mean((a-b)[np.maximum(a,b).argsort()[:q]]),
                    drop_top_1pc_each=[np.sort(a)[:q].mean(),np.sort(b)[:q].mean()])
    for title,a,b in [('validation',loss[1,:,:,0],loss[1,:,:,1]),
                      ('choice',loss[0,:,:,0],loss[1,:,:,0]),
                      ('validation_when_active',loss[0,:,:,0],loss[0,:,:,1])]:
        print(title,json.dumps(compare(a,b),default=float))
    # Fixed upper bounds use the same estimator and exactly the same 12 hits.
    # The best cap in these data is an optimistic exploratory comparator.
    caps = []
    for cap in range(1,7):
        fixed = estimate(obs,.01,limit=cap)['forecast']
        caps.append(float(((fixed-y)**2).mean()))
    print('fixed caps 1..6',caps)
    np.testing.assert_allclose(caps[-1],loss[1,:,:,1].mean(),rtol=2e-4)
    fit = estimate(obs,.01,limit=dim)['forecast']
    np.testing.assert_allclose(((fit-y)**2).mean(),loss[1,:,:,0].mean(),rtol=2e-4)
    # Assign another world's dimension to the same lane, preserving the histogram.
    other = np.roll(dim.reshape(n,4),1,axis=0).reshape(-1)
    swapped = estimate(obs,.01,limit=other)['forecast']
    print('transferred cap MSE',((swapped-y)**2).mean())
    for f in np.unique(fam):
        mask = fam==f
        print(f,'active, uniform, unrestricted uniform',loss[0,:,:,0][mask].mean(),
              loss[1,:,:,0][mask].mean(),loss[1,:,:,1][mask].mean())
    # Reconstruct charged counts and replay both committed forecasts and the
    # acceptance decision for every intervention, without using the model.
    with np.load(root/'examiner.npz') as raw, np.load(root/'locked.npz') as trial:
        data = raw['measured']
        events = trial['events']
        ticks = np.full(stats.shape[:3],4)
        approved = np.ones_like(ticks)
        p,b = np.indices(ticks.shape[:2])
        for i in range(16):
            e = events[:,:,i]
            lane,old,new = (e[...,j].astype(int) for j in range(3))
            loc = p,b,lane
            assert (old==approved[loc]).all()
            x = data[b[:,:,None],lane[:,:,None],ticks[loc][:,:,None]+[1,2]]
            first = ((e[...,3:5]-x)**2).sum(axis=2)
            second = ((e[...,5:7]-x)**2).sum(axis=2)
            use = (new>old)&(first-second>4*.01**2*(new-old))
            approved[loc] = np.where(use,new,old)
            ticks[loc] += 2
        assert (ticks==stats[...,0]).all() and ticks.max()<=18
        assert (approved==stats[...,1]).all() and (ticks.sum(axis=2)==48).all()
        print('PASS all prospective choices and dimensions')


if __name__=='__main__':
    for run in ['probe01','probe02']:
        diagnose(run)
