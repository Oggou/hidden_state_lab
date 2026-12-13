"""Score only locked forecasts. All reported paired intervals use boards as units."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

WIDTHS = np.array([0,2,8,32])


def read(path):
    return json.loads(path.read_text())


def score(one,clean,measured):
    n = clean.shape[0]
    mu = one['mu'].astype(float)
    var = one['var'].astype(float)
    s = one['summary']
    nt,level,pending,left,attempts,accepted = np.moveaxis(s,-1,0)
    assert np.all((nt>=4)&(nt<=18)) and (nt.sum(axis=2)==48).all()
    assert np.all((level==0)==(accepted==0)) and (level>=accepted).all()
    assert np.all((pending<0)==(left==0)) and np.all(attempts>=accepted)
    assert np.all(nt[2]==12)
    events = one['events']
    p,b = np.indices((len(nt),n))
    ticks = np.full_like(nt,4)
    current = np.full_like(nt,-1)
    by_lane = np.full_like(nt,-1)
    remain = np.zeros_like(nt)
    trial = np.zeros_like(nt,float)
    # Verify every observed test that starts after the warm packet. For tests
    # already halfway through we can verify the state transition but lack hit 3.
    verified = promoted = 0
    for a in range(33):
        final = a==32
        if final:
            rows = [(np.full_like(b,j),level[...,j],pending[...,j],left[...,j]) for j in range(4)]
        else:
            packet = events[:,:,a]
            rows = [tuple(packet[...,k].astype(int) for k in range(4))]
        for lane,lv,pt,lf in rows:
            loc = p,b,lane
            old = current[loc]
            prev = remain[loc]
            watched = old>=0
            assert np.all(lv>=old)
            assert np.all((lv==old)|~watched|(prev==1))
            waiting = prev==2
            assert np.all((lf[waiting]==1)&(pt[waiting]==by_lane[loc][waiting]))
            ended = (prev==1)&np.isfinite(trial[loc])
            should = np.where(trial[loc]>.25,by_lane[loc],old)
            assert np.array_equal(lv[ended],should[ended])
            verified += int(ended.sum())
            promoted += int(((lv>old)&ended).sum())
            if final: continue
            ticks[loc] += 1
            y = measured[b,lane,ticks[loc]].astype(float)
            m,v = packet[...,4:8].astype(float),packet[...,8:].astype(float)
            L = .5*(np.log(v)+(y[...,None]-m)**2/v)
            delta = (L[p,b,lv]-L[p,b,pt]).clip(-6,6)
            trial[loc] = np.where(lf==2,delta,np.where((lf==1)&watched,trial[loc]+delta,np.nan))
            current[loc],by_lane[loc],remain[loc] = lv,pt,lf
    np.testing.assert_array_equal(ticks,nt)
    np.testing.assert_array_equal(events[4,...,0],
          np.roll(events[0,...,0].reshape(-1,128,32),1,axis=1).reshape(n,32))
    p,b,j = np.indices(level.shape)
    shifted = np.roll(level.reshape(len(level),-1,128,4),1,axis=2).reshape(level.shape)
    output = {}
    for name,chosen in [('adaptive',level),('visible',np.zeros_like(level)),
                        ('full',np.full_like(level,3)),('width_transfer',shifted)]:
        pred,scale = mu[p,b,j,chosen],var[p,b,j,chosen]
        z = .5*(np.log(2*np.pi*scale)+(pred-measured[None,:,:,19:])**2/scale)
        output[name+'_nll'] = z.mean(axis=-1)
        output[name+'_mse'] = ((pred-clean[None,:,:,19:])**2).mean(axis=-1)
    output['classic_mse'] = ((one['classic']-clean[None,:,:,19:])**2).mean(axis=-1)
    output.update(expanded=(level>0).astype(float),width=WIDTHS[level],attempts=attempts,
                  admitted=accepted,pending=(pending>=0).astype(float),paid=nt)
    return output,dict(fully_observed_tests=verified,accepted_in_those_tests=promoted)


def difference(a,b,rng,block=False):
    # order is [model seed, board, lane]. Bootstrap model-averaged paired scores.
    x = (a-b).mean(axis=2)
    unit = x.mean(axis=0)
    if block:
        unit = unit.reshape(-1,128).mean(axis=1)
    indices = rng.integers(0,len(unit),(3000,len(unit)))
    ci = np.quantile(unit[indices].mean(axis=1),[.025,.975])
    return dict(mean=float(x.mean()),seeds=x.mean(axis=1).tolist(),ci95=ci.tolist(),
                units=len(unit),block=block)


def main(folder):
    rng = np.random.default_rng(6413)
    complete = read(folder/'complete.json')
    design = read(folder/'design.json')
    pol = design['protocol']['policies']
    n = design['config']['blocks']*128
    assert complete['boards']==n+256
    with np.load(folder/'examiner.npz') as d:
        clean,measured,fam = (d[k] for k in ['clean','measured','family'])
    audit = {}
    all_scores = []
    paths = read(folder/'locks.json')
    assert len(paths)==complete['models']
    for path,digest in paths.items():
        assert hashlib.sha256((folder/path).read_bytes()).hexdigest()==digest
        with np.load(folder/path) as d:
            z,check = score(d,clean,measured)
        all_scores.append(z)
        audit[path] = check
    x = {k:np.stack([z[k] for z in all_scores]) for k in all_scores[0]}
    report = dict(audit=audit,policies=pol,model_files=list(paths))
    for group,sl in [('unseen',slice(0,n)),('familiar',slice(n,n+128)),('negative',slice(n+128,None))]:
        base = {p:{k:float(v[:,i,sl].mean()) for k,v in x.items()} for i,p in enumerate(pol)}
        report[group] = base
        print(folder.name,group,'(NLL, adaptive MSE, full MSE, classical MSE, expanded)')
        for p in (pol if group=='unseen' else ['uniform']):
            print(p,*[round(base[p][k],6) for k in ('adaptive_nll','adaptive_mse','full_mse','classic_mse','expanded')])
    contrasts = {}
    for key in ['nll','mse']:
        active = x['adaptive_'+key][:,:,:n]
        for i in [1,2,3,4,5]:
            contrasts['gain_vs_'+pol[i]+'_'+key] = difference(active[:,0],active[:,i],rng,i==4)
        for head in ['full','visible','width_transfer']+(['classic'] if key=='mse' else []):
            contrasts['uniform_vs_'+head+'_'+key] = difference(active[:,2],x[head+'_'+key][:,2,:n],
                                                               rng,head=='width_transfer')
    report['contrasts'] = contrasts
    report['unseen_family_uniform'] = {}
    for f in np.unique(fam[:n]):
        mask = fam[:n]==f
        report['unseen_family_uniform'][str(f)] = {k:float(v[:,2,:n][:,mask].mean()) for k,v in x.items()}
    print('PRIMARY',contrasts['gain_vs_uniform_nll'])
    print('STATE',contrasts['uniform_vs_full_nll'])
    print('AUDIT',audit)
    (folder/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    for name in sys.argv[1:]:
        if not name.isalnum(): raise ValueError('Invalid run ID')
        main(Path('results')/name)
