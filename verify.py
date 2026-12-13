"""Small engine regression checks and an audit of the four saved runs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path('results')


def engine_checks():
    from worlds import twins,rails
    from rail_analysis import evaluate
    from stable_rank import forecast
    from active import hypotheses, Agent
    a,checks = twins(101,48,list(range(1,9)))
    repeat,_ = twins(101,48,list(range(1,9)))
    for key in a:
        np.testing.assert_array_equal(a[key],repeat[key])
    assert checks['first_echo_error'] < 1e-5 and checks['matched_prefix_gap']==0
    assert checks['max_store_energy_error'] < 1e-4
    k,pred = forecast(a['trace'][:,:19],0.)
    np.testing.assert_array_equal(k,a['k'])
    np.testing.assert_allclose(pred,a['trace'][:,19:],atol=2e-5)
    r,d = rails(202,32)
    assert d['max_oracle_error'] < 1e-4
    outcome = evaluate(r)
    assert outcome['accuracy']==outcome['all_pairs_pass_fraction']==1
    assert evaluate(dict(r,before=np.zeros_like(r['before'])))['abstained']==64
    # If a sensor has essentially zero noise, the matching model in the bank
    # agrees with the simulator. At every earlier hit the pair is indistinguishable.
    v = a['trace'].astype(float)
    bank,w = hypotheses(v[:,0],v[:,1],1e-7)
    match = bank[np.arange(len(v)),a['k']*21+10]
    np.testing.assert_allclose(match,v,atol=1e-5)
    for i in range(0,len(v),2):
        cut = a['k'][i+1]+1
        np.testing.assert_array_equal(v[i,:cut],v[i+1,:cut])
        assert abs(v[i,cut]-v[i+1,cut])>.1
    print('PASS native controls, deterministic replay, paired prefixes, rank, rail abstention and recurrence')


def get(run,fn):
    return json.loads((ROOT/run/(fn+'.json')).read_text())


def audit():
    pilot = get('pilot01','pilot')
    assert pilot['controls']['dev']['matched_prefix_gap']==0
    noise = get('noise01','noise')
    for key,expected in noise['models'].items():
        p = ROOT/'pilot01'/(key+'.pt')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
    for seed in noise['seeds']:
        obj = get('pilot01',f'seed-{seed}')
        for scores in obj['models'].values():
            tf = scores['teacher_forced']
            assert tf['max_abs_twin_prediction_gap_at_echo']<1e-5
            assert .5*(tf['hidden_first_echo_mse']+tf['damper_at_twin_echo_mse'])+1e-6>=obj['matched_first_echo_mse_floor']
    print('PASS checkpoint identities and first-echo bounds')
    total = get('pilot01','complete')['total_impacts']+get('noise01','complete')['box2d_impacts']
    rng = np.random.default_rng(33045)
    for run in ['active01','active02']:
        total += get(run,'complete')['box2d_impacts']
        report = get(run,'active')
        for family in ['mixed','long']:
            n = report[family]['boards']
            with np.load(ROOT/run/(family+'.npz')) as data:
                for budget,metrics in report[family]['by_budget'].items():
                    for policy,m in metrics.items():
                        actions = data[policy+'_actions'][:,:int(budget)-4]
                        counts = (actions[:,:,None]==np.arange(4)).sum(axis=1)+1
                        assert counts.shape==(n,4) and counts.max()<=18
                        assert np.all(counts.sum(axis=1)==int(budget))
                        x = data[policy+'_'+budget]
                        np.testing.assert_allclose(x.mean(axis=0),[m['nll'],m['mse']],atol=1e-10)
                scores = report[family]['by_budget']['24']
                print(run,family,'NLL/MSE at 24',[(p,round(s['nll'],6),round(s['mse'],6)) for p,s in scores.items()])
                for other in ['uniform','variance']:
                    base = data[other+'_24']
                    change = data['forecast_gain_24']-base
                    samples = rng.integers(0,n,(3000,n))
                    ci = np.quantile(change[samples].mean(axis=1),[.025,.975],axis=0)
                    print('gain minus',other,'mean,low,high',np.round(np.vstack([change.mean(axis=0),ci]),7).tolist(),
                          'MSE reduction %',round(-100*change[:,1].mean()/base[:,1].mean(),1))
    print('PASS saved budgets and scores, total Box2D impacts',total)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--saved',action='store_true',help='Audit pilot01, noise01, active01 and active02')
    p.add_argument('--data-only',action='store_true',help='Skip native build checks on the analysis host')
    args = p.parse_args()
    if not args.data_only:
        engine_checks()
    if args.saved or args.data_only:
        audit()
