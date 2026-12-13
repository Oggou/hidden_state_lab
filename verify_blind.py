"""Read-only integrity and policy-isolation checks for the blind study."""
from pathlib import Path
import hashlib
import json
import numpy as np

R = Path('results')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def compare(counts,values):
    total = 0
    worst = 0.
    for p in range(len(counts)):
        for q in range(p):
            same = counts[p]==counts[q]
            total += int(same.sum())
            if not same.any():
                continue
            for arr in values:
                a = arr[p][same]
                b = arr[q][same]
                worst = max(worst,float(np.max(np.abs(a-b))))
                np.testing.assert_allclose(a,b,atol=2e-5,rtol=1e-5)
    return total,worst


def verify():
    base = R/'blind01'
    prep = load(base/'prepare.json')
    readings = base/'readings'
    fit = load(readings/'frozen.json')
    for name,h in fit['hashes'].items():
        assert sha(readings/name)==h
    for m in fit['models']:
        assert sha(readings/m['checkpoint'])==m['sha256']
    n = sum(x['impacts'] for key in ('fit','value') for x in prep[key].values())
    assert {x.name for x in readings.iterdir()} == set(fit['hashes']) | {'frozen.json'} | {
        m['checkpoint'] for m in fit['models']}
    for run in ['blindexam01','blindexam02','probe01','probe02']:
        path = R/run
        config = load(path/'design.json')
        neural = run.startswith('blind')
        checks = config['player_files'] if neural else config['sha']
        allowed = {'blind_wire.py'}
        if neural:
            assert config['freeze_sha']==sha(readings/'frozen.json')
            for m in fit['models']:
                assert m['sha256']==checks[m['checkpoint']]
                allowed.add(m['checkpoint'])
            allowed.update(['blind_net.py','blind_play.py','blind_classic.py'])
        else:
            allowed.update(['state_probe.py','online_modes.py'])
        assert allowed==set(checks)=={x.name for x in (path/'worker').iterdir()}
        for name,h in checks.items():
            assert sha(path/'worker'/name)==h
        info = load(path/'engine.json')
        assert not set(info['unseen']).intersection(prep['fit'])
        impacts = sum(x['impacts'] for p in info.values() for x in p.values())
        assert impacts==load(path/'complete.json')['impacts']
        n += impacts
        total = 0
        worst = 0.
        for name,h in load(path/'locks.json').items():
            file = path/name
            assert sha(file)==h
            with np.load(file) as d:
                summary = d['summary']
                counts = summary[...,0]
                assert np.all(counts<=18) and np.all(counts.sum(axis=2)==48)
                outputs = [summary[...,1:]]
                outputs += [d[k] for k in (['mu','var','classic'] if neural else ['pred'])]
                count,diff = compare(counts,outputs)
                total += count
                worst = max(worst,diff)
        print(run,'matching histories',total,'max difference',worst)
    print('PASS all frozen hashes, splits, paid budgets, matched histories and impacts',n)


if __name__=='__main__':
    verify()
