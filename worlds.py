"""Generate independent Box2D worlds. Parameters and step counts are for grading only."""
from pathlib import Path
import ctypes as ct
import numpy as np

lib = ct.CDLL(str(Path(__file__).resolve().parent / 'build' / 'libchambers.so'))
F, I = [np.ctypeslib.ndpointer(dtype=t, flags='C_CONTIGUOUS,ALIGNED') for t in (np.float32, np.int32)]
lib.hs_trace.argtypes = [ct.c_int,ct.c_int,F,F,I,F,I,F]
lib.hs_rails.argtypes = [ct.c_int,ct.c_int,F,F,F,I,F]


def twins(seed, pairs, delays, T=24):
    if not (0 < pairs <= 100000 and min(delays)>=1 and max(delays)<T<=32):
        raise ValueError('Invalid trajectory configuration')
    rng = np.random.default_rng(seed)
    n = pairs*2
    initial = np.repeat(rng.uniform(.6,1.6,pairs)*rng.choice([-1,1],pairs),2).astype('f')
    c = np.repeat(rng.uniform(.35,.85,pairs),2).astype('f')
    k = np.zeros(n, np.int32)
    k[1::2] = rng.permutation(np.resize(np.array(delays),pairs))
    obs = np.empty((n,T+1),'f')
    steps = np.zeros((n,T),np.int32)
    diag = np.zeros(3,'f')
    code = lib.hs_trace(n,T,initial,c,k,obs,steps,diag)
    if code:
        raise RuntimeError(('trace',code,steps[code-1].tolist(),diag.tolist()))
    if not np.isfinite(obs).all() or not (np.diff(steps,axis=1)>0).all():
        raise ValueError('Nonfinite observations or duplicate events')
    raw = dict(trace=obs, k=k, c=c, steps=steps)
    diff = obs[1::2].astype(float)-obs[::2]
    prefix = np.arange(T+1) <= k[1::2,None]
    echo = diff[np.arange(pairs),k[1::2]+1]
    delta = (1.-c[1::2].astype(float)**2)*initial[1::2]
    checks = dict(pairs=pairs, impacts=n*T, max_normal_error=float(diag[0]),
                  max_tangent_error=float(diag[1]), max_store_energy_error=float(diag[2]),
                  matched_prefix_gap=float(np.abs(diff[prefix]).max()),
                  first_echo_error=float(np.max(np.abs(echo-delta))),
                  paired_first_echo_mse_floor=float(np.mean(echo**2)/4),
                  last_hit_step_range=[int(steps[:,-1].min()),int(steps[:,-1].max())])
    return raw, checks


def rails(seed, pairs, shots=12):
    if not (0<pairs<=10000 and 2<=shots<=128):
        raise ValueError('Invalid rail configuration')
    n = 2*pairs
    rng = np.random.default_rng(seed)
    strength = np.zeros(n,'f')
    strength[1::2] = rng.choice([-1,1],pairs)*rng.uniform(.07,.18,pairs)
    t = np.array([[1.,0.],[1.,1.],[1.,.5]])
    t /= np.linalg.norm(t,axis=1,keepdims=True)
    normal = t[:,::-1]*[-1,1]
    shape = (pairs,3,shots,1)
    v = t[:,None]*rng.uniform(-1.7,1.7,shape)-normal[:,None]*rng.uniform(1.5,3.5,shape)
    v = np.ascontiguousarray(v.repeat(2,axis=0),dtype='f')
    after = np.zeros_like(v)
    steps = np.zeros(v.shape[:-1],np.int32)
    diag = np.zeros(2,'f')
    code = lib.hs_rails(n,shots,v,strength,after,steps,diag)
    if code:
        raise RuntimeError(('rails',code,diag.tolist()))
    vn = (v*normal[:,None]).sum(axis=-1,keepdims=True)
    target = v - 2*vn*normal[:,None]
    target[:,2] += 2.5*strength[:,None,None]*vn[:,2]*t[2]
    # Unknown common camera transform and rail permutation shared by each pair.
    angle = rng.uniform(-np.pi,np.pi,pairs)
    co, si = np.cos(angle),np.sin(angle)
    rot = np.stack([co,-si,si,co],axis=1).reshape(-1,2,2)
    stretch = np.zeros_like(rot)
    stretch[:,0,0] = rng.uniform(.7,1.45,pairs)
    stretch[:,1,1] = rng.uniform(.7,1.45,pairs)
    stretch[:,0,1] = rng.uniform(-.4,.4,pairs)
    camera = (rot@stretch).repeat(2,axis=0)
    order = rng.random((pairs,3)).argsort(axis=1).repeat(2,axis=0)
    def screen(x):
        return x[np.arange(n)[:,None],order] @ camera[:,None].swapaxes(-2,-1)
    data = dict(before=screen(v),after=screen(after),incompatible=(strength!=0).astype(int),
                strength=strength,steps=steps,camera=camera,order=order)
    checks = dict(pairs=pairs, impacts=n*3*shots, max_normal_error=float(diag[0]),
                  max_tangent_error=float(diag[1]),max_oracle_error=float(np.max(abs(target-after))),
                  step_range=[int(steps.min()),int(steps.max())])
    return data,checks


if __name__=='__main__':
    from rail_analysis import evaluate
    print(twins(11,32,range(1,9))[1])
    worlds,checks = rails(12,32)
    print(checks)
    print(evaluate(worlds))
