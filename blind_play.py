"""Separate observation-only process. The examiner implements actions over pipes."""
import sys
import numpy as np
import torch
from blind_net import Observer, Utility, Admission, WIDTHS
from blind_wire import read,send
from blind_classic import forecast

POLICIES = ('gain','variance','uniform','random','yoked','challenge')
CAP = 18
PAID = 48


class Player:
    def __init__(self,ckpt,n):
        self.net = Observer()
        self.net.load_state_dict(ckpt['observer'])
        self.net = self.net.eval().cuda()
        self.value = Utility()
        self.value.load_state_dict(ckpt['value'])
        self.value = self.value.eval().cuda()
        self.mean = ckpt['mean'].numpy()
        self.std = ckpt['std'].numpy()
        self.gate = Admission(n)
        self.t = np.full(n,-1,int)
        self.history = np.full((n,CAP+1),np.nan,np.float32)
        self.h = [torch.zeros((1,n,b-a),device='cuda') for a,b in zip(WIDTHS,WIDTHS[1:])]
        self.mu = np.zeros((n,len(WIDTHS),7),np.float32)
        self.var = np.zeros_like(self.mu)
        self.utility = np.zeros(n)
        self.uncertainty = np.zeros(n)
        self.interest = np.zeros(n)

    @torch.no_grad()
    def step(self,ids,x):
        if self.t[ids].min()>=0:
            self.gate.reveal(ids,x,self.mu[ids,:,0],self.var[ids,:,0])
        self.t[ids] += 1
        ticks = self.t[ids]
        self.history[ids,ticks] = x
        dev = torch.as_tensor(ids,device='cuda')
        readout = torch.as_tensor(x[:,None],device='cuda')
        pos = torch.as_tensor(ticks[:,None],device='cuda')
        # Additional tiers run in shadow. Activating one preserves earlier coordinates.
        m,v,new = self.net(readout,pos,[s.index_select(1,dev) for s in self.h])
        for dest,state in zip(self.h,new):
            dest.index_copy_(1,dev,state)
        m,v = m[:,0].cpu().numpy(),v[:,0].cpu().numpy()
        self.mu[ids],self.var[ids] = m,v
        f = self.gate.features(ids,x,ticks,m,v)
        z = torch.as_tensor((f-self.mean)/self.std,device='cuda')
        self.utility[ids] = self.value(z).cpu().numpy()
        active = self.gate.level[ids]
        trial = self.gate.pending[ids]
        i = np.arange(len(ids))
        self.uncertainty[ids] = v[i,active,0]
        # Prefer a pending test in the lane with greatest standardized disagreement.
        disagreement = (m[i,active,0]-m[i,trial,0])**2/(v[i,active,0]+v[i,trial,0])
        self.interest[ids] = np.where(trial>=0,1.+disagreement,np.tanh(self.utility[ids]))

    def classical(self):
        out = np.empty((len(self.t),6))
        for t in np.unique(self.t):
            ix = np.flatnonzero(self.t==t)
            out[ix],_ = forecast(self.history[ix,:t+1],.01)
        return out


def choose(player,n,rng):
    count = player.t.reshape(len(POLICIES),n,4)
    value = player.utility.reshape(count.shape)
    s = np.stack((value[0],player.uncertainty.reshape(count.shape)[1],
                  -count[2],rng.random((n,4)),np.zeros((n,4)),player.interest.reshape(count.shape)[5]))
    s[count>=CAP] = -np.inf
    lane = s.argmax(axis=2)
    # Transfer a different board's whole schedule inside each 128-board block.
    lane[4] = np.roll(lane[0].reshape(-1,128),1,axis=1).ravel()
    return lane


def play(path):
    ckpt = torch.load(path,weights_only=True,map_location='cpu')
    rng = np.random.default_rng(9181)
    inp,out = sys.stdin.buffer,sys.stdout.buffer
    init = read(inp)
    n = len(init)
    if init.shape!=(n,4,5) or init.dtype!=np.float32 or n%128: raise ValueError('Bad warm start')
    p = len(POLICIES)
    total = p*n*4
    learner = Player(ckpt,total)
    rows = np.arange(total)
    prompt = np.broadcast_to(init,(p,n,4,5)).reshape(total,5).copy()
    for t in range(5):
        learner.step(rows,prompt[:,t])
    start = np.arange(0,total,4)
    for _ in range(PAID-16):
        lane = choose(learner,n,rng)
        ids = start+lane.ravel()
        g = learner.gate
        # Freeze the exact forecasts used for the pending test before observing a hit.
        packet = np.column_stack((lane.ravel(),g.level[ids],g.pending[ids],g.left[ids],
                                  learner.mu[ids,:,0],learner.var[ids,:,0]))
        send(out,packet.reshape(p,n,12))
        new = read(inp)
        if new.shape!=(p,n) or new.dtype!=np.float32:
            raise ValueError('Invalid response')
        learner.step(ids,new.ravel())
    g = learner.gate
    summary = np.stack((learner.t,g.level,g.pending,g.left,g.attempts,g.accepted),axis=-1)
    send(out,summary.reshape(p,n,4,6))
    send(out,learner.mu[:,:,1:].reshape(p,n,4,4,6))
    send(out,learner.var[:,:,1:].reshape(p,n,4,4,6))
    send(out,learner.classical().reshape(p,n,4,6))


if __name__=='__main__':
    torch.set_num_threads(2)
    play(sys.argv[1])
