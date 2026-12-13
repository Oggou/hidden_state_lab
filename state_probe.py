"""Independent sequential subspace observer, no simulator dependencies."""
import sys
import numpy as np
from online_modes import estimate
from blind_wire import read,send

SD = .01


class Workspace:
    def __init__(self,x):
        n = len(x)
        self.y = np.full((n,19),np.nan)
        self.y[:,:5] = x
        self.t = np.full(n,4,int)
        self.dim = np.ones(n,int)
        self.proposal = np.ones(n,int)
        self.status = np.zeros((n,2),int)
        self.alternatives = np.zeros((n,2,2))
        self.future = np.zeros((n,2,6))
        self.priority = np.zeros(n)
        self.refresh(np.arange(n))

    def refresh(self,ids):
        for t in np.unique(self.t[ids]):
            i = ids[self.t[ids]==t]
            y = self.y[i,:t+1]
            cand = estimate(y,SD)
            # Truncate the same learned basis to the largest confirmed dimension.
            d = self.dim[i]
            base = estimate(y,SD,limit=d)
            self.proposal[i] = cand['order']
            self.alternatives[i] = np.stack([base['next_two'],cand['next_two']],axis=1)
            self.future[i] = np.stack([base['forecast'],cand['forecast']],axis=1)
            # Prioritize disagreements that another pair of readings can test.
            # Also allocate contacts to poorly explained prefixes even when
            # too short to support the full rank suggested by the spectrum.
            conflict = np.sqrt(np.mean((base['next_two']-cand['next_two'])**2,axis=1))
            residual = np.maximum(base['residual']-SD,0.)
            self.priority[i] = (np.minimum(conflict,1.)+residual+.05)/(t-3)

    def observe(self,i,readings):
        costs = ((self.alternatives[i]-readings[:,None,:])**2).sum(axis=-1)
        propose = self.proposal[i]>self.dim[i]
        penalty = 4*SD**2*(self.proposal[i]-self.dim[i])
        passed = propose & (costs[:,0]-costs[:,1]>penalty)
        self.status[i,0] += propose
        self.status[i,1] += passed
        self.dim[i[passed]] = self.proposal[i[passed]]
        self.y[i[:,None],self.t[i,None]+[1,2]] = readings
        self.t[i] += 2
        self.refresh(i)

    def choose(self,n):
        count = self.t.reshape(3,n,4)
        s = self.priority.reshape(3,n,4)[0].copy()
        s[count[0]>=18] = -np.inf
        # Buy an initial eight contacts per lane, then adapt the remaining 16.
        least = count[0].argmin(axis=1)
        a = np.where(count[0].min(axis=1)<8,least,s.argmax(axis=1))
        other = np.roll(a.reshape(-1,128),1,axis=1).ravel()
        return np.stack([a,count[1].argmin(axis=1),other])


def play():
    source,reply = sys.stdin.buffer,sys.stdout.buffer
    x = read(source)
    n = len(x)
    agent = Workspace(np.tile(x.reshape(n*4,5),(3,1)))
    start = np.arange(0,3*n*4,4)
    for step in range(16):
        a = agent.choose(n).ravel()
        idx = start+a
        # Both proposed observations are still private to the examiner.
        packet = np.column_stack((a,agent.dim[idx],agent.proposal[idx],
                                  agent.alternatives[idx].reshape(len(idx),4)))
        send(reply,packet.reshape(3,n,7))
        measurements = read(source)
        agent.observe(idx,measurements.reshape(-1,2))
    send(reply,agent.future.reshape(3,n,4,2,6))
    summary = np.column_stack([agent.t,agent.dim,agent.proposal,agent.status])
    send(reply,summary.reshape(3,n,4,5))


if __name__=='__main__':
    play()
