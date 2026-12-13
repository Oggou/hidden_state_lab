"""Sensor-only observer. No imports from the examiner, physical model or reference policy."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

WIDTHS = (0,2,8,32)
D = 4
# Four heads share a visible trunk. A larger state contains all earlier coordinates.
class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cells = nn.ModuleList(nn.GRU(1+d,e-d,batch_first=True)
                                   for d,e in zip(WIDTHS,WIDTHS[1:]))
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(2+d,64),nn.SiLU(),
                                  nn.Linear(64,64),nn.SiLU(),nn.Linear(64,14)) for d in WIDTHS)

    def forward(self, x, ticks, states=None):
        # Only the scalar instrument stream enters the recurrent dynamics.
        h = x.unsqueeze(-1)
        outs, new = [], []
        for j,head in enumerate(self.heads):
            if j:
                y,s = self.cells[j-1](h,None if states is None else states[j-1])
                new.append(s)
                h = torch.cat((h,y),-1)
            out = head(torch.cat((h,(ticks/18.).unsqueeze(-1)),dim=-1))
            outs.append(out)
        z = torch.stack(outs,dim=2)
        mu = z[...,:7]
        # One next-reading distribution and six calendar-time marginal forecasts.
        var = .0001+torch.nn.functional.softplus(z[...,7:]-2.5)
        return mu,var,new


class Utility(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(15,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,features):
        return self.body(features).squeeze(-1)


class Admission:
    """Propose on past prequential evidence, then challenge on two NEW readings."""
    def __init__(self,n):
        self.level = np.zeros(n,int)
        self.pending = np.full(n,-1,int)
        self.left = np.zeros(n,int)
        self.test = np.zeros(n)
        self.evidence = np.zeros((n,D))
        self.age = np.zeros(n,int)
        self.last_error = np.zeros(n)
        self.attempts = np.zeros(n,int)
        self.accepted = np.zeros(n,int)

    def reveal(self,ids,reading,old_mu,old_var):
        # old_mu and old_var were committed before reading arrived.
        row = np.arange(len(ids))
        j = self.level[ids]
        v = old_var.astype(float)
        err = reading[:,None]-old_mu
        score = .5*(np.log(v)+err**2/v)
        diff = np.clip(score[row,j,None]-score,-6,6)
        self.last_error[ids] = np.abs(err[row,j])
        pending = self.pending[ids]
        busy = pending>=0
        ix = ids[busy]
        self.test[ix] += diff[row[busy],pending[busy]]
        self.left[ix] -= 1
        done = ix[self.left[ix]==0]
        accept = done[self.test[done]>.25]
        self.level[accept] = self.pending[accept]
        self.accepted[accept] += 1
        self.pending[done] = -1
        self.age[done] = 0
        self.evidence[done] = 0
        # Evidence used to nominate a state is never reused to confirm it.
        free = ids[~busy]
        self.age[free] += 1
        self.evidence[free] = .85*self.evidence[free]+diff[~busy]
        gap = np.arange(D)[None,:]-self.level[free,None]
        merit = np.where(gap>0,self.evidence[free]-.35*gap,-np.inf)
        propose = (merit.max(axis=1)>.75)&(self.age[free]>=2)
        chosen = free[propose]
        self.pending[chosen] = merit[propose].argmax(axis=1)
        self.left[chosen] = 2
        self.test[chosen] = 0
        self.attempts[chosen] += 1

    def features(self,ids,x,tick,mu,var):
        i = np.arange(len(ids))
        l = self.level[ids]
        m,v = mu[i,l],var[i,l]
        # Policy sees the admitted forecasts, evidence flags and recent innovation.
        return np.column_stack((x,np.abs(x),tick/18.,l/3.,self.left[ids]/2.,
                      self.last_error[ids],m[:,0],np.sqrt(v[:,0]),
                      np.mean(v[:,1:],axis=1),m[:,1:])).astype('f')


def scores(mu,var,target):
    err = (target-mu)**2
    return .5*(np.log(2*np.pi*var)+err/var)


@torch.no_grad()
def calibration_data(model,obs):
    n = len(obs)
    a = Admission(n)
    ids = np.arange(n)
    xx = torch.as_tensor(obs[:,:19],device='cuda')
    tt = torch.arange(19,device='cuda').expand(n,-1)
    mu,var,_ = model(xx,tt)
    mu,var = mu.cpu().numpy(),var.cpu().numpy()
    oo = np.zeros((n,19))
    feats = []
    for t in range(19):
        if t:
            a.reveal(ids,obs[:,t],mu[:,t-1,:,0],var[:,t-1,:,0])
        feats.append(a.features(ids,obs[:,t],np.full(n,t),mu[:,t],var[:,t]))
        oo[:,t] = ((mu[ids,t,a.level,1:]-obs[:,19:])**2).mean(axis=1)
    # Future readings serve as training targets only. Estimate average reduction
    # per contact over the next 1..3 available probes, handling delayed benefits.
    t = np.arange(4,18)
    end = np.minimum(18,t+3)
    gain = (oo[:,t]-oo[:,end])/(end-t)
    feats = np.stack(feats,axis=1)[:,t]
    return feats.reshape(-1,15),gain.astype('f').ravel(),np.bincount(a.level,minlength=D).tolist()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(fit_data,value_data,seed,epochs):
    start = time.monotonic()
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = Observer().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    x = torch.tensor(fit_data,device='cuda')
    for epoch in range(1,epochs+1):
        total = torch.zeros((),device='cuda')
        if epoch==int(epochs*.8):
            opt.param_groups[0]['lr'] *= .33
        for idx in torch.randperm(len(x),device='cuda').split(384):
            a = x[idx]
            t = torch.arange(19,device='cuda').expand(len(a),-1)
            mu,v,_ = model(a[:,:19],t)
            y = torch.cat([a[:,1:20,None],a[:,None,19:].expand(-1,19,-1)],dim=-1)
            err = (mu-y[:,:,None,:]).square()
            # Avoid large inverse-variance gradients before learning usable means.
            loss = err + (.02 if epoch<4 else .10)*(v.log()+err/v)
            loss = .4*loss[...,0].mean()+.6*loss[:,4:,:,1:].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total += len(idx)*loss.detach()
        if epoch==1 or epoch%4==0 or epoch==epochs:
            print('observer',seed,epoch,'objective',float(total.item()/len(x)),flush=True)
    model.eval()
    features,targets,hist = calibration_data(model,value_data)
    mean,std = features.mean(0),features.std(0).clip(.01)
    f = torch.as_tensor((features-mean)/std,device='cuda')
    y = torch.as_tensor(targets,device='cuda')
    value = Utility().cuda()
    opt = torch.optim.AdamW(value.parameters(),lr=.002)
    for epoch in range(12):
        for idx in torch.randperm(len(y),device='cuda').split(1024):
            loss = (value(f[idx])-y[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    obj = dict(observer=model.state_dict(),value=value.state_dict(),
               mean=torch.tensor(mean),std=torch.tensor(std),seed=seed,epochs=epochs)
    path = f'observer-{seed}.pt'
    torch.save(obj,path)
    return dict(seed=seed,checkpoint=path,sha256=file_sha(path),
                calibration_terminal_width_counts=hist,
                parameters=sum(p.numel() for p in model.parameters()),
                utility_parameters=sum(p.numel() for p in value.parameters()),
                elapsed_s=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[11,23,37])
    p.add_argument('--epochs',type=int,default=24)
    args = p.parse_args()
    torch.set_num_threads(2)
    if Path('frozen.json').exists():
        raise FileExistsError('Frozen run cannot be reused')
    fit_x,value_x = (np.load(k+'.npy',allow_pickle=False) for k in ('fit','value'))
    info = dict(args=vars(args),torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                hashes={k:file_sha(k) for k in ('blind_net.py','fit.npy','value.npy')},models=[])
    print('FIT',info,fit_x.shape,value_x.shape,flush=True)
    for seed in args.seeds:
        result = fit(fit_x,value_x,seed,args.epochs)
        info['models'].append(result)
        print('FROZEN',result,flush=True)
    Path('frozen.json').write_text(json.dumps(info,indent=2)+'\n')
