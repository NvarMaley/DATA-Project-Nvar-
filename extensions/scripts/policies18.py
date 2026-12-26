"""H05–H08. Training uses only development paths. OpenAI Codex assisted."""
import argparse
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.special import expit
from spxv2.hedge_ledger import coupled_paths, ledger, tail

ROOT = Path(__file__).resolve().parents[2]
ARMS = [('lstm','es'), ('lstm','mse'), ('ff','es'), ('rl','es'), ('rl','mse')]
JOBS = [(a,b,w,k) for a,b in ARMS for w in (32,64) for k in range(3)]
CHECKS = (10000,30000,100000)
K,R,Q,SD = 2500.,.03,.015,.12
FUND = math.exp(R/365)


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def inputs():
    files = [ROOT/'evidence'/p for p in ('risk17.npz','hedge16.npz')]
    with np.load(files[0]) as a, np.load(files[1]) as b:
        params, premium = a['params'], float(b['premium'].item())
    return params,premium,{p.name:digest(p) for p in files+[Path(__file__),ROOT/'src/spxv2/hedge_ledger.py']}


def stream(role,*indices):
    return np.random.SeedSequence([271012,18,role,*indices])


def block(params,role,index):
    return next(coupled_paths(K,params,R,Q,stream(role,index)))[1]


def features(spot):
    x = np.log(spot[:,:30]/K)
    returns = np.diff(x,axis=1,prepend=x[:,:1])
    padded = np.pad(returns,((0,0),(4,0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded,5,axis=1)
    rms = np.sqrt((windows**2).mean(axis=2))
    return np.stack((x,np.broadcast_to(1-np.arange(30)/30,x.shape),returns,rms),axis=-1)


def scaler(s):
    x=features(s)
    return np.stack([x.mean((0,1)),x.std((0,1))])


def check(s,pos,premium,fee,loss):
    record=ledger(s[:,:31],pos,premium,K,R,Q,fee_bps=fee)
    if not np.allclose(record['loss'],loss,rtol=0,atol=1e-6):
        raise ArithmeticError('Self-financing discrepancy')
    return record


def replay(s,premium,scale,weights,fee=1.,delay=False):
    """Independent NumPy implementation of deterministic, evaluation-time inference."""
    s=s[:,:31]
    n=len(s)
    x=(features(s)-scale[0])/scale[1]
    a=np.zeros(n)
    cash=np.full(n,premium,float)
    hidden=np.zeros((n,weights['head.weight'].shape[1]))
    cell=hidden.copy()
    raw,pos=np.zeros((2,n,30))
    for j in range(30):
        spot=s[:,j]
        obs=np.column_stack((x[:,j],a,cash/spot,np.full(n,fee)))
        def linear(name,value):
            return value@weights[name+'.weight'].T+weights[name+'.bias']
        if 'cell.weight_ih' in weights:
            logits=(obs@weights['cell.weight_ih'].T + weights['cell.bias_ih']
                    +hidden@weights['cell.weight_hh'].T+weights['cell.bias_hh'])
            i,f,g,o=np.split(logits,4,axis=1)
            cell=expit(f)*cell+expit(i)*np.tanh(g)
            hidden=expit(o)*np.tanh(cell)
        else:
            hidden=np.tanh(linear('second',np.tanh(linear('first',obs))))
        raw[:,j]=linear('head',hidden)[:,0]
        target=np.tanh(raw[:,j-int(delay)])  # last column is zero on delayed entry
        pos[:,j]=target
        trade=target-a
        cash=(cash-spot*trade-spot*abs(trade)*fee/10000)*FUND+target*spot*Q/365
        a=target
    loss=-100*(cash+s[:,-1]*(a-abs(a)*fee/10000)-np.maximum(s[:,-1]-K,0))
    return raw,pos,check(s,pos,premium,fee,loss)


def model_for(kind,width,seed):
    import torch
    from torch import nn
    torch.manual_seed(int(stream(2,seed).generate_state(1)[0]))
    model=nn.Module()
    if kind=='ff':
        width={32:67,64:131}[width]
        model.first=nn.Linear(7,width)
        model.second=nn.Linear(width,width)
    else:
        model.cell=nn.LSTMCell(7,width)
    model.head=nn.Linear(width,1)
    return model.double()


def log_density(mu,u):
    import torch
    return (-.5*((u-mu)/SD)**2-math.log(SD*math.sqrt(2*math.pi))
            -2*(math.log(2)-u-torch.nn.functional.softplus(-2*u)))


def centered(cost):
    return cost-(cost.sum()-cost)/(len(cost)-1)


def rollout(net,s,x,premium,noise=None,fee=1.):
    import torch
    a=s.new_zeros(len(s))
    cash=a+premium
    hidden=s.new_zeros((len(s),net.head.in_features))
    cell=hidden
    raw=[]
    logp=a
    for j in range(30):
        spot=s[:,j]
        obs=torch.cat((x[:,j],torch.stack((a,cash/spot,torch.full_like(a,fee)),1)),1)
        if hasattr(net,'cell'):
            hidden,cell=net.cell(obs,(hidden,cell))
        else:
            hidden=torch.tanh(net.second(torch.tanh(net.first(obs))))
        u=net.head(hidden)[:,0]
        if noise is not None:
            draw=u.detach()+SD*noise[:,j]
            logp=logp+log_density(u,draw)
            u=draw
        raw.append(u)
        target=torch.tanh(u)
        trade=target-a
        cash=(cash-spot*trade-spot*abs(trade)*fee/10000)*FUND+target*spot*Q/365
        a=target
    loss=-100*(cash+s[:,30]*(a-abs(a)*fee/10000)-(s[:,30]-K).relu())
    return loss,torch.stack(raw,1),logp


def save(file,arrays):
    file.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent) as temp:
        np.savez_compressed(temp,**arrays)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name,file)


def train(job,out):
    import torch
    if job not in range(len(JOBS)):
        raise ValueError('Unknown job')
    file=out/f'{job:02d}.npz'
    if file.exists():
        raise FileExistsError(file)
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params,premium,hashes=inputs()
    valid=block(params,1,0)
    kind,objective,width,seed=JOBS[job]
    net=model_for(kind,width,seed)
    threshold=torch.tensor(1.,dtype=torch.float64,requires_grad=objective=='es')
    optim=torch.optim.Adam([{'params':net.parameters(),'lr':.003},
                            {'params':[threshold],'lr':.012}])
    meta=dict(job=job,arm=JOBS[job],inputs=hashes,torch=torch.__version__,numpy=np.__version__,
              platform=platform.platform(),cpu=platform.processor(),
              python=platform.python_version(),parameters=sum(p.numel() for p in net.parameters()),
              checkpoints=[],updates=[])
    data={}
    for i in range(10):
        spot=block(params,0,i)
        if i==0:
            scale=data['scale']=scaler(spot)
        obs=(features(spot)-scale[0])/scale[1]
        for j in range(40):
            step=i*40+j
            part=slice(j*250,(j+1)*250)
            noise=None
            if kind=='rl':
                noise=torch.from_numpy(np.random.default_rng(stream(3,seed,step)).standard_normal((250,30)))
            optim.zero_grad(set_to_none=True)
            loss,u,logp=rollout(net,torch.from_numpy(spot[part]),torch.from_numpy(obs[part]),premium,noise)
            cost=threshold+20*(loss/10000-threshold).relu() if objective=='es' else (loss/10000)**2
            target=cost.mean()
            if kind=='rl':
                target=target+(centered(cost.detach())*logp).mean()
                data[f'u{step}']=u.numpy()
                data[f'reward{step}']=-cost.detach().numpy()
            target.backward()
            norm=float(torch.nn.utils.clip_grad_norm_([*net.parameters(),threshold],5,error_if_nonfinite=True))
            meta['updates'].append([step+1,float(cost.detach().mean()),norm,float(threshold.detach())])
            optim.step()
        count=(i+1)*10000
        if count in CHECKS:
            weights={k:v.detach().numpy().copy() for k,v in net.state_dict().items()}
            data.update({f'{count}_{k}':v for k,v in weights.items()})
            _,pos,account=replay(valid,premium,scale,weights)
            with torch.no_grad():
                y,r,_=rollout(net,torch.from_numpy(valid[:64]),
                              torch.from_numpy((features(valid[:64])-scale[0])/scale[1]),premium)
            np.testing.assert_allclose(torch.tanh(r).numpy(),pos[:64],atol=1e-10,rtol=0)
            np.testing.assert_allclose(y.numpy(),account['loss'][:64],atol=1e-6,rtol=0)
            losses=data[f'loss{count}']=account['loss']
            data[f'turnover{count}']=account['turnover'].sum(1)*100
            record=dict(paths=count,seconds=time.perf_counter()-start,mean_loss=float(losses.mean()),
                        es95=tail(losses,.95)['es'],es99=tail(losses,.99)['es'],
                        turnover=float(data[f'turnover{count}'].mean()),threshold=float(threshold.detach()),
                        saturate=float((abs(pos)>.99).mean()))
            meta['checkpoints'].append(record)
            print(job,record,flush=True)
    data['meta']=json.dumps(meta,allow_nan=False)
    save(file,data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train'])
    p.add_argument('--job',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    train(args.job,args.out)
