"""Development nested repricing of short calls under Q. OpenAI Codex assisted."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from hedge16 import parameters, RATE, CARRY, SPOT
from spxv2.stage import ROOT
from spxv2.hedge_ledger import coupled_paths
from spxv2.heston_cases import BASE, Option
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.heston_batch import guarded, legal
from spxv2.mlp_fit import reload_trial

STRIKES=SPOT*np.array([.95,1,1.05])
WIDTH=250
DEST=ROOT/'runs/development17'

def outer(job,params):
    if not 0<=job<120:
        raise ValueError('Invalid block')
    seed=np.random.SeedSequence([271008,job])
    _,s,v=next(coupled_paths(SPOT,params,RATE,CARRY,seed,WIDTH))
    return s[:,10],np.maximum(v[:,10],0)

def nested(job,rep,spot,var,params):
    """Independent replications. Prefix estimates share their first inner draws."""
    _,kappa,theta,xi,rho=params
    rng=np.random.default_rng([271009,job,rep])
    estimates=[]
    dt=1/365
    for start in range(0,len(spot),10):
        s=np.repeat(spot[start:start+10,None],4096,axis=1)
        v=np.repeat(var[start:start+10,None],4096,axis=1)
        for _ in range(20):
            dw,dz=rng.standard_normal((2,*s.shape))
            vp=np.maximum(v,0)
            vol=np.sqrt(vp*dt)
            s*=np.exp((RATE-CARRY-.5*vp)*dt+vol*dw)
            v+=kappa*(theta-vp)*dt+xi*vol*(rho*dw+np.sqrt(1-rho*rho)*dz)
        pay=np.maximum(s[:,:,None]-STRIKES,0)*np.exp(-20*dt*RATE)
        estimates.append(np.stack([pay[:,:n].mean(axis=1) for n in (256,1024,4096)],axis=1))
    return np.concatenate(estimates)

def run(job):
    params=parameters()
    spot,var=outer(job,params)
    compiler=ScalarCompiler()
    predict=reload_trial(ROOT/'evidence/mlp/14.npz')
    prices=np.full((3,WIDTH,3),np.nan)
    premium=[]
    fallback=[]
    retry=[]
    for i,k in enumerate(STRIKES):
        init=Option('initial',SPOT,k,30/365,RATE,CARRY,*params,'C')
        mark=adaptive(init,compiler,tight=True)
        if mark['warnings'] or not legal(init,mark['price'],mark['delta']):
            raise ArithmeticError('Invalid premium')
        premium.append(mark['price'])
        x=np.column_stack([spot,np.tile([k,20/365,RATE,CARRY],(WIDTH,1)),var,np.tile(params[1:],(WIDTH,1))])
        options=[Option(str(j),*row,'C') for j,row in enumerate(x)]
        fast,events,_=guarded(options,compiler)
        fallback.append(len(events))
        retries=0
        for j,o in enumerate(options):
            row=adaptive(o,compiler)
            if row['warnings'] or not legal(o,row['price'],row['delta']):
                row=adaptive(o,compiler,tight=True)
                retries+=1
            if not row['warnings'] and legal(o,row['price'],row['delta']):
                prices[0,j,i]=row['price']
            if fast[j]['valid']:
                prices[1,j,i]=fast[j]['price']
        retry.append(retries)
        prices[2,:,i]=predict(x,'C')[0]
    estimates=np.stack([nested(job,r,spot,var,params) for r in range(2)])
    if not np.isfinite(estimates).all() or not np.isfinite(prices[2]).all():
        raise ArithmeticError('Invalid state')
    path=DEST/f'{job:03}.npz'
    tmp=path.with_suffix('.pending')
    with tmp.open('xb') as out:
        np.savez_compressed(out,job=job,spot=spot,var=var,premium=premium,prices=prices,
                            nested=estimates,retry=retry,fallback=fallback)
    tmp.replace(path)
    return job,int(np.isnan(prices).sum())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('first',type=int)
    p.add_argument('stop',type=int)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    BASE.mkdir(parents=True,exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for job in as_completed([pool.submit(run,i) for i in range(args.first,args.stop)]):
            print(job.result(),flush=True)
