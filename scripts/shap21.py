"""Exact grouped interventional Shapley values on a finite training background.
OpenAI Codex assisted. Validation only. No model tuning.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from math import comb
import argparse
import numpy as np
from spxv2.stage import ROOT
from spxv2.synthetic_design import design
from spxv2.heston_cases import BASE,Option
from spxv2.heston_scalar import ScalarCompiler,adaptive
from spxv2.heston_batch import legal
from spxv2.market15 import model

NAMES=('Strike / spot','Maturity','Rates and carry','Initial variance','Mean reversion','Volatility and correlation')
COLS=((1,),(2,),(3,4),(5,),(6,7),(8,9))
DEST=ROOT/'runs/shap21'

@lru_cache(maxsize=1)
def sample():
    data=design()
    rng=np.random.default_rng([271010,21])
    # One cell per surface, chosen without labels. Each background surface is distinct.
    target=16*np.arange(600)+rng.integers(16,size=600)
    bg=16*rng.choice(2800,32,replace=False)+rng.integers(16,size=32)
    return data['validation']['X'][target],data['train']['X'][bg],target,bg

def explain(values):
    """Coalition axis first. Average over all orders analytically."""
    d=len(COLS)
    if len(values)!=2**d or not np.isfinite(values).all():
        raise ValueError('Incomplete coalition values')
    phi=np.zeros((d,*values.shape[1:]))
    for j in range(d):
        for k in range(2**d):
            if k & (1<<j):continue
            phi[j]+=(values[k|(1<<j)]-values[k])/(d*comb(d-1,k.bit_count()))
    np.testing.assert_allclose(phi.sum(axis=0),values[-1]-values[0],atol=1e-9,rtol=1e-10)
    return phi

@lru_cache(maxsize=1)
def compiler():
    return ScalarCompiler()

def coalition(x,bg):
    samples=np.tile(bg,(64,1,1))
    for j,cols in enumerate(COLS):
        for col in cols:
            samples[(np.arange(64)&(1<<j))>0,:,col]=x[col]
    rows,inverse=np.unique(samples.reshape(-1,10),axis=0,return_inverse=True)
    ref=np.empty((len(rows),2,2))
    retries=0
    for i,row in enumerate(rows):
        o=Option(str(i),*row,'C')
        result=adaptive(o,compiler())
        if result['warnings'] or not legal(o,result['price'],result['delta']):
            retries+=1
            result=adaptive(o,compiler(),tight=True)
        if result['warnings'] or not legal(o,result['price'],result['delta']):
            raise ArithmeticError(f'Invalid numerical reference at {row}')
        ref[i,0]=result['price'],result['delta']
    disc=np.exp(-rows[:,4]*rows[:,2])
    ref[:,1,0]=ref[:,0,0]-rows[:,0]*disc+rows[:,1]*np.exp(-rows[:,3]*rows[:,2])
    ref[:,1,1]=ref[:,0,1]-disc
    pred=np.stack([np.column_stack(model()[0](rows,side)[:2]) for side in ('C','P')],axis=1)
    errors=np.abs(pred-ref)[inverse.ravel()].reshape(64,len(bg),2,2)
    # Keep disjoint halves of the background for a sensitivity check.
    values=errors.reshape(64,2,len(bg)//2,2,2).mean(axis=2)
    explain(values)
    return values,retries

def run(j):
    if not 0<=j<120:raise ValueError(j)
    x,bg,ids,draw=sample()
    selected=slice(j*5,(j+1)*5)
    values,retries=zip(*(coalition(row,bg) for row in x[selected]))
    path=DEST/f'{j:03d}.npz'
    tmp=path.with_suffix('.pending')
    with tmp.open('xb') as f:
        np.savez_compressed(f,job=j,ids=ids[selected],background=draw,values=values,retries=retries)
    tmp.replace(path)
    return j,sum(retries)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('first',type=int)
    ap.add_argument('stop',type=int)
    ap.add_argument('--workers',type=int,default=1)
    a=ap.parse_args()
    BASE.mkdir(exist_ok=True,parents=True)
    DEST.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for task in as_completed([pool.submit(run,j) for j in range(a.first,a.stop)]):
            print(task.result(),flush=True)
