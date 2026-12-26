"""Reconcile all three simulation grids on identical daily decision dates. Codex assisted."""
import numpy as np
from hedge16 import CARRY, RATE, SPOT, parameters
from spxv2.hedge_ledger import coupled_paths, ledger, tail
from spxv2.stage import ROOT
from spxv2.synthetic_design import SEEDS, support

GRIDS=(30,60,120)
COUNT=10000
WIDTH=250
STEPS=30


def read_block(folder, job, seed, start, premium):
    with np.load(folder/f'{job:03d}.npz',allow_pickle=False) as archive:
        row=dict(archive)
    if (row['seed'],row['start'])!=(seed,start):
        raise ValueError(f'Identity mismatch in {folder.name} block {job}')
    np.testing.assert_allclose(row['premium'],premium,rtol=0,atol=1e-8)
    for key,shape in [('spots',(WIDTH,31)),('variance',(WIDTH,31)),('delta',(3,WIDTH,30)),
                      ('rejected',(2,WIDTH,30)),('retry',(WIDTH,30)),('fallback',(WIDTH,30))]:
        if row[key].shape!=shape:
            raise ValueError(f'Unexpected {key} dimensions in block {job}')
    np.testing.assert_array_equal(~np.isfinite(row['delta'][:2]),row['rejected'])
    if not np.isfinite(row['delta'][2]).all():
        raise ValueError('Missing network positions')
    return row


def build():
    seeds=SEEDS['hedging']
    params=parameters()
    ids=np.repeat(seeds,COUNT)
    path=np.tile(np.arange(COUNT),len(seeds))
    with np.load(ROOT/'evidence/hedge16.npz',allow_pickle=False) as baseline:
        np.testing.assert_array_equal(ids,baseline['seeds'])
        np.testing.assert_array_equal(path,baseline['path'])
        premium=float(baseline['premium'])
        original=baseline['losses'][:,0,1]
    losses=np.full((3,3,len(ids)),np.nan)
    errors=np.zeros((3,3))
    flags=np.zeros((3,9),dtype=int)
    # Statistics at daily positions only, including the common time-zero state.
    outside,negative,retry,fallback,breach,breach_outside=np.zeros((6,3),dtype=int)
    rejected=[]
    for j,seed in enumerate(seeds):
        for i,(steps,s,v) in enumerate(coupled_paths(SPOT,params,RATE,CARRY,seed,COUNT)):
            if GRIDS[i]!=steps:
                raise ValueError('Unexpected simulation grid')
            name='development16' if steps==30 else f'grid{steps}'
            folder=ROOT/'runs'/name
            blocks=[read_block(folder,(j*COUNT+start)//WIDTH,seed,start,premium)
                    for start in range(0,COUNT,WIDTH)]
            spots=np.concatenate([b['spots'] for b in blocks])
            raw=np.concatenate([b['variance'] for b in blocks])
            stride=steps//STEPS
            np.testing.assert_allclose(spots,s[:,::stride],rtol=1e-12,atol=1e-9)
            np.testing.assert_allclose(raw,v[:,::stride],rtol=1e-12,atol=1e-12)
            delta=np.concatenate([b['delta'] for b in blocks],axis=1)
            retry[i]+=sum(b['retry'].sum() for b in blocks)
            fallback[i]+=sum(b['fallback'].sum() for b in blocks)
            negative[i]+=(raw[:,:-1]<0).sum()
            days=np.arange(STEPS,0,-1)
            X=np.empty((COUNT,STEPS,10))
            X[:,:,0]=spots[:,:-1]
            X[:,:,1]=SPOT
            X[:,:,2]=days/365
            X[:,:,3:5]=RATE,CARRY
            X[:,:,5]=np.maximum(raw[:,:-1],0.)
            X[:,:,6:]=params[1:]
            exceed=support(X.reshape(-1,10))
            flags[i]+=exceed.sum(axis=0)
            any_exceed=exceed.any(axis=1).reshape(COUNT,STEPS)
            outside[i]+=any_exceed.sum()
            bad=(delta[2]<0)|(delta[2]>np.exp(-CARRY*days/365))
            breach[i]+=bad.sum()
            breach_outside[i]+=(bad&any_exceed).sum()
            for engine,position in enumerate(delta):
                valid=np.isfinite(position).all(axis=1)
                rejected.extend((steps,engine,seed,row,day) for row,day in np.argwhere(~np.isfinite(position)))
                cash=ledger(spots[valid],position[valid],premium,SPOT,RATE,CARRY,interval=1,fee_bps=1)
                losses[i,engine,j*COUNT+np.flatnonzero(valid)]=cash['loss']
                errors[i,engine]=max(errors[i,engine],np.abs(cash['discrepancy']).max())
    np.testing.assert_allclose(losses[0],original,rtol=1e-12,atol=1e-8,equal_nan=True)
    target=ROOT/'evidence/grid16.npz'
    with target.with_suffix('.pending').open('wb') as output:
        np.savez_compressed(output,losses=losses,errors=errors,grids=GRIDS,seeds=ids,path=path,
            premium=premium,rejected=np.asarray(rejected,dtype=int).reshape(-1,5),negative=negative,
            retry=retry,fallback=fallback,flags=flags,outside=outside,breach=breach,
            breach_outside=breach_outside)
    target.with_suffix('.pending').replace(target)
    keep=np.isfinite(losses).all(axis=(0,1))
    print('Common sample',keep.sum(),'max discrepancy',errors.max())
    for i,grid in enumerate(GRIDS):
        matched=losses[i][:,keep]
        print(grid,flags[i],outside[i],negative[i],breach[i],breach_outside[i])
        for fn in (np.mean,lambda a:tail(a,.95)['es'],lambda a:tail(a,.99)['es']):
            values=[fn(a) for a in matched]
            print(values,'gap',values[2]-values[1])


if __name__=='__main__':
    build()
