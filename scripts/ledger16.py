"""Reconcile development hedge losses with matched path identities. OpenAI Codex assisted."""
import numpy as np
from hedge16 import parameters, RATE, CARRY, SPOT
from spxv2.stage import ROOT
from spxv2.hedge_ledger import coupled_paths, ledger, tail

def build():
    folder=ROOT/'runs/development16'
    records=[]
    for i in range(120):
        with np.load(folder/f'{i:03d}.npz',allow_pickle=False) as f:
            assert f['seed']==271005+i//40 and f['start']==250*(i%40)
            records.append(dict(f))
    def combine(key,axis=0):
        return np.concatenate([r[key] for r in records],axis=axis)
    spots,variance=combine('spots'),combine('variance')
    delta=combine('delta',1)
    np.testing.assert_array_equal(~np.isfinite(delta[:2]),combine('rejected',1))
    if not np.isfinite(delta[2]).all() or not np.isfinite(delta[0,:,0]).all():
        raise ValueError('Incomplete network positions or invalid initial reference')
    premium=float(records[0]['premium'])
    np.testing.assert_allclose([r['premium'] for r in records],premium,rtol=0,atol=1e-8)
    for index in range(3):
        section=slice(index*10000,(index+1)*10000)
        _,s,v=next(coupled_paths(SPOT,parameters(),RATE,CARRY,271005+index))
        np.testing.assert_allclose(spots[section],s,rtol=1e-12,atol=1e-9)
        np.testing.assert_allclose(variance[section],v,rtol=1e-12,atol=1e-12)
    losses=np.full((3,2,2,30000),np.nan)
    errors=np.zeros((3,2,2))
    for engine,positions in enumerate(delta):
        for j,step in enumerate((1,5)):
            keep=np.isfinite(positions[:,::step]).all(axis=1)
            trade=positions[keep].copy()
            trade[:,np.arange(30)%step!=0]=0
            for k,fee in enumerate((0,1)):
                result=ledger(spots[keep],trade,premium,SPOT,RATE,CARRY,interval=step,fee_bps=fee)
                losses[engine,j,k,keep]=result['loss']
                errors[engine,j,k]=abs(result['discrepancy']).max()
    # Post hoc diagnostic only. Keep the unmodified hedge as the primary comparison.
    upper=np.exp(-CARRY*np.arange(30,0,-1)/365)
    below,above=delta[2]<0,delta[2]>upper
    bounded=ledger(spots,np.clip(delta[2],0,upper),premium,SPOT,RATE,CARRY,interval=1,fee_bps=1)
    output=ROOT/'evidence/hedge16.npz'
    with output.with_suffix('.pending').open('wb') as stream:
        np.savez_compressed(stream,losses=losses,errors=errors,premium=premium,
            bounded_loss=bounded['loss'],bounded_error=abs(bounded['discrepancy']).max(),
            below=below.sum(axis=0),above=above.sum(axis=0),
            affected_paths=(below|above).any(axis=1).sum(),
            delta_range=np.array([delta[2].min(),delta[2].max()]),
            rejected=np.argwhere(combine('rejected',1)),retry=combine('retry').sum(),
            fallback=combine('fallback').sum(),negative=(variance[:,:-1]<0).sum(),
            zero=(variance[:,:-1]<=0).sum(),seeds=np.repeat(np.arange(271005,271008),10000),
            path=np.tile(np.arange(10000),3))
    output.with_suffix('.pending').replace(output)
    net=losses[:,0,1]
    keep=np.isfinite(net).all(axis=0)
    print('Matched',keep.sum(),'maximum cash discrepancy',errors.max())
    for level in (.95,.99):
        print(level,[tail(row[keep],level)['es'] for row in net])
    print('All-path scalar and MLP',[tail(net[i],.95)['es'] for i in (0,2)])

if __name__=='__main__':
    build()
