"""Validate 120 hedge blocks and measure paired sensitivity. OpenAI Codex assisted."""
import argparse
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import diagnostic17 as d
from gp_core import publish, digest, encode
from spxv2.hedge_ledger import ledger, coupled_paths

CONFIG = 'a0dc83b8cfc24232e828ecd2b1bda579dfc725fcbbc7f9c8deb2930b594e4177'
FILE = d.EXT/'evidence/17/controls.npz'
GROUPS = {'Refinement':[0,1,2,3,4,5],'Exposure':[0,1,6,7]}
CONTRASTS = {'Refinement':[
    ('MLP minus classical, 30',[ -1,1,0,0,0,0]),
    ('MLP minus classical, 60',[0,0,-1,1,0,0]),
    ('MLP minus classical, 120',[0,0,0,0,-1,1]),
    ('Gap change, 60 minus 30',[1,-1,-1,1,0,0]),
    ('Gap change, 120 minus 30',[1,-1,0,0,-1,1]),
    ('Gap change, 120 minus 60',[0,0,1,-1,-1,1])],
    'Exposure':[
    ('MLP minus classical',[-1,1,0,0]),
    ('Projection 1e-6 minus classical',[-1,0,1,0]),
    ('Projection 2e-6 minus classical',[-1,0,0,1]),
    ('MLP minus projection 1e-6',[0,1,-1,0]),
    ('MLP minus projection 2e-6',[0,1,0,-1]),
    ('Projection 1e-6 minus 2e-6',[0,0,1,-1])]}


def require(ok, name):
    if not ok:
        raise ValueError(name)


def verify_block(z, job, key, seed):
    require(int(z['job'])==job and int(z['seed'])==seed and str(z['source'])==key,'Wrong block')
    np.testing.assert_array_equal(z['path'],np.arange(250)+(job%40)*250)
    p,l,e,f = [z[name] for name in ('positions','losses','error','status')]
    require(p.shape==(8,250,30) and l.shape==(8,2,250) and f.shape==(5,250,30)
            and e.shape==(8,) and np.isfinite(e).all() and ((e>=0)&(e<=1e-6)).all(),'Shape or ledger discrepancy')
    require(np.isfinite(p[[0,1,3,5]]).all() and not np.isinf(p).any() and not np.isinf(l).any()
            and np.isin(f,[0,1,2]).all(),'Invalid values')
    np.testing.assert_array_equal(np.isnan(p[[0,6,7,2,4]]), f==2)
    np.testing.assert_array_equal(np.isnan(l), np.repeat(np.isnan(p).any(2)[:,None,:],2,axis=1))


def assemble():
    require(digest(d.ROOT/'config/acceptance.json')==CONFIG,'Acceptance protocol')
    key=d.fingerprint()
    spec=json.loads((d.SRC/'params.json').read_text())
    plan=spec['rule']
    with np.load(d.SRC/'hedge16.npz') as z:
        original=z['losses'][[0,2],0]
        premium=float(z['premium'])
        seeds=z['seeds']
        np.testing.assert_array_equal(z['path'],np.tile(np.arange(10000),3))
        np.testing.assert_array_equal(seeds,np.repeat(plan['hedging_seeds'],10000))
    with np.load(d.SRC/'deltas.npz') as z:
        archived=z['delta'][[0,2]]
    manifest=[]
    loss=np.empty((8,2,30000))
    diff=np.empty((30000,30))
    boundary=np.empty_like(diff,dtype=bool)
    flags=np.empty((5,30000,30),dtype=np.int8)
    discrepancy=np.zeros(8)
    K,r,q=plan['spot'],plan['rate'],plan['carry']
    for i,seed in enumerate(plan['hedging_seeds']):
        group=slice(i*10000,(i+1)*10000)
        positions=np.empty((8,10000,30))
        for j in range(40):
            job=40*i+j
            path=d.OUT/f'{job:03}.npz'
            proof=json.loads(path.with_suffix('.json').read_text())
            require(proof==dict(job=job,source=key,sha256=digest(path)),'Receipt mismatch')
            with np.load(path) as z:
                verify_block(z,job,key,seed)
                manifest.append({**proof,**{k:str(z[k]) for k in ('python','numpy','scipy','compiler')}})
                positions[:,250*j:250*(j+1)]=z['positions']
                loss[:,:,250*job:250*(job+1)]=z['losses']
                flags[:,250*job:250*(job+1)]=z['status']
        np.testing.assert_array_equal(positions[:2],archived[:,group])
        diff[group]=np.abs(positions[6]-positions[7])
        for steps,s,v in coupled_paths(K,spec['params'],r,q,seed,10000):
            spot=s[:,::steps//30]
            if steps==30:
                boundary[group]=v[:,:30]<=0
            for k in {30:[0,1,6,7],60:[2,3],120:[4,5]}[steps]:
                keep=np.isfinite(positions[k]).all(1)
                require(keep.any(),'No valid paths in stream')
                for fee in (0,1):
                    cash=ledger(spot[keep],positions[k,keep],premium,K,r,q,fee_bps=fee)
                    np.testing.assert_allclose(cash['loss'],loss[k,fee,group][keep],atol=1e-7,rtol=1e-11)
                    discrepancy[k]=max(discrepancy[k],abs(cash['discrepancy']).max())
    np.testing.assert_allclose(original,loss[:2],atol=1e-7,rtol=1e-11)
    require(np.isfinite(discrepancy).all() and (discrepancy<=1e-6).all(),'Regenerated ledger discrepancy')
    return dict(loss=loss,flags=flags,diff=diff,boundary=boundary,seeds=seeds,error=discrepancy,
                manifest=encode(manifest).decode(),source=key,config=CONFIG)


def es(x):
    # Equal losses at the boundary contribute the same value in any order.
    require(x.ndim==2 and x.shape[1]>0 and np.isfinite(x).all(),'Finite path panel required')
    n=x.shape[1]
    whole,rest=divmod(n,20)
    ix=n-whole-1
    y=np.partition(x,ix,axis=1)
    return (y[:,ix+1:].sum(1)+(rest/20)*y[:,ix])/(n/20)


def paired(loss,seeds,name,reps=2000):
    methods=GROUPS[name]
    complete=np.isfinite(loss[methods]).all((0,1))
    ids=[np.flatnonzero(complete & (seeds==s)) for s in np.unique(seeds)]
    require(len(ids)==3 and all(len(x)>0 for x in ids),'Missing stream')
    gross,net=loss[methods].transpose(1,0,2)
    table=[]
    for i,k in enumerate(methods):
        g,n=gross[i,complete],net[i,complete]
        table.append([d.LABELS[k],np.isfinite(net[i]).sum(),len(n),g.std(ddof=1),n.std(ddof=1),
                      (n-g).mean(),n.mean(),es(n[None,:])[0]])
    labels,weights=zip(*CONTRASTS[name])
    w=np.array(weights)
    point=w@es(net[:,complete])
    rng=np.random.default_rng(571017)
    draws=np.empty((reps,len(w)))
    for i in range(reps):
        sample=np.concatenate([rng.choice(b,len(b)) for b in ids])
        draws[i]=w@es(net[:,sample])
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return (pd.DataFrame(table,columns=['Policy','Available','Common','Gross SD','Net SD','Financed fees','Mean net','Net ES95']),
            pd.DataFrame(dict(Contrast=labels,Gap=point,Low=lo,High=hi)))


def bumps(flags,diff,boundary):
    valid=np.isfinite(diff)
    mixed=((flags[:3]==1).any(axis=0) & (flags[:3]==0).any(axis=0)) & valid
    within=np.arange(30)>=27
    rows=[]
    for label,mask in [('Projected zero',boundary),('Positive',~boundary)]:
        for timing,dates in [('First 27 decisions',~within),('Last three',within)]:
            hit=mask & dates
            x=diff[hit & valid]
            rows.append([label,timing,hit.sum(),len(x),mixed[hit].sum(),
                         *(np.quantile(x,[.5,.99,1]) if len(x) else [np.nan]*3)])
    return pd.DataFrame(rows,columns=['Variance','Period','Decisions','Paired','Mixed retries','Median','P99','Max'])


def check_archive(data):
    """Check the compact replay independently of the local block directory."""
    manifest=json.loads(str(data['manifest']))
    require([x['job'] for x in manifest]==list(range(120)) and
            len({x['sha256'] for x in manifest})==120 and
            all(x['source']==str(data['source']) and len(x['sha256'])==64 and
                all(c in '0123456789abcdef' for c in x['sha256']) for x in manifest),'Incomplete receipts')
    loss,flags,diff,boundary,err=[data[k] for k in ('loss','flags','diff','boundary','error')]
    require(loss.shape==(8,2,30000) and np.isfinite(loss[[0,1,3,5]]).all() and
            not np.isinf(loss).any(),'Invalid loss panel')
    require(err.shape==(8,) and np.isfinite(err).all() and ((err>=0)&(err<=1e-6)).all(),'Ledger discrepancies')
    np.testing.assert_array_equal(data['seeds'],np.repeat([371005,371006,371007],10000))
    require(flags.shape==(5,30000,30) and np.isin(flags,[0,1,2]).all() and
            not (flags[0]==2).any(),'Invalid solver states')
    require(boundary.dtype==bool and boundary.shape==diff.shape==(30000,30)
            and not np.isinf(diff).any() and not (diff<0).any(),'Bump diagnostics')
    np.testing.assert_array_equal(np.isnan(diff),(flags[:3]==2).any(0))
    for policy,row in [(2,3),(4,4),(6,1),(7,2)]:
        np.testing.assert_array_equal(np.isnan(loss[policy]),np.tile((flags[row]==2).any(1),(2,1)))


def compare(result, filename):
    """Compare a new calculation with saved evidence without assuming identical build metadata."""
    check_archive(result)
    with np.load(filename) as saved:
        check_archive(saved)
        require(set(result)==set(saved.files),'Unexpected archive')
        for k in ('source','config','seeds','boundary'):
            np.testing.assert_array_equal(result[k],saved[k])
        for k,threshold in [('loss',1e-4),('diff',1e-6)]:
            np.testing.assert_allclose(result[k],saved[k],rtol=0,atol=threshold,equal_nan=True)
        np.testing.assert_array_equal(result['flags']==2,saved['flags']==2)
        print('Changed solver flags',np.count_nonzero(result['flags']!=saved['flags']))
        for data in (result,saved):
            require(np.isfinite(data['error']).all() and (np.abs(data['error'])<=1e-6).all(),'Discrepancy')
            receipts=json.loads(str(data['manifest']))
            require([r['job'] for r in receipts]==list(range(120)) and
                    all(r['source']==str(data['source']) for r in receipts),'Incomplete provenance')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=FILE)
    parser.add_argument('--compare',type=Path)
    args=parser.parse_args()
    result=assemble()
    check_archive(result)
    if args.out.exists():
        compare(result,args.out)
    else:
        buf=io.BytesIO()
        np.savez_compressed(buf,**result)
        publish(args.out,buf.getvalue())
    print(digest(args.out))
    if args.compare:
        compare(result,args.compare)
