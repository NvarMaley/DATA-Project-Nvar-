"""Portable attribution, paired uncertainty and recomputation. OpenAI Codex assisted."""
import argparse
import io
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import game21 as g
import worker21 as w
from gp_core import ROOT,EXT,digest,publish,encode,local

NAMES=list(g.PLAYERS)+[g.PLAYERS[a]+g.PLAYERS[b] for a,b in g.PAIRS]+['total','absP_minus_absH']


def verify_block(d,j,key):
    receipt=json.loads(d['meta'].item())
    if receipt['job']!=j or receipt['gate']!=key or receipt['seconds']<=0:
        raise ValueError('Unregistered worker output')
    shapes={'initial':(7,2),'hedge':(7,2,250),'mark':(7,2,250),'failure':(7,250,11,3),
            'events':(7,11),'flags':(7,11,3),'endpoints':(7,2,2,2,250)}
    if set(d)!=set(shapes)|{'meta'} or any(d[k].shape!=v for k,v in shapes.items()):
        raise ValueError('Incomplete block')
    failed=d['failure']
    if failed.dtype!=np.bool_ or failed[:,:,0].any() or not np.isfinite(d['initial']).all():
        raise ValueError('Incorrect mask')
    if (d['events']<0).any() or (d['events'][:,0]>3).any() or (d['events'][:,1:]>750).any():
        raise ValueError('Incorrect retry accounting')
    for name,mask in [('mark',failed[:,:,10]),('hedge',failed[:,:,:10].any(2))]:
        flags=np.stack((mask[:,:,1],mask.any(-1)),axis=1)
        np.testing.assert_array_equal(flags,np.isnan(d[name]))
        if np.isinf(d[name]).any():
            raise ValueError('Unbounded result')
    if (d['flags']<0).any() or (d['flags'][:,0]>3).any() or (d['flags'][:,1:]>750).any():
        raise ValueError('Invalid neural diagnostics')
    return receipt


def collect(out,folder):
    key=digest(out/'gate.json')
    grant=w.validate_gate(out,key)
    if grant['params']!=w.inputs() or grant['parent']!=digest(EXT/'evidence/13/complete.json'):
        raise ValueError('Changed upstream receipt')
    if (grant['plan'],grant['tests'])!=(digest(EXT/'plans/21.md'),digest(EXT/'tests/test_game21.py')):
        raise ValueError('Changed study design')
    files=[out/'jobs'/f'{j:03d}.npz' for j in range(120)]
    if set((out/'jobs').glob('*.npz'))!=set(files):
        raise ValueError('Incomplete or duplicate jobs')
    products=[]
    timing=[]
    with np.load(w.RISK) as a:
        external=w.book(a['premium'])
    for j,f in enumerate(files):
        with np.load(f) as z:
            d=dict(z)
        rec=verify_block(d,j,key)
        timing.append(dict(job=j,sha=digest(f),seconds=rec['seconds'],compiler=rec['compiler'],
                           compile_seconds=rec['compile_seconds'],**rec['environment']))
        if products:
            np.testing.assert_allclose(d['initial'],products[0]['initial'],atol=1e-7,rtol=0)
        for i,ref in enumerate(g.ENGINES[:2]):
            for b in (0,1):
                for dynamic in (0,1):
                    for fixed in (0,1):
                        matrix=g.game(ref,d['initial'][:,b],d['hedge'][:,b],d['mark'][:,b],
                                      external[b] if fixed else None,dynamic)
                        for mask,engine in [(0,ref),(15,'mlp')]:
                            k=g.KEYS.index((engine,engine))
                            np.testing.assert_allclose(matrix[mask],d['endpoints'][k,b,dynamic,fixed],
                                                       atol=1e-6,rtol=0,equal_nan=True)
        del d['endpoints'],d['meta']
        products.append(d)
    merged={k:np.concatenate([r[k] for r in products],axis=ax) for k,ax in
            [('hedge',2),('mark',2),('failure',1)]}
    merged['flags']=np.stack([r['flags'] for r in products])
    merged['events']=np.stack([r['events'] for r in products])
    merged['initial']=np.stack([r['initial'] for r in products])
    merged['id']=np.arange(30000)
    merged['external']=external
    blob=io.BytesIO()
    np.savez_compressed(blob,**merged)
    publish(folder/'panel.npz',blob.getvalue())
    pd.DataFrame(timing).to_csv(folder/'blocks.csv',index=False)
    return merged


def bootstrap(rows,blocks,draws,seed):
    """Re-rank all distinct loss vectors, retaining their preferred path coupling."""
    groups=[np.flatnonzero(blocks==b) for b in np.unique(blocks)]
    rng=np.random.default_rng(seed)
    out=np.empty((draws+1,len(rows)))
    out[0]=g.es(rows)
    for left in range(1,draws+1,16):
        n=min(16,draws+1-left)
        indices=np.column_stack([rng.choice(a,(n,len(a))) for a in groups])
        for k,row in enumerate(rows):
            out[left:left+n,k]=g.es(row[indices])
    return out


def inference(values,dynamic,fixed):
    phi,inter=g.explain(values)
    stats=np.column_stack((phi,inter,values[:,15]-values[:,0],abs(phi[:,0])-abs(phi[:,2])))
    point=stats[0]
    lo,hi=np.quantile(stats[1:],[.025,.975],axis=0)
    structural={i for i,flag in [(0,fixed),(2,not dynamic)] if flag}
    active=[j for j in range(4) if j not in structural]
    raw=(1+(np.abs(stats[1:,active]-point[active])>=np.abs(point[active])).sum(0))/len(values)
    ix=np.argsort(raw)
    adj=np.empty_like(raw)
    adj[ix]=np.minimum(1,np.maximum.accumulate(raw[ix]*np.arange(len(ix),0,-1)))
    for i,name in enumerate(NAMES):
        dummy=(i in structural or (4<=i<10 and any(j in structural for j in g.PAIRS[i-4])))
        if dummy:
            np.testing.assert_allclose(stats[:,i],0.,atol=1e-8)
        yield dict(effect=name,estimate=point[i],low=lo[i],high=hi[i],dummy=dummy,
                   p=raw[active.index(i)] if i in active else np.nan,
                   holm=adj[active.index(i)] if i in active else np.nan)


def analyze(panel,draws=2000):
    ids=panel['id']
    blocks=ids//250
    n=len(ids)
    np.testing.assert_array_equal(ids,np.arange(n))
    coverage=[]
    estimates=[]
    coalition=[]
    samples=[]
    diagnostics=[]
    for k,(engine,cal) in enumerate(g.KEYS):
        for d in range(11):
            f=panel['failure'][k,:,d]
            diagnostics.append(dict(engine=engine,calibration=cal,day=d,
                fallback_or_retry=panel['events'][:,k,d].sum(),requests=3*(n if d else len(np.unique(blocks))),
                invalid_states=f.sum(),invalid_path_days=f.any(1).sum(),
                **dict(zip(('outside_support','price_violations','delta_violations'),
                           panel['flags'][:,k,d].sum(0)))))
    for book,label in enumerate(w.BOOKS):
        initial=panel['initial'][blocks,:,book].T
        residual=panel['mark'][:,book]
        net=panel['hedge'][:,book]
        for dynamic in (False,True):
            identifier=dict(book=label,trading='dynamic' if dynamic else 'static')
            # P is deterministic within a block. Bootstrap its exact effect via
            # differences against the first block when cross-platform digits vary.
            outcomes={}
            for ref in g.ENGINES[:2]:
                for fixed in (False,True):
                    x=g.game(ref,initial,net,residual,panel['external'][book] if fixed else None,dynamic)
                    outcomes[(ref,fixed)]=x
            keep=np.logical_and.reduce([np.isfinite(v).all(0) for v in outcomes.values()])
            if keep.sum()<40 or set(np.unique(blocks[keep]))!=set(np.unique(blocks)):
                raise ValueError('Insufficient matched stream support')
            samples.append(pd.DataFrame(dict(**identifier,id=ids,block=blocks,matched=keep)))
            # Only merge rows whose pathwise translation holds to numerical tolerance.
            rows=[]
            lookup={}
            for tag,array in outcomes.items():
                for i,row in enumerate(array):
                    finite=row[keep]
                    candidate=(tag[0],i&14 if dynamic else i&10)
                    if candidate in lookup:
                        idx,_=lookup[candidate]
                        shift=finite[0]-rows[idx][0]
                        if np.max(abs(finite-rows[idx]-shift))>1e-10:
                            idx=len(rows)
                            rows.append(finite)
                            shift=0.
                    else:
                        idx=len(rows)
                        rows.append(finite)
                        lookup[candidate]=(idx,0.)
                        shift=0.
                    lookup[tag,i]=(idx,shift)
            res=bootstrap(np.stack(rows),blocks[keep],draws,[471021,book,int(dynamic)])
            for tag,array in outcomes.items():
                ref,fixed=tag
                key=dict(**identifier,reference=ref,premium='external' if fixed else 'model')
                vals=np.empty((draws+1,16))
                for i,row in enumerate(array):
                    index,difference=lookup[tag,i]
                    vals[:,i]=res[:,index]+difference
                    estimate=g.es(row[keep])
                    np.testing.assert_allclose(estimate,vals[0,i],atol=1e-8,rtol=0)
                    coverage.append(dict(**key,mask=i,n_available=int(np.isfinite(row).sum()),
                                         matched=int(keep.sum()),excluded=n-int(keep.sum())))
                    coalition.append(dict(**key,mask=i,es975=estimate,
                                      **dict(zip(g.PLAYERS,g.selectors(ref,i)))))
                for stat in inference(vals,dynamic,fixed):
                    estimates.append(dict(**key,matched=int(keep.sum()),draws=draws,**stat))
    return dict(availability=pd.DataFrame(coverage),effects=pd.DataFrame(estimates),
                coalitions=pd.DataFrame(coalition),paths=pd.concat(samples,ignore_index=True),
                diagnostics=pd.DataFrame(diagnostics))


def review(out=w.OUT,full=False):
    folder=out/'result'
    receipt=json.loads((folder/'complete.json').read_text())
    if receipt['gate']!=digest(out/'gate.json') or receipt['script']!=digest(Path(__file__)):
        raise ValueError('Receipt mismatch')
    grant=w.validate_gate(out,receipt['gate'])
    if grant['params']!=w.inputs() or grant['parent']!=digest(EXT/'evidence/13/complete.json'):
        raise ValueError('Upstream identity mismatch')
    if (grant['plan'],grant['tests'])!=(digest(EXT/'plans/21.md'),digest(EXT/'tests/test_game21.py')):
        raise ValueError('Reviewed design changed')
    if any(digest(folder/k)!=sha for k,sha in receipt['files'].items()):
        raise ValueError('File mismatch')
    names=['availability','effects','coalitions','paths','diagnostics']
    tables={k:pd.read_csv(folder/(k+'.csv')) for k in names}
    if [len(tables[k]) for k in names]!=[256,192,256,120000,77]:
        raise ValueError('Incomplete analysis')
    with np.load(folder/'panel.npz') as z:
        panel=dict(z)
    if full:
        for name,df in analyze(panel).items():
            pd.testing.assert_frame_equal(df,tables[name],rtol=1e-10,atol=1e-7,check_dtype=False)
    else:
        for _,group in tables['coalitions'].groupby(['book','trading','reference','premium']):
            np.testing.assert_array_equal(group['mask'],np.arange(16))
            phi,interaction=g.explain(group.es975.to_numpy())
            first=group.iloc[0]
            q=tables['effects']
            match=np.logical_and.reduce([q[k]==first[k] for k in ('book','trading','reference','premium')])
            np.testing.assert_allclose(np.r_[phi,interaction],q[match].estimate.to_numpy()[:10],atol=1e-7,rtol=0)
    return tables


def merge(out):
    final=out/'result'
    if final.exists():
        raise FileExistsError(final)
    folder=Path(tempfile.mkdtemp(dir=out))
    panel=collect(out,folder)
    for k,t in analyze(panel).items():
        t.to_csv(folder/(k+'.csv'),index=False)
    pd.DataFrame([('Y01','module selector edge checks'),('Y04','coupled selector rejected in tests'),
                  ('Y02','120 blocks and complete endpoint ledger'),
                  ('Y03','all 16 masks, 24 permutations and 2000 paired draws')],
                 columns=['id','control']).to_csv(folder/'checks.csv',index=False)
    receipt=dict(gate=digest(out/'gate.json'),script=digest(Path(__file__)),
                 files={p.name:digest(p) for p in folder.iterdir()})
    publish(folder/'complete.json',encode(receipt))
    os.rename(folder,final)
    review(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=w.OUT)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    if a.verify:
        review(local(a.out),True)
    else:
        merge(local(a.out))
