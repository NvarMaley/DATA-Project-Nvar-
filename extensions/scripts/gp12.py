"""12, Gaussian price and fixed-strike delta uncertainty. OpenAI Codex assisted.
Run from the checkout root with ./python.sh extensions/scripts/gp12.py --help.
"""
import argparse
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import ndtri
from gp_core import GP,ROOT,EXT,LEVELS,local,publish,encode,signature,environment,digest,compiler
sys.path.insert(0,str(ROOT/'scripts'))
from retrain import archived_frames
from spxv2.heston_scalar import adaptive
from spxv2.heston_cases import Option
from spxv2.heston_batch import legal
from spxv2.mlp_fit import reload_trial
from spxv2.mlp_design import anchor

OUT=EXT/'evidence/12'
MAT={'grid01':.1,'grid05':.5,'grid10':1.,'grid20':2.}
SIZES={'n256':256,'n512':512,'n1024':1024}
JOBS=tuple(MAT)+tuple(SIZES)
VARIANTS=('constant_m52','analytic_m52','constant_rbf','analytic_rbf')


def features(x):
    return np.column_stack((np.log(x[:,1]/x[:,0]),x[:,2:]))


def parity(x):
    dq=np.exp(-x[:,4]*x[:,2])
    return np.column_stack((x[:,0]*dq-x[:,1]*np.exp(-x[:,3]*x[:,2]),dq))


def both(x,calls):
    return np.stack((calls,calls-parity(x)),axis=1)


class Emulator:
    def __init__(self,x,p,variant):
        mode,kind=variant.split('_')
        self.analytic=mode=='analytic'
        target=(p-anchor(x)[0] if self.analytic else p)/x[:,0]
        self.model=GP(features(x),target,kind,constant=not self.analytic)

    def predict(self,x):
        vals,scales=[],[]
        for first in range(0,len(x),256):
            b=x[first:first+256]
            f=features(b)
            price,ps=self.model.predict(f)
            delta,ds=self.model.predict(f,True)
            v=np.column_stack((price*b[:,0],delta))
            if self.analytic:
                v+=np.column_stack(anchor(b))
            vals.append(v)
            scales.append(np.column_stack((ps*b[:,0],ds)))
        return both(x,np.concatenate(vals)),np.concatenate(scales)


class Small:
    """Random tanh features, fitted ridge head and exact network derivative."""
    def __init__(self,x,p):
        f=features(x)
        self.mu,self.sd=f.mean(0),f.std(0)
        self.sd[self.sd<1e-12]=1.
        rng=np.random.default_rng(121202)
        self.w=rng.normal(size=(f.shape[1],128))/np.sqrt(f.shape[1])
        self.b=rng.normal(size=128)
        h=self.hidden(x)
        y=(p-anchor(x)[0])/x[:,0]
        self.beta=np.linalg.solve(h.T@h+1e-5*np.eye(128),h.T@y)

    def hidden(self,x):
        return np.tanh(((features(x)-self.mu)/self.sd)@self.w+self.b)

    def predict(self,x):
        h=self.hidden(x)
        y=h@self.beta
        d=y-(1-h*h)@(self.beta*self.w[0]/self.sd[0])
        return both(x,np.column_stack((x[:,0]*y,d))+np.column_stack(anchor(x))),None


def fd_error(model,x):
    ids=np.unique(np.r_[np.arange(min(16,len(x))),np.linspace(0,len(x)-1,128,dtype=int),
                        x.argmin(axis=0),x.argmax(axis=0)])
    b=x[ids].copy()
    a=b.copy()
    a[:,0]*=1-1e-5
    c=b.copy()
    c[:,0]*=1+1e-5
    fd=(model.predict(c)[0][:,:,0]-model.predict(a)[0][:,:,0])/(c[:,0]-a[:,0])[:,None]
    return float(np.max(np.abs(fd-model.predict(b)[0][:,:,1])))


def grid(t,n,slo,shi,vlo,vhi):
    # Lecture 10 slides 61–62. Ranges are documented design choices.
    s,v=np.meshgrid(np.linspace(slo,shi,n),np.linspace(vlo,vhi,n))
    return np.column_stack([s.ravel(),np.full(n*n,100.),np.full(n*n,t),np.full(n*n,.002),
        np.zeros(n*n),v.ravel()**2,np.full(n*n,.1),np.full(n*n,.15),np.full(n*n,.1),np.full(n*n,-.9)])


def grids(t):
    train=grid(t,30,60,140,.10,.60)
    test=np.vstack([grid(t,40,60,140,.10,.60),grid(t,40,50,150,.05,.70)])
    from scipy.spatial import cKDTree
    dist=cKDTree(train[:,[0,5]]).query(test[:,[0,5]])[0]
    inside=((test[:,[0,5]]>=train[:,[0,5]].min(0)-1e-12)&
            (test[:,[0,5]]<=train[:,[0,5]].max(0)+1e-12)).all(1)
    region=np.where(dist<1e-10,'seen',np.where(inside,'interpolation','extrapolation'))
    return train,test,np.char.add(np.repeat(['aligned_','extended_'],1600),region)


def reference(x,engine):
    prices=np.empty((len(x),2,2))
    retries=0
    for j,b in enumerate(x):
        for i,cp in enumerate(('C','P')):
            item=Option(str(j),*b,cp)
            for tight in (False,True):
                r=adaptive(item,engine,tight=tight)
                if not r['warnings'] and legal(item,r['price'],r['delta']):
                    prices[j,i]=r['price'],r['delta']
                    break
                retries+=1
            else:
                raise ArithmeticError(f'Unresolved scalar reference at {j}/{cp}')
    if np.max(abs(prices[:,0]-prices[:,1]-parity(x)))>1e-6:
        raise ArithmeticError('Reference parity')
    return prices,retries


def select(train,n):
    groups=np.unique(train['group'])
    ids=np.random.default_rng(121201).permutation(groups)[:n]
    if len(ids)!=n:
        raise ValueError('Group budget')
    indices=[]
    for j,g in enumerate(ids):
        ok=np.flatnonzero((train['group']==g)&train['valid'].all(1))
        if not len(ok):
            raise ValueError('No valid pair in group')
        indices.append(ok[np.argmin((train['pair'][ok]%16-j)%16)])
    return np.array(indices)


def inputs(task,out):
    if task in MAT:
        engine=compiler(out)
        train,x,region=grids(MAT[task])
        labels,retries=reference(np.vstack([train,x]),engine)
        return dict(train=train,p=labels[:len(train),0,0],x=x,true=labels[len(train):],
                    region=region,group=np.arange(len(x)),pair=np.arange(len(x))),dict(
                    compiler=engine.compiler,retries=retries,reference_sides=len(labels)*2)
    frames=archived_frames()
    train,valid=frames['train'],frames['validation']
    if set(train['group']) & set(valid['group']):
        raise ValueError('Leaked group')
    ix=select(train,SIZES[task])
    q=valid['valid'].all(1)
    x=valid['X'][q]
    cells=valid['pair'][q]%16
    region=np.array([f'term{c//4}_strike{c%4}' for c in cells])
    return dict(train=train['X'][ix],p=train['price'][ix,0],train_group=train['group'][ix],
                train_pair=train['pair'][ix],group=valid['group'][q],pair=valid['pair'][q],x=x,
                true=np.stack([valid['price'][q],valid['delta'][q]],axis=-1),region=region),dict(
                excluded_pairs=int((~q).sum()),training_invalid_pairs=int((~train['valid'].all(1)).sum()))


def task_run(task,out):
    if digest(ROOT/'evidence/G1/release.json')!='22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415':
        raise ValueError('Wrong parent freeze')
    model=ROOT/'evidence/mlp/14.npz'
    if digest(model)!=json.loads((ROOT/'evidence/G1/release.json').read_text())['files']['evidence/mlp/14.npz']:
        raise ValueError('Changed model')
    start=perf_counter()
    data,meta=inputs(task,out)
    prep=perf_counter()-start
    reports={}
    for variant in VARIANTS+('small',):
        t=perf_counter()
        m=(Small(data['train'],data['p']) if variant=='small'
           else Emulator(data['train'],data['p'],variant))
        fitted=perf_counter()-t
        t=perf_counter()
        pred,sd=m.predict(data['x'])
        elapsed=perf_counter()-t
        error=fd_error(m,data['x'])
        meta_v={} if sd is None else m.model.report()
        meta_v.update(setup_seconds=fitted,predict_seconds=elapsed,fd_max=error)
        reports[variant]=meta_v
        data[variant]=pred
        if sd is not None:
            data[variant+'_sd']=sd
        print(task,variant,'finite difference',error,flush=True)
    if task in SIZES:
        model=reload_trial(ROOT/'evidence/mlp/14.npz')
        t=perf_counter()
        data['full']=np.stack([np.column_stack(model(data['x'],side)) for side in ('C','P')],axis=1)
        reports['full']=dict(predict_seconds=perf_counter()-t)
    data['receipt']=encode(dict(task=task,proof=signature(12),inputs=meta,variants=reports,
                                prep_seconds=prep,total_seconds=perf_counter()-start,
                                environment=environment())).decode()
    verify_data(task,data)
    buf=BytesIO()
    np.savez_compressed(buf,**data)
    publish(out/(task+'.npz'),buf.getvalue())


def verify_data(task,d):
    r=json.loads(str(d['receipt']))
    n=900 if task in MAT else SIZES[task]
    m=3200 if task in MAT else 9599
    if r['proof']!=signature(12) or r['task']!=task or len(d['train'])!=n or len(d['x'])!=m:
        raise ValueError('Input provenance or budget')
    if task in SIZES and (len(np.unique(d['train_group']))!=n or len(np.unique(d['group']))!=600
                          or np.intersect1d(d['train_group'],d['group']).size):
        raise ValueError('Invalid split')
    if d['true'].shape!=(m,2,2) or not np.isfinite(d['true']).all():
        raise ValueError('Labels')
    expected=set(VARIANTS)|{'small'}|({'full'} if task in SIZES else set())
    if set(r['variants'])!=expected:
        raise ValueError('Incomplete model register')
    for name,report in r['variants'].items():
        if d[name].shape!=d['true'].shape or not np.isfinite(d[name]).all():
            raise ValueError('Incomplete prediction')
        if name!='full':
            np.testing.assert_allclose(d[name][:,0]-d[name][:,1],parity(d['x']),atol=1e-8,rtol=0)
            if not np.isfinite(report['fd_max']) or report['fd_max']>2e-4:
                raise ValueError('Derivative gate')
        if name in VARIANTS:
            sd=d[name+'_sd']
            if sd.shape!=(m,2) or not np.isfinite(sd).all() or np.any(sd<=0):
                raise ValueError('Posterior scale')
    return r


def calibration(yhat,y,sd):
    e=yhat-y
    row=dict(n=len(e),mae=np.mean(abs(e)),rmse=np.sqrt(np.mean(e**2)))
    if sd is not None:
        row['nll']=np.mean(.5*np.log(2*np.pi)+np.log(sd)+.5*(e/sd)**2)
        for level in LEVELS:
            c=str(round(100*level))
            half=ndtri((1+level)/2)*sd
            row['width'+c]=2*half.mean()
            row['coverage'+c]=np.mean(abs(e)<=half)
    return row


def grouped(d):
    groups,inverse=np.unique(d['group'],return_inverse=True)
    n=len(groups)
    counts=np.bincount(inverse)
    errors=np.stack([abs(d[name]-d['true']).mean(axis=1) for name in VARIANTS+('small','full')],axis=1)
    total=np.zeros((n,*errors.shape[1:]))
    np.add.at(total,inverse,errors)
    rng=np.random.default_rng(121203)
    draws=np.empty((2000,*errors.shape[1:]))
    for b in range(len(draws)):
        ids=rng.integers(0,n,n)
        draws[b]=total[ids].sum(0)/counts[ids].sum()
    for i,name in enumerate(VARIANTS+('small','full')):
        if name=='small':
            continue
        for j,outcome in enumerate(('price','delta')):
            gap=errors[:,i,j].mean()-errors[:,4,j].mean()
            lo,hi=np.quantile(draws[:,i,j]-draws[:,4,j],[.025,.975])
            yield dict(model=name,outcome=outcome,baseline='small',gap=gap,low=lo,high=hi,groups=n)


def tables(out):
    metrics,intervals,reports=[],[],[]
    for task in JOBS:
        with np.load(out/(task+'.npz'),allow_pickle=False) as z:
            d=dict(z)
        report=verify_data(task,d)
        if task in SIZES:
            intervals.extend(dict(task=task,**row) for row in grouped(d))
        for name,r in report['variants'].items():
            reports.append(dict(task=task,model=name,peak_mib=report['environment']['peak_rss_mib'],
                                prep_seconds=report['prep_seconds'],**r))
            for j,y in enumerate(('price','delta')):
                sd=d[name+'_sd'][:,j] if name in VARIANTS else None
                masks={'all':np.ones(len(d['x']),bool)}
                masks.update({k:d['region']==k for k in np.unique(d['region'])})
                if sd is not None:
                    for i,ix in enumerate(np.array_split(np.argsort(sd,kind='stable'),5)):
                        selected=np.zeros(len(sd),bool)
                        selected[ix]=True
                        masks[f'uncertainty_Q{i+1}']=selected
                for side,cp in enumerate(('C','P')):
                    for region,mask in masks.items():
                        res=calibration(d[name][mask,side,j],d['true'][mask,side,j],
                                        None if sd is None else sd[mask])
                        metrics.append(dict(task=task,model=name,region=region,side=cp,outcome=y,**res))
    return {key:pd.DataFrame(rows) for key,rows in zip(('metrics','intervals','diagnostics'),
                                                       (metrics,intervals,reports))}


def merge(out):
    result=tables(out)
    for name,table in result.items():
        publish(out/(name+'.csv'),table.to_csv(index=False).encode())
    files={k+'.npz':digest(out/(k+'.npz')) for k in JOBS}
    files.update({k+'.csv':digest(out/(k+'.csv')) for k in result})
    failed=int((result['diagnostics']['success']==False).sum())
    publish(out/'complete.json',encode(dict(stage=12,proof=signature(12),files=files,
                                          unresolved=0,optimiser_nonconvergence=failed)))
    return verify(out)


def verify(out,full=True):
    receipt=json.loads((out/'complete.json').read_text())
    names={k+'.npz' for k in JOBS}|{k+'.csv' for k in ('metrics','diagnostics','intervals')}
    if receipt['stage']!=12 or receipt['proof']!=signature(12) or receipt['unresolved'] or set(receipt['files'])!=names:
        raise ValueError('Invalid stage 12 receipt')
    for k,v in receipt['files'].items():
        if digest(out/k)!=v:
            raise ValueError(k)
    if full:
        for name,t in tables(out).items():
            saved=pd.read_csv(out/(name+'.csv'))
            regenerated=pd.read_csv(BytesIO(t.to_csv(index=False).encode()))
            pd.testing.assert_frame_equal(saved,regenerated,rtol=1e-9,atol=1e-10,check_dtype=False)
    return digest(out/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--task',choices=JOBS)
    m.add_argument('--merge',action='store_true')
    m.add_argument('--verify',action='store_true')
    a=p.parse_args()
    out=local(a.out)
    if a.task:
        if (out/(a.task+'.npz')).exists():
            raise FileExistsError(a.task)
        try:
            task_run(a.task,out)
        except Exception as exc:
            publish(out/(a.task+'.failed.json'),encode(dict(task=a.task,error=str(exc),type=type(exc).__name__)))
            raise
    else:
        print(merge(out) if a.merge else verify(out))
