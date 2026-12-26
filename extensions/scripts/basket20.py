"""Controlled projection experiment, ADA lecture 11. OpenAI Codex assisted."""
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'extensions/evidence/20a'
CFG = dict(seed=20262001, groups=[20000,5000,10000], spot=[100.]*10,
           weights=[.1]*10, sigma=np.linspace(.15,.33,10).tolist(),
           strike=100., maturity=1., rate=.03, rho=.3, spectra=1000, paired=2000)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def payoff(z, grad=False, cfg=CFG):
    w, vol = np.asarray(cfg['weights']), np.asarray(cfg['sigma'])
    if len(w)!=10 or not np.isclose(w.sum(),1.) or min(w)<0:
        raise ValueError('Invalid weights')
    t,r,rho = cfg['maturity'],cfg['rate'],cfg['rho']
    corr = np.full((10,10),float(rho))
    np.fill_diagonal(corr,1.)
    L = np.linalg.cholesky(corr)
    np.testing.assert_allclose(L @ L.T,corr,atol=1e-14)
    x = np.asarray(cfg['spot'])*np.exp((r-.5*vol**2)*t + (z @ L.T)*vol*np.sqrt(t))
    edge = x @ w - cfg['strike']
    y = np.exp(-r*t)*np.maximum(edge,0.)
    if not grad:
        return y
    g = np.exp(-r*t)*(edge[:,None]>0)*((x*(w*vol*np.sqrt(t))) @ L)
    return y,g


def eig(g):
    c = g.T @ g / len(g)
    values,vectors = np.linalg.eigh(c)
    if values.min() < -1e-10:
        raise ValueError('Negative spectrum')
    np.testing.assert_allclose(np.trace(c),values.sum(),rtol=1e-12)
    return values[::-1],vectors[:,::-1]


def design(z,v):
    a = z @ v
    i,j = np.triu_indices(v.shape[1])
    return np.column_stack((np.ones(len(z)),a,a[:,i]*a[:,j]))


def fit(z,y,v):
    x = design(z,v)
    beta,_,rank,_ = np.linalg.lstsq(x,y,rcond=None)
    if rank!=x.shape[1]:
        raise ValueError('Rank-deficient regression')
    return beta


def angle(v,w):
    return float(np.degrees(subspace_angles(v,w)).max())


def build(out):
    checks = ROOT/'evidence/08/checks.csv'
    if (digest(checks)!=json.loads((checks.parent/'receipt.json').read_text())['checks.csv']
            or not pd.read_csv(checks).eq(True).all().all()):
        raise ValueError('Stage 08 controls missing or changed')
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(CFG['seed']).spawn(6)]
    train,val = [streams[i].standard_normal((n,10)) for i,n in enumerate(CFG['groups'][:2])]
    t = time.perf_counter()
    y,g = payoff(train,True)
    values,vectors = eig(g)
    elapsed = time.perf_counter()-t
    z = train[:512]
    step = 1e-5*np.eye(10)
    fd = np.stack([(payoff(z+h)-payoff(z-h))/2e-5 for h in step],axis=1)
    stable = np.all([(payoff(z+h)>0)==(payoff(z-h)>0) for h in step],axis=0)
    if stable.sum()<500 or not np.any(g[:512][stable]):
        raise ValueError('Insufficient smooth derivative checks')
    np.testing.assert_allclose(g[:512][stable],fd[stable],rtol=1e-6,atol=1e-7)
    spec,angles = [],[]
    for _ in range(CFG['spectra']):
        e,u = eig(g[streams[3].integers(len(train),size=len(train))])
        spec.append(e)
        angles.append([angle(u[:,:k],vectors[:,:k]) for k in range(1,11)])
    np.savez_compressed(out/'spectrum.npz',moment=g.T@g/len(g),values=spec,angles=angles)
    ranks = np.arange(1,11)
    lo,hi = np.quantile(spec,[.025,.975],axis=0)
    pd.DataFrame(dict(rank=ranks,eigenvalue=values,low=lo,high=hi,
                      mass=values.cumsum()/values.sum(),
                      angle95_deg=np.quantile(angles,.95,axis=0))).to_csv(out/'eigenvalues.csv',index=False)
    bases = dict(active=vectors,full=np.eye(10))
    for j in range(10):
        bases[f'random{j}'] = np.linalg.qr(streams[4].standard_normal((10,10)))[0]
    ref = payoff(val)
    fits = []
    for name,basis in bases.items():
        for k in ([10] if name=='full' else ranks):
            v = basis[:,:k]
            t = time.perf_counter()
            beta = fit(train,y,v)
            seconds = time.perf_counter()-t
            err = abs(design(val,v) @ beta-ref)
            fits.append((dict(method=name,rank=int(k),fit_s=seconds,angle_deg=angle(v,vectors[:,:k]),
                              val_mae=err.mean(),val_se=err.std(ddof=1)/np.sqrt(len(err))),v,beta))
    best = min((r for r,_,_ in fits if r['method']=='active'),key=lambda r:r['val_mae'])
    chosen = min(r['rank'] for r,_,_ in fits if r['method']=='active' and
                 r['val_mae']<=best['val_mae']+best['val_se'])
    decision = dict(rank=chosen,validation=[r for r,_,_ in fits])
    (out/'decision.json').write_text(json.dumps(decision,allow_nan=False))
    # No access to the third stream before the rank decision.
    test = streams[2].standard_normal((CFG['groups'][2],10))
    true = payoff(test)
    errors,rows,full = {},[],[]
    for row,v,beta in fits:
        t = time.perf_counter()
        pred = design(test,v) @ beta
        seconds = time.perf_counter()-t
        err = abs(pred-true)
        if row['rank']==10:
            full.append(pred)
        if row['rank']==chosen or row['method']=='full':
            errors[row['method']] = err
        rows.append(dict(**row,inference_s=seconds,price=pred.mean(),mae=err.mean(),
                         p95=np.quantile(err,.95),p99=np.quantile(err,.99),
                         tail=np.sort(err)[-250:].mean(),negative=int((pred<0).sum())))
    for v in full:
        np.testing.assert_allclose(v,full[0],atol=1e-9,rtol=0)
    pd.DataFrame(rows).to_csv(out/'projection_error.csv',index=False)
    delta = np.stack([errors['active']-errors['full'],errors['active']-
                      np.mean([errors[f'random{i}'] for i in range(10)],axis=0)],axis=1)
    if chosen==10:
        delta.fill(0.)
    boot = np.array([delta[streams[5].integers(len(test),size=len(test))].mean(0)
                     for _ in range(CFG['paired'])])
    p = (1+(abs(boot-delta.mean(0))>=abs(delta.mean(0))).sum(0))/(len(boot)+1)
    order = p.argsort()
    adj = np.empty_like(p)
    adj[order] = np.minimum(1,np.maximum.accumulate(p[order]*[2,1]))
    pd.DataFrame(dict(contrast=['active-full','active-random mean'],gap=delta.mean(0),
                      low=np.quantile(boot,.025,axis=0),high=np.quantile(boot,.975,axis=0),
                      p=p,holm=adj)).to_csv(out/'paired.csv',index=False)
    meta = dict(config=CFG,rank=chosen,price=true.mean(),mc_se=true.std(ddof=1)/100,
                spectrum_s=elapsed,fd_max=abs(fd-g[:512])[stable].max(),crossings=int((~stable).sum()),
                selection=digest(out/'decision.json'),spectrum=digest(out/'spectrum.npz'),numpy=np.__version__,
                python=platform.python_version(),vectors=vectors.tolist(),
                script=digest(Path(__file__)),plan=digest(ROOT/'extensions/plans/20a.md'),
                files={p.name:digest(p) for p in out.glob('*.csv')})
    (out/'basket_inputs.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def review(out=OUT):
    meta = json.loads((out/'basket_inputs.json').read_text())
    if (meta['selection']!=digest(out/'decision.json') or meta['spectrum']!=digest(out/'spectrum.npz')
        or meta['config']!=CFG or meta['script']!=digest(Path(__file__)) or
        meta['plan']!=digest(ROOT/'extensions/plans/20a.md') or
        meta['files']!={p.name:digest(p) for p in out.glob('*.csv')}):
        raise ValueError('Basket receipt mismatch')
    tables = [pd.read_csv(out/(f+'.csv')) for f in ('eigenvalues','projection_error','paired')]
    for t,n in zip(tables,[10,111,2]):
        if len(t)!=n or not np.isfinite(t.select_dtypes('number')).all().all():
            raise ValueError('Invalid results')
    return meta,*tables


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    dest=parser.parse_args().out.resolve()
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError('Choose an unused --out to rebuild')
    stage=Path(tempfile.mkdtemp(dir=dest.parent))
    build(stage)
    print('Selected rank',review(stage)[0]['rank'])
    os.rename(stage,dest)
