"""Lagged volatility regimes, EM estimation and conditional errors. OpenAI Codex assisted."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import duckdb
import pandas as pd
import numpy as np
from scipy.special import logsumexp, xlogy
from spxv2.hedge_ledger import tail

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT/'extensions/inputs/20b'
OUT = ROOT/'extensions/evidence/20b'
SEED = 20262002
NAMES = ['scalar','guarded','mlp']
FEATURES = ['log_vix','log_rv']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lagged():
    ledger=json.loads((IN/'sources.json').read_text())
    for name,row in ledger.items():
        if digest(IN/name)!=row['extract']:
            raise ValueError('Changed daily input')
    cal=pd.read_csv(ROOT/'evidence/01/calendar.csv').query("status!='off_calendar'").set_index('day')
    if not cal.index.is_unique or not cal.index.is_monotonic_increasing:
        raise ValueError('Calendar drift')
    close=pd.read_csv(IN/'SPX_History.csv',index_col='DATE').SPX
    vix=pd.read_csv(IN/'vix_cboe.csv',index_col='DATE').CLOSE
    days=close.index[close.index<cal.index[0]][-22:].append(cal.index)
    if not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError('Invalid sessions')
    prior=days.to_series().shift()
    cal['obs']=prior
    cal['log_vix']=np.log(vix.reindex(days).shift())
    cal['log_rv']=np.log(np.log(close.reindex(days)).diff().shift().rolling(21).std()*np.sqrt(252))
    if not (cal.obs<cal.index).all():
        raise ValueError('Noncausal features')
    cal['complete']=np.isfinite(cal[FEATURES]).all(axis=1)
    return cal.rename_axis('date').reset_index()


def posterior(x,w,mu,cov):
    sign,logs=np.linalg.slogdet(cov)
    if np.any(sign<=0) or np.linalg.eigvalsh(cov).min()<=0 or not (w>0).all():
        raise ValueError('Degenerate component')
    z=x[:,None,:]-mu
    logp=np.log(w)-.5*(2*np.log(2*np.pi)+logs+np.einsum('nki,kij,nkj->nk',z,np.linalg.inv(cov),z))
    norm=logsumexp(logp,axis=1)
    return np.exp(logp-norm[:,None]),norm.sum()


def fit(x,k,kind,seed):
    rand=np.random.default_rng(seed)
    mu=x[rand.choice(len(x),k,replace=False)]
    cov=np.tile(np.eye(2),(k,1,1))
    w=np.ones(k)/k
    last=-np.inf
    for it in range(1,1001):
        resp,ll=posterior(x,w,mu,cov)
        if abs(ll-last)<1.e-6*len(x):
            break
        if it==1000:
            return None,ll,it
        last=ll
        n=resp.sum(axis=0)
        if n.min()<1.e-6:
            return None,ll,it
        w=n/len(x)
        mu=resp.T@x/n[:,None]
        z=x[:,None,:]-mu
        cov=np.einsum('nk,nki,nkj->kij',resp,z,z)/n[:,None,None]
        if kind=='diag':
            cov*=np.eye(2)
        cov+=np.eye(2)*1.e-6
    order=np.lexsort((np.arange(k),mu[:,1],mu[:,0]))
    return (w[order],mu[order],cov[order]),ll,it


def estimate(df):
    ok=df.complete
    dev=ok & df.period.eq('development')
    train=df.loc[dev,FEATURES].to_numpy()
    mean,scale=train.mean(0),train.std(0)
    x=(train-mean)/scale
    candidates=[]
    rows=[]
    for kind in ['diag','full']:
        for k in range(1,6):
            params=k-1+k*(4 if kind=='diag' else 5)
            for j in range(10):
                seed=SEED+len(rows)
                model,ll,it=fit(x,k,kind,seed)
                bic=-2*ll+params*np.log(len(x))
                rows.append(dict(k=k,covariance=kind,start=j,seed=seed,loglik=ll,parameters=params,
                                 bic=bic,iterations=it,converged=model is not None))
                if model is not None:
                    candidates.append((bic,len(rows)-1,model))
    if not candidates:
        raise ValueError('No converged mixture')
    _,i,model=min(candidates,key=lambda r:r[:2])
    best=rows[i]
    allx=(df.loc[ok,FEATURES].to_numpy()-mean)/scale
    probs,_=posterior(allx,*model)
    np.testing.assert_allclose(probs.sum(1),1,atol=1e-10,rtol=0)
    for _,idx,m in candidates:
        row=rows[idx]
        if (row['k'],row['covariance'])==(best['k'],best['covariance']):
            alt,_=posterior(allx,*m)
            row['aligned_agreement']=np.mean(probs.argmax(1)==alt.argmax(1))
    cols=[f'G{i+1}' for i in range(best['k'])]
    df.loc[ok,cols]=probs
    df.loc[ok,'entropy']=-xlogy(probs,probs).sum(1)
    df.loc[ok,'dominant']=probs.argmax(1)+1
    df['one']=1.
    df['high']=df.log_vix>np.median(train[:,0])
    df['low']=~df.high
    df['crisis']=df.date.str[:4].isin(['2020','2022'])
    df['other']=~df.crisis
    info=dict(row=i,mean=mean.tolist(),scale=scale.tolist(),components=cols,
              parameters=[v.tolist() for v in model],median=float(np.exp(np.median(train[:,0]))))
    return info,pd.DataFrame(rows)


def resamples(d,length,seed):
    """Continuous session blocks within annual runs. Short runs are counted separately."""
    rng=np.random.default_rng(seed)
    usable=d.complete & d.matched.gt(0)
    year=d.date.str[:4].to_numpy()
    batches=[]
    kept=[]
    n_short=0
    for y in np.unique(year):
        ix=np.flatnonzero(usable & (year==y))
        if not len(ix):
            continue
        parts=np.split(ix,np.flatnonzero(np.diff(ix)>1)+1)
        good=[s for s in parts if len(s)>=length]
        n_short+=sum(len(s) for s in parts if len(s)<length)
        if not good:
            continue
        n=sum(map(len,good))
        sizes=np.array(list(map(len,good)))
        seg=rng.choice(len(good),(2000,int(np.ceil(n/length))),p=sizes/n)
        heads=np.array([s[0] for s in good])[seg]+rng.integers(sizes[seg]-length+1)
        batches.append((heads[:,:,None]+np.arange(length)).reshape(2000,-1)[:,:n])
        kept.extend(np.concatenate(good))
    if not batches:
        raise ValueError('No uninterrupted runs')
    return np.array(kept),np.hstack(batches),n_short


def conditional(df,cols):
    results=[]
    intervals=[]
    for number,(phase,source) in enumerate([('validation','market15'),('test','market23')]):
        scores=pd.read_csv(ROOT/'evidence'/source/'sessions.csv')
        for panel in ['fixed','own']:
            s=scores[(scores.panel==panel)&scores['sample'].eq('compatible')]
            d=df[df.period.eq(phase)].merge(s,on='date',how='left',validate='1:1')
            if len(d)!=len(s) or d.matched.isna().any():
                raise ValueError('Panel mismatch')
            valid=(d.matched>0)&d.complete
            err=d[[m+'_abs' for m in NAMES]].to_numpy()/np.maximum(d.matched.to_numpy()[:,None],1)
            err[~valid]=0.
            dif=err[:,[2,2,1]]-err[:,[1,0,0]]
            weights=d[cols].fillna(0).to_numpy(float)
            np.testing.assert_allclose(weights[valid,:-5].sum(),valid.sum())
            for j,label in enumerate(cols):
                w=weights[:,j]*valid.to_numpy()
                mass=w.sum()
                if mass==0:
                    results.append(dict(period=phase,panel=panel,group=label,mass=0,thin=True))
                    continue
                eff=mass**2/(w@w)
                hard=int(((weights[:,j]>.5)&valid).sum())
                eligible=np.sum(weights[:,j]*d.eligible*d.complete)
                quote=w*d.matched.to_numpy()
                results.append(dict(period=phase,panel=panel,group=label,mass=mass,ess=eff,days_over_half=hard,positive_days=int((w>0).sum()),
                     thin=eff<30 or hard<30,scheduled=len(d),excluded=int((~valid).sum()),
                     matched_mass=quote.sum(),eligible_mass=eligible,coverage=quote.sum()/eligible,
                     **dict(zip(NAMES,w@err/mass)),**dict(zip([n+'_quote' for n in NAMES],quote@err/quote.sum()))))
            for length in (5,10,20):
                kept,idx,short=resamples(d,length,SEED+1000+number*100+length)
                for j,label in enumerate(cols):
                    w=weights[:,j]
                    a=w[kept]
                    support=int((a>.5).sum())
                    if support<30 or a.sum()**2/(a@a)<30:
                        continue
                    den=w[idx].sum(1)
                    if (den<=0).any():
                        continue
                    delta=a@dif[kept]/a.sum()
                    for c,key in enumerate(['mlp-guarded','mlp-scalar','guarded-scalar']):
                        b=(w*dif[:,c])[idx].sum(1)/den
                        lo,hi=np.quantile(b,[.025,.975])
                        intervals.append(dict(period=phase,panel=panel,group=label,length=length,
                            short=short,n=len(kept),contrast=key,gap=delta[c],low=lo,high=hi,
                            p=(1+(abs(b-delta[c])>=abs(delta[c])).sum())/2001))
    ci=pd.DataFrame(intervals)
    for _,g in ci.groupby(['period','panel','length']):
        p=g.p.sort_values()
        ci.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
    return pd.DataFrame(results),ci


def portfolio(df,cols):
    root=ROOT/'evidence/confirmation'
    day=json.loads((root/'params.json').read_text())['date']
    row=df[df.date.eq(day)].iloc[0]
    h=np.load(root/'hedge16.npz')['losses'][:,0,1]
    with np.load(root/'risk17.npz') as r:
        marks=(r['prices']-r['premium']*np.exp(.03*10/365))*100
    rows=[]
    for name,a,level in [('daily_net',h,.95),('static_atm',marks[:,:,1],.975),
                          ('static_ladder',marks.sum(2),.975)]:
        keep=np.isfinite(a).all(0)
        for method,loss in zip(NAMES,a[:,keep]):
            rows.append(dict(date=day,book=name,method=method,level=level,n=len(loss),mean=loss.mean(),
                             es=tail(loss,level)['es'],**{c:row[c] for c in cols}))
    return pd.DataFrame(rows)


def run(dest):
    if dest.exists():
        raise FileExistsError('Use a new output directory')
    dest.parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(dir=dest.parent))
    df=lagged()
    info,bic=estimate(df)
    (out/'model.json').write_text(json.dumps(info,indent=2))
    bic.to_csv(out/'bic.csv',index=False)
    con=duckdb.connect()
    con.register('features',df)
    con.execute("COPY features TO ? (FORMAT PARQUET)",[str(out/'regime_weights.parquet')])
    con.close()
    errs,ci=conditional(df,info['components']+['one','high','low','crisis','other'])
    for name,d in [('conditional_errors',errs),('intervals',ci),('portfolio',portfolio(df,info['components']))]:
        d.to_csv(out/(name+'.csv'),index=False)
    inputs=[Path(__file__),ROOT/'extensions/plans/20b.md',IN/'sources.json',ROOT/'evidence/01/calendar.csv',
            *[ROOT/'evidence'/p for p in ['market15/sessions.csv','market23/sessions.csv','confirmation/params.json',
                                             'confirmation/hedge16.npz','confirmation/risk17.npz']]]
    receipt=dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in inputs},files={p.name:digest(p) for p in out.iterdir()})
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    os.rename(out,dest)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    run(parser.parse_args().out.resolve())
