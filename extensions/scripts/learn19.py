"""E03 · Two exercise classifiers under a retrospective forecast. OpenAI Codex assisted."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import duckdb
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cholesky,cho_solve
from scipy.linalg.blas import dtrmm,dsyrk
from scipy.spatial.distance import cdist
from scipy.special import expit,logit,log_expit
from scipy.optimize import minimize
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import panel19 as panel

sys.path.insert(0,str(panel.ROOT/'scripts'))
from merge15 import runs,sample_year,holm

SEED=202619
BATCH=8192
PASSES=5
M=512
METHODS=('tree','gp')
POLICIES=(*METHODS,'never')
SIDES=(-1,1)
MASKS=('clear','include_ambiguous','uncensored')
YEARS={'train':(2008,2019),'freeze':(2020,2022),'evaluate':(2024,2025)}
FEATURES=('side','log_moneyness','log_spot','log_days','vol','rate','delay','events','log_lag','cum_close','forecast_ratio')
NODES,WEIGHTS=np.polynomial.hermite.hermgauss(20)
NEVER=float(np.nextafter(1.,2.))
digest=panel.digest


def encode(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,indent=2)


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def slices(n):
    for start in range(0,n,BATCH):
        yield slice(start,min(start+BATCH,n))


def features(f):
    event=f.events.to_numpy()>0
    require(((f.lag>=0)==event).all() and (f.cash[~event]==0).all(),'Invalid forecast')
    x=np.column_stack([f.side,np.log(f.k/f.spot),np.log(f.spot),np.log(f.days),f.vol,f.rate,
                       f.delay,f.events,np.log1p(np.maximum(f.lag,0)),event&(f.lag==0),f.cash/f.spot])
    require(np.isfinite(x).all() and f.side.isin(SIDES).all(),'Invalid predictor')
    return x


def kernel(x,z):
    return np.exp(cdist(x,z,'sqeuclidean')*(-.5/x.shape[1]))


def projection(x,state):
    # Kxz times inverse transpose of lower triangular inducing factor.
    a=dtrmm(1.,state['inverse'],kernel(x,state['z']).T,lower=1,overwrite_b=1).T
    r=1-np.einsum('ij,ij->i',a,a)
    require(np.min(r)>=-1e-7,'Invalid conditional variance')
    return a,np.maximum(0.,r)


def moments(a,r,m,factor):
    b=dtrmm(1.,factor,a.T,lower=1,trans_a=1).T
    return a@m,r+np.einsum('ij,ij->i',b,b)


def logistic_normal(mu,var):
    return expit(mu[:,None]+np.sqrt(2*var[:,None])*NODES)@(WEIGHTS/np.sqrt(np.pi))


def gp_fit(x,y):
    start=perf_counter()
    indices=np.random.default_rng(SEED).choice(len(x),M,replace=False)
    z=x[indices].copy()
    identity=np.eye(M)
    lower=cholesky(kernel(z,z)+1e-6*identity,lower=True)
    state=dict(z=z,indices=indices,inverse=scipy.linalg.solve_triangular(lower,identity,lower=True))
    mean=np.zeros(M)
    factor=identity
    h=np.zeros(M)
    log=[]
    for epoch in range(PASSES):
        p=np.zeros_like(identity,order='F')
        constant=0.
        variance=0.
        for j in slices(len(y)):
            a,r=projection(x[j],state)
            if epoch==0:
                h+=a.T@(y[j]-.5)
                xi=np.ones_like(r)
            else:
                mu,v=moments(a,r,mean,factor)
                xi=np.sqrt(mu**2+v)
            w=np.divide(np.tanh(.5*xi),2*xi,out=np.full_like(xi,.25),where=xi>1.e-10)
            constant+=np.sum(log_expit(xi)-xi/2+w*(xi**2-r)/2)
            variance+=r.sum()
            a*=np.sqrt(w[:,None])
            p=dsyrk(1.,a.T,beta=1.,c=p,lower=1,overwrite_c=1)
        chol=cholesky(p+identity,lower=True)
        cov=cho_solve((chol,True),identity)
        nxt=cov@h
        bound=float(constant+.5*h@nxt-np.log(np.diag(chol)).sum())
        require(np.isfinite(bound) and (not log or bound>=log[-1]['bound']-1e-5),'GP bound failed')
        log.append(dict(epoch=epoch+1,bound=bound,delta=float(np.linalg.norm(nxt-mean)),
                        residual=float(variance/len(y)),elapsed=perf_counter()-start))
        mean=nxt
        factor=cholesky(cov,lower=True)
        print('GP',len(y),log[-1],flush=True)
    state.update(mean=mean,factor=factor)
    return state,log


def gp_predict(x,state):
    a,r=projection(x,state)
    mu,var=moments(a,r,state['mean'],state['factor'])
    return logistic_normal(mu,var)


def tree_fit(x,y):
    model=HistGradientBoostingClassifier(loss='log_loss',learning_rate=.1,max_iter=200,max_depth=3,
        max_bins=255,min_samples_leaf=20,early_stopping=False,random_state=SEED).fit(x,y)
    require(model.n_iter_==200,'Incomplete boosting')
    # Standardised predictors are all finite. Export numeric partitions for safe portable replay.
    rules=np.zeros((200,15,6))
    for i,(tree,) in enumerate(model._predictors):
        nodes=tree.nodes
        require(len(nodes)<=15 and not nodes['is_categorical'].any(),'Unexpected tree')
        for k,name in enumerate(('feature_idx','num_threshold','left','right','is_leaf','value')):
            rules[i,:len(nodes),k]=nodes[name]
    state=dict(base=np.array(model._baseline_prediction.item()),rules=rules)
    control=x[:BATCH]
    np.testing.assert_allclose(tree_predict(control,state),model.predict_proba(control)[:,1],atol=1e-12,rtol=0.)
    return state


def tree_predict(x,state):
    # Enumerate eight paths per tree as a depth-three oblivious binary index.
    out=np.full(len(x),float(state['base']))
    for tree in state['rules']:
        def split(j):
            f,t,l,r,leaf,val=tree[j]
            if leaf:return float(val)
            return np.where(x[:,int(f)]<=t,split(int(l)),split(int(r)))
        out+=split(0)
    return expit(out)


def logits(p):
    return logit(np.clip(p,1e-10,1-1e-10))


def calibrate(prob,side,y):
    require(set(np.unique(y))=={0,1},'OOF labels lack a class')
    x=np.column_stack([np.ones(len(y)),logits(prob),side])
    def loss(beta):
        eta=x@beta
        penalty=beta.copy()
        penalty[0]=0.
        return np.logaddexp(0.,(1-2*y)*eta).sum()+.5*beta@penalty,x.T@(expit(eta)-y)+penalty
    result=minimize(loss,[0.,1.,0.],jac=True,method='L-BFGS-B',options=dict(ftol=1e-13,maxiter=300))
    require(result.success and np.isfinite(result.x).all(),'Failed OOF calibration')
    return result.x,dict(iterations=int(result.nit),loss=float(result.fun),gradient=float(np.linalg.norm(result.jac)))


def corrected(p,side,beta):
    return expit(beta[0]+beta[1]*logits(p)+beta[2]*side)


def threshold(p,gap):
    require(len(p)>0 and np.isfinite(gap).all() and ((p>=0)&(p<=1)).all(),'Invalid threshold sample')
    idx=np.argsort(-p,kind='stable')
    score=p[idx]
    ends=np.r_[score[1:]!=score[:-1],True]
    # Changing continue to exercise decreases regret by exactly the signed dollar gap.
    savings=np.r_[0.,np.cumsum(gap[idx],dtype=np.longdouble)[ends]]
    best=np.argmax(savings)
    return float(np.r_[NEVER,score[ends]][best])


def provenance():
    return dict(panel=panel.proof(),classifier=digest(__file__),plan=digest(panel.ROOT/'extensions/plans/19-classification.md'),
        resampling=digest(panel.ROOT/'scripts/merge15.py'),features=list(FEATURES),
        versions=dict(numpy=np.__version__,pandas=pd.__version__,duckdb=duckdb.__version__,
                      scipy=scipy.__version__,sklearn=sklearn.__version__))


def inventory(source,stage):
    first,last=YEARS[stage]
    proof=panel.proof()
    jobs={}
    for month in panel.MONTHS:
        if first<=int(month[:4])<=last:
            path=source/month
            meta=json.loads((path/'receipt.json').read_text())
            require(meta['month']==month and meta['proof']==proof and digest(path/'labels.parquet')==meta['sha'],
                    'Invalid panel '+month)
            require(sum(meta['labels'].values())==meta['counts']['accepted'],'Count mismatch')
            jobs[month]=digest(path/'receipt.json')
    require(len(jobs)==12*(last-first+1),'Missing months')
    return jobs


def frames(source,inventory,first,last):
    with duckdb.connect(config={'threads':1,'memory_limit':'500MB'}) as con:
        for month in inventory:
            if first<=int(month[:4])<=last:
                folder=source/month
                require(digest(folder/'receipt.json')==inventory[month],'Changed source receipt')
                info=json.loads((folder/'receipt.json').read_text())
                require(digest(folder/'labels.parquet')==info['sha'],'Changed monthly labels')
                f=con.execute('SELECT * FROM read_parquet(?) ORDER BY date,contract_id',
                    [str(folder/'labels.parquet')]).df()
                require(f.date.str.startswith(month).all() and month[:4]!='2023' and
                        not f.duplicated(['date','contract_id']).any() and
                        {str(k):int(v) for k,v in f.decision.value_counts().items()}==info['labels'],
                        'Wrong month or decision counts')
                require(f.decision.isin([-2,-1,0,1]).all() and
                        np.isfinite(f.loc[f.decision!=-2,'margin']).all(),'Invalid labels')
                yield month,f


def clear(f,last):
    mask=f.decision.ge(0)
    if last!=2019:
        mask&=f.expiration.str[:4].astype(int).le(last)
    return f.loc[mask]


def fit(source,jobs,last):
    n=sum(json.loads((source/m/'receipt.json').read_text())['counts']['accepted'] for m in jobs if int(m[:4])<=last)
    x=np.empty((n,len(FEATURES)),float)
    y=np.empty(n,np.int8)
    pos=0
    start=perf_counter()
    for _,f in frames(source,jobs,2008,last):
        g=clear(f,last)
        x[pos:pos+len(g)]=features(g)
        y[pos:pos+len(g)]=g.decision
        pos+=len(g)
    x=x[:pos]
    y=y[:pos]
    require(len(np.unique(y))==2,'Single training class')
    mean=x.mean(0)
    scale=x.std(0)
    scale[scale==0.]=1.
    xmin,xmax=x.min(0),x.max(0)
    x-=mean
    x/=scale
    state=dict(center=mean,scale=scale,xmin=xmin,xmax=xmax)
    state.update(tree_fit(x,y))
    diag=dict(last=last,n=len(y),positives=int(y.sum()),tree_and_setup_s=perf_counter()-start)
    print('Booster',diag,flush=True)
    model,diag['gp']=gp_fit(x,y)
    state.update(model)
    return state,diag


def predict(f,model):
    x=(features(f)-model['center'])/model['scale']
    p=np.concatenate([gp_predict(x[j],model) for j in slices(len(f))])
    return dict(tree=tree_predict(x,model),gp=p)


def train(source,jobs,folder):
    oof=[]
    report=[]
    for last in (2015,2017,2019):
        model,info=fit(source,jobs,last)
        report.append(info)
        np.savez_compressed(folder/f'fit{last}.npz',**model)
        if last==2019:break
        for month,f in frames(source,jobs,last+1,last+2):
            g=clear(f,last+2)
            if not len(g):continue
            preds=predict(g,model)
            oof.append(pd.DataFrame(dict(date=g.date,contract_id=g.contract_id,side=g.side,y=g.decision,last=last,**preds)))
        gc.collect()
    oof=pd.concat(oof,ignore_index=True)
    require((oof.date.str[:4].astype(int)>oof['last']).all(),'In-sample predictions')
    summary=oof.groupby(['last','side']).y.agg(['size','sum']).reset_index()
    summary.to_csv(folder/'oof_counts.csv',index=False)
    params={}
    diagnostics={}
    for method in METHODS:
        coef,diag=calibrate(oof[method].to_numpy(),oof.side.to_numpy(),oof.y.to_numpy())
        params[method]=coef.tolist()
        diagnostics[method]=diag
    (folder/'models.json').write_text(encode(dict(fold=report,coefficients=params,calibration=diagnostics)))
    parquet(oof,folder/'oof.parquet')


def parquet(table,path):
    with duckdb.connect(config={'threads':1,'memory_limit':'500MB'}) as con:
        con.register('pred',table)
        con.execute('COPY pred TO ? (FORMAT PARQUET,COMPRESSION ZSTD)',[str(path)])


def mask_for(f,name):
    if name=='clear':return f.decision>=0
    if name=='include_ambiguous':return f.decision!=-2
    if name=='uncensored':return (f.decision>=0)&~f.censored
    raise ValueError('Invalid mask')


def summarise(f,thresholds):
    daily=[]
    bins=[]
    curves=[]
    for mask in MASKS:
        eligible=mask_for(f,mask)
        for side in SIDES:
            g=f.loc[eligible&(f.side==side)]
            if not len(g):continue
            gap=g.margin.to_numpy()
            y=gap>0
            weight=100*np.abs(gap)
            for method in POLICIES:
                cut=thresholds[str(side)][method] if method!='never' else NEVER
                p=g[method].to_numpy() if method!='never' else np.zeros(len(g))
                action=p>=cut
                label=dict(mask=mask,side=side,method=method)
                table=pd.DataFrame(dict(date=g.date.to_numpy(),n=1,tn=~action&~y,fp=action&~y,
                    fn=~action&y,tp=action&y,brier=(p-y)**2,
                    regret_exercise=weight*(action&~y),regret_continue=weight*(~action&y)))
                table['regret']=table.regret_exercise+table.regret_continue
                grouped=table.groupby('date',as_index=False).sum().assign(**label)
                daily.append(grouped)
                idx=np.minimum((20*p).astype(int),19)
                bins.append(pd.DataFrame(dict(bin=np.arange(20),n=np.bincount(idx,minlength=20),
                    observed=np.bincount(idx,weights=y,minlength=20),
                    predicted=np.bincount(idx,weights=p,minlength=20))).assign(**label))
                if method=='never':
                    cuts=np.array([NEVER])
                else:
                    cuts=np.unique(np.r_[np.linspace(0.,1.,1001),cut,NEVER])
                hit=np.searchsorted(cuts,p,side='right')
                def counts(q):
                    return np.cumsum(np.bincount(hit[q],minlength=len(cuts)+1)[::-1])[::-1][1:]
                tp,fp=counts(y),counts(~y)
                curves.append(pd.DataFrame(dict(cut=cuts,tp=tp,fp=fp,fn=y.sum()-tp,tn=(~y).sum()-fp)).assign(**label))
    return [pd.concat(t,ignore_index=True) for t in (daily,bins,curves)]


def paired(frame,year,length):
    # A single draw supplies both denominator conventions and all comparisons.
    n=frame.n.to_numpy(float)
    x=frame[list(POLICIES)].to_numpy(float)
    delta=np.column_stack([x[:,0]-x[:,2],x[:,1]-x[:,2],x[:,1]-x[:,0]])
    good=(n>0)&np.isfinite(delta).all(1)
    matched=int(good.sum())
    pieces=runs(year,good)
    pairs=np.concatenate([r[:-1] for r in pieces]) if pieces else np.array([],dtype=int)
    draws=2000
    stats=np.full((draws,2,3),np.nan)
    ok=matched>=2*length and any(len(r)>=length for r in pieces)
    if ok:
        rng=np.random.default_rng(SEED)
        num=np.zeros_like(stats)
        den=np.zeros(draws)
        for y in np.unique(year):
            seg=[r for r in pieces if year[r[0]]==y]
            if not seg:continue
            ids=sample_year(seg,length,draws,rng)
            for start in range(0,draws,100):
                j=slice(start,start+100)
                signs=delta[ids[j]]
                sizes=n[ids[j]]
                num[j,0]+=(signs/sizes[:,:,None]).sum(1)
                num[j,1]+=signs.sum(1)
                den[j]+=sizes.sum(1)
        stats[:,0]=num[:,0]/matched
        stats[:,1]=num[:,1]/den[:,None]
    controls=[('tree','never'),('gp','never'),('gp','tree')]
    for i,(a,b) in enumerate(controls):
        d=delta[:,i]/n
        corr=np.nan
        if len(pairs)>1 and d[pairs].std()>0 and d[pairs+1].std()>0:
            corr=np.corrcoef(d[pairs],d[pairs+1])[0,1]
        for j,rule in enumerate(['session','quote']):
            gap=low=high=p=np.nan
            if matched:
                gap=d[good].mean() if j==0 else delta[good,i].sum()/n[good].sum()
            if ok:
                values=stats[:,j,i]
                low,high=np.quantile(values,[.025,.975])
                p=(1+(np.abs(values-gap)>=abs(gap)).sum())/(draws+1)
            yield dict(method=a,control=b,weighting=rule,block=length,scheduled=len(n),matched=matched,
                quotes=int(n[good].sum()),runs=len(pieces),short_runs=sum(len(r)<length for r in pieces),
                lag1=corr,gap=gap,lo=low,hi=high,p=p,replicates=draws if ok else 0)


def inference(daily,calendar):
    records=[]
    for mask in MASKS:
        for side in SIDES:
            data=daily.loc[(daily['mask']==mask)&(daily.side==side)]
            require(data.groupby('date').n.nunique().eq(1).all(),'Different populations')
            panel_data=data.pivot(index='date',columns='method',values='regret').reindex(index=calendar,columns=POLICIES)
            panel_data['n']=data.groupby('date').n.first()
            require(panel_data[list(POLICIES)].notna().sum(1).isin([0,3]).all(),'Missing comparison')
            years=panel_data.index.str[:4].astype(int).to_numpy()
            for period in ['all',*map(str,np.unique(years))]:
                subset=(years.astype(str)==period) if period!='all' else np.ones(len(years),bool)
                for length in (5,10,20):
                    records.extend(dict(mask=mask,side=side,period=period,**r)
                                   for r in paired(panel_data[subset],years[subset],length))
    data=pd.DataFrame(records)
    data['holm']=np.nan
    for _,group in data.groupby(['period','mask','block','weighting']):
        require(len(group)==6,'Incomplete family')
        adjusted=holm(group.p.fillna(1.).to_numpy())
        data.loc[group.index,'holm']=np.where(group.p.notna(),adjusted,np.nan)
    return data


def save_reports(folder,daily,bins,curves,calendar):
    keys=['mask','side','method']
    reliability=bins.groupby(keys+['bin'],as_index=False).sum()
    reliability['frequency']=reliability.observed/reliability.n
    reliability['mean_probability']=reliability.predicted/reliability.n
    pr=curves.groupby(keys+['cut'],as_index=False).sum()
    pr['precision']=pr.tp/(pr.tp+pr.fp)
    pr['recall']=pr.tp/(pr.tp+pr.fn)
    table=daily.drop(columns='date').groupby(keys,as_index=False).sum()
    table['brier_mean']=table.brier/table.n
    table['regret_mean']=table.regret/table.n
    table['prevalence']=(table.tp+table.fn)/table.n
    table['both_classes']=table.prevalence.between(0.,1.,inclusive='neither')
    table['precision']=table.tp/(table.tp+table.fp)
    table['recall']=table.tp/(table.tp+table.fn)
    require(table.n.eq(table[['tp','tn','fp','fn']].sum(1)).all(),'Confusion mismatch')
    for name,frame in dict(daily=daily,reliability=reliability,pr=pr,summary=table,
                          contrasts=inference(daily,calendar)).items():
        frame.to_csv(folder/(name+'.csv'),index=False)


def score(source,jobs,root,folder,stage):
    first,last=YEARS[stage]
    with np.load(root/'train/fit2019.npz',allow_pickle=False) as archive:model=dict(archive)
    params=json.loads((root/'train/models.json').read_text())['coefficients']
    thresholds=None if stage=='freeze' else json.loads((root/'freeze/thresholds.json').read_text())
    predictions=folder/'predictions'
    predictions.mkdir()
    coverage=[]
    for month,f in frames(source,jobs,first,last):
        keep=['date','contract_id','side','margin','decision','tolerance','censored','lower_boundary_used','zero_hit']
        result=f[keep].copy()
        raw=predict(f,model)
        x=features(f)
        result['outside']=((x<model['xmin'])|(x>model['xmax'])).any(1)
        for name,p in raw.items():
            result[name+'_raw']=p
            result[name]=corrected(p,result.side,np.asarray(params[name]))
            for values in (p,result[name]):
                require(np.isfinite(values).all() and ((values>=0)&(values<=1)).all(),'Invalid predictions')
        counts=result.assign(n=1).groupby(['date','side','decision'],as_index=False)[
            ['n','censored','outside','lower_boundary_used','zero_hit']].sum()
        coverage.append(counts)
        parquet(result,predictions/(month+'.parquet'))
        print('Predicted',month,len(f),flush=True)
    pd.concat(coverage,ignore_index=True).to_csv(folder/'coverage.csv',index=False)
    daily=[];bins=[];curves=[]
    with duckdb.connect(config={'threads':1,'memory_limit':'750MB'}) as con:
        files=str(predictions/'*.parquet')
        if thresholds is None:
            thresholds={}
            for side in SIDES:
                data=con.execute('SELECT tree,gp,margin FROM read_parquet(?) WHERE decision>=0 AND side=? ORDER BY date,contract_id',
                                  [files,side]).df()
                thresholds[str(side)]={name:threshold(data[name].to_numpy(),data.margin.to_numpy()) for name in METHODS}
                del data
        (folder/'thresholds.json').write_text(encode(thresholds))
        for path in sorted(predictions.glob('*.parquet')):
            table=con.execute('SELECT date,side,margin,decision,censored,tree,gp FROM read_parquet(?)',[str(path)]).df()
            d,b,c=summarise(table,thresholds)
            daily.append(d)
            bins.append(b)
            curves.append(c)
    cal=panel.clock().index
    calendar=cal[(cal.str[:4].astype(int)>=first)&(cal.str[:4].astype(int)<=last)]
    save_reports(folder,*(pd.concat(t,ignore_index=True) for t in (daily,bins,curves)),calendar)


def register(folder):
    return {str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p!=folder/'receipt.json'}


def verify(root,stage,stamp=None):
    folder=root/stage
    f=folder/'receipt.json'
    key=digest(f)
    if stage=='freeze':
        require(stamp and key==stamp,'Supply exact external freeze digest')
    meta=json.loads(f.read_text())
    require(meta['stage']==stage and meta['proof']==provenance() and meta['files']==register(folder),'Changed stage')
    if stage!='train':
        prev='freeze' if stage=='evaluate' else 'train'
        require(meta['parent']==verify(root,prev,stamp),'Changed predecessor')
    return key


def execute(stage,source,root,stamp=None,threads=1):
    require(1<=threads<=5,'Thread allocation')
    if stage=='verify':
        key=verify(root,'evaluate',stamp)
        for phase in YEARS:
            record=json.loads((root/phase/'receipt.json').read_text())
            require(record['inputs']==inventory(source,phase),'Different panel register')
        return key
    if (root/stage).exists():raise FileExistsError(root/stage)
    previous=None
    if stage!='train':
        previous=verify(root,'train' if stage=='freeze' else 'freeze',stamp)
    proof=provenance()
    jobs=inventory(source,stage)
    root.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(dir=root,prefix='pending-'+stage+'-'))
    start=perf_counter()
    with threadpool_limits(limits=threads):
        if stage=='train':
            train(source,jobs,folder)
        else:
            score(source,jobs,root,folder,stage)
    require(provenance()==proof and inventory(source,stage)==jobs,'Data or code drift')
    meta=dict(stage=stage,files=register(folder),proof=proof,parent=previous,inputs=jobs,
              elapsed=perf_counter()-start,threads=threads,seed=SEED)
    (folder/'receipt.json').write_text(encode(meta))
    os.rename(folder,root/stage)
    return digest(root/stage/'receipt.json')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=(*YEARS,'verify'))
    cli.add_argument('--panels',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--threads',type=int,default=1)
    cli.add_argument('--freeze')
    args=cli.parse_args()
    print(execute(args.stage,args.panels,args.out,args.freeze,args.threads))
