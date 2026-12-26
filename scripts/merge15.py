"""Validation comparison at matched score keys and year-stratified inference. Codex assisted."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'evidence/market15'
CFG=json.loads((ROOT/'config/acceptance.json').read_text())
METHODS=('scalar','guarded','mlp')
CONTRASTS=((2,1),(2,0),(1,0))
PANELS=('fixed','own')
SAMPLES=('compatible','all')


def stats(prediction, mid, bid, ask, eligible):
    """All three methods must price the same side of the same line."""
    if prediction.shape!=(3,len(mid)) or not (mid.shape==bid.shape==ask.shape==eligible.shape):
        raise ValueError('Misaligned score panel')
    if np.isinf(prediction).any():
        raise ValueError('Infinite prediction')
    paired=eligible & np.isfinite(prediction).all(axis=0)
    result={'eligible':int(eligible.sum()),'matched':int(paired.sum())}
    for method,prices in zip(METHODS,prediction):
        result[method+'_priced']=int((eligible & np.isfinite(prices)).sum())
        error=prices[paired]-mid[paired]
        result[method+'_abs']=abs(error).sum()
        result[method+'_sq']=error@error
        result[method+'_hits']=int(((bid[paired]<=prices[paired])&(prices[paired]<=ask[paired])).sum())
    return result


def aggregate(day,inputs,returns,reference,fit_status):
    from spxv2.market15 import validate,SHA
    from spxv2.stage import digest
    from spxv2.calibration import adequate
    with np.load(inputs,allow_pickle=False) as z:
        source=dict(z)
    with np.load(returns,allow_pickle=False) as z:
        out=dict(z)
    report=json.loads(str(out['receipt']))
    available=validate(source)
    score=source['score']
    ok=score[:,10]==1
    for key,expected in [('date',day),('source',str(source['source'])),('input_sha256',digest(inputs)),
                         ('model_sha256',SHA),('n_score',len(score)),('n_fit',len(source['fit'])),
                         ('compatible',int(ok.sum())),('available',int(available.sum()))]:
        if report[key]!=expected:
            raise ValueError(f'Bad {key} on {day}')
    if str(source['date'])!=day or report['source']!=reference.source:
        raise ValueError(f'Wrong source on {day}')
    for key,expected in [('date',day),('source',report['source']),('line',score[:,0]),
                         ('side',score[:,1]),('bid',score[:,7]),('ask',score[:,8]),
                         ('mid',score[:,9]),('compatible',ok),('available',available)]:
        np.testing.assert_array_equal(out[key],expected)
    for p,i,key in [('fixed',1,'guarded'),('own',1,'guarded'),('own',0,'scalar')]:
        np.testing.assert_array_equal(out[p][i],source[key])
    ready=adequate(int(ok.sum()),len(np.unique(score[ok,4])),'score')
    if ready!=reference.score_ready or reference.total!=ok.sum():
        raise ValueError('Score eligibility disagrees with notebook 09')
    fit=report['fit']
    trials=fit['starts']
    if len(trials) not in (0,3) or any(t['start']!=i or t['actual']>100 for i,t in enumerate(trials)):
        raise ValueError('Unexpected calibration budget')
    if fit['params'] is not None:
        winner=min((t['loss'],t['start']) for t in trials if t['loss'] is not None and t['exit']!='numerical')
        if winner!=(fit['loss'],fit['selected']):
            raise ValueError('Selected restart differs from lowest usable loss')
        np.testing.assert_array_equal(trials[fit['selected']]['params'],fit['params'])
    audit=dict(date=day,source=report['source'],score_ready=ready,n_fit=report['n_fit'],
               n_score=len(score),available=int(available.sum()),compatible=int(ok.sum()),
               input_sha256=report['input_sha256'],output_sha256=digest(returns),
               scalar_status=fit_status[0],guarded_status=fit_status[1],mlp_status=fit['status'],
               fixed_scalar_status=report['scalar_fixed'],mlp_starts=len(trials),
               mlp_calls=sum(t['actual'] for t in trials),mlp_selected=fit.get('selected'),
               mlp_loss=fit.get('loss'),mlp_unstable=fit.get('unstable'),mlp_cpu=report['cpu'],
               mlp_wall=report['wall'])
    audit.update(zip(CFG['parameter_order'],fit['params'] or [np.nan]*5))
    rows=[]
    for panel in PANELS:
        pred=out[panel]
        for prices in pred:
            if np.isfinite(prices).any() and not np.array_equal(np.isfinite(prices),available):
                raise ValueError('Partial session or price without sufficient inputs')
        for key in ('status','outside_support','violations'):
            audit[f'{panel}_{key}']=report[panel][key]
        for sample,mask in [('compatible',ok),('all',np.ones(len(ok),bool))]:
            result=stats(pred,out['mid'],out['bid'],out['ask'],mask)
            if result['matched']!=report[panel]['matched_compatible' if sample=='compatible' else 'matched']:
                raise ValueError('Unreconciled score keys')
            if sample=='compatible' and not ready and result['matched']:
                raise ValueError('Thin session requires exclusion')
            rows.append(dict(date=day,panel=panel,sample=sample,**result))
    return rows,audit


def build():
    from spxv2.market15 import MODEL,SHA
    from spxv2.stage import digest
    if digest(MODEL)!=SHA:
        raise ValueError('Wrong checkpoint')
    base=ROOT/'evidence/calibration'
    ref=pd.read_csv(base/'compatible.csv').query("engine=='guarded' and mode=='fit'").set_index('date')
    fits=pd.read_csv(base/'fits.csv').query("period=='validation'").pivot(index='date',columns='engine',values='status')
    if len(ref)!=756 or not ref.index.equals(fits.index):
        raise ValueError('Validation session inventory')
    inputs,returns=[ROOT/'runs'/p for p in ('validation15','returns15')]
    for folder in (inputs,returns):
        if sorted(p.stem for p in folder.glob('*.npz'))!=list(ref.index):
            raise ValueError(f'Incomplete or extra dates in {folder.name}')
    rows,diagnostics=[],[]
    for day,record in ref.iterrows():
        daily,detail=aggregate(day,inputs/(day+'.npz'),returns/(day+'.npz'),record,
                               [fits.loc[day,k] for k in METHODS[:2]])
        rows.extend(daily)
        diagnostics.append(detail)
    scores,details=pd.DataFrame(rows),pd.DataFrame(diagnostics)
    check(scores,details)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    for name,frame in [('sessions',scores),('receipts',details)]:
        with NamedTemporaryFile(mode='w',dir=OUTPUT,delete=False) as stream:
            frame.to_csv(stream,index=False)
            stream.flush()
            os.fsync(stream.fileno())
        Path(stream.name).replace(OUTPUT/(name+'.csv'))
    print('Verified',len(details),'validation dates and',len(scores),'daily summaries')


def check(scores,details):
    """Independently tie the paired Heston scores to the archived 09 evidence."""
    if len(details)!=756 or not details.date.is_unique or not details.date.is_monotonic_increasing:
        raise ValueError('Unexpected receipt calendar')
    if len(scores)!=4*len(details) or scores.duplicated(['date','sample','panel']).any():
        raise ValueError('Incomplete or duplicated daily summaries')
    for sample,name in zip(SAMPLES,('compatible','sessions')):
        baseline=pd.read_csv(ROOT/'evidence/calibration'/(name+'.csv')).query("mode=='fit'")
        for panel in PANELS:
            df=scores.query('panel==@panel and sample==@sample').reset_index(drop=True)
            np.testing.assert_array_equal(df.date,details.date)
            np.testing.assert_array_equal(df.eligible,details.compatible if sample=='compatible' else details.n_score)
            np.testing.assert_array_equal(df.matched,df[[m+'_priced' for m in METHODS]].min(axis=1))
            for engine in METHODS[:2]:
                if engine=='scalar' and panel=='fixed':
                    continue
                old=baseline[baseline.engine==engine].reset_index(drop=True)
                np.testing.assert_array_equal(df.date,old.date)
                np.testing.assert_array_equal(df[engine+'_priced'],old.priced)
                mask=df.matched>0
                for field,metric in [('abs','mae'),('sq','mse'),('hits','coverage')]:
                    np.testing.assert_allclose(df.loc[mask,engine+'_'+field]/df.loc[mask,'matched'],
                                               old.loc[mask,metric],atol=1e-9,rtol=1e-10)


def runs(year,valid):
    """Return disjoint consecutive trading-session indices, split at every missing row."""
    eligible=np.flatnonzero(valid)
    if not len(eligible):
        return []
    cut=(np.diff(eligible)!=1)|(np.diff(year[eligible])!=0)
    return np.split(eligible,np.flatnonzero(cut)+1)


def sample_year(segments,length,reps,rng):
    """Draw moving blocks in one year. Short runs contribute intact blocks.

    Select runs in proportion to length divided by emitted block size. Thus
    expected contribution before final trimming is proportional to run length.
    Draw a uniform valid start within a selected run. Never join gap endpoints.
    """
    sizes=np.array([len(r) for r in segments])
    width=np.minimum(sizes,length)
    if length<1 or not len(sizes) or not sizes.min():
        raise ValueError('Invalid run or block size')
    weight=sizes/width
    start=np.array([r[0] for r in segments])
    count=sizes.sum()
    result=np.empty((reps,count),dtype=int)
    filled=np.zeros(reps,dtype=int)
    offsets=np.arange(length)
    while (filled<count).any():
        active=np.flatnonzero(filled<count)
        choice=rng.choice(len(sizes),size=len(active),p=weight/weight.sum())
        begin=start[choice]+rng.integers(0,sizes[choice]-width[choice]+1)
        take=np.minimum(width[choice],count-filled[active])
        i,k=np.nonzero(offsets[None,:]<take[:,None])
        result[active[i],filled[active[i]]+k]=begin[i]+k
        filled[active]+=take
    return result


def holm(p):
    p=np.asarray(p)
    order=np.argsort(p)
    adjusted=np.empty_like(p,dtype=float)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return adjusted


def contrast(df,length,reps=2000,seed=271010):
    """Paired session-equal MAE differences and centred two-sided bootstrap tests."""
    year=df.date.str[:4].astype(int).to_numpy()
    n=df.matched.to_numpy()
    good=n>0
    loss=df[[m+'_abs' for m in METHODS]].to_numpy()/np.where(good,n,1)[:,None]
    diff=np.column_stack([loss[:,a]-loss[:,b] for a,b in CONTRASTS])
    estimate=diff[good].mean(axis=0)
    segments=runs(year,good)
    rng=np.random.default_rng(seed)
    samples=np.zeros((reps,len(CONTRASTS)))
    for y in np.unique(year):
        subset=[r for r in segments if year[r[0]]==y]
        if subset:
            idx=sample_year(subset,length,reps,rng)
            samples+=diff[idx].sum(axis=1)
    samples/=good.sum()
    lo,hi=np.quantile(samples,[.025,.975],axis=0)
    p=(1+(np.abs(samples-estimate)>=np.abs(estimate)).sum(axis=0))/(1+reps)
    adjusted=holm(p)
    lag=np.concatenate([r[:-1] for r in segments])
    short=np.zeros(len(df),bool)
    for r in segments:
        if len(r)<length:
            short[r]=True
    rows=[]
    for j,(a,b) in enumerate(CONTRASTS):
        corr=np.nan
        if len(lag)>1 and diff[lag,j].std()>0 and diff[lag+1,j].std()>0:
            corr=np.corrcoef(diff[lag,j],diff[lag+1,j])[0,1]
        rows.append(dict(pair=METHODS[a]+' − '+METHODS[b],block=length,days=int(good.sum()),
                         gap=estimate[j],lo=lo[j],hi=hi[j],p=p[j],holm=adjusted[j],lag1=corr,
                         runs=len(segments),short_runs=sum(len(r)<length for r in segments),
                         short_days=int(short.sum()),short_contribution=diff[short,j].sum()/good.sum(),
                         nominal_blocks=good.sum()/length))
    return pd.DataFrame(rows)


if __name__=='__main__':
    build()
