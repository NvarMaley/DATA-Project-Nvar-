"""13 · Active calibration under fixed budgets. OpenAI Codex assisted.
Use stage 09 fit and score panels on the validation calendar only.
"""
from pathlib import Path
from time import perf_counter, process_time
from functools import lru_cache
import argparse, gzip, json, sys
import numpy as np
import pandas as pd
import duckdb
from scipy.optimize import least_squares
from scipy.special import ndtri
from gp_core import GP,LEVELS,improvement,local,encode,compiler,publish,environment,signature,ROOT,EXT,digest
import gp12
from spxv2 import calibration as cal
from spxv2 import calibration_run as ledger
from spxv2.market15 import objective_prices
from export15 import matrix

OUT=EXT/'evidence/13'
ARMS=('local','random','ei','explore')
ENGINES=('scalar','guarded','mlp')
LIMITS=(25,50,100)
LOW,HIGH=cal.BOX.T
INITIAL=(cal.STARTS-LOW)/(HIGH-LOW)
FAILURES=(ArithmeticError,ValueError,np.linalg.LinAlgError)
SEED=131301


def rng(day,stream,slot):
    return np.random.default_rng(np.random.SeedSequence([SEED,int(day.replace('-','')),stream,slot]))


def draw(day,stream,slot):
    return rng(day,stream,slot).random(5)


def propose(day,arm,slot,points,losses,theta):
    if arm=='random' or slot<=10 or len(points)<6:
        if slot<=3:
            return INITIAL[slot-1].copy(),dict(mode='initial'),theta
        stream=0 if slot<=10 else 1
        return draw(day,stream,slot),dict(mode='initial' if slot<=10 else
            ('random' if arm=='random' else 'insufficient_gp')),theta
    optimise=theta is None or slot in (31,51,71,91)
    model=GP(points,losses,fixed_inputs=True,theta=theta,optimise=optimise,maxiter=20)
    candidates=rng(day,2,slot).random((2048,5))
    explore=arm=='explore' and slot%5==0
    if explore:
        candidates[0]=draw(day,3,slot)
    mu,sd=model.predict(candidates)
    ei=improvement(min(losses),mu,sd)
    i=0 if explore else int(np.argmax(ei))
    report=dict(mode='uniform_probe' if explore else 'ei',mu=float(mu[i]),sd=float(sd[i]),
                ei=float(ei[i]),pool=len(ei),variance_floors=model.clipped,
                jitter=model.jitter,failed_jitter=model.failures)
    if optimise:
        report.update(refit=model.report())
    return candidates[i],report,model.theta


class Stop(Exception):
    pass


class Journal:
    """A cache hit is a request, a failed new surface is a charge."""
    def __init__(self,surface,origin):
        self.surface=surface
        self.start=origin
        self.cache={}
        self.rows=[]
        self.requests=[]
        self.best=None

    def append(self,row):
        row['call']=len(self.rows)+1
        if row['loss'] is not None and (self.best is None or row['loss']<self.best['loss']):
            self.best=row
        row.update(best=self.best['call'] if self.best else None,elapsed=perf_counter()-self.start)
        self.rows.append(row)

    def request(self,x,limit,info):
        if len(self.rows)>=limit:
            raise Stop()
        if len(self.requests)>=10000:
            raise RuntimeError('Cache requests without progress')
        x=np.asarray(x,dtype=float)
        if x.shape!=(5,) or not np.isfinite(x).all() or (x<0).any() or (x>1).any():
            raise RuntimeError('Point outside unit box')
        key=x.tobytes()
        if key in self.cache:
            slot,res=self.cache[key]
            self.requests.append(dict(mode=info['mode'],cached=slot,elapsed=perf_counter()-self.start))
            if res is None:
                raise ArithmeticError('Repeated unavailable point')
            return res
        row=dict(info,x=x.tolist(),loss=None,fail=None)
        t=perf_counter()
        res=None
        try:
            vals,fallback=self.surface(LOW+x*(HIGH-LOW))
            loss=float(np.linalg.norm(vals))
            if not np.isfinite(loss):
                raise ArithmeticError('Nonfinite objective')
            row.update(loss=loss,fallback=int(fallback))
            res=vals
        except FAILURES as exc:
            row['fail']=str(exc)[:140] or type(exc).__name__
        row['pricing_seconds']=perf_counter()-t
        self.append(row)
        self.cache[key]=row['call'],res
        if res is None:
            raise ArithmeticError('Invalid pricing request')
        return res


def local_search(journal,day):
    exits=[]
    for start,stop in enumerate((34,67,100)):
        x0=INITIAL[start]
        while len(journal.rows)<stop:
            begin=len(journal.rows)
            def request(x,mode):
                return journal.request(x,stop,dict(mode=mode,start=start+1))
            def jac(x):
                base=request(x,'anchor')
                cols=[]
                for j in range(5):
                    step=cal.C['jacobian_box_step']
                    if x[j]+step>1:
                        step=-step
                    trial=x.copy()
                    trial[j]+=step
                    cols.append((request(trial,'probe'+str(j))-base)/step)
                return np.column_stack(cols)
            try:
                fit=least_squares(lambda x:request(x,'objective'),x0,method='trf',bounds=(0.,1.),
                                    max_nfev=100,jac=jac,**{k:cal.C[k] for k in ('ftol','xtol','gtol')})
                state='converged' if fit.success else 'limit'
            except Stop:
                state='budget'
            except FAILURES:
                state='failed'
            exits.append(dict(start=start+1,begin=begin,stop=len(journal.rows),status=state))
            if begin==len(journal.rows):
                raise RuntimeError('Local restart made no progress')
            x0=draw(day,4,len(journal.rows)+1)
    return exits


def search(day,arm,surface):
    if arm not in ARMS:
        raise ValueError(arm)
    begin,cpu=perf_counter(),process_time()
    journal=Journal(surface,begin)
    exits=[]
    if arm=='local':
        exits=local_search(journal,day)
    else:
        points,losses,theta=[],[],None
        for slot in range(1,101):
            t=perf_counter()
            try:
                x,info,theta=propose(day,arm,slot,points,losses,theta)
            except FAILURES as exc:
                theta=None
                journal.append(dict(mode='acquisition_failure',x=None,fail=str(exc)[:160],
                                    loss=None,setup_seconds=perf_counter()-t,pricing_seconds=0.))
                continue
            info['setup_seconds']=perf_counter()-t
            if x.tobytes() in journal.cache:
                raise RuntimeError('Duplicate candidate')
            try:
                journal.request(x,100,info)
            except ArithmeticError:
                continue
            points.append(x)
            losses.append(journal.rows[-1]['loss'])
    if len(journal.rows)!=100:
        raise ValueError('Incomplete budget')
    return dict(rows=journal.rows,cache=journal.requests,exits=exits,wall=perf_counter()-begin,
                cpu=process_time()-cpu)


def predictor(frame,engine,cc):
    if engine=='mlp':
        net=objective_prices(matrix(frame))
        return lambda p:(net(p),0)
    options=cal.contracts(frame)
    return lambda p:cal.prices(options,p,engine,cc)


def surface(frame,engine,cc):
    price=predictor(frame,engine,cc)
    mid=frame.mid.to_numpy()
    scale=np.sqrt(cal.weights((frame.ask-frame.bid).to_numpy()))
    def evaluate(params):
        values,fallback=price(params)
        return (values-mid)*scale,fallback
    return evaluate


def schedule():
    with duckdb.connect(config={'threads':1}) as db:
        days=ledger.calendar(db).query("period=='validation'")
    if len(days)!=756 or days.d.min()<'2020-01-01' or days.d.max()>='2023-01-01':
        raise ValueError('Wrong calendar')
    return list(days.itertuples())


@lru_cache(2)
def monthly(month,role):
    if not '202001'<=month<='202212':
        raise PermissionError('Validation only')
    path=ledger.population(month,role)
    with duckdb.connect(config={'threads':1}) as db:
        frame=ledger.read(db,path)
    return frame,digest(path)


def read_panel(day,role):
    frame,h=monthly(day[:7].replace('-',''),role)
    return frame.loc[frame.d==pd.Timestamp(day)].copy(),h


def independent(history,fit,score,engine,cc):
    """Called after every policy has finished. Fixed scores on the common mask."""
    references=surface(fit,'scalar',cc)
    if score is not None:
        own=predictor(score,engine,cc)
        classical=predictor(score,'scalar',cc)
    for arm in ARMS:
        path=history[arm]['rows']
        audit=[]
        for limit in LIMITS:
            selected=path[limit-1]['best']
            cutoff=min(history[a]['rows'][limit-1]['elapsed'] for a in ARMS)
            available=[row for row in path[:limit] if row['elapsed']<=cutoff and row['best']]
            row=dict(limit=limit,selected=selected,time_cutoff=cutoff,fit=None,ref_fit=None,score=None,
                     ref_score=None,timed=path[available[-1]['best']-1]['loss'] if available else None,
                     errors={},seconds=0.,audits=0)
            if selected:
                start=perf_counter()
                candidate=path[selected-1]
                params=LOW+np.array(candidate['x'])*(HIGH-LOW)
                row['fit']=candidate['loss']
                evaluate={'ref_fit':lambda:np.linalg.norm(references(params)[0])}
                if score is not None:
                    def mae(fn):
                        return np.mean(abs(fn(params)[0]-score.mid.to_numpy()))
                    evaluate.update(score=lambda:mae(own),ref_score=lambda:mae(classical))
                for key,fn in evaluate.items():
                    row['audits']+=1
                    try:
                        value=float(fn())
                        if not np.isfinite(value):
                            raise ArithmeticError('Failed audit')
                        row[key]=value
                    except FAILURES as exc:
                        row['errors'][key]=str(exc)[:140]
                row['seconds']=perf_counter()-start
            audit.append(row)
        history[arm]['audit']=audit


def job(i,days,key,cc,compile_seconds):
    day=days[i//3]
    engine=ENGINES[i%3]
    start=perf_counter()
    fit,h=read_panel(day.d,'fit')
    if len(fit)!=day.retained_fit or not fit.compatible.all():
        raise ValueError('Incorrect fit panel')
    row=dict(id=i,date=day.d,engine=engine,proof=signature(13),parent=key,fit_sha=h,fit_count=len(fit),
             setup=0.,compile_seconds=compile_seconds,compiler=cc.compiler,history={})
    if cal.adequate(len(fit),fit.expiry.nunique(),'fit'):
        obj=surface(fit,engine,cc)
        row['setup']=perf_counter()-start
        shift=(i//3)%len(ARMS)
        for arm in ARMS[shift:]+ARMS[:shift]:
            row['history'][arm]=search(day.d,arm,obj)
    score,h=read_panel(day.d,'score')
    if len(score)!=day.score_total or len(score[score.compatible])!=day.score_ok:
        raise ValueError('Incorrect score panel')
    if len(np.intersect1d(fit.line,score.line)):
        raise ValueError('Pair crosses roles')
    score=score[score.compatible].copy()
    row.update(score_sha=h,score_count=len(score),source=day.source_status)
    if row['history']:
        ready=cal.adequate(len(score),score.expiry.nunique(),'score')
        independent(row['history'],fit,score if ready else None,engine,cc)
    row.update(environment=environment(),seconds=perf_counter()-start)
    return row


def parent():
    if digest(ROOT/'evidence/G1/release.json')!='22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415':
        raise ValueError('Changed G1')
    key=gp12.verify(gp12.OUT,full=False)
    if key!='a3f3256e0c3cb0d1dc23d6cd74617966552ebc74777d8ee869ae440ee51ff2d6':
        raise ValueError('Wrong stage 12 receipt')
    return key


def incumbent(record,arm='explore',budget=100):
    if arm not in ARMS or budget not in LIMITS:
        raise ValueError('Unknown policy or budget')
    if not record['history']:
        return None
    trace=record['history'][arm]['rows']
    i=trace[budget-1]['best']
    if i is None:
        return None
    if i>budget or i<1:
        raise ValueError('Noncausal selection')
    return LOW+np.array(trace[i-1]['x'])*(HIGH-LOW)


def verify_trace(arm,hist):
    seen=set()
    best=None
    previous=0.
    if len(hist['rows'])!=100 or [a['limit'] for a in hist['audit']]!=list(LIMITS):
        raise ValueError('Budget')
    for j,r in enumerate(hist['rows'],1):
        if j!=r['call'] or not previous<=r['elapsed']<=hist['wall']:
            raise ValueError('Clock')
        previous=r['elapsed']
        if r['x'] is not None:
            x=np.asarray(r['x'])
            if x.shape!=(5,) or not ((x>=0)&(x<=1)).all() or tuple(x) in seen:
                raise ValueError('Box or duplicate')
            seen.add(tuple(x))
            if arm=='local' and r['start']!=1+int(j>34)+int(j>67):
                raise ValueError('Restart allocation')
        elif r['mode']!='acquisition_failure':
            raise ValueError('Missing vector')
        if 'mu' in r:
            if not np.isfinite([r['mu'],r['sd'],r['ei']]).all() or r['sd']<=0 or r['pool']!=2048:
                raise ValueError('Invalid GP record')
            if r['mode']!=('uniform_probe' if arm=='explore' and j%5==0 else 'ei'):
                raise ValueError('Unexpected acquisition')
        if r['loss'] is not None:
            if r['fail'] or r['loss']<0 or not np.isfinite(r['loss']):
                raise ValueError('Invalid loss')
            if best is None or r['loss']<best['loss']:
                best=r
        elif not r['fail']:
            raise ValueError('Unexplained failure')
        if r['best']!=(best['call'] if best else None):
            raise ValueError('Noncausal best')
    for a in hist['audit']:
        i=hist['rows'][a['limit']-1]['best']
        if a['selected']!=i or a['fit']!=(hist['rows'][i-1]['loss'] if i else None):
            raise ValueError('Unexpected audit choice')
        if any(a[k] is not None and (not np.isfinite(a[k]) or a[k]<0) for k in ENDPOINTS):
            raise ValueError('Invalid audit')


ENDPOINTS=('fit','ref_fit','score','ref_score','timed')
PAIRS=(('explore','random'),('explore','local'),('ei','random'),('ei','local'))


def validate(record,i,days,key,proof):
    day=days[i//3]
    d=day.d
    month=d[:7].replace('-','')
    expected=dict(id=i,date=d,engine=ENGINES[i%3],proof=proof,parent=key,
                  fit_count=day.retained_fit,score_count=day.score_ok,source=day.source_status)
    for role in ('fit','score'):
        expected[role+'_sha']=ledger.PROOF['files'][f'inputs/{month}/{role}.parquet']
    if any(record[k]!=v for k,v in expected.items()):
        raise ValueError('Run identity or input mismatch')
    history=record['history']
    if bool(history)!=bool(day.fit_ready):
        raise ValueError('Fit coverage mismatch')
    if history and set(history)!=set(ARMS):
        raise ValueError('Missing strategy')
    for arm,hist in history.items():
        verify_trace(arm,hist)
        if arm!='local':
            for j,r in enumerate(hist['rows'][:10],1):
                np.testing.assert_allclose(r['x'],INITIAL[j-1] if j<=3 else draw(d,0,j),rtol=0,atol=0)
    return record


def path(out,i):
    return out/'jobs'/f'{i:04d}.json.gz'


def execute(out,ids):
    days=schedule()
    if len(ids)!=len(set(ids)) or any(i not in range(len(days)*3) for i in ids):
        raise ValueError('Invalid allocation')
    key=parent()
    proof=signature(13)
    begin=perf_counter()
    cc=compiler(out)
    seconds=perf_counter()-begin
    for i in ids:
        target=path(out,i)
        if target.exists():
            raise FileExistsError(target)
        row=job(i,days,key,cc,seconds)
        seconds=0.
        validate(row,i,days,key,proof)
        if signature(13)!=proof:
            raise ValueError('Source changed')
        publish(target,gzip.compress(encode(row),compresslevel=5,mtime=0))
        print(i,row['date'],row['engine'],digest(target),flush=True)


def paired(frame,metric,length):
    from merge15 import runs,sample_year,holm
    year=frame.index.str[:4].astype(int).to_numpy()
    obs=frame.loc[:,list(ARMS)].to_numpy(dtype=float)
    mask=np.isfinite(obs).all(axis=1)
    n=int(mask.sum())
    segments=runs(year,mask)
    pairs=np.stack([frame[a].to_numpy()-frame[b].to_numpy() for a,b in PAIRS],axis=1)
    true=pairs[mask].mean(0) if n else np.full(len(PAIRS),np.nan)
    out=np.full((4,len(PAIRS)),np.nan)
    if n>=2*length and any(len(r)>=length for r in segments):
        rng=np.random.default_rng(131302)
        stats=np.zeros((2000,len(PAIRS)))
        for y in np.unique(year):
            streaks=[r for r in segments if year[r[0]]==y]
            if streaks:
                idx=sample_year(streaks,length,len(stats),rng)
                stats+=pairs[idx].sum(axis=1)/n
        out[:2]=np.quantile(stats,[.025,.975],axis=0)
        out[2]=(1+(abs(stats-true)>=abs(true)).sum(axis=0))/2001
        out[3]=holm(out[2])
    lag=np.concatenate([r[:-1] for r in segments]) if segments else np.array([],dtype=int)
    for j,(a,b) in enumerate(PAIRS):
        corr=np.nan
        if len(lag)>1 and pairs[lag,j].std()>0 and pairs[lag+1,j].std()>0:
            corr=np.corrcoef(pairs[lag,j],pairs[lag+1,j])[0,1]
        weighted=np.nan
        if metric in ('score','ref_score') and n:
            weighted=np.average(pairs[mask,j],weights=frame.score_count.to_numpy()[mask])
        yield dict(metric=metric,arm=a,control=b,length=length,scheduled=len(frame),matched=n,
                   runs=len(segments),short=sum(len(r)<length for r in segments),lag1=corr,
                   gap=true[j],quote_gap=weighted,lo=out[0,j],hi=out[1,j],p=out[2,j],holm=out[3,j])


def aggregate(out):
    key,proof=parent(),signature(13)
    days=schedule()
    sessions,coverage,streams,predictions=[],[],[],[]
    registry={}
    expected={path(out,i) for i in range(3*len(days))}
    if set((out/'jobs').glob('*.json.gz'))!=expected:
        raise ValueError('Incomplete task collection')
    for i in range(len(expected)):
        file=path(out,i)
        registry[file.name]=digest(file)
        row=validate(json.loads(gzip.decompress(file.read_bytes())),i,days,key,proof)
        base={k:row[k] for k in ('id','date','engine','source','fit_count','score_count')}
        coverage.append(dict(**base,eligible=bool(row['history']),seconds=row['seconds'],setup=row['setup'],
                             compilation=row['compile_seconds'],cpu_architecture=row['environment']['machine']))
        for arm in ARMS:
            h=row['history'].get(arm)
            if h:
                r=h['rows']
                streams.append(dict(**base,arm=arm,wall=h['wall'],cpu=h['cpu'],calls=len(r),
                    cache=len(h['cache']),failed=sum(v['loss'] is None for v in r),
                    acquisition_seconds=sum(v.get('setup_seconds',0.) for v in r),
                    pricing_seconds=sum(v['pricing_seconds'] for v in r),
                    acquisition_failures=sum(v['x'] is None for v in r),
                    gp_refit_flags=sum(not v['refit']['success'] for v in r if 'refit' in v),
                    audits=sum(v['audits'] for v in h['audit']),
                    audit_seconds=sum(v['seconds'] for v in h['audit'])))
                for v in r:
                    if 'mu' in v:
                        pred=dict(**base,arm=arm,slot=v['call'],mode=v['mode'],loss=v['loss'],mu=v['mu'],sd=v['sd'])
                        for lev in LEVELS:
                            pred['covered'+str(round(100*lev))]=(int(abs(v['loss']-v['mu'])<=ndtri((1+lev)/2)*v['sd'])
                                                         if v['loss'] is not None else None)
                        predictions.append(pred)
            for k,limit in enumerate(LIMITS):
                params=incumbent(row,arm,limit)
                info=h['audit'][k] if h else {}
                sessions.append(dict(**base,arm=arm,budget=limit,**{v:info.get(v) for v in ENDPOINTS},
                                    **dict(zip(cal.ORDER,params if params is not None else [None]*5))))
    data=pd.DataFrame(sessions)
    rows=[]
    for (engine,limit),group in data.groupby(['engine','budget']):
        for metric in ENDPOINTS:
            block=group.pivot(index='date',columns='arm',values=metric)
            block['score_count']=group.groupby('date').score_count.first()
            for period in ('all','2020','2021','2022'):
                frame=block if period=='all' else block[block.index.str.startswith(period)]
                for length in (5,10,20):
                    rows.extend(dict(engine=engine,budget=limit,period=period,**r)
                                for r in paired(frame,metric,length))
    return dict(sessions=data,coverage=pd.DataFrame(coverage),cost=pd.DataFrame(streams),
                calibration=pd.DataFrame(predictions),contrasts=pd.DataFrame(rows)),registry


def merge(out,check=False):
    tables,registry=aggregate(out)
    files={}
    for key,t in tables.items():
        f=out/(key+'.csv')
        if check:
            pd.testing.assert_frame_equal(pd.read_csv(f),t,rtol=1e-8,atol=1e-10,check_dtype=False)
        else:
            publish(f,t.to_csv(index=False).encode())
        files[f.name]=digest(f)
    receipt=dict(stage=13,proof=signature(13),parent=parent(),tasks=registry,files=files)
    file=out/'complete.json'
    if check:
        if json.loads(file.read_text())!=receipt:
            raise ValueError('Changed receipts')
    else:
        publish(file,encode(receipt))
    return digest(file)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--ids',nargs='+',type=int)
    mode.add_argument('--merge',action='store_true')
    mode.add_argument('--verify',action='store_true')
    args=p.parse_args()
    out=local(args.out)
    if args.ids:
        execute(out,args.ids)
    else:
        print(merge(out,args.verify))
