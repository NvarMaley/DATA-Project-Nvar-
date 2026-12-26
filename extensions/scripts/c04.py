"""Rebuild or replay C04. OpenAI Codex assisted. No reserved market inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
import itertools
import os
import sys
from tempfile import NamedTemporaryFile
import multiprocessing as mp
from c04_panels import (ROOT, DATA, AUX, ORIGINAL, HISTORY, REGISTER, ENGINES, ORDER, VARIANTS, dates, tasks,
                        signature, specification, populations, panels, aggregate, digest, sha256, json,
                        gzip, np, pd, duckdb, Path, fit, evaluate, ScalarCompiler, C)
sys.path.insert(0,str(ROOT/'scripts'))
from merge15 import runs, sample_year, holm

PLAN=ROOT/'extensions/plans/C04.md'
ID=['date','engine','variant']
MONTHS=sorted(REGISTER['months'])
SAMPLES=('primary','all_priced','converged')
G1=ROOT/'evidence/G1/release.json'
if digest(G1)!='22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415':
    raise ValueError('G1 release mismatch')
SEED=271010
DRAWS=2000


def write_table(frame,path):
    """Zstandard-compressed, immutable table without an optional pandas parquet engine."""
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        with duckdb.connect(config={'threads':1}) as db:
            db.register('data_to_write',frame)
            db.execute('copy data_to_write to ? (format parquet, compression zstd)',[tmp.name])
        os.link(tmp.name,path)


def save_new(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name,path)


def json_bytes(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,default=lambda x:x.item()).encode()


@lru_cache(1)
def setup(m):
    from spxv2 import heston_scalar
    heston_scalar.BASE.mkdir(parents=True,exist_ok=True)
    return populations(m),ScalarCompiler(),signature()


def rebuild_key(args):
    out,m,day,e,v=args
    path=out/'raw'/m/e/v/(day+'.json.gz')
    data,compiler,proof=setup(m)
    if not path.exists():
        fit0,score0,inp,hold=panels(data,day,v)
        result=fit(inp,e,compiler,v)
        result.update(date=day,engine=e,variant=v,proof=proof,inputs=specification(m),n=len(inp),
                      original_fit=len(fit0),original_score=len(score0),
                      score=evaluate(hold,result['params'],e,compiler))
        save_new(path,gzip.compress(json_bytes(result),mtime=0))
    return (day,e,v),path.read_bytes()


def rebuild(out,months,workers):
    if not 1<=workers<=os.cpu_count():
        raise ValueError('Invalid CPU allocation')
    days=dates()
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        for m in months:
            target=out/'months'/(m+'.parquet')
            if target.exists():
                raise FileExistsError(target)
            keys=tasks(days[days.month==m])
            rows=dict(pool.map(rebuild_key,[(out,m,*k) for k in keys]))
            write_table(aggregate(m,rows,portable=True),target)
            print('Audited',m,len(rows),flush=True)


def load_months(folder,months=MONTHS):
    files=[folder/'months'/(m+'.parquet') for m in months]
    if not files or len(set(months))!=len(months) or not set(months)<=set(MONTHS):
        raise ValueError('Select distinct authorised months')
    if any(f.is_symlink() or not f.is_file() for f in files):
        raise ValueError('Missing or linked monthly evidence')
    with duckdb.connect(config={'threads':1}) as db:
        data=db.read_parquet([str(p) for p in files],union_by_name=True,filename=True).df()
    if not all(Path(x).stem==d[:7].replace('-','') for d,x in zip(data.date,data.filename)):
        raise ValueError('Misfiled monthly row')
    data=data.drop(columns='filename')
    days=dates()
    return validate(data,days[days.month.isin(months)])


def validate(data,days):
    expected=tasks(days)
    actual=list(data[ID].itertuples(index=False,name=None))
    if len(expected)!=len(actual) or set(expected)!=set(actual):
        raise ValueError('Missing, repeated or unauthorised comparison')
    if not data.receipt.str.fullmatch('[a-f0-9]{64}').all() or not data.receipt.is_unique:
        raise ValueError('Invalid or reused receipt identity')
    if not (data.starts==3*data.alt_status.ne('insufficient')).all() or not data.calls.between(data.starts,100*data.starts).all():
        raise ValueError('Failed physical-call accounting')
    if not (np.isfinite(data.cpu)&data.cpu.ge(0)).all():
        raise ValueError('Bad timing')
    for prefix in ('base','alt'):
        fit=data[prefix+'_status']
        score=data[prefix+'_score']
        if (not fit.isin(['insufficient','converged','solver_limit','budget','failed']).all()
            or not score.isin(['priced','no_inputs','no_parameters','pricing_failure']).all()
            or not fit.isin(['failed','insufficient']).eq(score.eq('no_parameters')).all()
            or not data[prefix+'_priced'].gt(0).eq(score.eq('priced')).all()):
            raise ValueError('Unknown or inconsistent status')
        values=data[[prefix+'_'+k for k in ORDER]].to_numpy(float)
        if not np.array_equal(np.isfinite(values).all(axis=1),~fit.isin(['failed','insufficient'])):
            raise ValueError('Parameter availability')
    cal=days.set_index('d')
    if not (data.original_fit.eq(data.date.map(cal.retained_fit))&
            data.original_score.eq(data.date.map(cal.score_total))&
            data.n_fit.between(0,data.original_fit)&data.n_score.between(0,data.original_score)&
            data.compatible.between(0,data.n_score)&data.common.between(0,data.compatible)&
            data.terms.between(0,data.common)&data.common.le(data.wide_n)&
            data.wide_n.between(0,data[['base_priced','alt_priced']].min(axis=1))).all():
        raise ValueError('Invalid populations')
    if not data.supported.eq((data.common>=C['min_score_quotes'])&(data.terms>=C['min_score_expiries'])).all():
        raise ValueError('Incorrect score eligibility')
    for name,count in [('main','common'),('wide','wide_n')]:
        for k in ('base','changed'):
            x=data[name+'_'+k]
            if not ((np.isfinite(x)&x.ge(0)&data[count].gt(0))|(x.isna()&data[count].eq(0))).all():
                raise ValueError('Failed panel has nonmissing loss or a valid loss is missing')
    same=data.groupby(['date','variant'])[['n_fit','n_score','compatible']].nunique()
    if same.ne(1).any().any():
        raise ValueError('Engines fit different observations')
    return data.sort_values(ID).reset_index(drop=True)


@lru_cache(3)
def draw_indices(years,mask,length):
    """Resample complete trading sessions within observed runs and calendar years."""
    good=np.frombuffer(mask,dtype=bool)
    year=np.frombuffer(years,dtype=np.int16)
    segments=runs(year,good)
    rng=np.random.default_rng(SEED)
    blocks=[]
    for y in np.unique(year):
        group=[r for r in segments if year[r[0]]==y]
        if group:
            blocks.append(sample_year(group,length,DRAWS,rng).astype(np.int16))
    return np.hstack(blocks),len(segments),sum(len(r) for r in segments if len(r)<length)


def interval(x,years,length,weights=None):
    valid=np.isfinite(x)
    n=int(valid.sum())
    result=dict(block=length,days=n,descriptive=n<2*length,lo=np.nan,hi=np.nan,
                p=np.nan,quote_p=np.nan,quote_lo=np.nan,quote_hi=np.nan,
                replicates=0,segments=0,short_days=0,short_segments=0)
    if not n:
        return result
    ids,segments,short=draw_indices(np.asarray(years,np.int16).tobytes(),valid.tobytes(),length)
    result.update(segments=segments,short_days=short,
                  short_segments=sum(len(run)<length for run in runs(years,valid)))
    # A nominal block length needs at least one intact run of that length.
    if n<2*length or short==n:
        result['descriptive']=True
        return result
    if weights is None:
        weights=np.ones_like(x)
    if not (np.isfinite(weights[valid])&(weights[valid]>0)).all():
        raise ValueError('Invalid quote weighting')
    quote=np.average(x[valid],weights=weights[valid])
    estimate=x[valid].mean()
    weighted=np.empty(DRAWS)
    draws=np.empty(DRAWS)
    for start in range(0,DRAWS,100):
        index=ids[start:start+100]
        values=x[index]
        draws[start:start+100]=values.mean(axis=1)
        weighted[start:start+100]=np.average(values,weights=weights[index],axis=1)
    lo,hi=np.quantile(draws,[.025,.975])
    p=(1+int((abs(draws-estimate)>=abs(estimate)).sum()))/(DRAWS+1)
    qlo,qhi=np.quantile(weighted,[.025,.975])
    qp=(1+int((abs(weighted-quote)>=abs(quote)).sum()))/(DRAWS+1)
    result.update(lo=lo,hi=hi,p=p,replicates=DRAWS,quote_p=qp,quote_lo=qlo,quote_hi=qhi)
    return result


def tables(data,days):
    """Positive gaps indicate larger session-equal midpoint errors after the refit."""
    summary=[];tests=[]
    for period,block in days.groupby('period'):
        for engine,v in itertools.product(ENGINES,VARIANTS):
            sessions=block[block.month.ge('202207')] if v in ('am','pm') else block
            panel=data[(data.engine==engine)&(data.variant==v)].set_index('date').reindex(sessions.d)
            years=panel.index.str[:4].astype(int).to_numpy()
            good=panel.supported.eq(True)
            conv=panel.alt_status.eq('converged')&panel.base_status.eq('converged')
            for name,count,prefix,keep in [('primary','common','main',good),
                                           ('all_priced','wide_n','wide',panel.wide_n.gt(0)),
                                           ('converged','common','main',good&conv)]:
                n=panel[count].where(keep)
                base=panel[prefix+'_base']/n
                alt=panel[prefix+'_changed']/n
                diff=alt-base
                paired=diff.to_numpy(float)
                valid=np.isfinite(paired)
                adj=valid[1:]&valid[:-1]&(years[1:]==years[:-1])
                x,y=paired[:-1][adj],paired[1:][adj]
                lag=np.corrcoef(x,y)[0,1] if len(x)>1 and x.std()>0 and y.std()>0 else np.nan
                total=n.sum()
                tag=dict(period=period,engine=engine,variant=v,sample=name)
                row=dict(tag,scheduled=len(panel),fit_ready=int(panel.starts.count()),
                         attempted=int(panel.starts.gt(0).sum()),starts=int(panel.starts.sum()),
                         usable=int(panel.alt_status.isin(['converged','solver_limit','budget']).sum()),
                         insufficient=int(panel.alt_status.eq('insufficient').sum()),
                         budget=int(panel.alt_status.eq('budget').sum()),
                         failed=int(panel.alt_status.eq('failed').sum()),
                         pricing_failure=int(panel.alt_score.eq('pricing_failure').sum()),
                         days=int(keep.sum()),sides=int(n.sum()),mae_base=base.mean(),
                         mae_variant=alt.mean(),gap=diff.mean(),
                         quote_mae_base=(base*n).sum()/total if total else np.nan,
                         quote_mae_variant=(alt*n).sum()/total if total else np.nan,
                         quote_gap=(diff*n).sum()/total if total else np.nan,
                         lag1=lag,adjacent_pairs=len(x))
                for flag in ['boundary','weak','unstable']:
                    # A missing diagnostic does not imply a negative flag.
                    for arm in ('base','alt'):
                        val=panel.loc[keep,arm+'_'+flag].dropna()
                        row[arm+'_'+flag]=int(val.eq(True).sum())
                        row[arm+'_'+flag+'_known']=len(val)
                for k in ORDER:
                    row['shift_'+k]=(panel.loc[keep,'alt_'+k]-panel.loc[keep,'base_'+k]).mean()
                # Report attrition before the sample mask separately from retained sides.
                for column in ('original_score','n_score','compatible','common','calls','cpu'):
                    row[column]=float(panel[column].sum()) if column=='cpu' else int(panel[column].sum())
                for arm in ('base','alt'):
                    for state in ('priced','no_inputs','no_parameters','pricing_failure'):
                        row[arm+'_'+state+'_days']=int(panel[arm+'_score'].eq(state).sum())
                summary.append(row)
                for length in (5,10,20):
                    tests.append(dict(tag,gap=row['gap'],quote_gap=row['quote_gap'],
                                      **interval(paired,years,length,n.to_numpy(float))))
    stats=pd.DataFrame(tests)
    for _,group in stats.groupby(['period','sample','block']):
        if len(group)!=24:
            raise ValueError('Incomplete testing family')
        for prefix in ('','quote_'):
            corrected=holm(group[prefix+'p'].fillna(1.).to_numpy())
            stats.loc[group.index,prefix+'holm']=np.where(group.descriptive,np.nan,corrected)
    return pd.DataFrame(summary),stats


def yearly(data,days):
    """Year-level descriptive audit of the main common mask. Never bridge calendar gaps."""
    rows=[]
    for year,calendar in days.groupby(days.d.str[:4]):
        for engine,v in itertools.product(ENGINES,VARIANTS):
            d=calendar[calendar.month.ge('202207')] if v in ('am','pm') else calendar
            if not len(d):
                continue
            g=data[(data.engine==engine)&(data.variant==v)].set_index('date').reindex(d.d)
            g=g[g.supported.eq(True)]
            n=g.common
            rows.append(dict(year=int(year),engine=engine,variant=v,scheduled=len(d),
                          days=len(g),sides=int(n.sum()),base=(g.main_base/n).mean(),
                          variant_mae=(g.main_changed/n).mean(),gap=((g.main_changed-g.main_base)/n).mean(),
                          quote_gap=(g.main_changed-g.main_base).sum()/n.sum() if len(n) else np.nan))
    return pd.DataFrame(rows)


def proof_set(folder):
    paths=[PLAN,G1,Path(__file__).resolve(),Path(__file__).with_name('c04_panels.py').resolve(),
           ROOT/'scripts/merge15.py',ROOT/'config/acceptance.json',ROOT/'evidence/09/manifest.json',
           ROOT/'evidence/09/daily.parquet',*sorted(AUX.glob('*'))]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    return dict(files=hashes,portable=signature(),
                months={m:digest(folder/'months'/(m+'.parquet')) for m in MONTHS})


def publish(folder):
    """Only a complete 156-month collection may produce an annual release."""
    panels=load_months(folder)
    if len(panels)!=63184:
        raise ValueError('Incomplete comparison ledger')
    receipt=proof_set(folder)
    stats={}
    for name,table in zip(('summary','intervals','years'),(*tables(panels,dates()),yearly(panels,dates()))):
        path=folder/(name+'.csv')
        blob=table.to_csv(index=False).encode()
        if path.exists() and digest(path)!=sha256(blob).hexdigest():
            raise ValueError('Different published table')
        if not path.exists():
            save_new(path,blob)
        stats[path.name]=digest(path)
    if receipt!=proof_set(folder):
        raise ValueError('Inputs changed before publication')
    receipt.update(stage='C04',rows=len(panels),tables=stats,
                   source=HISTORY if folder==DATA else 'portable')
    save_new(folder/'complete.json',json_bytes(receipt))


def replay(folder=DATA):
    receipt=json.loads((folder/'complete.json').read_text())
    if (receipt['stage']!='C04' or receipt['rows']!=63184 or
        receipt['source']!=(HISTORY if folder==DATA else 'portable') or
        any(receipt[k]!=v for k,v in proof_set(folder).items())):
        raise ValueError('Release mismatch')
    panels=load_months(folder)
    summary,intervals=tables(panels,dates())
    for name,table in [('summary.csv',summary),('intervals.csv',intervals),('years.csv',yearly(panels,dates()))]:
        path=folder/name
        if digest(path)!=receipt['tables'][name]:
            raise ValueError('Published analysis changed')
        old=pd.read_csv(path,float_precision='round_trip')
        pd.testing.assert_frame_equal(table,old,check_dtype=False,rtol=1e-9,atol=1e-10)
    return panels,summary,intervals


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DATA)
    parser.add_argument('--workers',type=int,default=2)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rebuild',action='store_true')
    mode.add_argument('--merge',action='store_true')
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--inventory',action='store_true')
    parser.add_argument('--months',nargs='+',choices=MONTHS)
    args=parser.parse_args()
    out=args.out.resolve()
    if args.months and not args.rebuild:
        parser.error('Only --rebuild accepts --months')
    if args.rebuild:
        if not out.is_relative_to(ROOT/'runs') or out==ROOT/'runs':
            parser.error('Use a dedicated rebuild directory below runs/')
        chosen=args.months or MONTHS
        if len(chosen)!=len(set(chosen)):
            parser.error('Repeated month')
        rebuild(out,chosen,args.workers)
    elif args.merge:
        if out!=DATA and not out.is_relative_to(ROOT/'runs'):
            parser.error('Merge either the delivery or an independent rebuild')
        publish(out)
        print('Final C04 tables written')
    elif args.inventory:
        months=sorted(p.stem for p in (out/'months').glob('*.parquet'))
        print('Audited complete monthly tables',len(months),'of 156')
        print('Collected keys',len(load_months(out,months)) if months else 0,'of 63184')
    else:
        result=replay(out)
        print('Verified C04',list(map(len,result)))
