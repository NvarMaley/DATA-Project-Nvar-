"""Aggregate notebook 09 evidence without publishing contract records. OpenAI Codex assisted."""
from pathlib import Path
import numpy as np
import pandas as pd
from .calibration import CONFIG, ORDER, BOX
from .calibration_run import BASE, ENGINES, load, digest_key, signature, digest
from .calibration_validation import report

def identification(fits,starts):
    eligible = fits.loc[fits.eligible & fits.completed]
    assert len(starts)==3*len(eligible)
    chosen = eligible.dropna(subset=['selected'])[['date','engine','period','selected','loss']]
    selection = starts.merge(chosen,on=['date','engine'],suffixes=('','_best'),validate='many_to_one')
    winner = selection[selection.start==selection.selected].copy()
    assert len(winner)==len(chosen)
    np.testing.assert_allclose(winner.loss,winner.loss_best)
    for pos,label in [(0,'largest'),(-1,'smallest')]:
        winner[label] = winner.spectrum.map(lambda values:values[pos] if values else np.nan)
    winner['has_jacobian'] = winner.spectrum.notna()
    costs = starts.groupby(['engine','date']).agg(seconds=('wall','sum'),cpu_total=('cpu','sum'),
                                                  physical=('actual','sum'))
    winner = winner.join(costs,on=['engine','date'])
    winner['year'] = winner.date.str[:4]
    other = starts[starts.exit=='converged'].groupby(['engine','date']).loss.min()
    winner = winner.join(other.rename('converged_loss'),on=['engine','date'])
    winner['convergence_gap'] = winner.converged_loss-winner.loss
    ledger = BASE/digest_key(signature())
    details = []
    for row in winner.itertuples():
        raw = load(ledger/row.engine/(row.date+'.json.gz'))
        peers = [a['params'] for a in raw['starts'] if a['loss'] is not None and a['exit']!='numerical'
                 and a['loss']-row.loss<=max(CONFIG['calibration']['comparable_start_loss_floor_index_points'],
                                          CONFIG['calibration']['comparable_start_loss_fraction']*row.loss)]
        span = np.ptp(peers,axis=0)/np.ptp(BOX,axis=1)
        np.testing.assert_allclose(span.max(),raw['span'],atol=1e-12)
        details.append(dict(span=raw['span'],unstable=raw['unstable'],competitors=len(peers),
                            **dict(zip(ORDER,span))))
    return pd.concat([winner.reset_index(drop=True),pd.DataFrame(details)],axis=1)

def summary(daily):
    records=[]
    for (engine,mode),g in daily.groupby(['engine','mode']):
        observed = g[g.source=='observed']
        count = int(g.priced.sum())
        total = int(g.total.sum())
        records.append(dict(engine=engine,mode=mode,calendar=len(g),observed=len(observed),
            priced_days=int(g.mae.count()),mae=g.mae.mean(),rmse=np.sqrt(g.mse.mean()),
            in_spread=g.coverage.mean(),quote_mae=g.absolute.sum()/count if count else np.nan,
            unpriced=total-count,all_sides=total,lower=g.hits.sum()/total if total else np.nan,
            upper=(g.hits.sum()+total-count)/total if total else np.nan))
    return pd.DataFrame(records)

def paired(daily):
    """Moving blocks within each year and uninterrupted shared-price segment."""
    rng = np.random.default_rng(CONFIG['seeds']['bootstrap'])
    settings = CONFIG['bootstrap']
    n = settings['replicates']
    out = []
    for mode,g in daily.groupby('mode'):
        grid = g.pivot(index='date',columns='engine',values='mae').sort_index()
        assert len(grid)==756
        series = grid.guarded-grid.scalar
        year = series.index.str[:4]
        breaks = series.isna() | (year!=pd.Series(year,index=series.index).shift())
        runs = [v.dropna().to_numpy() for _,v in series.groupby(breaks.cumsum()) if v.notna().any()]
        count = int(series.count())
        assert sum(map(len,runs))==count>0
        for size in settings['block_sessions']:
            totals = np.zeros(n)
            for a in runs:
                if len(a)<=size:
                    totals += a.sum()
                    continue
                blocks = np.lib.stride_tricks.sliding_window_view(a,size)
                indices = rng.integers(0,len(blocks),size=(n,(len(a)+size-1)//size))
                totals += blocks[indices].reshape(n,-1)[:,:len(a)].sum(axis=1)
            alpha = (1-settings['confidence'])/2
            lo,hi = np.quantile(totals/count,[alpha,1-alpha])
            out.append(dict(mode=mode,block=size,days=count,excluded=len(series)-count,
                runs=len(runs),short_days=sum(len(a) for a in runs if len(a)<size),
                mean=series.mean(),lower=lo,upper=hi,lag1=series.corr(series.shift()) if series.std()>0 else np.nan if series.std()>0 else np.nan,
                weights=series.groupby(year).count().div(count).round(4).to_dict()))
    return pd.DataFrame(out)

def compatible_sessions(daily,groups):
    """All scheduled sessions are retained even if a price or an input is unavailable."""
    from .calibration_run import calendar
    import duckdb
    db = duckdb.connect(config={'threads':1})
    days = calendar(db)
    db.close()
    support = days[days.period=='validation'][['d','score_ok','score_ready']].rename(columns={'d':'date'})
    columns = ['date','engine','mode']
    scored = groups[(groups.axis=='compatibility') & (groups.group.astype(str)=='True')]
    merged = daily.merge(support,on='date',validate='many_to_one')
    assert merged.score_ready.notna().all()
    valid = merged.merge(scored[columns+['priced','mae','mse','coverage']],on=columns,how='left',
                         validate='one_to_one',suffixes=('_raw',''))
    valid['total']=valid.score_ok.astype(int)
    valid['priced']=valid.priced.fillna(0).astype(int)
    assert (valid.priced<=valid.total).all()
    assert (valid.loc[valid.status=='priced','priced']==valid.loc[valid.status=='priced','total']).all()
    valid['scope']=np.where(valid.score_ready,'eligible','thin')
    valid['absolute']=(valid.mae*valid.priced).fillna(0.)
    valid['squared']=(valid.mse*valid.priced).fillna(0.)
    valid['hits']=(valid.coverage*valid.priced).fillna(0.).round().astype(int)
    primary = valid.copy()
    primary.loc[~primary.score_ready,['mae','mse','coverage']]=np.nan
    primary.loc[~primary.score_ready,['total','priced','absolute','squared','hits']]=0
    return primary,valid

def validation_tables():
    daily,groups = report()
    from .stage import ROOT
    import duckdb
    db = duckdb.connect(config={'threads':1})
    history = db.read_parquet(str(ROOT/'runs/quotes/curve_inputs.parquet')).project(
        'd, obs, lag_vix, regime').filter("d >= date '2020-01-01' and d < date '2023-01-01'").df()
    db.close()
    history['date'] = history.d.astype(str).str[:10]
    history = history[history.date.between('2020-01-01','2022-12-31')]
    assert history.date.is_unique and set(history.date)==set(daily.date)
    assert (history.obs.isna() | (history.obs<history.d)).all()
    daily = daily.merge(history[['date','regime','obs','lag_vix']],on='date',validate='many_to_one')
    for mode,block in daily.groupby('mode'):
        by_engine = block.pivot(index='date',columns='engine',values='priced')
        common = by_engine.notna().all(axis=1) & (by_engine.min(axis=1)>0)
        assert (by_engine.loc[common,'guarded']==by_engine.loc[common,'scalar']).all()
    for field in ['mae','mse','coverage']:
        assert daily.loc[daily.priced==0,field].isna().all()
    grouped = groups.groupby(['axis','group','engine','mode']).agg(
        sessions=('date','size'),quotes=('priced','sum'),mae=('mae','mean'),
        mse=('mse','mean'),coverage=('coverage','mean')).reset_index()
    grouped['rmse'] = np.sqrt(grouped.pop('mse'))
    denominator = daily.groupby(['engine','mode']).priced.sum()
    for axis,part in groups.groupby('axis'):
        pd.testing.assert_series_equal(part.groupby(['engine','mode']).priced.sum(),denominator,check_dtype=False)
    session_keys = ['date','engine','mode']
    groups = groups.merge(daily[session_keys+ORDER+['regime']],on=session_keys,validate='many_to_one')
    levels = groups.groupby(['axis','group','engine','mode'])[ORDER].median().reset_index()
    grouped = grouped.merge(levels,on=['axis','group','engine','mode'],validate='one_to_one')
    primary,compatible = compatible_sessions(daily,groups)
    totals = pd.concat([summary(primary).assign(population='eligible compatible'),
                        summary(compatible).assign(population='all compatible'),
                        summary(daily).assign(population='all selected')],ignore_index=True)
    blocks = paired(primary)
    compatible.to_csv((BASE/'validation'/digest_key(signature())/'compatible.csv'),index=False)
    daily['score_ready']=primary.score_ready.to_numpy()
    daily['primary_mae']=primary.mae.to_numpy()
    out = next((BASE/'validation'/digest_key(signature())).glob(digest(Path(__file__).with_name('calibration_validation.py'))))/'reports'
    out.mkdir(parents=True,exist_ok=True)
    for name,data in [('calendar',daily),('headline',totals),('slices',grouped),('contrasts',blocks)]:
        data.to_csv(out/(name+'.csv'),index=False)
    return daily,totals,grouped,blocks

def sensitivity_progress():
    """Count expected fits from the calendar even if a machine has not returned yet."""
    from .calibration_sensitivity import VARIANTS, proof
    from .calibration_run import calendar
    import duckdb
    db = duckdb.connect(config={'threads':1})
    days = calendar(db)
    db.close()
    area = BASE/'sensitivity'/digest_key(proof())
    planned = set(days.loc[days.fit_ready,'d'])
    rows = []
    for variant in VARIANTS:
        dates = {d for d in planned if variant not in ('am','pm') or d>='2022-07-01'}
        for engine in ENGINES:
            present = {p.name[:10] for p in (area/variant/engine).glob('????-??-??.json.gz')}
            if not present<=dates:
                raise ValueError('Results outside sensitivity calendar')
            rows.append(dict(variant=variant,engine=engine,planned=len(dates),returned=len(present),
                             remaining=len(dates-present)))
    return pd.DataFrame(rows)

def sensitivity_results(months=None):
    """Compare every alternative to the original fit on the corresponding scored sides."""
    from .calibration_sensitivity import populations, select, proof, jobs
    from .calibration_run import calendar
    import duckdb
    db = duckdb.connect(config={'threads':1})
    days = calendar(db)
    db.close()
    ledger = BASE/digest_key(signature())
    version = proof()
    root = BASE/'sensitivity'/digest_key(version)
    records = []
    for month,part in days.groupby(days.d.str.replace('-','').str[:6]):
        if months is not None and month not in months:
            continue
        todo = jobs(month)
        if not todo:
            continue
        frames,inputs = populations(month)
        for _,date,engine,variant in todo:
            file = root/variant/engine/(date+'.json.gz')
            r = load(file)
            assert (r['date'],r['engine'],r['variant'],r['proof'],r['inputs'])==(date,engine,variant,version,inputs)
            assert len(r['starts'])==3*int(r['status']!='insufficient')
            for start in r['starts']:
                assert len(start['events'])==start['requests'] and sum(ev['actual'] for ev in start['events'])==start['actual']<=100
            base = load(ledger/engine/file.name)
            assert base['inputs']=={role:inputs[role] for role in ('fit','score')}
            hold = frames['score'].get(date,frames['fit'][date].iloc[:0])
            curve = frames.get(variant,{}).get(date)
            scored = select(hold,variant,curve) if variant in ('restricted','am','pm') else hold
            assert len(hold)==r['original_score']==base['score']['all_count']
            assert len(scored)==r['score']['all_count'] and scored.index.isin(hold.index).all()
            entry = dict(date=date,period=base['period'],engine=engine,variant=variant,status=r['status'],
                         fit_before=r['original_fit'],fit_after=r['n'],total=len(hold),retained=len(scored),
                         base_priced=base['score'].get('priced',0),variant_priced=r['score'].get('priced',0),
                         paired=0,calls=sum(x['actual'] for x in r['starts']),
                         seconds=sum(x['wall'] for x in r['starts']),receipt=digest(file))
            entry.update(base_status=base['status'],base_score_status=base['score']['status'],
                         refit_score_status=r['score']['status'],removed=len(hold)-len(scored),
                         adequate_both=bool(base['score']['adequate'] and r['score']['adequate']),
                         base_eligible=base['score']['adequate'],refit_eligible=r['score']['adequate'])
            records.append(entry)
            if base['score']['status']!='priced' or r['score']['status']!='priced':
                continue
            def errors(table,rec):
                mask = np.isfinite(table.rate)&np.isfinite(table.carry)
                points = pd.Series(rec['predictions'],index=table.index[mask])
                assert np.isfinite(points).all()
                error = (points-table.mid.loc[points.index]).abs()
                np.testing.assert_allclose(error.sum(),rec['absolute'],rtol=1e-10)
                return error
            original = errors(hold,base['score'])
            changed = errors(scored,r['score'])
            shared = original.index.intersection(changed.index)
            if len(shared):
                entry.update(paired=len(shared),base_mae=original.loc[shared].mean(),
                             variant_mae=changed.loc[shared].mean(),delta=changed.loc[shared].mean()-original.loc[shared].mean())
    frame = pd.DataFrame(records)
    if months is None:
        assert len(frame)==sensitivity_progress().planned.sum()
    assert not frame.duplicated(['date','engine','variant']).any()
    frame['lost'] = frame.base_priced-frame.paired
    frame['added'] = frame.variant_priced-frame.paired
    frame['dropped_fit'] = frame.fit_before-frame.fit_after
    frame['primary_delta'] = frame.delta.where(frame.adequate_both) if 'delta' in frame else np.nan
    assert (frame[['lost','added','removed','dropped_fit']]>=0).all().all()
    if months is None:
        frame.to_csv(root/'paired.csv',index=False)
    return frame
