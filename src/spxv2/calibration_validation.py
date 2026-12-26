"""Reconstruct validation from saved quotes and daily fits. OpenAI Codex assisted."""
import duckdb
import numpy as np
import pandas as pd
from .calibration import ORDER
from .calibration_run import (BASE, BUILD, ENGINES, PROOF, ROOT, calendar, cached_ledger, digest_key,
                              digest, evaluate, load, read, run, save, score_reader, signature,
                              ScalarCompiler, verified)


def collect_fit(days, ledger, proof):
    """Check every restart and event. Preserve unavailable fits as calendar rows."""
    rows, selected = [], []
    sessions = dict(zip(days.d,days.fit_ready))
    for engine in ENGINES:
        for day in days.itertuples():
            path = ledger/engine/(day.d+'.json.gz')
            entry = load(path)
            month = day.d[:7].replace('-','')
            hashes = {r: PROOF['files'][f'inputs/{month}/{r}.parquet'] for r in ('fit','score')}
            assert (entry['engine'],entry['date'],entry['proof'],entry['inputs'],entry['variant'])==(
                engine,day.d,proof,hashes,'base')
            assert entry['period']==day.period and entry['n']==day.retained_fit
            assert entry['score']['all_count']==day.score_total and entry['score']['compatible_count']==day.score_ok
            starts = entry['starts']
            assert [s['start'] for s in starts]==list(range(3*int(sessions[day.d])))
            for s in starts:
                events = s['events']
                assert s['actual']==sum(x['actual'] for x in events)<=100
                assert [x['request'] for x in events]==list(range(1,s['requests']+1))
            valid = [s for s in starts if s['exit']!='numerical' and s['loss'] is not None]
            if valid:
                best = min(valid,key=lambda s:(s['loss'],s['start']))
                assert (entry['selected'],entry['params'],entry['loss'],entry['status'])==(
                    best['start'],best['params'],best['loss'],best['exit'])
                sv = best.get('spectrum')
                selected.append(dict(date=day.d, engine=engine, weak=best['weak'], boundary=best['boundary'],
                                     condition=best['condition'], span=entry['span'], unstable=entry['unstable'],
                                     largest=sv[0] if sv else np.nan, smallest=sv[-1] if sv else np.nan))
            else:
                assert entry['params'] is None
            row = {k:entry.get(k) for k in ['date','engine','period','status','unstable','loss','selected','n']}
            row.update(sha256=digest(path), starts=len(starts))
            row.update({k:sum(s[k] for s in starts) for k in ['actual','requests','cpu','wall']})
            row.update(zip(ORDER,entry['params'] or []))
            rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(selected)


def transfer(ledger,engine,date,prior,frame,compiler):
    """Preserve the preceding calendar session, including missing observations."""
    current = ledger/engine/(date+'.json.gz')
    previous = ledger/engine/(prior+'.json.gz')
    origin = [digest(current),digest(previous)]
    old = load(previous)
    assert old['date']==prior and old['engine']==engine and prior<date
    target = ledger/'transfer'/engine/current.name
    if not target.exists():
        if compiler is None:
            raise FileNotFoundError(target)
        result = evaluate(frame,old['params'],engine,compiler)
        save(target,dict(source=origin,prior=prior,transfer=result))
    held = load(target)
    if held['source']!=origin or held['prior']!=prior:
        raise ValueError('Stale transfer')
    return old,held['transfer']


def validation(db, days, ledger, compiler=None):
    """2020–22 only. The first transfer can use the last 2019 calibration."""
    valid = days[days.period=='validation']
    assert len(valid)==756 and (valid.source_status=='observed').sum()==743
    rows, compatible = [], []
    for month,block in valid.groupby(valid.d.str.replace('-','').str[:6]):
        scores = read(db,score_reader(month))
        groups = {str(d)[:10]:g for d,g in scores.groupby('d')}
        for day in block.itertuples():
            frame = groups.get(day.d,scores.iloc[:0])
            assert len(frame)==day.score_total and frame.compatible.sum()==day.score_ok
            supported = frame[np.isfinite(frame.rate) & np.isfinite(frame.carry)]
            mask = supported.compatible.to_numpy(dtype=bool)
            assert mask.sum()==day.score_ok
            for engine in ENGINES:
                now = load(ledger/engine/(day.d+'.json.gz'))
                old,lag = transfer(ledger,engine,day.d,days.iloc[day.Index-1].d,frame,compiler)
                for mode,source,result in [('fit',now,now['score']),('transfer',old,lag)]:
                    row = dict(date=day.d,engine=engine,mode=mode,source=day.source_status,
                               origin=source['date'],status=result['status'],total=len(frame),
                               priced=0,hits=0,absolute=0.,squared=0.)
                    row.update(zip(ORDER,source['params'] or [None]*5))
                    assert result['all_count']==len(frame) and result['supported']==len(supported)
                    c = dict(score_ok=day.score_ok,score_ready=day.score_ready,priced=0,
                             mae=np.nan,mse=np.nan,coverage=np.nan)
                    if result['status']=='priced':
                        prices = np.asarray(result['predictions'])
                        assert len(prices)==len(supported) and np.isfinite(prices).all()
                        err = prices-supported.mid.to_numpy()
                        hits = (prices>=supported.bid.to_numpy()) & (prices<=supported.ask.to_numpy())
                        row.update(priced=len(prices), hits=int(hits.sum()),
                                   absolute=float(abs(err).sum()), squared=float(err@err))
                        np.testing.assert_allclose([row[k] for k in ['absolute','squared','hits']],
                            [result[k] for k in ['absolute','squared','hits']],rtol=1e-10)
                        if mask.any():
                            c.update(priced=int(mask.sum()),mae=float(abs(err[mask]).mean()),
                                     mse=float((err[mask]**2).mean()),coverage=float(hits[mask].mean()))
                    rows.append(row)
                    compatible.append(c)
    daily = pd.DataFrame(rows)
    assert len(daily)==3024 and not daily.duplicated(['date','engine','mode']).any()
    for name,key in [('mae','absolute'),('mse','squared'),('coverage','hits')]:
        daily[name] = daily[key]/daily.priced
    daily['year'] = daily.date.str[:4]
    history = pd.read_csv(verified('regime.csv')).rename(columns={'d':'date'})
    assert history.date.tolist()==valid.d.tolist() and (history.obs.isna() | (history.obs<history.date)).all()
    scored = daily.merge(history[['date','regime','obs','lag_vix']],on='date',validate='many_to_one')
    scored = scored.rename(columns={k:k+'_raw' for k in ['priced','mae','mse','coverage']})
    scored = pd.concat([scored,pd.DataFrame(compatible)],axis=1)
    scored['total'] = scored.score_ok.astype(int)
    scored['scope'] = np.where(scored.score_ready,'eligible','thin')
    scored['absolute'] = (scored.mae*scored.priced).fillna(0.)
    scored['squared'] = (scored.mse*scored.priced).fillna(0.)
    scored['hits'] = (scored.coverage*scored.priced).fillna(0.).round().astype(int)
    return daily,scored


def reproduce(rebuild=False):
    """Reconcile archived runs by default. Fresh work stays in an isolated ledger."""
    if not __debug__:
        raise RuntimeError('Python assertions must be enabled')
    if rebuild:
        for engine in ENGINES:
            run(engine)
        proof = signature()
        ledger = BASE/digest_key(proof)
        BUILD.mkdir(exist_ok=True,parents=True)
        compiler = ScalarCompiler()
    else:
        proof,ledger,compiler = PROOF['source'],cached_ledger(),None
    with duckdb.connect(config={'threads':1}) as db:
        days = calendar(db)
        fits,identification = collect_fit(days,ledger,proof)
        daily,scored = validation(db,days,ledger,compiler)
    target = ledger/'reports'
    target.mkdir(exist_ok=True)
    identification.to_csv(target/'identification.csv',index=False)
    for key,table in [('fits',fits),('sessions',daily),('compatible',scored)]:
        table.to_csv(target/(key+'.csv'),index=False)
        if not rebuild:
            published = pd.read_csv(ROOT/'evidence/calibration'/(key+'.csv'),float_precision='round_trip')
            rebuilt = pd.read_csv(target/(key+'.csv'),float_precision='round_trip')
            pd.testing.assert_frame_equal(published,rebuilt,check_dtype=False,rtol=1e-10,atol=1e-10)
    return target
