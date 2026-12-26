"""Validation-only same-session and lagged-parameter diagnostics. OpenAI Codex assisted."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import duckdb
from .calibration_run import (BASE, ENGINES, signature, digest_key, calendar, read, load,
                              score_reader, fit_reader, evaluate, ScalarCompiler, digest, save)
from .calibration import CONFIG, ORDER

def collect_month(month):
    if not ('202001' <= month <= '202212' and len(month)==6 and month.isdigit()):
        raise ValueError('Validation months only')
    proof = signature()
    ledger = BASE/digest_key(proof)
    db = duckdb.connect(config={'threads':1})
    days = calendar(db)
    compiler = ScalarCompiler()
    table = read(db, score_reader(month))
    hashes = {'fit':digest(fit_reader(month)), 'score':digest(score_reader(month))}
    groups = {str(d)[:10]:g for d,g in table.groupby('d')}
    output = BASE/'validation'/ledger.name/digest(Path(__file__))
    for i,row in days[days.d.str.replace('-','').str[:6]==month].iterrows():
        assert row.period=='validation'
        prior = days.iloc[i-1].d
        frame = groups.get(row.d,table.iloc[:0])
        assert len(frame)==row.score_total and frame.compatible.sum()==row.score_ok
        for engine in ENGINES:
            today = ledger/engine/(row.d+'.json.gz')
            yesterday = ledger/engine/(prior+'.json.gz')
            if not today.exists() or not yesterday.exists():
                continue
            dest = output/engine/today.name
            origin = [digest(today),digest(yesterday)]
            if dest.exists():
                assert load(dest)['source']==origin
                continue
            now,prev = load(today),load(yesterday)
            assert now['inputs']==hashes
            for record,date in [(now,row.d),(prev,prior)]:
                assert (record['proof'],record['engine'],record['date'],record['variant'])==(proof,engine,date,'base')
            lag = evaluate(frame,prev['params'],engine,compiler)
            save(dest,dict(source=origin,prior=prior,transfer=lag))
    db.close()
    return output

def report():
    db = duckdb.connect(config={'threads':1})
    days = calendar(db)
    valid = days[days.period=='validation']
    assert len(valid)==756 and (valid.source_status=='observed').sum()==743
    ledger = BASE/digest_key(signature())
    daily,groups = [],[]
    for month,block in valid.groupby(valid.d.str.replace('-','').str[:6]):
        cache = collect_month(month)
        scores = read(db,score_reader(month))
        by_date = {str(d)[:10]:g for d,g in scores.groupby('d')}
        for i,row in block.iterrows():
            frame = by_date.get(row.d,scores.iloc[:0])
            available = np.isfinite(frame.rate) & np.isfinite(frame.carry)
            supported = frame[available]
            for engine in ENGINES:
                receipt = load(ledger/engine/(row.d+'.json.gz'))
                held = load(cache/engine/(row.d+'.json.gz'))
                assert held['prior']==days.iloc[i-1].d
                previous = load(ledger/engine/(held['prior']+'.json.gz'))
                for mode,source,result in [('fit',receipt,receipt['score']),('transfer',previous,held['transfer'])]:
                    line = dict(date=row.d,engine=engine,mode=mode,source=row.source_status,
                                origin=source['date'],status=result['status'],total=len(frame),
                                priced=0,hits=0,absolute=0.,squared=0.)
                    line.update(zip(ORDER,source['params'] if source['params'] is not None else [None]*5))
                    daily.append(line)
                    assert result['all_count']==len(frame) and result['supported']==len(supported)
                    if result['status']!='priced':
                        continue
                    p = np.asarray(result['predictions'])
                    assert len(p)==len(supported) and np.isfinite(p).all()
                    err = p-supported.mid.to_numpy()
                    hit = (p>=supported.bid.to_numpy()) & (p<=supported.ask.to_numpy())
                    np.testing.assert_allclose([abs(err).sum(),err@err,hit.sum()],
                                               [result['absolute'],result['squared'],result['hits']],rtol=1e-10)
                    line.update(priced=len(p),hits=int(hit.sum()),absolute=float(abs(err).sum()),squared=float(err@err))
                    market = CONFIG['market']
                    axes = dict(side=frame.side, maturity=np.digitize(frame.days,market['maturity_edges_days'][1:-1]),
                                moneyness=np.digitize(frame.k/frame.spot,market['moneyness_edges'][1:-1]),
                                compatibility=frame.compatible,
                                forward_otm=np.where(frame.k>=frame.spot*np.exp((frame.rate-frame.carry)*frame.days/365),
                                                     frame.side=='C',frame.side=='P'))
                    for axis,labels in axes.items():
                        for label in np.unique(labels):
                            mask = np.asarray(labels)==label
                            selected = mask[available.to_numpy()]
                            if not selected.any():
                                continue
                            groups.append(dict(date=row.d,engine=engine,mode=mode,axis=axis,group=str(label),
                                priced=int(selected.sum()),mae=float(abs(err[selected]).mean()),
                                mse=float((err[selected]**2).mean()),coverage=float(hit[selected].mean())))
    daily = pd.DataFrame(daily)
    assert len(daily)==3024 and not daily.duplicated(['date','engine','mode']).any()
    daily['mae'] = daily.absolute/daily.priced
    daily['mse'] = daily.squared/daily.priced
    daily['coverage'] = daily.hits/daily.priced
    daily['year'] = daily.date.str[:4]
    groups = pd.DataFrame(groups)
    output = cache/'reports'
    output.mkdir(exist_ok=True)
    daily.to_csv(output/'sessions.csv',index=False)
    groups.to_csv(output/'groups.csv',index=False)
    return daily,groups
