"""Verify the compact SPY evidence without training dependencies. OpenAI Codex assisted."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import panel19 as p

OUT=p.ROOT/'extensions/evidence/19'


def audit():
    clock=p.clock()
    years=pd.read_csv(p.AUDIT/'checks.csv')
    if p.digest(OUT/'overlap_detail.json')!='81090af44c354bac2c380e837f6801d07208c6a2674fa1cff75465118e4fa087':
        raise ValueError('Provider cross-check changed')
    source=json.loads((OUT/'overlap_detail.json').read_text())
    dates=pd.read_csv(p.AUDIT/'dates.csv')
    if (len(years)!=18 or years.rows.sum()!=24681665 or years.basic.sum()!=22920896
        or years.dates.sum()!=4514 or source['matched']!=source['equal_bid_and_ask']
        or source['valid']!=source['american'] or source['valid']!=source['pm']
        or source['mirror_extra_valid']!=0 or source['matched']!=1003910):
        raise ValueError('SPY reconciliation failed')
    missing=sorted(set(clock.index)-set(dates.date))
    extra=sorted(set(dates.date)-set(clock.index))
    if not (len(missing)==4 and extra==['2024-01-15'] and years.missing_stock_rows.sum()==2):
        raise ValueError('Calendar mismatch')
    return years,source,missing,extra


def classifiers(root=OUT):
    parent=None
    tables={}
    for stage in ('train','freeze','evaluate'):
        folder=root/stage
        file=folder/'receipt.json'
        meta=json.loads(file.read_text())
        proof=meta['proof']
        if (meta['stage']!=stage or meta['parent']!=parent or proof['panel']!=p.proof()
            or proof['classifier']!=p.digest(p.HERE/'learn19.py')
            or proof['plan']!=p.digest(p.ROOT/'extensions/plans/19-classification.md')
            or proof['resampling']!=p.digest(p.ROOT/'scripts/merge15.py')):
            raise ValueError('Input drift')
        expected=[m for m in p.MONTHS if {'fit':'train','validation':'freeze','evaluation':'evaluate'}[p.phase(int(m[:4]))]==stage]
        if set(expected)!=set(meta['inputs']):
            raise ValueError('Incomplete date panel')
        required=({'oof_counts.csv','models.json','fit2019.npz','fit2015.npz','fit2017.npz','oof.parquet'}
                  if stage=='train' else {'thresholds.json','coverage.csv','summary.csv','pr.csv','daily.csv',
                                          'reliability.csv','contrasts.csv'} | {'predictions/'+m+'.parquet' for m in expected})
        if set(meta['files'])!=required:
            raise ValueError('Output inventory mismatch '+stage)
        if stage=='freeze':
            stamp=(root/'frozen.sha256' if root==OUT else root.parent/'frozen.sha256')
            if stamp.read_text().strip()!=p.digest(file):
                raise ValueError('External freeze mismatch')
        for name,sha in meta['files'].items():
            if name.endswith(('.csv','.json')) or name=='fit2019.npz':
                if p.digest(folder/name)!=sha:
                    raise ValueError('Changed evidence '+name)
        parent=p.digest(file)
        if stage=='train':
            continue
        rows={name:pd.read_csv(folder/(name+'.csv')) for name in
              ['daily','summary','coverage','pr','contrasts','reliability']}
        a=rows['summary']
        if not a.n.eq(a[['tn','fp','fn','tp']].sum(axis=1)).all():
            raise ValueError('Confusion counts')
        for side in (-1,1):
            eligibility=rows['coverage']
            clear=eligibility.loc[(eligibility.side==side)&(eligibility.decision>=0),'n'].sum()
            if not a.loc[a['mask'].eq('clear')&a.side.eq(side),'n'].eq(clear).all():
                raise ValueError('Decision counts')
        g=rows['daily'].groupby(['mask','side','method']).regret.sum()
        np.testing.assert_allclose(g,a.set_index(['mask','side','method']).regret.sort_index())
        tables[stage]=rows
    if (root/'freeze/thresholds.json').read_bytes()!=(root/'evaluate/thresholds.json').read_bytes():
        raise ValueError('Changed action threshold')
    return tables
