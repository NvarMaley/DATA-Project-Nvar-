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


def monthly(root=OUT):
    """Reconcile raw quote counts, disjoint exclusions and classifier inputs."""
    import hashlib
    saved=(json.loads((OUT/'months.json').read_text()) if root==OUT else
           {m:(root.parent/'panels'/m/'receipt.json').read_text() for m in p.MONTHS})
    if set(saved)!=set(p.MONTHS):
        raise ValueError('Incomplete monthly record')
    rows=[]
    digests=set()
    for stage in ('train','freeze','evaluate'):
        inputs=json.loads((root/stage/'receipt.json').read_text())['inputs']
        for key,sha in sorted(inputs.items()):
            if hashlib.sha256(saved[key].encode()).hexdigest()!=sha:
                raise ValueError('Changed solver receipt '+key)
            r=json.loads(saved[key])
            rows.append(account(key,r))
            digests.add(r['sha'])
    if len(digests)!=len(p.MONTHS):
        raise ValueError('Repeated monthly label file')
    df=pd.DataFrame(rows).set_index('month').sort_index()
    if list(df.index)!=p.MONTHS:
        raise ValueError('Missing or repeated month')
    dates=pd.read_csv(p.AUDIT/'dates.csv')
    raw=dates.groupby(dates.date.str[:7])[['n','basic']].sum().loc[p.MONTHS]
    np.testing.assert_array_equal(raw.n,df.total)
    np.testing.assert_array_equal(raw.basic,df.total-df.quote)
    folds=json.loads((root/'train/models.json').read_text())['fold']
    fit=df.loc[df.phase=='fit']
    if ([row['last'] for row in folds]!=[2015,2017,2019] or
        folds[-1]['n']!=(fit.hold+fit.exercise).sum() or folds[-1]['positives']!=fit.exercise.sum()):
        raise ValueError('Final training sample differs from the clear decisions')
    for stage,period in [('freeze','validation'),('evaluate','evaluation')]:
        coverage=pd.read_csv(root/stage/'coverage.csv')
        actual=coverage.groupby([coverage.date.str[:7],'decision']).n.sum().unstack(fill_value=0)
        expected=df.loc[df.phase==period,['failed','ambiguous','hold','exercise']]
        if not set(actual.columns)<=set(range(-2,2)) or list(actual.index)!=list(expected.index):
            raise ValueError('Unexpected classifier coverage')
        np.testing.assert_array_equal(actual.reindex(columns=range(-2,2),fill_value=0),expected)
    return df


def account(key,r):
    counts=r['counts']
    labels=r['labels']
    error,jump=r['solver_checks']
    if (len(r['sha'])!=64 or any(c not in '0123456789abcdef' for c in r['sha']) or
        not 0<=error<=.01 or not 0<=jump<10):
        raise ValueError('Invalid digest or numerical controls '+key)
    if (key!=r['month'] or r['proof']!=p.proof() or
        set(counts)!={'total','quote','no_spot','expired','cross_split','unresolved_expiration','accepted'} or
        not set(labels)<={'-2','-1','0','1'} or
        any(type(n)!=int or n<0 for n in [*counts.values(),*labels.values()]) or
        sum(counts.values())!=2*counts['total'] or sum(labels.values())!=counts['accepted'] or
        not np.isfinite(r['seconds']) or r['seconds']<=0):
        raise ValueError('Invalid monthly counts '+key)
    return dict(month=key,phase=p.phase(int(key[:4])),**counts,
                failed=labels.get('-2',0),ambiguous=labels.get('-1',0),
                hold=labels.get('0',0),exercise=labels.get('1',0),worker_seconds=r['seconds'])


def precision_recall(tables):
    """Draw descriptive evaluation curves with the fixed validation actions marked."""
    from IPython.display import SVG,display
    curves=tables['pr'].query("mask=='clear'")
    points=tables['summary'].query("mask=='clear'")
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 338" width="800" font-family="sans-serif" font-size="12" fill="#143343">',
           '<rect width="800" height="338" fill="#fafaf8"/>',
           '<text x="20" y="24" font-size="16" font-weight="bold">Exercise decisions · precision versus recall</text>',
           '<text x="20" y="45">Clear quotes · circles mark the thresholds fixed on validation · dashed lines show prevalence</text>']
    for x,side,name in [(54,-1,'Puts'),(442,1,'Calls')]:
        parts.append(f'<text x="{x}" y="72" font-weight="bold">{name}</text>')
        for fraction in [0,.25,.5,.75,1]:
            a=x+310*fraction
            b=280-194*fraction
            parts.extend([f'<path d="M{x} {b}h310 M{a} 86v194" stroke="#d9e2e4"/>',
                          f'<text x="{x-8}" y="{b+4}" text-anchor="end">{fraction:g}</text>',
                          f'<text x="{a}" y="299" text-anchor="middle">{fraction:g}</text>'])
        parts.append(f'<text x="{x+155}" y="324" text-anchor="middle">Recall</text>')
        side_data=points[points.side==side].set_index('method')
        prevalence=side_data.loc['tree','prevalence']
        if np.isfinite(prevalence):
            parts.append(f'<path d="M{x} {280-194*prevalence}h310" stroke="#546778" stroke-dasharray="5 4"/>')
        for method,title,hue,dx in [('tree','Trees','#007266',145),('gp','GP','#b04319',250)]:
            parts.append(f'<text x="{x+dx}" y="72" fill="{hue}" font-weight="bold">{title}</text>')
            line=curves[(curves.side==side)&(curves.method==method)].sort_values('cut')
            xy=line[['recall','precision']].dropna().to_numpy()
            if len(xy):
                coords=' '.join(f'{x+310*r:.2f},{280-194*q:.2f}' for r,q in xy)
                parts.append(f'<polyline points="{coords}" fill="none" stroke="{hue}" stroke-width="2"/>')
            r,q=side_data.loc[method,['recall','precision']]
            if np.isfinite([r,q]).all():
                parts.append(f'<circle cx="{x+310*r}" cy="{280-194*q}" r="5" fill="{hue}" stroke="white"/>')
    display(SVG(''.join(parts)+'</svg>'))
