"""Conditional validation errors on chronological lagged VIX groups. Codex assisted."""
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from merge15 import CFG, ROOT, OUTPUT, METHODS, PANELS, check, runs, sample_year

GROUPS=('below20','20to30','30plus')
LABELS=('Below 20','20 to <30','30 or more')


def validate(vix,dates):
    if (len(vix)!=len(dates) or not vix.d.is_unique or not vix.d.is_monotonic_increasing
            or not np.array_equal(vix.d,dates) or not vix.d.between('2020-01-01','2022-12-31').all()):
        raise ValueError('Calendar drift')
    day=pd.to_datetime(vix.d,format='%Y-%m-%d',errors='raise')
    obs=pd.to_datetime(vix.obs,format='%Y-%m-%d',errors='raise')
    if not (obs<day).all() or not np.isfinite(vix.lag_vix).all() or not (vix.lag_vix>=0).all():
        raise ValueError('Missing, future or invalid VIX observation')
    expected=np.select([vix.lag_vix<20,vix.lag_vix<30],GROUPS[:2],default=GROUPS[2])
    if not np.array_equal(expected,vix.regime):
        raise ValueError('Thresholds changed')
    return (day-obs).dt.days


def load():
    base=ROOT/'evidence/09'
    path=base/'regime.csv'
    if sha256(path.read_bytes()).hexdigest()!=json.loads((base/'manifest.json').read_text())['files'][path.name]:
        raise ValueError('VIX evidence changed')
    vix=pd.read_csv(path)
    scores=pd.read_csv(OUTPUT/'sessions.csv',float_precision='round_trip')
    details=pd.read_csv(OUTPUT/'receipts.csv',float_precision='round_trip')
    check(scores,details)
    vix['age']=validate(vix,details.date)
    frames={}
    for panel in PANELS:
        sub=scores[(scores.panel==panel)&(scores['sample']=='compatible')]
        linked=sub.merge(details[['date','source']],on='date',validate='1:1').merge(
            vix.rename(columns={'d':'date'}),on='date',validate='1:1')
        np.testing.assert_array_equal(linked.date,details.date)
        linked['year']=linked.date.str[:4].astype(int)
        for method in METHODS:
            linked[method]=linked[method+'_abs']/linked.matched.where(linked.matched>0)
        linked['gap']=linked.mlp-linked.guarded
        frames[panel]=linked
    return vix,frames


def coverage(frames):
    results=[]
    for panel,d in frames.items():
        for group in GROUPS:
            part=d[d.regime==group]
            matched=part[part.matched>0]
            observed=(part.source=='observed').sum()
            if matched.empty:
                raise ValueError('No paired market data for '+group)
            results.append(dict(panel=panel,regime=group,scheduled=len(part),observed=observed,
                failed=observed-len(matched),days=len(matched),thin=len(matched)<30,
                eligible=part.eligible.sum(),paired=matched.matched.sum(),
                share=matched.matched.sum()/part.eligible.sum(),
                **{m:matched[m].mean() for m in METHODS},
                **{m+'_hit':(matched[m+'_hits']/matched.matched).mean() for m in METHODS},
                gap=matched.gap.mean(),quote_gap=(matched.mlp_abs-matched.guarded_abs).sum()/matched.matched.sum()))
    return pd.DataFrame(results)


def bootstrap(d,length,reps=2000,seed=271010):
    """Keep regime transitions within runs. Resample losses and lagged labels jointly."""
    year=d.year.to_numpy()
    gap=d.gap.to_numpy()
    group=d.regime.to_numpy()
    valid=d.matched.to_numpy()>0
    if not np.array_equal(np.isfinite(gap),valid) or set(group[valid])!=set(GROUPS):
        raise ValueError('Invalid daily gap or missing group')
    segments=runs(year,valid)
    rng=np.random.default_rng(seed)
    draw=[]
    for y in np.unique(year):
        batch=[r for r in segments if year[r[0]]==y]
        if batch:
            draw.append(sample_year(batch,length,reps,rng))
    indices=np.concatenate(draw,axis=1)
    samples=gap[indices]
    estimates=[]
    means=[]
    rows=[]
    def append(label,estimate,values):
        values=values[np.isfinite(values)]
        if not len(values):
            raise ValueError('No valid replicates for '+label)
        lo,hi=np.quantile(values,[.025,.975])
        rows.append(dict(block=length,regime=label,gap=estimate,lo=lo,hi=hi,valid=len(values)))
    for g in GROUPS:
        selection=group==g
        inside=selection[indices]
        count=inside.sum(axis=1)
        values=np.divide(np.where(inside,samples,0).sum(axis=1),count,
                         out=np.full(reps,np.nan),where=count>0)
        estimates.append(gap[selection&valid].mean())
        means.append(values)
        append(g,estimates[-1],values)
    append('high minus low',estimates[-1]-estimates[0],means[-1]-means[0])
    return pd.DataFrame(rows)


def interval_chart(table):
    """Self-contained paired-gap forest plot with a shared scale across two panels."""
    colors={'fixed':'#175A78','own':'#BB5027'}
    x0,x1=180,664
    xmax=max(1.,np.ceil(2*table.hi.max())/2)
    xmin=min(0.,np.floor(2*table.lo.min())/2)
    x=lambda a:x0+(a-xmin)*(x1-x0)/(xmax-xmin)
    elements=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 890 395" width="890" role="img">',
        '<title>MLP minus optimised Heston MAE in index points, by prior VIX</title>',
        '<rect width="890" height="395" fill="#FAFBFC"/>',
        '<g font-family="Arial, sans-serif" fill="#223449" font-size="14">',
        '<text x="24" y="32" font-size="20" font-weight="bold">Extra pricing error of the MLP by prior VIX</text>',
        '<text x="24" y="57" fill="#445669">Validation, 2020–2022   ·   MAE difference in index points   ·   95% paired block intervals</text>',
        '<text x="24" y="94" font-weight="bold">Prior VIX</text>',
        '<text x="699" y="94" font-weight="bold">Gap [95% interval]</text>']
    for i,(p,label) in enumerate([('fixed','Shared parameters'),('own','Separate refits')]):
        left=192+200*i
        elements.extend([f'<circle cx="{left}" cy="89" r="5" fill="{colors[p]}"/>',
                         f'<text x="{left+12}" y="94">{label}</text>'])
    for t in np.arange(xmin,xmax+.01,.5):
        shade='#8799A7' if t==0 else '#D9E0E5'
        elements.extend([f'<line x1="{x(t)}" y1="110" x2="{x(t)}" y2="345" stroke="{shade}"/>',
                         f'<text x="{x(t)}" y="369" text-anchor="middle">{t:.1f}</text>'])
    for i,(group,label) in enumerate(zip(GROUPS,('Below 20','20 to &lt;30','30 or more'))):
        center=149+i*78
        elements.append(f'<text x="24" y="{center+5}" font-weight="bold">{label}</text>')
        for panel,dy in [('fixed',-12),('own',12)]:
            row=table[(table.panel==panel)&(table.regime==group)].iloc[0]
            y=center+dy
            c=colors[panel]
            elements.extend([f'<line x1="{x(row.lo)}" y1="{y}" x2="{x(row.hi)}" y2="{y}" stroke="{c}" stroke-width="3" stroke-linecap="round"/>',
                             f'<circle cx="{x(row.gap)}" cy="{y}" r="5.5" fill="{c}"/>',
                             f'<text x="699" y="{y+5}" fill="{c}">{row.gap:.2f} [{row.lo:.2f}, {row.hi:.2f}]</text>'])
    return ''.join(elements+['</g></svg>'])
