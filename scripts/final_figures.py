"""Generate the two G1 figures from checked outputs, without fitting or repricing.
Use 'confirmation' or 'holdout' and optionally --png with Poppler installed.
OpenAI Codex assisted with implementation and verification.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

from exhibits23 import BLUE, ORANGE, GREEN, INK, TEXT, GRAY, RULE, Figure, SOURCE, DEST
from spxv2.stage import ROOT, digest
from spxv2.hedge_review import upper_mean

NAMES = {'confirmation':'05_confirmation','holdout':'06_holdout'}
METHODS = ('scalar','guarded','mlp')
POSITIONS = ('Daily hedge, 30 days','Static ATM call, 10 days','Static ladder, 10 days')


def paired(losses, level, strata, seed):
    """Same paired resamples and percentile construction as the confirmation notebook."""
    if not np.isfinite(losses).all() or losses.shape[0] != 3 or not losses.shape[1]:
        raise ValueError('Expected a complete matched panel')
    rng = np.random.default_rng(seed)
    if strata is not None:
        groups = [np.flatnonzero(strata==s) for s in np.unique(strata)]
    estimates = [upper_mean(x,level) for x in losses]
    gaps = np.empty(2000)
    for i in range(len(gaps)):
        if strata is None:
            ids = rng.integers(0,losses.shape[1],size=losses.shape[1])
        else:
            ids = np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        gaps[i] = upper_mean(losses[2,ids],level)-upper_mean(losses[1,ids],level)
    lo, hi = np.quantile(gaps,[.025,.975])
    return dict(zip(METHODS,estimates), gap=estimates[2]-estimates[1], low95=lo, high95=hi)


def risk_rows(folder, rule, params):
    with np.load(folder/'hedge16.npz',allow_pickle=False) as h:
        np.testing.assert_array_equal(h['seeds'],np.repeat(rule['hedging_seeds'],10000))
        np.testing.assert_array_equal(h['path'],np.tile(np.arange(10000),3))
        net = h['losses'][:,0,1]
        if net.shape!=(3,30000) or not h['errors'].max()<1e-6 or np.isinf(net).any():
            raise ValueError('Incomplete cash ledger')
        valid = np.isfinite(net).all(axis=0)
        streams = h['seeds'][valid]
        hedge = net[:,valid]
        premium = float(h['premium'])
    with np.load(folder/'risk17.npz',allow_pickle=False) as r:
        np.testing.assert_array_equal(r['ids'],np.arange(30000))
        np.testing.assert_array_equal(r['params'],params)
        np.testing.assert_allclose(r['premium'][1],premium,atol=1e-6,rtol=0)
        marks = r['prices']
        if marks.shape != (3,30000,3) or np.isinf(marks).any():
            raise ValueError('Invalid static risk panel')
        financed = r['premium']*np.exp(rule['rate']*10/365)
    books = [hedge]
    for strikes in ([1],[0,1,2]):
        complete = np.isfinite(marks[:,:,strikes]).all(axis=(0,2))
        books.append(rule['multiplier']*(marks[:,complete][:,:,strikes]-financed[strikes]).sum(axis=2))
    rows = []
    for i,(book,name) in enumerate(zip(books,POSITIONS)):
        level = .95 if i==0 else .975
        stats = paired(book,level,streams if i==0 else None,rule['bootstrap'])
        rows.append(dict(position=name,level=level,matched=book.shape[1],seed=rule['bootstrap'],
                         mean_gap=book[2].mean()-book[1].mean(),**stats))
    return rows


def confirmation_table():
    from confirm import read_params
    folder = SOURCE/'confirmation'
    selected = json.loads((folder/'params.json').read_text())
    params = read_params(folder/'params.json')
    rule = json.loads((ROOT/'config/evaluation.json').read_text())['confirmation']
    if rule['bootstrap']!=371010 or selected['release_sha256']!=digest(SOURCE/'2023/release.json'):
        raise ValueError('Confirmation identity changed')
    dates = pd.read_csv(SOURCE/'01/calendar.csv')
    required = dates[dates.day.between('2023-02-01',selected['date']) & (dates.status!='off_calendar')]
    if required.day.tolist() != [r['date'] for r in selected['history']]:
        raise ValueError('Incomplete selection history')
    rows = risk_rows(folder,rule,params)
    previous = pd.read_csv(DEST/'estimates.csv',float_precision='round_trip')
    result = []
    for row in rows:
        name = row['position']
        old = previous[(previous.panel==name) & previous.metric.str.startswith('ES_')].set_index('method')
        if set(old.index)!={*METHODS,'mlp_minus_guarded'}:
            raise ValueError('Incomplete development comparison')
        gap = old.loc['mlp_minus_guarded']
        before = dict(position=name,level=row['level'],matched=int(gap.sample_size),seed=271010,
                      **{m:old.loc[m,'estimate'] for m in METHODS},
                      gap=gap.estimate,low95=gap.low95,high95=gap.high95)
        np.testing.assert_allclose(before['mlp']-before['guarded'],before['gap'],atol=1e-8)
        # Preserve the daily average loss check in the notebook. The figure uses ES only.
        row.pop('mean_gap')
        result.extend([dict(scenario='Development',date='2010-01-04',**before),
                       dict(scenario='Confirmation',date=selected['date'],**row)])
    return pd.DataFrame(result)


def holdout_table():
    from archive23 import tables, FOLDER
    from merge15 import contrast
    verified = tables(FOLDER)
    sessions = pd.read_csv(FOLDER/'sessions.csv',float_precision='round_trip')
    published = pd.read_csv(FOLDER/'contrasts.csv',float_precision='round_trip')
    subset = sessions[sessions['sample']=='compatible']
    rows = []
    for panel in ('fixed','own'):
        data = subset[subset.panel==panel].sort_values('date')
        if data.date.tolist() != verified.date.tolist():
            raise ValueError('Incomplete score calendar')
        jan = data.date.str.startswith('2023-01')
        for label, block in [('full',data),('january',data[jan]),('feb_dec',data[~jan])]:
            matched = block[block.matched>0]
            if len(matched) < 2:
                raise ValueError('Insufficient paired market coverage')
            mae = {m:(matched[m+'_abs']/matched.matched).mean() for m in METHODS}
            paired_stats = contrast(block.reset_index(drop=True),5,reps=2000,seed=271010)
            result = paired_stats[paired_stats.pair=='mlp − guarded'].iloc[0]
            check = published[(published['sample']=='compatible') & (published.panel==panel)
                              & (published.window==label) & (published.block==5)
                              & (published.pair==result.pair)]
            if len(check)!=1:
                raise ValueError('Unmatched published market contrast')
            np.testing.assert_allclose([result.gap,result.lo,result.hi],
                                       check[['gap','lo','hi']].to_numpy()[0],atol=1e-10)
            np.testing.assert_allclose(mae['mlp']-mae['guarded'],result.gap,atol=1e-10)
            rows.append(dict(panel=panel,window=label,scheduled=len(block),days=len(matched),
                             matched_sides=int(matched.matched.sum()),**mae,
                             gap=result.gap,low95=result.lo,high95=result.hi,
                             descriptive=bool(check.iloc[0].descriptive)))
    return pd.DataFrame(rows)


def scale(frame):
    """Use a linear axis that always includes zero and all six confidence intervals."""
    low = min(0.,frame.low95.min(),frame.gap.min())
    high = max(0.,frame.high95.max(),frame.gap.max())
    span = max(high-low,1e-8)
    base = 10.**np.floor(np.log10(span/5))
    step = next(x*base for x in (1,2,2.5,5,10) if x*base>=span/5)
    ticks = np.arange(np.floor(low/step),np.ceil(high/step)+1)*step
    left = low-.07*span
    right = high+.07*span
    return (lambda v:226+289*(v-left)/(right-left)), [t for t in ticks if left<=t<=right]


def axes(f, frame, top, bottom):
    px, ticks = scale(frame)
    for tick in ticks:
        x = px(tick)
        f.line(x,top,x,bottom,INK if tick==0 else RULE,1.3 if tick==0 else 1)
        f.text(x,bottom+16,f'{tick:g}',11,GRAY,align='middle')
    return px


def mark(f, px, row, y, color, square, decimals):
    a, b = px(row.low95), px(row.high95)
    f.line(a,y,b,y,color,1.9)
    for x in (a,b):
        f.line(x,y-5,x,y+5,color,1.4)
    f.point(px(row.gap),y,color,square,3.8)
    f.text(542,y+3.5,f'{row.gap:+.{decimals}f}',11,color,True)
    f.text(599,y+3.5,f'[{row.low95:+.{decimals}f}, {row.high95:+.{decimals}f}]',10.5,TEXT)


def risk_plot(frame):
    f = Figure('05','CONDITIONAL SIMULATIONS   /   TWO CALIBRATIONS',
               'Expected Shortfall under two market calibrations',
               'MLP minus optimised Heston in USD. Each pair compares the same position under different fitted dynamics.',410)
    f.key(29,115,'Development   /   '+frame.iloc[0].date,BLUE)
    f.key(298,115,'Confirmation   /   '+frame.iloc[1].date,ORANGE,True)
    f.text(542,115,'Gap and 95% interval',12,INK,True)
    px = axes(f,frame,137,342)
    for i,row in enumerate(frame.itertuples()):
        j,k = divmod(i,2)
        middle = 168+j*71
        if k==0:
            f.text(24,middle-2,row.position,13,INK,True)
            f.text(24,middle+15,('ES 95%   /   1 bp fee' if j==0 else
                           'ES 97.5%   /   '+('1 call' if j==1 else '3 calls')),11,GRAY)
        mark(f,px,row,middle+(11 if k else -11),ORANGE if k else BLUE,k,1)
    f.footer('Paired path bootstrap with 2,000 draws per calibration. Intervals omit uncertainty in the fitted parameters.')
    return f


def market_plot(frame):
    f = Figure('06','SPX MARKET   /   2023',
               'Pricing error with shared parameters and separate fits',
               'Session-average MAE gap in index points. Positive values mean the MLP is farther from the midpoint.',437)
    f.text(24,113,'Period',12,INK,True)
    f.text(148,113,'Days',12,INK,True)
    f.text(226,113,'MLP minus optimised Heston',12,INK,True)
    f.text(542,113,'Gap and 95% interval',12,INK,True)
    px = axes(f,frame,129,369)
    labels = {'full':'Full year','january':'January*','feb_dec':'February-December'}
    for i,row in enumerate(frame.itertuples()):
        j,k = divmod(i,3)
        y = 169+j*126+k*32
        if k==0:
            f.text(24,y-24,'Shared parameters' if j==0 else 'Separate refits',13,INK,True)
        f.text(24,y+4,labels[row.window],12,TEXT)
        f.text(162,y+4,row.days,12,INK,align='middle')
        mark(f,px,row,y,ORANGE if row.descriptive else (GREEN if j else BLUE),row.descriptive,2)
    f.footer('* January was previously seen. Compatible sides only. Paired five-session block bootstrap with 2,000 draws.')
    return f


def build(kind, folder=DEST, png=False):
    folder.mkdir(exist_ok=True, parents=True)
    name = NAMES[kind]
    table, render = ((confirmation_table,risk_plot) if kind=='confirmation' else (holdout_table,market_plot))
    frame = table()
    if len(frame)!=6 or not np.isfinite(frame[['low95','gap','high95']]).all().all():
        raise ValueError('Missing paired estimates')
    render(frame).save(folder,name)
    frame.to_csv(folder/(name+'.csv'),index=False,lineterminator='\n')
    if png:
        subprocess.run(['pdftoppm','-scale-to','2160','-singlefile','-png',
                        str(folder/(name+'.pdf')),str(folder/name)],check=True)
    return frame


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=list(NAMES))
    parser.add_argument('--png',action='store_true')
    args = parser.parse_args()
    print(build(args.kind,png=args.png).to_string(index=False))
