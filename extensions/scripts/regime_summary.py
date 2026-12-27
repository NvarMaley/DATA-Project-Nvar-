"""ANN02 paired summaries, conditional on the thirty selected calibrations.

Only frozen, complete, matching inputs can enter. The fast replay authenticates
all tables and recomputes accuracy from saved predictions. The per-law
regime_eval.py --verify also re-evaluates the networks and PDE diagnostics.
OpenAI Codex assisted with implementation.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import regime_eval as ev
from regime_eval import ann, require, sha

ID = ['law_index', 'date', 'year', 'group', 'vix']
KEY = ['subset', 'side', 'comparison']
METRICS = ('price', 'delta')
TABLES = (*ann.TABLES, 'audit', 'dates', 'groups', 'years')


def source(root):
    """Bind every input to its law, global freeze, design and evaluation receipt."""
    frozen = ev.require_freeze(root)
    roster = json.loads((ev.EXT/ev.GATE).read_bytes())['dates']
    files = {'predictions.npz', *(k+'.csv' for k in ann.TABLES)}
    receipts = {}
    for key in ev.INDICES:
        folder = root/key
        result = folder/'result'
        meta = result/'complete.json'
        record = json.loads(meta.read_bytes())
        require(record['stage']=='ANN02' and record['law_index']==int(key)
                and record['inputs']==ev.identity(folder)
                and set(record['files'])==files, 'Wrong result identity '+key)
        for name, digest in record['files'].items():
            require(sha(result/name)==digest, 'Changed law '+key+' '+name)
        receipts[key] = sha(meta)
    proof = dict(stage='ANN02', design=frozen['design_sha256'], freeze=sha(root/'freeze.json'),
                 gate=ev.GATE_SHA, aggregator=sha(Path(__file__)), receipts=receipts)
    return proof, roster


def retries(path, split):
    with np.load(path, allow_pickle=False) as z:
        stats = z[split+'_quadrature_retries']
    require(stats.shape==(2,) and stats.dtype.kind in 'iu' and stats[0]>=0
            and 0<=stats[1]<=4 and (stats[1]==0)==(stats[0]==0), 'Invalid refinement log')
    return {split+'_refined_panels':int(stats[0]), split+'_max_depth':int(stats[1])}


def law_tables(folder):
    result = folder/'result'
    tables = {k:pd.read_csv(result/(k+'.csv'),float_precision='round_trip') for k in ann.TABLES}
    pred = ev.load(result/'predictions.npz')
    require(pred['x'].shape==(1024,3) and pred['common'].shape==(1024,)
            and pred['common'].all() and pred['valid'].all(), 'Incomplete paired sample')
    np.testing.assert_array_equal(pred['common'], pred['valid'].all(0))
    np.testing.assert_array_equal(pred['in_support'], ~pred['ood'].any(1))
    require(0<pred['in_support'].sum()<1024, 'Missing support comparison')
    for name, expected in ann.scores(pred).items():
        pd.testing.assert_frame_equal(expected, tables[name], check_dtype=False,
                                      rtol=1e-10, atol=1e-12)
    diag, timing = tables['diagnostics'], tables['timing']
    require(tuple(diag.method)==ann.MODELS and tuple(timing.method)==ann.METHODS
            and tuple(diag.arm)==ann.ARMS*3
            and np.array_equal(diag.seed,np.repeat(ann.SEEDS,5)), 'Wrong diagnostics order')
    require(np.isfinite(diag.select_dtypes(include='number')).all().all()
            and diag.fd_n.eq(1024).all() and diag.fd_half_n.eq(1024).all(),
            'Incomplete derivative diagnostics')
    cost = timing[timing.method.isin(ann.MODELS)]
    require(cost.threads.eq(1).all() and timing.inference_seconds.gt(0).all()
            and cost[['train_seconds','cpu_seconds','peak_rss_mib']].gt(0).all().all(),
            'Invalid training resources')
    flags = pred['guarded_fallback']
    require(flags.shape==(1024,2) and flags.dtype.kind=='b', 'Invalid guarded fallback mask')
    audit = dict(scheduled=1024, common=int(pred['common'].sum()),
                 in_support=int(pred['in_support'].sum()),
                 out_of_support=int((~pred['in_support']).sum()),
                 guarded_call_fallback=int(flags[:,0].sum()),guarded_put_fallback=int(flags[:,1].sum()),
                 **retries(folder/'train.npz','train'), **retries(folder/'test.npz','test'))
    return tables, audit, pred['x']


def summarize(contrasts):
    """Average three within-seed paired gaps first. Always give each date one vote."""
    rows = contrasts[contrasts.seed.ne(0)].copy()
    expected = pd.MultiIndex.from_tuples(
        [(i,subset,side,label,seed,a,b) for i in range(30)
         for subset in ann.SUBSETS for side in ('C','P')
         for label,seed,a,b in ann.pairs() if seed])
    columns = ['law_index', *KEY, 'seed','first','reference']
    observed = pd.MultiIndex.from_frame(rows[columns])
    require(observed.is_unique and len(observed)==len(expected) and expected.isin(observed).all(),
            'Missing, repeated or unpaired seed contrast')
    labels = rows[ID].drop_duplicates()
    require(len(labels)==30 and labels.date.nunique()==30 and
            labels.groupby('group').size().to_dict()=={0:10,1:10,2:10},
            'Expected ten distinct dates per group')
    require(np.isfinite(rows[['price_gap','delta_gap']].to_numpy()).all()
            and rows.n.gt(0).all() and rows.groupby('subset').n.nunique().eq(1).all(),
            'Changing support or missing contrast')
    dates = rows.groupby(ID+KEY,as_index=False,sort=True).agg(
        n=('n','first'), seeds=('seed','size'),
        price_gap=('price_gap','mean'),delta_gap=('delta_gap','mean'))
    require(len(dates)==720 and dates.seeds.eq(3).all(),'Incomplete date averages')
    groups, years = [], []
    for values, frame in dates.groupby(KEY,sort=True):
        for g in (-1,0,1,2):
            cohort = frame if g==-1 else frame[frame.group==g]
            require(len(cohort)==(30 if g==-1 else 10),'Incomplete date cohort')
            for metric in METRICS:
                tag = dict(zip(KEY,values), group=g, metric=metric)
                x = cohort[metric+'_gap'].to_numpy()
                # No pooling of paths, contracts or training histories across laws.
                leave = (x.sum()-x)/(len(x)-1)
                groups.append(dict(**tag, dates=len(x), negative=int((x<0).sum()),
                    positive=int((x>0).sum()), ties=int((x==0).sum()), mean=x.mean(),
                    median=np.median(x), minimum=x.min(), maximum=x.max(),
                    loo_min=leave.min(), loo_max=leave.max()))
                if g in (-1,2):
                    for y in sorted(cohort.year.unique()):
                        keep = cohort.year.ne(y)
                        counts = cohort.loc[keep,'group'].value_counts()
                        years.append(dict(**tag, omitted_year=int(y), dates=int(keep.sum()),
                            n_low=int(counts.get(0,0)), n_mid=int(counts.get(1,0)),
                            n_high=int(counts.get(2,0)),
                            mean=x[keep.to_numpy()].mean() if keep.any() else np.nan))
    return dates, pd.DataFrame(groups), pd.DataFrame(years)


def aggregate(root, roster):
    combined = {k:[] for k in ann.TABLES}
    audits = []
    coordinates = None
    for key,row in zip(ev.INDICES,roster,strict=True):
        i = int(key)
        tag = dict(law_index=i,date=row['date'],year=int(row['date'][:4]),
                   group=row['group'],vix=row['vix'])
        tables, audit, x = law_tables(root/key)
        if coordinates is None:
            coordinates = x
        else:
            np.testing.assert_array_equal(x, coordinates)
        for name, frame in tables.items():
            combined[name].append(frame.assign(**tag)[ID+list(frame.columns)])
        audits.append(dict(**tag,**audit))
    out = {k:pd.concat(frames,ignore_index=True) for k,frames in combined.items()}
    out['audit'] = pd.DataFrame(audits)
    out['dates'], out['groups'], out['years'] = summarize(out['contrasts'])
    return out


def publish(root=ev.DEFAULT):
    root = Path(root)
    dest = root/'summary'
    require(not dest.exists(),'Summary exists. Use --verify.')
    inputs, roster = source(root)
    tables = aggregate(root, roster)
    with TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)/'summary'
        work.mkdir()
        for k in TABLES:
            tables[k].to_csv(work/(k+'.csv'),index=False)
        files = {p.name:sha(p) for p in sorted(work.iterdir())}
        require(source(root)[0]==inputs,'Input changed during aggregation')
        (work/'complete.json').write_text(json.dumps(dict(inputs=inputs,files=files),
                                                   sort_keys=True)+'\n')
        work.rename(dest)
    return tables


def review(root=ev.DEFAULT):
    root = Path(root)
    dest = root/'summary'
    inputs, roster = source(root)
    receipt = json.loads((dest/'complete.json').read_bytes())
    require(receipt['inputs']==inputs and set(receipt['files'])=={k+'.csv' for k in TABLES},
            'Wrong summary release')
    for name, digest in receipt['files'].items():
        require(sha(dest/name)==digest,'Changed summary '+name)
    expected = aggregate(root, roster)
    tables = {}
    for name, frame in expected.items():
        saved = pd.read_csv(dest/(name+'.csv'),float_precision='round_trip')
        pd.testing.assert_frame_equal(frame,saved,check_dtype=False,rtol=1e-11,atol=1e-12)
        tables[name] = saved
    return tables


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ev.DEFAULT)
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    result = (review if args.verify else publish)(args.root)
    print('ANN02 verified laws',len(result['audit']),'fits',len(result['diagnostics']))
