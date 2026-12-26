"""Compact final policies, with no intermediate checkpoint dependency. OpenAI Codex assisted."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
import policies18 as p
import evaluate18 as e
from review18 import read,review,file_register

ROOT=p.ROOT/'extensions/evidence/18'
PUBLIC=['checks.csv','selection/lstm_history.csv','selection/reward_checks.csv','selection/training.json',
        'selection/selection.json','transfer/environment.json','transfer/intervals.csv',
        'transfer/paths.parquet','transfer/policy_costs.csv','transfer/policy_results.csv','final.npz']


def checksums(root):
    return {f:p.digest(root/f) for f in PUBLIC}


def export(root):
    if file_register(root)!=read(root/'receipt.json')['files']:
        raise ValueError('Unverified private archive')
    chosen=read(root/'selection/selection.json')['chosen']
    arrays={}
    for jobs in chosen.values():
        for job in jobs:
            with np.load(root/'jobs'/f'{job:02d}.npz') as data:
                for name,v in dict(scale=data['scale'],**e.weights(data)).items():
                    arrays[f'{job}_{name}']=v
    p.save(root/'final.npz',arrays)
    e.write(root/'public.json',dict(files=checksums(root),private_receipt=p.digest(root/'receipt.json')))


def replay(root=ROOT,full=False):
    if read(root/'public.json')['files']!=checksums(root):
        raise ValueError('Compact evidence changed')
    s,t=root/'selection',root/'transfer'
    selection=read(s/'selection.json')
    env=read(t/'environment.json')
    if (env['selection']!=p.digest(s/'selection.json') or selection['source']!=p.digest(e.__file__)
        or selection['inputs']!=p.inputs()[2] or env['draws']!=2000 or env['bootstrap']!=471018):
        raise ValueError('Source mismatch')
    for k,v in env['confirmation'].items():
        if p.digest(p.ROOT/'evidence/confirmation'/k)!=v:
            raise ValueError('Confirmation source changed')
    history=pd.read_csv(s/'lstm_history.csv')
    updates=pd.read_csv(s/'reward_checks.csv')
    final=history[history.paths==100000]
    if len(history)!=90 or len(updates)!=12000 or len(final)!=30 or not final.job.is_unique:
        raise ValueError('Incomplete selection')
    for name,g in final.groupby('method'):
        width=g.groupby('width').es95.mean().idxmin()
        if selection['chosen'][name]!=g[g.width==width].job.tolist():
            raise ValueError('Wrong validation winner')
    results=pd.read_csv(t/'policy_results.csv')
    costs=pd.read_csv(t/'policy_costs.csv')
    intervals=pd.read_csv(t/'intervals.csv')
    if len(results)!=40 or len(costs)!=220 or len(intervals)!=20:
        raise ValueError('Missing evidence')
    pd.testing.assert_frame_equal(results,costs[costs.scenario=='base'].reset_index(drop=True))
    with duckdb.connect() as con:
        paths=con.execute('SELECT * FROM read_parquet(?) ORDER BY stream,path',[str(t/'paths.parquet')]).df()
    np.testing.assert_array_equal(paths.stream,np.repeat(e.SEEDS,10000))
    np.testing.assert_array_equal(paths.path,np.tile(np.arange(10000),3))
    common=paths.matched.to_numpy()
    np.testing.assert_array_equal(common,paths[[name+'_valid' for name in e.DELTA]].all(1))
    if common.sum()!=29603:
        raise ValueError('Mask mismatch')
    if full:
        spot,premium,delta,original,stream,path=e.confirmation()
        for name,x in zip(e.DELTA,original):
            np.testing.assert_allclose(paths[name+'_-1'],x,atol=1e-6,rtol=0,equal_nan=True)
        with np.load(root/'final.npz') as data:
            for name,jobs in selection['chosen'].items():
                for job in jobs:
                    prefix=f'{job}_'
                    network={k[len(prefix):]:data[k] for k in data.files if k.startswith(prefix)}
                    raw,pos,account=p.replay(spot,premium,network.pop('scale'),network)
                    seed=p.JOBS[job][-1]
                    np.testing.assert_allclose(account['loss'],paths[name+'_'+str(seed)],atol=1e-6,rtol=0)
    losses={}
    for row in results.itertuples():
        x=paths[row.method+'_'+str(row.seed)].to_numpy()
        if row.method in e.DELTA:
            np.testing.assert_array_equal(np.isfinite(x),paths[row.method+'_valid'])
        elif not np.isfinite(x).all():
            raise ValueError('Policy coverage')
        if row.coverage=='common':
            x=x[common]
            losses.setdefault(row.method,[]).append(x)
        else:
            x=x[np.isfinite(x)]
        np.testing.assert_allclose([len(x),x.mean(),p.tail(x,.95)['es'],p.tail(x,.99)['es'],row.turnover/10000],
                                   [row.n,row.mean_loss,row.es95,row.es99,row.fees],atol=1e-7,rtol=0)
    for row in intervals.itertuples():
        def estimates(name):
            return np.array([p.tail(x,.95)['es'] for x in losses[name]])
        gap=estimates(row.policy)-estimates(row.reference)
        np.testing.assert_allclose([gap.mean(),gap.std(ddof=1)],[row.gap,row.seed_sd],atol=1e-7,rtol=0)
    if full:
        pd.testing.assert_frame_equal(intervals,e.contrasts(losses,stream[common]),rtol=1e-10,atol=1e-7)
    return history,updates,selection,results,costs,intervals


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--export',action='store_true',help='Maintainer step after full training review')
    a=parser.parse_args()
    if a.export:
        export(a.root)
    print(replay(a.root,a.full)[-1].to_string(index=False))
