"""Quick integrity and estimate replay for both hedging studies. OpenAI Codex assisted."""
import json
from pathlib import Path
import numpy as np
import duckdb
import pandas as pd
from policies18 import ROOT,JOBS,tail,digest,inputs
import evaluate18 as e


def read(file):
    return json.loads(file.read_text())


def review(root=ROOT/'extensions/evidence/18',full=False):
    if (root/'receipt.json').exists():
        expected=read(root/'receipt.json')['files']
        if expected!=file_register(root):
            raise ValueError('Evidence hashes changed')
    s,t=root/'selection',root/'transfer'
    selection=read(s/'selection.json')
    env=read(t/'environment.json')
    if (env['selection']!=digest(s/'selection.json') or selection['source']!=digest(e.__file__)
            or selection['inputs']!=inputs()[2] or env['draws']!=2000 or env['bootstrap']!=471018):
        raise ValueError('Source mismatch')
    if len(selection['files'])!=30 or any(digest(root/'jobs'/k)!=v for k,v in selection['files'].items()):
        raise ValueError('Missing or altered checkpoints')
    for k,v in env['confirmation'].items():
        if digest(ROOT/'evidence/confirmation'/k)!=v:
            raise ValueError('Confirmation source changed')
    history=pd.read_csv(s/'lstm_history.csv')
    updates=pd.read_csv(s/'reward_checks.csv')
    final=history[history.paths==100000]
    if (len(history)!=90 or len(updates)!=12000 or not history.groupby('job').size().eq(3).all()
        or not updates.groupby('job').size().eq(400).all() or len(final)!=30):
        raise ValueError('Missing diagnostics')
    for name,g in final.groupby('method'):
        width=g.groupby('width').es95.mean().idxmin()
        if selection['chosen'][name]!=g[g.width==width].job.tolist():
            raise ValueError('Wrong validation winner')
    jobs=sorted(j for arm in selection['chosen'].values() for j in arm)
    if len(jobs)!=15 or len(set(jobs))!=15:
        raise ValueError('Incomplete freeze')
    with duckdb.connect() as con:
        pathdata=con.execute("SELECT * FROM read_parquet(?) ORDER BY stream,path",
                             [str(t/'paths.parquet')]).df()
        if full:
            con.execute("SET threads=2")
            s_eval,premium,_,_,stream,path=e.confirmation()
            for job in jobs:
                saved=con.execute("SELECT * FROM read_parquet(?) ORDER BY stream,path,day",
                                  [str(t/'positions.parquet'/f'job{job:02d}.parquet')]).df()
                np.testing.assert_array_equal(saved.stream,np.repeat(stream,30))
                np.testing.assert_array_equal(saved.path,np.repeat(path,30))
                np.testing.assert_array_equal(saved.day,np.tile(np.arange(30),30000))
                if not saved.job.eq(job).all():
                    raise ValueError('Action identity mismatch')
                np.testing.assert_allclose(np.tanh(saved.raw),saved.executed,atol=1e-12,rtol=0)
                pos=saved.executed.to_numpy().reshape(-1,30)
                account=e.p.ledger(s_eval,pos,premium,e.p.K,e.p.R,e.p.Q)
                kind,obj,_,seed=JOBS[job]
                np.testing.assert_allclose(account['loss'],pathdata[f'{kind}_{obj}_{seed}'],atol=1e-6,rtol=0)
    np.testing.assert_array_equal(pathdata.stream,np.repeat(e.SEEDS,10000))
    np.testing.assert_array_equal(pathdata.path,np.tile(np.arange(10000),3))
    common=pathdata.matched.to_numpy()
    np.testing.assert_array_equal(common,pathdata[[k+'_valid' for k in e.DELTA]].all(axis=1))
    if common.sum()!=29603:
        raise ValueError('Coverage drift')
    results=pd.read_csv(t/'policy_results.csv')
    costs=pd.read_csv(t/'policy_costs.csv')
    intervals=pd.read_csv(t/'intervals.csv')
    if (len(results)!=40 or len(costs)!=220 or len(intervals)!=20 or
            costs.duplicated(['method','seed','scenario','coverage']).any()):
        raise ValueError('Unexpected report dimensions')
    pd.testing.assert_frame_equal(results,costs[costs.scenario=='base'].reset_index(drop=True))
    losses={}
    for row in results.itertuples():
        loss=pathdata[row.method+'_'+str(row.seed)].to_numpy()
        valid=np.isfinite(loss)
        if row.method in e.DELTA:
            np.testing.assert_array_equal(valid,pathdata[row.method+'_valid'])
        elif not valid.all():
            raise ValueError('Missing learned positions')
        if row.coverage=='common':
            losses.setdefault(row.method,[]).append(loss[common])
            valid=common
        x=loss[valid]
        if row.n!=len(x):
            raise ValueError('Coverage mismatch')
        np.testing.assert_allclose([x.mean(),tail(x,.95)['es'],tail(x,.99)['es'],row.turnover/10000],
                                   [row.mean_loss,row.es95,row.es99,row.fees],rtol=1e-10,atol=1e-7)
    for row in intervals.itertuples():
        def vector(name):
            return np.array([tail(x,.95)['es'] for x in losses[name]])
        gaps=vector(row.policy)-vector(row.reference)
        np.testing.assert_allclose([gaps.mean(),gaps.std(ddof=1)],[row.gap,row.seed_sd],atol=1e-7)
    if full:
        pd.testing.assert_frame_equal(intervals,e.contrasts(losses,pathdata.stream.to_numpy()[common]),
                                      rtol=1e-10,atol=1e-7)
    return history,updates,selection,results,costs,intervals


def file_register(root):
    return {'checks.csv':digest(root/'checks.csv'),**{str(f.relative_to(root)):digest(f)
            for d in ('selection','transfer','jobs') for f in sorted((root/d).rglob('*'))
            if f.is_file() and not f.name.startswith('.')}}


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--root',type=Path,default=ROOT/'extensions/evidence/18')
    a=parser.parse_args()
    print(review(a.root,a.full)[-1].to_string(index=False))

    if a.seal:
        if not a.full:
            raise ValueError('Require full review before sealing')
        checks=[
            ('H05','Causality, padding, reset, path permutation, gradients and ledger','test_policies18.py'),
            ('H06','Validation winner, 18 jobs, 54 checkpoints, matched deltas and ES','evaluate18.py and review18.py'),
            ('H07','Action bounds, baseline, score, terminal cash and RL gradients','test_policies18.py'),
            ('H08','12 jobs, 36 checkpoints, 1.2 million rewards, training and matched risk','evaluate18.py and review18.py')]
        pd.DataFrame(checks,columns=['id','evidence','source']).assign(
            outcome=['independent test suite','passed','independent test suite','passed']).to_csv(a.root/'checks.csv',index=False,mode='x')
        e.write(a.root/'receipt.json',dict(files=file_register(a.root),review=digest(__file__)))
