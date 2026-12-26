"""Validation-only selection, then frozen policy transfer. OpenAI Codex assisted."""
import argparse
import json
import time
import os
from pathlib import Path
import numpy as np
import pandas as pd
import duckdb
import policies18 as p

SEEDS=np.arange(371005,371008)
DELTA=['scalar','guarded','MLP']


def write(file,value):
    with file.open('x') as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)


def weights(data,count=100000):
    prefix=f'{count}_'
    return {k[len(prefix):]:data[k] for k in data.files if k.startswith(prefix)}


def select(jobs,out):
    params,premium,hashes=p.inputs()
    valid=p.block(params,1,0)
    expected=p.scaler(p.block(params,0,0))
    rows=[]
    rewards=[]
    files={}
    training=[]
    scales={}
    rl_paths=np.vstack([p.block(params,0,i) for i in range(10)])
    for job,(arm,obj,width,seed) in enumerate(p.JOBS):
        file=jobs/f'{job:02d}.npz'
        files[file.name]=p.digest(file)
        with np.load(file) as z:
            m=json.loads(z['meta'].item())
            if (m['job']!=job or tuple(m['arm'])!=p.JOBS[job] or m['inputs']!=hashes or
                [r['paths'] for r in m['checkpoints']]!=list(p.CHECKS)):
                raise ValueError(f'Input mismatch in job {job}')
            updates=np.array(m['updates'])
            if updates.shape!=(400,4) or not np.isfinite(updates).all():
                raise ValueError('Incomplete updates')
            np.testing.assert_array_equal(updates[:,0],np.arange(1,401))
            np.testing.assert_allclose(z['scale'],expected,rtol=1e-12,atol=1e-12)
            training.append({k:v for k,v in m.items() if k not in ('updates','host')})
            for step,(_,cost,norm,threshold) in enumerate(updates):
                sat=None
                if arm=='rl':
                    u=z[f'u{step}']
                    reward=z[f'reward{step}']
                    if u.shape!=(250,30) or reward.shape!=(250,) or not np.isfinite(u).all():
                        raise ValueError('Inconsistent RL episode log')
                    np.testing.assert_allclose(-reward.mean(),cost,rtol=1e-11,atol=1e-12)
                    pos=np.tanh(u)
                    realised=p.ledger(rl_paths[250*step:250*(step+1)],pos,premium,p.K,p.R,p.Q)['loss']/10000
                    expected_cost=(threshold+20*np.maximum(0,realised-threshold)
                                   if obj=='es' else realised**2)
                    np.testing.assert_allclose(-reward,expected_cost,rtol=1e-9,atol=1e-9)
                    sat=float((abs(pos)>.99).mean())
                rewards.append(dict(job=job,step=step+1,mean_reward=-cost,gradient_norm=norm,
                                    clipped=norm>5,saturation=sat,threshold=threshold if obj=='es' else None))
            for r in m['checkpoints']:
                count=r['paths']
                w=weights(z,count)
                if sum(v.size for v in w.values())!=m['parameters']:
                    raise ValueError('Bad checkpoint')
                _,_,account=p.replay(valid,premium,z['scale'],w)
                np.testing.assert_allclose(z[f'loss{count}'],account['loss'],atol=1e-6,rtol=0)
                np.testing.assert_allclose(z[f'turnover{count}'],account['turnover'].sum(1)*100,atol=1e-5,rtol=0)
                np.testing.assert_allclose(r['es95'],p.tail(account['loss'],.95)['es'],atol=1e-6,rtol=0)
                rows.append(dict(job=job,method=arm+'_'+obj,width=width,seed=seed,
                                 parameters=m['parameters'],flagged=r['saturate']>.5,**r))
                if count==100000 and obj=='es':
                    scales[str(job)]=r['threshold']
    history=pd.DataFrame(rows)
    final=history[history.paths==100000]
    chosen={}
    for name,group in final.groupby('method'):
        width=int(group.groupby('width').es95.mean().idxmin())
        chosen[name]=group[group.width==width].job.tolist()
    history.to_csv(out/'lstm_history.csv',index=False)
    pd.DataFrame(rewards).to_csv(out/'reward_checks.csv',index=False)
    write(out/'training.json',training)
    write(out/'selection.json',dict(chosen=chosen,files=files,thresholds=scales,
                                    source=p.digest(__file__),inputs=hashes))


def confirmation():
    root=p.ROOT/'evidence/confirmation'
    params=json.loads((root/'params.json').read_text())
    if params['date']!='2023-02-01' or params['freeze_sha256']!=p.digest(p.ROOT/'evidence/G1/release.json'):
        raise ValueError('G1 identity mismatch')
    with np.load(root/'deltas.npz') as d,np.load(root/'hedge16.npz') as h:
        if d['params_sha256'].item()!=p.digest(root/'params.json'):
            raise ValueError('Invalid path source')
        for arr in (d,h):
            np.testing.assert_array_equal(arr['seeds'],np.repeat(SEEDS,10000))
            np.testing.assert_array_equal(arr['path'],np.tile(np.arange(10000),3))
        spots=np.vstack([next(p.coupled_paths(p.K,params['params'],p.R,p.Q,int(seed)))[1] for seed in SEEDS])
        delta=d['delta']
        np.testing.assert_array_equal(np.argwhere(~np.isfinite(delta[:2])),h['rejected'])
        return spots,float(h['premium'].item()),delta,h['losses'][:,0,1],h['seeds'],h['path']


def upper(x):
    """Empirical ES95 over rows, including a fractional boundary observation."""
    k=x.shape[1]*.05
    m=int(np.ceil(k))
    ranked=np.partition(x,-m,axis=1)[:,-m:]
    return (ranked.sum(1)-(m-k)*ranked[:,0])/k


def contrasts(losses,streams,draws=2000):
    rng=np.random.default_rng(471018)
    groups=[np.flatnonzero(streams==s) for s in np.unique(streams)]
    estimates={name:np.zeros((draws+1,len(arr))) for name,arr in losses.items()}
    for name,arr in losses.items():
        estimates[name][0]=[p.tail(x,.95)['es'] for x in arr]
    for left in range(1,draws+1,16):
        n=min(draws+1-left,16)
        idx=np.column_stack([rng.choice(group,(n,len(group))) for group in groups])
        for name,arr in losses.items():
            for j,x in enumerate(arr):
                estimates[name][left:left+n,j]=upper(x[idx])
    rows=[]
    pairs=[(a+'_'+b,d) for a,b in p.ARMS for d in DELTA]
    pairs += [('rl_es','lstm_es'),('lstm_es','ff_es'),('lstm_es','lstm_mse'),
              ('rl_es','rl_mse'),('rl_mse','lstm_mse')]
    for a,b in pairs:
        diff=estimates[a]-estimates[b]
        gap=diff.mean(1)
        lo,hi=np.quantile(gap[1:],[.025,.975])
        rows.append(dict(policy=a,reference=b,gap=gap[0],low=lo,high=hi,
                         seed_sd=diff[0].std(ddof=1),n=len(streams),draws=draws))
    return pd.DataFrame(rows)


def parquet(table,file):
    with duckdb.connect() as con:
        con.register('panel',table)
        con.execute("COPY panel TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",[str(file)])


def transfer(jobs,out,selected):
    freeze=json.loads((selected/'selection.json').read_text())
    if freeze['source']!=p.digest(__file__) or freeze['inputs']!=p.inputs()[2]:
        raise ValueError('Selection changed')
    if freeze['files']!={f'{j:02d}.npz':p.digest(jobs/f'{j:02d}.npz') for j in range(30)}:
        raise ValueError('Checkpoint files changed')
    history=pd.read_csv(selected/'lstm_history.csv')
    final=history[history.paths==100000]
    if len(final)!=30 or not final.job.is_unique:
        raise ValueError('Incomplete selection')
    chosen={}
    for name,group in final.groupby('method'):
        width=int(group.groupby('width').es95.mean().idxmin())
        chosen[name]=group[group.width==width].job.tolist()
    if chosen!=freeze['chosen'] or len(chosen)!=5:
        raise ValueError('Validation selection changed')
    s,premium,delta,original,streams,path=confirmation()
    keep=np.isfinite(delta).all(axis=(0,2))
    if keep.sum()!=29603:
        raise ValueError('Unexpected matched coverage')
    controls=dict(zip(DELTA,delta))
    controls.update(unhedged=np.zeros_like(delta[0]),half=np.full_like(delta[0],.5))
    rows=[]
    losses={}
    positions=out/'positions.parquet'
    positions.mkdir()
    ids=dict(stream=streams,path=path,matched=keep)
    pathdata=pd.DataFrame(ids)
    for name in DELTA:
        pathdata[name+'_valid']=np.isfinite(controls[name]).all(1)

    def report(name,seed,job,scenario,valid,account,raw,pos,seconds):
        loss=account['loss']
        trades=np.diff(np.pad(raw,((0,0),(1,1))),axis=1)
        raw_notional=100*(abs(trades)*s[valid]).sum(1)
        if scenario=='base':
            losses.setdefault(name,[]).append(loss[keep[valid]])
            column=name+'_'+str(seed)
            pathdata[column]=np.nan
            pathdata.loc[valid,column]=loss
        for label,mask in [('available',np.ones(len(loss),bool)),('common',keep[valid])]:
            rows.append(dict(method=name,seed=seed,job=job,scenario=scenario,coverage=label,
                             n=int(mask.sum()),mean_loss=loss[mask].mean(),
                             es95=p.tail(loss[mask],.95)['es'],es99=p.tail(loss[mask],.99)['es'],
                             fees=100*account['fees'][mask].sum(1).mean(),
                             turnover=100*account['turnover'][mask].sum(1).mean(),
                             raw_turnover=raw_notional[mask].mean(),
                             saturation=(abs(pos[mask])>.99).mean(),seconds=seconds))

    for name,base in controls.items():
        valid=np.isfinite(base).all(1)
        for scenario,fee in [('base',1),('zero',0),('five',5),('delay',1)]:
            start=time.perf_counter()
            pos=base[valid]
            if scenario=='delay':
                pos=np.pad(pos[:,:-1],((0,0),(1,0)))
            account=p.ledger(s[valid],pos,premium,p.K,p.R,p.Q,fee_bps=fee)
            if name in DELTA and scenario=='base':
                expected=original[DELTA.index(name)]
                np.testing.assert_array_equal(valid,np.isfinite(expected))
                np.testing.assert_allclose(account['loss'],expected[valid],atol=1e-6,rtol=0)
            report(name,-1,-1,scenario,valid,account,pos,pos,time.perf_counter()-start)
    for name,chosen in freeze['chosen'].items():
        for job in chosen:
            seed=p.JOBS[job][3]
            with np.load(jobs/f'{job:02d}.npz') as z:
                w=weights(z)
                scale=z['scale']
            valid=np.ones(len(s),bool)
            for scenario,fee in [('base',1),('zero',0),('five',5),('delay',1),('fixed_zero',0),('fixed_five',5)]:
                start=time.perf_counter()
                if scenario.startswith('fixed'):
                    raw,pos=base_raw,base_pos
                    account=p.ledger(s,pos,premium,p.K,p.R,p.Q,fee_bps=fee)
                else:
                    raw,pos,account=p.replay(s,premium,scale,w,fee,scenario=='delay')
                    if scenario=='delay':
                        raw=np.pad(raw[:,:-1],((0,0),(1,0)))
                elapsed=time.perf_counter()-start
                if scenario=='base':
                    base_raw,base_pos=raw,pos
                    table=pd.DataFrame(dict(stream=np.repeat(streams,30),path=np.repeat(path,30),
                                            day=np.tile(np.arange(30),len(path)),job=job,
                                            raw=raw.ravel(),executed=pos.ravel()))
                    parquet(table,positions/f'job{job:02d}.parquet')
                report(name,seed,job,scenario,valid,account,raw,pos,elapsed)
            print(name,job,flush=True)
    parquet(pathdata,out/'paths.parquet')
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'policy_costs.csv',index=False)
    frame[frame.scenario=='base'].to_csv(out/'policy_results.csv',index=False)
    contrasts(losses,streams[keep]).to_csv(out/'intervals.csv',index=False)
    write(out/'environment.json',dict(selection=p.digest(selected/'selection.json'),premium=premium,
            seeds=SEEDS.tolist(),bootstrap=471018,draws=2000,fee_bp=1,days=30,K=p.K,R=p.R,Q=p.Q,
            confirmation={k:p.digest(p.ROOT/'evidence/confirmation'/k)
                          for k in ('params.json','hedge16.npz','deltas.npz')}))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('action',choices=['select','transfer'])
    args.add_argument('--jobs',type=Path,required=True)
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--selected',type=Path)
    a=args.parse_args()
    partial=a.out.with_name(a.out.name+'.partial')
    if a.out.exists():
        raise FileExistsError(a.out)
    partial.mkdir(parents=True)
    if a.action=='select':
        select(a.jobs,partial)
    elif a.selected:
        transfer(a.jobs,partial,a.selected)
    else:
        args.error('--selected required for transfer')
    os.rename(partial,a.out)
