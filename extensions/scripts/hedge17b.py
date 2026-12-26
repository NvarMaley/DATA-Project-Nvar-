"""Frozen multi-date hedge worker. OpenAI Codex assisted.

The coordinator verifies the dated selection and upstream releases before
issuing the SHA-256 of gate.json. This worker only needs the signed-off
manifest and the files in source(). No model training or recalibration.
"""
import argparse
from dataclasses import replace
from datetime import date
from hashlib import sha256
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from gp_core import ROOT, EXT, compiler, digest, encode, environment, local, publish
from spxv2.hedge_ledger import coupled_paths, ledger
from spxv2.heston_batch import guarded, legal
from spxv2.heston_cases import Option
from spxv2.heston_scalar import adaptive
from spxv2.mlp_fit import reload_trial
from spxv2.synthetic_design import BOX, support

OUT = EXT/'evidence/17b'
MODEL = ROOT/'evidence/mlp/14.npz'
K, RATE, CARRY = 2500., .03, .015
POLICIES = ('scalar', 'guarded', 'mlp', 'projection1', 'projection2')
BUMPS = (1e-6, 2e-6)
N, DAYS = 250, 30


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source():
    files = ['python.sh', 'config/acceptance.json', 'evidence/mlp/14.npz',
             'extensions/scripts/gp_core.py', 'extensions/scripts/hedge17b.py']
    files += ['src/spxv2/'+f for f in ('__init__.py','stage.py','hedge_ledger.py',
              'heston_cases.py','heston_scalar.py','heston_callback.cpp','heston_batch.py',
              'synthetic_design.py','mlp_design.py','mlp_fit.py')]
    return {f:digest(ROOT/f) for f in files}


def read_gate(path, sha):
    raw = Path(path).read_bytes()
    require(sha256(raw).hexdigest() == sha, 'Wrong gate digest')
    gate = json.loads(raw)
    files = source()
    require(gate['source'] == files, 'Changed worker or inputs')
    require(files['evidence/mlp/14.npz'] ==
            'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db', 'Wrong model')
    dates = gate['dates']
    require(len(dates) == 30, 'Expected 30 selected dates')
    keys = [r['date'] for r in dates]
    require(keys == sorted(set(keys)), 'Dates must be unique and chronological')
    require(sorted(r['group'] for r in dates) == [0]*10+[1]*10+[2]*10, 'Unbalanced groups')
    for row in dates:
        day = date.fromisoformat(row['date'])
        require(day.isoformat()==row['date'] and 2010<=day.year<=2022, 'Out-of-scope date')
        p = np.asarray(row['params'], dtype=float)
        require(p.shape==(5,) and np.isfinite(p).all() and
                ((p>=BOX[:,0]-1e-12)&(p<=BOX[:,1]+1e-12)).all(), 'Invalid calibration')
    return dates


def identity(i):
    require(type(i) is int and 0<=i<3600, 'Invalid block index')
    d, within = divmod(i,120)
    stream, block = divmod(within,40)
    return dict(job=i,index=d,stream=stream,block=block,seed=571100+3*d+stream)


def price(option, cc):
    """Primary scalar evaluation, one tighter retry, then explicit rejection."""
    for tight in (False, True):
        try:
            result = adaptive(option,cc,tight=tight)
            if not result['warnings'] and legal(option,result['price'],result['delta']):
                return result['price'], result['delta'], int(tight)
        except (ArithmeticError, ValueError):
            continue
    return np.nan, np.nan, 2


def empty(i):
    ids = identity(i)
    return dict(seed=ids['seed'], stream=ids['stream'], path=ids['block']*N+np.arange(N),
                loss=np.full((5,N),np.nan), fees=np.full((5,N),np.nan), premium=np.nan,
                flags=np.full((5,N,DAYS),2,np.uint8), fallback=np.zeros((N,DAYS),bool),
                outside=np.zeros((N,DAYS),bool), zero=np.zeros((N,DAYS),bool),
                bump_diff=np.full((N,DAYS),np.nan), error=np.zeros(5))


def compute(i, row, cc, model):
    """Return status and arrays. Flags 0/1/2 indicate accepted/retried/unavailable.

    Projection flags include the base price's status. All-false state masks
    for a failed block are placeholders and must not enter state counts.
    """
    p = row['params']
    result = empty(i)
    initial = Option('0',K,K,DAYS/365,RATE,CARRY,*p,'C')
    premium,d0,first = price(initial,cc)
    if first==2:
        return 'invalid_premium',result
    result['premium'] = premium
    ids = result['path']
    try:
        steps,s,v = next(coupled_paths(K,p,RATE,CARRY,result['seed'],int(ids[-1])+1))
    except ArithmeticError:
        return 'simulation_failure',result
    require(steps==DAYS, 'Unexpected grid')
    spot,raw = s[ids],v[ids]
    if (spot<=0).any():
        return 'simulation_failure',result
    position = np.full((5,N,DAYS),np.nan)
    flags = result['flags']
    for t in range(DAYS):
        n = N if t else 1
        x = np.column_stack((spot[:n,t],np.full(n,K),np.full(n,(DAYS-t)/365),
                np.full(n,RATE),np.full(n,CARRY),np.maximum(0.,raw[:n,t]),np.tile(p[1:],(n,1))))
        result['outside'][:,t] = support(x).any(axis=1)
        result['zero'][:,t] = x[:,5]==0
        options = [Option(str(j),*values,'C') for j,values in enumerate(x)]
        fast,events,_ = guarded(options,cc)
        for event in events:
            result['fallback'][int(event[0]),t] = True
        neural = model(x,'C')[1]
        valid = np.isfinite(neural)
        position[2,:,t] = np.where(valid,neural,np.nan)
        flags[2,:,t] = np.where(valid,0,2)
        for j,o in enumerate(options):
            if fast[j]['valid']:
                position[1,j,t] = fast[j]['delta']
                flags[1,j,t] = int(result['fallback'][j,t])
            base,d,flag = price(o,cc) if t else (premium,d0,first)
            flags[0,j,t] = flag
            if flag==2:
                continue
            position[0,j,t] = d
            for k,bump in enumerate(BUMPS,3):
                shifted,_,retry = price(replace(o,v0=o.v0+bump),cc)
                if retry!=2:
                    h = d+p[4]*p[3]*(shifted-base)/(bump*o.spot)
                    if np.isfinite(h):
                        position[k,j,t] = h
                        flags[k,j,t] = max(flag,retry)
        if not t:
            position[:,:,0] = position[:,0:1,0]
            flags[:,:,0] = flags[:,0:1,0]
            result['fallback'][:,0] = result['fallback'][0,0]
    result['bump_diff'] = np.abs(position[3]-position[4])
    for k,positions in enumerate(position):
        keep = np.isfinite(positions).all(axis=1)
        if not keep.any():
            continue
        def account(fee):
            return ledger(spot[keep],positions[keep],premium,K,RATE,CARRY,fee_bps=fee)
        gross,net = account(0.),account(1.)
        result['loss'][k,keep] = net['loss']
        # Accumulate the dated fees at funding rates, including liquidation.
        fees = net['fees'] @ np.exp(RATE*np.arange(DAYS,-1,-1)/365)*100
        result['fees'][k,keep] = fees
        err = max(np.abs(net['loss']-gross['loss']-fees).max(),
                  *(np.abs(x['discrepancy']).max() for x in (gross,net)))
        require(err<=1e-6,'Cash reconciliation failed')
        result['error'][k] = err
    return 'ok',result


def validate(data, i, sha, row):
    """Check path identities, status propagation and terminal missingness."""
    template = empty(i)
    require(set(data)==set(template)|{'meta'}, 'Unexpected block fields')
    meta = json.loads(data['meta'].item())
    expected = dict(identity(i),gate=sha,date=row['date'],group=row['group'])
    require(all(meta.get(k)==v for k,v in expected.items()), 'Wrong block identity')
    status = meta['status']
    require(status in ('ok','invalid_premium','simulation_failure'), 'Unknown block status')
    require(np.isfinite(meta['seconds']) and meta['seconds']>0 and
            np.isfinite(meta['compile_seconds']) and meta['compile_seconds']>=0 and
            meta['compiler'] and isinstance(meta['environment'],dict), 'Missing worker provenance')
    for k,example in template.items():
        values = data[k]
        require(values.shape==np.shape(example) and values.dtype.kind==np.asarray(example).dtype.kind,
                'Wrong shape or type for '+k)
        if k in ('seed','stream','path'):
            np.testing.assert_array_equal(values,example)
        if status!='ok' and k!='premium':
            np.testing.assert_array_equal(values,example)
    premium = data['premium'].item()
    require(np.isnan(premium) if status=='invalid_premium' else np.isfinite(premium) and 0<=premium<=K,
            'Invalid premium')
    flags = data['flags']
    require((flags<=2).all() and not (flags[2]==1).any(), 'Invalid status')
    if status=='ok':
        require(flags[0,0,0]!=2 and np.array_equal(flags[1]!=0,data['fallback'])
                and (flags[3:]>=flags[0]).all(), 'Inconsistent retries or projection')
        for k in ('flags','outside','zero','fallback','bump_diff'):
            first = data[k][...,0]
            np.testing.assert_array_equal(first,np.broadcast_to(first[...,:1],first.shape))
    for k,mask in (('loss',(flags==2).any(2)),('fees',(flags==2).any(2)),
                   ('bump_diff',(flags[3:]==2).any(0))):
        np.testing.assert_array_equal(np.isnan(data[k]),mask)
        require(np.isfinite(data[k][~mask]).all() and
                (k=='loss' or (data[k][~mask]>=0).all()), 'Invalid '+k)
    require(((data['error']>=0)&(data['error']<=1e-6)).all(),'Invalid cash reconciliation')
    return meta


def verify(path, i, sha, *, gatefile=None):
    path = Path(path)
    if gatefile is None:
        candidate = path.parent.parent/'gate.json'
        gatefile = candidate if candidate.is_file() else OUT/'gate.json'
    row = read_gate(gatefile,sha)[identity(i)['index']]
    require(not path.is_symlink(),'Symbolic job path')
    with np.load(path,allow_pickle=False) as z:
        return validate(dict(z),i,sha,row)


def run(out, sha, jobs):
    out = local(out)
    rows = read_gate(out/'gate.json',sha)
    require(jobs and len(set(jobs))==len(jobs),'Empty or duplicated assignment')
    tasks = [identity(i) for i in jobs]
    cc = model = None
    for task in tasks:
        i = task['job']
        path = out/'jobs'/f'{i:04d}.npz'
        if not path.exists():
            if cc is None:
                cc,model = compiler(out),reload_trial(MODEL)
            start = perf_counter()
            row = rows[task['index']]
            status,data = compute(i,row,cc,model)
            meta = dict(task,gate=sha,date=row['date'],group=row['group'],status=status,
                        seconds=perf_counter()-start,compiler=cc.compiler,compile_seconds=cc.cost,
                        environment=environment())
            buf = io.BytesIO()
            np.savez_compressed(buf,**data,meta=encode(meta).decode())
            with np.load(io.BytesIO(buf.getvalue()),allow_pickle=False) as z:
                validate(dict(z),i,sha,row)
            publish(path,buf.getvalue())
        record = verify(path,i,sha,gatefile=out/'gate.json')
        print(i,record['status'],digest(path),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--sha',required=True)
    cli.add_argument('--jobs',nargs='+',type=int,required=True)
    args = cli.parse_args()
    run(args.out,args.sha,args.jobs)
