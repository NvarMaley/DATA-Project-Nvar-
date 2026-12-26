"""Independent daily scalar or guarded baseline fits for the approved holdout.

Call ./python.sh scripts/reserved15.py INPUT_DIR/tasks.json --sha256 DIGEST
--workers N --out DIR. Each task requires YYYY-MM-DD/{fit,score}.parquet under
INPUT_DIR with the full stage 03 columns. The digest authenticates the assigned
inventory against a separately recorded reference. OpenAI Codex assisted.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import date
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time
import duckdb
import numpy as np
import pandas as pd
from spxv2.stage import ROOT,digest
from spxv2.calibration import CONFIG,adequate,fit,contracts,prices
from spxv2.heston_cases import BASE
from spxv2.heston_scalar import ScalarCompiler

ENGINES=('scalar','guarded')
ROLES=('fit','score')
FILES=[ROOT/'scripts/reserved15.py',ROOT/'config/acceptance.json',
       *[ROOT/'src/spxv2'/s for s in ('stage.py','calibration.py','heston_cases.py',
                                     'heston_scalar.py','heston_batch.py','heston_callback.cpp')]]


def signature():
    return {str(p.relative_to(ROOT)):digest(p) for p in FILES}


def is_hash(s):
    return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None


def assignment(path,key):
    if path.name!='tasks.json' or path.is_symlink() or path.parent.is_symlink() or not is_hash(key):
        raise PermissionError('Unexpected assignment path or fingerprint')
    data=path.read_bytes()
    if sha256(data).hexdigest()!=key:
        raise PermissionError('Assignment does not match the assigned digest')
    record=json.loads(data)
    if (record.get('stage')!='G1' or record.get('approved') is not True or record.get('year')!=2023
            or not is_hash(record.get('release_sha256')) or record.get('proof')!=signature()
            or CONFIG!=json.loads((ROOT/'config/acceptance.json').read_text())):
        raise PermissionError('Unapproved release or changed model source')
    tasks=record.get('tasks')
    if not isinstance(tasks,list) or not 1<=len(tasks)<=500:
        raise ValueError('Invalid task count')
    seen=set()
    for task in tasks:
        check_task(task,2023)
        pair=(task['date'],task['engine'])
        if pair in seen:
            raise ValueError('Duplicate day and engine')
        seen.add(pair)
    return record


def check_task(task,year):
    d=date.fromisoformat(task['date'])
    if (d.year!=year or task['date']!=d.isoformat() or task['engine'] not in ENGINES
            or task['source_status'] not in ('observed','missing')):
        raise ValueError('Unexpected date, engine or coverage')
    keys=('retained_fit','score_total','score_ok')
    if (any(type(task[k]) is not int or task[k]<0 for k in keys)
            or task['score_ok']>task['score_total']
            or task['source_status']=='missing' and any(task[k] for k in keys)):
        raise ValueError('Invalid counts')
    if set(task['inputs'])!=set(ROLES) or not all(is_hash(x) for x in task['inputs'].values()):
        raise ValueError('Both daily panel digests are required')


def read(db,folder,task,role):
    path=folder/task['date']/(role+'.parquet')
    expected=task['inputs'][role]
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file() or digest(path)!=expected:
        raise ValueError('Changed '+role+' panel')
    frame=db.read_parquet(str(path)).project("""d,expiry,line,side,k::double as k,
        spot::double as spot,days,mid,bid::double as bid,ask::double as ask,
        rate,carry,compatible,role,reporting_label""").order('d,line,side').df()
    if digest(path)!=expected:
        raise ValueError('Concurrent panel change')
    if (len(frame)!=task['retained_fit' if role=='fit' else 'score_total']
            or frame.drop(columns=['rate','carry']).isna().any().any()
            or not frame.role.eq(role).all() or not frame.side.isin(['C','P']).all()
            or not frame.reporting_label.eq('unknown').all()
            or not frame.d.dt.strftime('%Y-%m-%d').eq(task['date']).all()
            or frame.duplicated(['line','side']).any()
            or not frame.days.eq((frame.expiry-frame.d).dt.days).all()
            or not frame.days.between(7,365).all()
            or not np.isfinite(frame[['line','spot','k','days','mid','bid','ask']].to_numpy()).all()
            or (frame[['spot','k','bid']]<=0).any().any() or (frame.ask<frame.bid).any()
            or not np.allclose(frame.mid,(frame.bid+frame.ask)/2,atol=1e-8,rtol=1e-10)
            or not pd.api.types.is_bool_dtype(frame.compatible)):
        raise ValueError('Invalid '+role+' population')
    available=np.isfinite(frame.rate)&np.isfinite(frame.carry)
    if (np.isinf(frame[['rate','carry']].to_numpy()).any() or (frame.compatible&~available).any()
            or role=='fit' and not frame.compatible.all()
            or role=='score' and frame.compatible.sum()!=task['score_ok']):
        raise ValueError('Economic eligibility changed')
    return frame


@lru_cache(maxsize=1)
def compiler():
    BASE.mkdir(parents=True,exist_ok=True)
    return ScalarCompiler()


def evaluate(frame,params,engine,engine_compiler):
    mask=frame.compatible.to_numpy()
    available=np.isfinite(frame.rate.to_numpy())&np.isfinite(frame.carry.to_numpy())
    result=dict(all_count=len(frame),compatible_count=int(mask.sum()),supported=int(available.sum()),
                adequate=adequate(int(mask.sum()),frame[mask].expiry.nunique(),'score'))
    if params is None or not available.any():
        return dict(result,status='no_parameters' if params is None else 'no_inputs')
    begin,clock=perf_counter(),process_time()
    try:
        values,falls=prices(contracts(frame[available]),params,engine,engine_compiler)
        residual=values-frame.mid.to_numpy()[available]
        if not np.isfinite(residual).all():
            raise ArithmeticError('Nonfinite score')
        return dict(result,status='priced',fallback=falls,wall=perf_counter()-begin,cpu=process_time()-clock,
                    priced=len(values),absolute=float(abs(residual).sum()),squared=float(residual@residual),
                    hits=int(((values>=frame.bid.to_numpy()[available])&(values<=frame.ask.to_numpy()[available])).sum()),
                    predictions=values.tolist())
    except (ArithmeticError,ValueError) as exc:
        return dict(result,status='pricing_failure',reason=str(exc)[:160],
                    wall=perf_counter()-begin,cpu=process_time()-clock)


def daily(folder,task,*,assignment_record=None):
    """Fit before accessing score prices. Only synthetic 2022 cases use the fixture route."""
    if assignment_record is None:
        check_task(task,2022)
    else:
        path,key=assignment_record
        record=assignment(path,key)
        if task not in record['tasks'] or folder!=path.parent:
            raise PermissionError('Unassigned task or folder')
    engine=task['engine']
    with duckdb.connect(config={'threads':1}) as db:
        panel=read(db,folder,task,'fit')
        code=compiler() if adequate(len(panel),panel.expiry.nunique(),'fit') else None
        result=fit(panel,engine,code)
        score=read(db,folder,task,'score')
    if np.intersect1d(panel.line,score.line).size:
        raise ValueError('Score and fit pairs overlap')
    if task['source_status']=='missing':
        result['status']='missing'
    if any(s['actual']>100 for s in result['starts']):
        raise ArithmeticError('Physical call budget exceeded')
    result.update(date=task['date'],period='test' if assignment_record else 'fixture',
        engine=engine,variant='base',n=len(panel),expiries=panel.expiry.nunique(),
        inputs=task['inputs'],source_status=task['source_status'],
        score=evaluate(score,result['params'],engine,code))
    if assignment_record:
        if assignment(path,key)!=record:
            raise ValueError('Concurrent assignment change')
        result.update(assignment_sha256=key,release_sha256=record['release_sha256'],proof=record['proof'])
    return result


def save(target,result):
    """Publish one complete gzip file atomically. Never replace a previous receipt."""
    payload=json.dumps(result,allow_nan=False,default=lambda x:x.item()).encode()
    with NamedTemporaryFile(dir=target.parent,delete=False) as stream:
        temp=Path(stream.name)
        stream.write(gzip.compress(payload,mtime=0))
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temp,target)
    finally:
        temp.unlink(missing_ok=True)


def run_one(path,key,task,out):
    target=out/task['engine']/(task['date']+'.json.gz')
    if target.is_symlink() or target.parent.is_symlink() or target.exists():
        raise FileExistsError('Existing output '+str(target))
    result=daily(path.parent,task,assignment_record=(path,key))
    save(target,result)
    return task['date'],task['engine'],result['status'],result['score']['status'],digest(target)


def run(path,key,workers,out):
    record=assignment(path,key)
    if workers<1 or out.is_symlink() or out.resolve()==path.parent.resolve():
        raise ValueError('Choose a separate output folder and a positive worker count')
    for engine in ENGINES:
        folder=out/engine
        if folder.is_symlink():
            raise PermissionError('Linked result folder')
        folder.mkdir(parents=True,exist_ok=True)
    for task in record['tasks']:
        target=out/task['engine']/(task['date']+'.json.gz')
        if target.exists() or target.is_symlink():
            raise FileExistsError('Assign unfinished tasks only')
    with ProcessPoolExecutor(min(workers,len(record['tasks'])),mp_context=mp.get_context('spawn')) as pool:
        for job in as_completed([pool.submit(run_one,path,key,t,out) for t in record['tasks']]):
            print(*job.result(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--out',type=Path,required=True)
    options=parser.parse_args()
    run(options.tasks,options.sha256,options.workers,options.out)
