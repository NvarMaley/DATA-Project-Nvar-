"""Split a pretest month between computers without changing the live 09 source.
OpenAI Codex assisted. Private use on licensed machines only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import lru_cache
from types import SimpleNamespace
import json
import math
import hashlib
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory,NamedTemporaryFile

import duckdb
from spxv2 import calibration_run as cal
from spxv2.forward_readers import fit_reader,score_reader
from spxv2.stage import ROOT,digest


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def months(first,last):
    allowed = [f'{year}{month:02}' for year in range(2010,2023) for month in range(1,13)]
    check(first in allowed and last in allowed and first<=last,'Expected YYYYMM within 201001–202212')
    return [m for m in reversed(allowed) if first<=m<=last]


def version():
    tracked = [p for p in cal.FILES if not p.is_relative_to(ROOT/'runs')]
    tracked.extend([Path(__file__),ROOT/'config/scope.json',ROOT/'config/comparisons.json',
                    Path(cal.__file__).with_name('forward_readers.py')])
    return {p.name:digest(p) for p in tracked}


def valid_path(path):
    check(path.is_file() and not path.is_symlink() and path.resolve()==path.absolute(),'Missing or linked input')
    return path


def workdir():
    return cal.BASE/cal.digest_key(cal.signature())


def schedule():
    return cal.calendar(duckdb.connect(config={'threads':1}))


def tasks(days,selection):
    return [(e,SimpleNamespace(**row._asdict())) for row in reversed(list(days.itertuples()))
            if row.d.replace('-','')[:6] in selection for e in reversed(cal.ENGINES)]


def receipt(engine,date):
    return workdir()/engine/(date+'.json.gz')


def materials(selection):
    forward=ROOT/'runs/forward'
    paths=[forward/'daily.parquet',forward/'complete.json']
    for m in selection:
        paths.extend([fit_reader(m),score_reader(m),forward/'partitions'/m/'evidence.json'])
    return {p.relative_to(forward).as_posix():digest(valid_path(p)) for p in paths}


def put_new(path,content):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        tmp=Path(stream.name)
        stream.write(content)
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()


def make(first,last,output):
    selection=months(first,last)
    days=schedule()
    for engine,row in tasks(days,selection):
        check(not receipt(engine,row.d).exists(),'Already processed on Mac: '+row.d)
    info=dict(version=version(),months=selection,proof=cal.signature(),files=materials(selection))
    check(not output.exists(),'Choose a new private folder')
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder=Path(tmp)
        for name,expected in info['files'].items():
            dest=folder/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/'runs/forward'/name,dest)
            check(digest(dest)==expected,'Copy error')
        (folder/'job.json').write_text(json.dumps(info,sort_keys=True))
        folder.rename(output)
    print('Private job prepared for',len(tasks(days,selection)),'engine-days. Keep off GitHub.')


def setup(source):
    job=json.loads(valid_path(source/'job.json').read_text())
    selection=job['months']
    check(selection==months(selection[-1],selection[0]) and job['version']==version(),'Incorrect code or dates')
    allowed={'daily.parquet','complete.json'}|{f'partitions/{m}/{f}' for m in selection
        for f in ('evidence.json','fit.parquet','score.parquet')}
    check(set(job['files'])==allowed,'Unexpected inputs')
    target=ROOT/'runs/forward'
    check(not target.is_symlink() and not target.parent.is_symlink(),'Linked workspace')
    for name,expected in job['files'].items():
        src=valid_path(source/name)
        check(digest(src)==expected,'Damaged job')
        dest=target/name
        if not dest.exists():
            check(dest.parent.resolve()==dest.parent.absolute(),'Linked input directory')
            put_new(dest,src.read_bytes())
        check(digest(valid_path(dest))==expected,'Refusing to change existing input')
    check(cal.signature()==job['proof'] and materials(selection)==job['files'],'Unverified inputs')
    return selection


@lru_cache(maxsize=1)
def compiler():
    return cal.ScalarCompiler()


@lru_cache(maxsize=2)
def population(month,role):
    path=(fit_reader if role=='fit' else score_reader)(month)
    return cal.read(duckdb.connect(config={'threads':1}),path),digest(path)


def solve(item):
    engine,row=item
    prefix=row.d.replace('-','')[:6]
    path=receipt(engine,row.d)
    if path.exists():
        check('worker' in cal.load(path),'Use a dedicated clone without local 09 fits')
        return row.d,engine,'saved'
    inputs,fit_hash=population(prefix,'fit')
    frame=inputs[inputs.d==row.d]
    check(len(frame)==row.retained_fit and frame.compatible.all() and
          cal.adequate(len(frame),frame.expiry.nunique(),'fit')==row.fit_ready,'Fit reconciliation')
    result=cal.fit(frame,engine,compiler())
    if row.source_status=='missing':
        result['status']='missing'
    targets,score_hash=population(prefix,'score')
    score=targets[targets.d==row.d]
    check(len(score)==row.score_total and score.compatible.sum()==row.score_ok,'Score reconciliation')
    result.update(date=row.d,period=row.period,engine=engine,variant='base',n=len(frame),
        expiries=frame.expiry.nunique(),inputs=dict(fit=fit_hash,score=score_hash),proof=cal.signature(),
        score=cal.evaluate(score,result['params'],engine,compiler()),
        worker=dict(system=platform.system(),arch=platform.machine(),compiler=compiler().compiler,
                    python=platform.python_version(),runner=digest(Path(__file__))))
    cal.save(path,result)
    return row.d,engine,result['status']


def validate(record,engine,row,proof,inputs):
    r=record
    check((r['date'],r['engine'],r['variant'],r['period'],r['proof'],r['inputs'],r['n'])==
          (row.d,engine,'base',row.period,proof,inputs,row.retained_fit),'Receipt origin')
    check(r['worker']['runner']==digest(Path(__file__)),'Worker drift')
    check(r['score']['all_count']==row.score_total and r['score']['compatible_count']==row.score_ok,
          'Holdout reconciliation')
    check(len(r['starts'])==3*int(row.fit_ready),'Start count')
    for i,start in enumerate(r['starts']):
        events=start['events']
        check(start['start']==i and len(events)==start['requests'] and
              sum(x['actual'] for x in events)==start['actual']<=100 and
              all(x['request']==j for j,x in enumerate(events,1)),'Call ledger')
    if not row.fit_ready:
        check(r['status']==('missing' if row.source_status=='missing' else 'insufficient'),'Exclusion')
    else:
        check(r['status'] in ('converged','budget','solver_limit','failed','numerical'),'Fit status')
    if r['params'] is not None:
        check(len(r['params'])==5 and all(math.isfinite(v) for v in r['params']) and
              r['params']==r['starts'][r['selected']]['params'],'Parameter identity')
    if r['score']['status']=='priced':
        check(len(r['score']['predictions'])==r['score']['priced']==r['score']['supported'] and
              all(math.isfinite(v) for v in r['score']['predictions']),'Prediction reconciliation')


def collect(month,output):
    selection=months(month,month)
    jobs=tasks(schedule(),selection)
    check(jobs and not output.exists(),'Use a new return folder')
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder=Path(tmp)
        hashes={}
        for engine,row in jobs:
            path=valid_path(receipt(engine,row.d))
            check('worker' in cal.load(path),'Use only PC results')
            name=engine+'-'+path.name
            shutil.copyfile(path,folder/name)
            hashes[name]=digest(folder/name)
        (folder/'return.json').write_text(json.dumps(dict(month=month,hashes=hashes,version=version())))
        folder.rename(output)
    print('Verified files to return:',len(hashes))


def merge(source):
    meta=json.loads(valid_path(source/'return.json').read_text())
    month=meta['month']
    check(meta['version']==version(),'Different project version')
    days=schedule()
    jobs=tasks(days,months(month,month))
    check(len(jobs)==len(meta['hashes']) and jobs,'Incomplete month')
    proof=cal.signature()
    inputs={'fit':digest(fit_reader(month)),'score':digest(score_reader(month))}
    ready=[]
    for engine,row in jobs:
        dest=receipt(engine,row.d)
        name=engine+'-'+dest.name
        path=valid_path(source/name)
        check(digest(path)==meta['hashes'][name],'Damaged return')
        validate(cal.load(path),engine,row,proof,inputs)
        if dest.exists():
            check(digest(dest)==meta['hashes'][name],'Conflict: '+row.d)
        else:
            ready.append((path,dest,meta['hashes'][name]))
    # Active Mac workers snapshot their queue at the beginning of each month.
    for e in cal.ENGINES:
        for offset in (0,1):
            log=cal.BASE/f'{e}.{offset}.log'
            last=log.read_text().splitlines()[-1].split()[0]
            pos=days.index[days.d==last].tolist()
            check(len(pos)==1 and pos[0]%2==offset,'Unexpected Mac worker position')
            ahead={d[:7] for i,d in enumerate(days.d) if i%2==offset and last[:7]<d[:7] and
                   d[:7].replace('-','')<month and not receipt(e,d).exists()}
            check(len(ahead)>=2,'Choose a later month. Mac queue is too close.')
    for src,dest,expected in ready:
        blob=src.read_bytes()
        check(hashlib.sha256(blob).hexdigest()==expected,'Return changed')
        put_new(dest,blob)
    print('Installed',len(ready),'receipts. Existing ledger entries preserved.')


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    actions=cli.add_subparsers(dest='action',required=True)
    send=actions.add_parser('prepare')
    send.add_argument('first')
    send.add_argument('last')
    send.add_argument('folder',type=Path)
    send.add_argument('--authorised-local-use',action='store_true',required=True)
    launch=actions.add_parser('run')
    launch.add_argument('folder',type=Path)
    launch.add_argument('--workers',type=int,choices=range(1,9),default=4)
    launch.add_argument('--pilot',action='store_true')
    receive=actions.add_parser('return')
    receive.add_argument('month')
    receive.add_argument('folder',type=Path)
    actions.add_parser('merge').add_argument('folder',type=Path)
    args=cli.parse_args()
    folder=args.folder.expanduser().absolute()
    check(not folder.resolve().is_relative_to(ROOT),'Use a private folder outside this repository')
    if args.action=='prepare':
        make(args.first,args.last,folder)
    elif args.action=='run':
        check(sys.platform.startswith('linux'),'Use a dedicated WSL2/Linux checkout on the borrowed PC')
        cal.BASE.mkdir(exist_ok=True,parents=True)
        with (cal.BASE/'split09.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            selection=setup(folder)
            jobs=tasks(schedule(),selection)
            if args.pilot:
                jobs=jobs[:2]
            print('Assigned:',len(jobs),flush=True)
            import multiprocessing
            with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                for result in pool.map(solve,jobs):
                    print(*result,flush=True)
    elif args.action=='return':
        collect(args.month,folder)
    else:
        merge(folder)


if __name__=='__main__':
    main()
