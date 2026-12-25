"""Authorised Linux execution of matched pretest sessions. OpenAI Codex assisted."""
import argparse
import importlib.metadata as md
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy
import duckdb
import pandas as pd
import split09 as split
from split09 import cal, ROOT, check, digest, score_reader, fit_reader
from spxv2.heston_cases import BASE as COMPILER_DIR, TOL_P

DAY = '2010-01-04'
CONTROL = '201001'
HOME = Path.home()/'.spx09'
LOCAL = ROOT/'private/cloud09'
ABS_PARAM = 1e-4
ABS_LOSS = 1e-6


def fingerprint():
    proof=split.version()
    for name in ('cloud09.py','cloud_worker.sh','requirements.txt','setup.sh'):
        proof['handoff/'+name]=digest(Path(__file__).with_name(name))
    proof['environment']=digest(ROOT/'requirements-preparation.txt')
    return proof


def private_write(path,obj):
    split.put_new(path,json.dumps(obj,allow_nan=False,sort_keys=True).encode())


def engine_inputs(month):
    return dict(fit=digest(fit_reader(month)),score=digest(score_reader(month)))


def context():
    pins={}
    for filename in ('requirements-preparation.txt','handoff/requirements.txt'):
        for line in (ROOT/filename).read_text().splitlines():
            if line and not line.startswith('#'):
                package,pin=line.split('==')
                check(md.version(package)==pin,'Package changed: '+package)
                pins[package]=pin
    return dict(code=fingerprint(),packages=pins,system=platform.system(),architecture=platform.machine(),
        python=platform.python_version(),cpu_count=os.cpu_count(),numpy=np.__version__,
        scipy=scipy.__version__,duckdb=duckdb.__version__,pandas=pd.__version__,
        compiler=split.compiler().compiler,threads={name:os.environ.get(name) for name in
        ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS')},
        machine=hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()
        if Path('/etc/machine-id').is_file() else 'local-rehearsal')


def common():
    return split.tasks(split.schedule().query('d==@DAY'),[CONTROL])


def prepare_control():
    # This historical date is complete on the Mac. No fitted vector goes to the Linux host.
    output=LOCAL/'common'
    check(not output.exists(),'Control already staged')
    materials=split.materials([CONTROL])
    for engine,row in common():
        ref=cal.load(split.receipt(engine,row.d))
        check(ref['status']=='converged' and ref['proof']==cal.signature() and
              ref['inputs']==engine_inputs(CONTROL),'Original control unavailable')
    LOCAL.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        folder=Path(tmp)
        for name,h in materials.items():
            dest=folder/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(split.valid_path(ROOT/'runs/forward'/name),dest)
            check(digest(dest)==h,'Control copy changed')
        private_write(folder/'job.json',dict(version=split.version(),months=[CONTROL],
                                            proof=cal.signature(),files=materials))
        folder.rename(output)
    print('Independent calibration control staged. Keep it private.')


def run_jobs(jobs,workers):
    check(1<=workers<=min(8,os.cpu_count() or 1),'Worker limit exceeded')
    COMPILER_DIR.mkdir(mode=0o700,parents=True,exist_ok=True)
    begin=perf_counter()
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(split.solve,item) for item in jobs]
        for i,future in enumerate(as_completed(futures),1):
            print(i,'/',len(jobs),*future.result(),round(perf_counter()-begin,2),'s',flush=True)
    print('Batch finished',len(jobs),'tasks in',round(perf_counter()-begin,2),'s',flush=True)


def control_on_server():
    check(split.setup(HOME/'common')==[CONTROL],'Unexpected control date')
    env=context()
    jobs=common()
    check(len(jobs)==2,'Control day unavailable')
    dest=HOME/'comparison'
    if dest.exists():
        check(json.loads((dest/'host.json').read_text())==env,'Environment changed')
        print('Control already available')
        return
    for engine,row in jobs:
        check(not split.receipt(engine,row.d).exists(),'Use a fresh server checkout for the control')
    run_jobs(jobs,2)
    with TemporaryDirectory(dir=HOME) as tmp:
        folder=Path(tmp)
        private_write(folder/'host.json',env)
        for engine,row in jobs:
            path=split.receipt(engine,row.d)
            shutil.copyfile(path,folder/(engine+'.json.gz'))
        folder.rename(dest)


def compare(ref,other):
    # Optimiser paths can vary at machine precision. All fit and disjoint score outputs are checked.
    check(len(ref['starts'])==len(other['starts'])==3,'Expected three restarts')
    check(ref['status']==other['status']=='converged' and ref['selected']==other['selected'],
          'Different winner or convergence status')
    for a,b in zip(ref['starts'],other['starts'],strict=True):
        check(a['exit']==b['exit']=='converged' and a['initial']==b['initial'],'Changed restart')
        check(math.isfinite(b['loss']) and abs(a['loss']-b['loss'])<=ABS_LOSS,'Restart loss drift')
        np.testing.assert_allclose(a['params'],b['params'],rtol=0,atol=ABS_PARAM,equal_nan=False)
    check(abs(ref['loss']-other['loss'])<=ABS_LOSS,'Loss drift')
    a,b=ref['score'],other['score']
    check(a['status']==b['status']=='priced' and a['priced']==b['priced']>0 and
          len(a['predictions'])==len(b['predictions'])==a['priced'],'Score failed')
    np.testing.assert_allclose(a['predictions'],b['predictions'],rtol=0,atol=TOL_P,equal_nan=False)
    return dict(max_price_gap=float(np.max(np.abs(np.subtract(a['predictions'],b['predictions'])))),
        loss_gap=abs(ref['loss']-other['loss']),calls=[s['actual'] for s in other['starts']])


def approve(folder):
    host=json.loads(split.valid_path(folder/'host.json').read_text())
    check(host['packages']==context()['packages'],'Dependencies differ')
    check(host['code']==fingerprint() and host['system']=='Linux' and host['architecture']=='x86_64',
          'Expected the pinned Linux x86_64 build')
    result={}
    for engine,row in common():
        path=split.valid_path(folder/(engine+'.json.gz'))
        sample=cal.load(path)
        split.validate(sample,engine,row,cal.signature(),engine_inputs(CONTROL))
        check(sample['worker']['compiler']==host['compiler'],'Compiler drift')
        result[engine]=compare(cal.load(split.receipt(engine,row.d)),sample)
    print('Common date accepted:',DAY,result)
    grant=dict(host=host,summary=result,proof=cal.signature(),date=DAY)
    dest=LOCAL/'approval.json'
    if dest.exists():
        check(json.loads(dest.read_text())==grant,'Previous approval differs; use a new workspace')
    else:
        private_write(dest,grant)


def check_month(month):
    split.months(month,month)
    check(month!=CONTROL,'Pilot excluded')


def preflight(month):
    check_month(month)
    days=split.schedule()
    for engine,row in split.tasks(days,[month]):
        check(not split.receipt(engine,row.d).exists(),'Mac already processed '+row.d)
    for engine in cal.ENGINES:
        for offset in (0,1):
            log=cal.BASE/f'{engine}.{offset}.log'
            last=log.read_text().splitlines()[-1].split()[0]
            idx=days.index[days.d==last].tolist()
            check(len(idx)==1 and idx[0]%2==offset,'Unknown partition state')
            ahead={d[:7] for i,d in enumerate(days.d) if i%2==offset and
                   last[:7]<d[:7] and d[:7].replace('-','')<month and not split.receipt(engine,d).exists()}
            check(len(ahead)>=2,'Mac queue too close to '+month)


def stage(month):
    preflight(month)
    dest=LOCAL/month
    if dest.exists():
        data=json.loads((dest/'job.json').read_text())
        check(data['months']==[month] and data['files']==split.materials([month]) and
              data['version']==split.version() and data['proof']==cal.signature(),'Different job')
        return
    split.make(month,month,dest)


def compute(month,workers,pilot):
    check_month(month)
    grant=json.loads(split.valid_path(HOME/'approval.json').read_text())
    check(grant['host']==context() and grant['date']==DAY,'Machine or code changed')
    check(split.setup(HOME/month)==[month] and grant['proof']==cal.signature(),'Wrong assignment')
    jobs=split.tasks(split.schedule(),[month])
    if pilot:
        jobs=[job for job in jobs if job[1].fit_ready][:2]
        check(len(jobs)==2,'No eligible pilot')
    if not pilot:
        probe=[item for item in jobs if item[1].fit_ready][:2]
        check(len(probe)==2,'No eligible pilot date')
        for engine,row in probe:
            sample=cal.load(split.valid_path(split.receipt(engine,row.d)))
            split.validate(sample,engine,row,cal.signature(),engine_inputs(month))
            check(sample['params'] is not None and sample['score']['status']=='priced','Pilot failed')
    run_jobs(jobs,workers)
    if pilot:
        for engine,row in jobs:
            sample=cal.load(split.receipt(engine,row.d))
            split.validate(sample,engine,row,cal.signature(),engine_inputs(month))
            check(sample['params'] is not None and sample['score']['status']=='priced','Pilot needs inspection')
            print(engine,'pilot',sample['status'],'calls',sum(s['actual'] for s in sample['starts']),
                  'wall seconds',round(sum(s['wall'] for s in sample['starts']),2),flush=True)
    if not pilot:
        dest=HOME/('return-'+month)
        if not dest.exists():
            split.collect(month,dest)
        info=dict(host=grant['host'],month=month,workers=workers,sha256=digest(dest/'return.json'))
        if not (dest/'machine.json').exists():
            private_write(dest/'machine.json',info)


def reconcile(folder,install):
    meta=json.loads(split.valid_path(folder/'return.json').read_text())
    month=meta['month']
    check_month(month)
    check(folder.name=='return-'+month,'Unexpected return name')
    report=json.loads(split.valid_path(folder/'machine.json').read_text())
    approved=json.loads(split.valid_path(LOCAL/'approval.json').read_text())['host']
    check(report['host']==approved and report['month']==month and report['sha256']==digest(folder/'return.json')
          and meta['version']==split.version(),'Wrong host, manifest or runner')
    proof=cal.signature()
    inputs=engine_inputs(month)
    jobs=split.tasks(split.schedule(),[month])
    check(len(jobs)==len(meta['hashes'])>0,'Month count mismatch')
    check(set(p.name for p in folder.iterdir())==set(meta['hashes'])|{'return.json','machine.json'},
          'Unexpected return contents')
    for engine,row in jobs:
        f=split.valid_path(folder/(engine+'-'+row.d+'.json.gz'))
        check(digest(f)==meta['hashes'][f.name],'Corrupted transfer')
        r=cal.load(f)
        split.validate(r,engine,row,proof,inputs)
        check(r['worker']['python']==approved['python'] and r['worker']['compiler']==approved['compiler'] and r['worker']['arch']==approved['architecture']
              and r['worker']['system']==approved['system'],'Mixed machines')
        dest=split.receipt(engine,row.d)
        check(not dest.exists() or digest(dest)==digest(f),'Overlapping Mac results')
    print(len(jobs),'engine-days reconciled for',month)
    if install:
        with (cal.BASE/'cloud09.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            split.merge(folder)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['stage-check','reference','control','approve','stage','pilot','run','check','merge'])
    parser.add_argument('month',nargs='?',default='202212')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.action=='stage-check':
        data=json.loads(split.valid_path(LOCAL/'common/job.json').read_text())
        check(data==dict(version=split.version(),months=[CONTROL],proof=cal.signature(),
                         files=split.materials([CONTROL])),'Changed reference inputs')
        for name,h in data['files'].items():
            check(digest(split.valid_path(LOCAL/'common'/name))==h,'Damaged control')
    elif args.action=='reference':
        prepare_control()
    elif args.action=='approve':
        approve(LOCAL/'comparison')
    elif args.action=='stage':
        stage(args.month)
    elif args.action in ('check','merge'):
        check_month(args.month)
        reconcile(LOCAL/('return-'+args.month),args.action=='merge')
    else:
        check(sys.platform.startswith('linux') and platform.machine()=='x86_64','Dedicated Linux x86_64 required')
        HOME.mkdir(exist_ok=True,parents=True)
        cal.BASE.mkdir(exist_ok=True,parents=True)
        COMPILER_DIR.mkdir(exist_ok=True,parents=True)
        with (cal.BASE/'split09.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.action=='control':
                control_on_server()
            else:
                compute(args.month,args.workers,args.action=='pilot')


if __name__=='__main__':
    main()
