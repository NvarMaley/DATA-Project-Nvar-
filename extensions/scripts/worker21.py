"""Stage 21. Verified frozen states and independent module products. OpenAI Codex assisted."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import numpy as np
from gp_core import ROOT,EXT,digest,compiler,encode,publish,environment,local
from spxv2.hedge_ledger import coupled_paths
from spxv2.heston_cases import Option,TOL_P,TOL_D
from spxv2.synthetic_design import support
from spxv2.heston_scalar import adaptive
from spxv2.heston_batch import guarded,legal
from spxv2.mlp_fit import reload_trial
import game21 as g

OUT=EXT/'evidence/21'
ANCHOR='2023-02-01'
K=np.array([2375.,2500.,2625.])
BOOKS=['ATM','ladder']
PIN={
'evidence/G1/release.json':'22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415',
'evidence/confirmation/params.json':'5ccbf0ae6e4c10e05b3e49a08e33f534e3b12e411e8e8946eced9b0b48c4a1e2',
'evidence/confirmation/risk17.npz':'dbd1ea568b18bee7f87c5f0ae4e87f94a8c1f4c421973a07d4ef9ee2629e2168',
'evidence/market23/complete.json':'b539e4cd2f0d81623b79da05c589d2869d518dd9c87080a45a3091634243530f',
'evidence/market23/archives.json':'3f295173818e8fee501ac6612be420e09b662976d0a4b7ece849098496039b99',
'evidence/mlp/14.npz':'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'}
MODEL=ROOT/'evidence/mlp/14.npz'
RISK=ROOT/'evidence/confirmation/risk17.npz'


def source():
    paths=['extensions/scripts/'+n+'.py' for n in ('worker21','gp_core','game21')]
    paths+=['src/spxv2/'+n for n in ('stage.py','hedge_ledger.py','heston_scalar.py','heston_cases.py',
                                    'heston_batch.py','synthetic_design.py','mlp_design.py','mlp_fit.py','heston_callback.cpp')]
    paths+=['evidence/mlp/14.npz','evidence/confirmation/risk17.npz','config/acceptance.json','src/spxv2/__init__.py']
    return {k:digest(ROOT/k) for k in paths}


def inputs():
    for file,expected in PIN.items():
        if digest(ROOT/file)!=expected:
            raise ValueError(file)
    base=ROOT/'evidence/market23'
    anchor=json.loads((ROOT/'evidence/confirmation/params.json').read_text())
    if anchor['date']!=ANCHOR or anchor['freeze_sha256']!=PIN['evidence/G1/release.json']:
        raise ValueError('Wrong anchor')
    meta=json.loads((base/'complete.json').read_text())
    if digest(base/'receipts.csv')!=meta['files']['receipts.csv']:
        raise ValueError('Market receipt changed')
    with (base/'receipts.csv').open() as f:
        day,=[r for r in csv.DictReader(f) if r['date']==ANCHOR]
    archive=base/'2023-02.zip'
    if digest(archive)!=json.loads((base/'archives.json').read_text())[archive.name]:
        raise ValueError('Archive changed')
    params={}
    with ZipFile(archive) as z:
        for engine in g.ENGINES[:2]:
            data=z.read(f'fits23/{engine}/{ANCHOR}.json.gz')
            if hashlib.sha256(data).hexdigest()!=anchor['history'][0]['sha256'][engine]:
                raise ValueError('Wrong fit')
            fit=json.loads(gzip.decompress(data))
            if (fit['status'],fit['engine'],fit['date'])!=('converged',engine,ANCHOR):
                raise ValueError('Invalid fit')
            params[engine]=fit['params']
        data=z.read(f'score23/daily/{ANCHOR}.npz')
        if hashlib.sha256(data).hexdigest()!=day['output_sha256']:
            raise ValueError('MLP archive changed')
        with np.load(io.BytesIO(data)) as zdata:
            record=json.loads(zdata['receipt'].item())
        if record['params']!=params or record['fit']['status']!='converged':
            raise ValueError('MLP fit')
        params['mlp']=record['fit']['params']
    with np.load(RISK) as a:
        np.testing.assert_array_equal(a['params'],params['guarded'])
        np.testing.assert_array_equal(a['ids'],np.arange(30000))
    return params


def gate(out):
    import subprocess,sys,os
    import search13
    subprocess.run([sys.executable,str(EXT/'tests/test_game21.py')],cwd=ROOT,check=True,
                   env=dict(os.environ,PYTHONPATH=str(ROOT/'src')))
    g.isolate()
    proof=search13.merge(search13.OUT,check=True)
    if len(json.loads((search13.OUT/'complete.json').read_text())['tasks'])!=2268:
        raise ValueError('Incomplete search evidence')
    grant=dict(stage=21,anchor=ANCHOR,params=inputs(),source=source(),parent=proof,
               plan=digest(EXT/'plans/21.md'),tests=digest(EXT/'tests/test_game21.py'))
    publish(out/'gate.json',encode(grant))
    print(digest(out/'gate.json'))


def validate_gate(out,expected):
    if expected!=digest(out/'gate.json'):
        raise ValueError('Wrong gate digest')
    obj=json.loads((out/'gate.json').read_text())
    if obj['stage']!=21 or obj['anchor']!=ANCHOR or obj['source']!=source() or len(obj['parent'])!=64:
        raise ValueError('Changed gate')
    return obj


def price(engine,x,cc,mlp):
    if engine=='mlp':
        marks=np.column_stack(mlp(x,'C'))
        if not np.isfinite(marks).all():
            raise ValueError('Nonfinite network output')
        return marks,0
    opts=[Option(str(i),*row,'C') for i,row in enumerate(x)]
    answer=np.full((len(x),2),np.nan)
    if engine=='guarded':
        values,events,_=guarded(opts,cc)
        for i,r in enumerate(values):
            if r['valid']:
                answer[i]=(r['price'],r['delta'])
        return answer,len(events)
    retry=0
    for i,o in enumerate(opts):
        for tight in (False,True):
            retry+=int(tight)
            try:
                row=adaptive(o,cc,tight=tight)
            except (ArithmeticError,ValueError):
                continue
            if not row['warnings'] and legal(o,row['price'],row['delta']):
                answer[i]=(row['price'],row['delta'])
                break
    return answer,retry


def book(values):
    return np.stack((values[...,1],values.sum(-1)))


def job(j,grant,cc,mlp):
    if j not in range(120):
        raise ValueError('Job outside grid')
    seed=np.random.SeedSequence([371008,j])
    _,s,v=next(coupled_paths(2500.,grant['params']['guarded'],.03,.015,seed,250))
    s=s[:,:11]
    block=slice(j*250,(j+1)*250)
    with np.load(RISK) as a:
        np.testing.assert_allclose(s[:,10],a['spot'][block],rtol=1e-12,atol=1e-9)
        np.testing.assert_allclose(np.maximum(v[:,10],0.),a['var'][block],rtol=1e-12,atol=1e-12)
        observed=a['prices'][:,block]
        external=book(a['premium'])
    data={k:[] for k in ('initial','hedge','mark','failure','events','flags','endpoints')}
    for engine,cal in g.KEYS:
        params=grant['params'][cal]
        interim=[]
        failures=[]
        events=[]
        flags=[]
        for d in range(11):
            n=250 if d else 1
            state=np.maximum(v[:n,d],0.) if d else [params[0]]
            x=np.column_stack((np.repeat(s[:n,d],3),np.tile(K,n),
                               np.tile([(30-d)/365,.03,.015],(n*3,1)),np.repeat(state,3),
                               np.tile(params[1:],(n*3,1))))
            marks,count=price(engine,x,cc,mlp)
            values=marks.reshape(n,3,2)
            failures.append(np.broadcast_to(~np.isfinite(values).all(-1),(250,3)))
            events.append(count)
            if engine=='mlp':
                cq=np.exp(-x[:,4]*x[:,2])
                upper=x[:,0]*cq
                lower=np.maximum(0.,upper-x[:,1]*np.exp(-x[:,3]*x[:,2]))
                flags.append([support(x).any(1).sum(),
                              ((marks[:,0]<lower-TOL_P)|(marks[:,0]>upper+TOL_P)).sum(),
                              ((marks[:,1]<-TOL_D)|(marks[:,1]>cq+TOL_D)).sum()])
            else:
                flags.append([0,0,0])
            if d==0:
                premium=book(values[0,:,0])
                if not np.isfinite(premium).all():
                    raise ValueError('Invalid initial premium')
            if d<10:
                interim.append(np.broadcast_to(book(values[:,:,1]),(2,250)))
            else:
                if cal=='guarded':
                    np.testing.assert_allclose(values[:,:,0],observed[g.ENGINES.index(engine)],
                                               rtol=1e-10,atol=1e-7,equal_nan=True)
                residual=book(values[:,:,0])
        holdings=np.stack(interim,axis=-1)
        net=np.stack([g.hedge(s,h) for h in holdings])
        endpoints=np.empty((2,2,2,250))
        for b in range(2):
            for dynamic in (0,1):
                for fixed in (0,1):
                    paid=external[b] if fixed else premium[b]
                    h=holdings[b] if dynamic else np.zeros((250,10))
                    direct=g.endpoint(s,h,paid,residual[b])
                    expected=100*(residual[b]-paid*np.exp(.03*10/365)-(net[b] if dynamic else 0.))
                    np.testing.assert_allclose(direct,expected,atol=1e-6,rtol=0,equal_nan=True)
                    endpoints[b,dynamic,fixed]=direct
        for name,val in zip(data,(premium,net,residual,np.stack(failures,1),events,flags,endpoints)):
            data[name].append(val)
    return {k:np.stack(a) for k,a in data.items()}


def run(out,expected,jobs):
    grant=validate_gate(out,expected)
    if not jobs or len(set(jobs))!=len(jobs):
        raise ValueError('Duplicate jobs')
    cc=compiler(out)
    mlp=reload_trial(MODEL)
    for j in jobs:
        path=out/'jobs'/f'{j:03d}.npz'
        if path.exists():
            raise FileExistsError(path)
        start=perf_counter()
        data=job(j,grant,cc,mlp)
        receipt=dict(job=j,gate=expected,seconds=perf_counter()-start,compiler=cc.compiler,
                     compile_seconds=cc.cost,environment=environment())
        buf=io.BytesIO()
        np.savez_compressed(buf,**data,meta=encode(receipt).decode())
        validate_gate(out,expected)
        publish(path,buf.getvalue())
        print(j,receipt['seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--gate',action='store_true')
    action.add_argument('--preflight',action='store_true')
    action.add_argument('--jobs',type=int,nargs='+')
    parser.add_argument('--sha')
    a=parser.parse_args()
    if a.preflight:
        g.isolate()
        print(ANCHOR,sorted(inputs()),sorted(source()))
    elif a.gate:
        gate(local(a.out))
    else:
        run(local(a.out),a.sha,a.jobs)
