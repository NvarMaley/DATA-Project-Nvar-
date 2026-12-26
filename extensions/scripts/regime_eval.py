"""ANN02. Seal all 450 fits before any reserved experiment.

Run one law per Python process. A numerical failure leaves inputs and all
checkpoints intact, raises and precludes a result receipt. Original failures
are never replaced by a smaller comparison. Only --evaluate needs Torch.
OpenAI Codex assisted with implementation.
"""
import argparse
from contextlib import contextmanager
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import qmc

import pinn_evaluate as ann
from pinn_evaluate import require, sha, load

EXT = Path(__file__).resolve().parents[1]
DEFAULT = EXT/'evidence/ann02'
GATE = 'evidence/17b/gate.json'
GATE_SHA = '7d06af086a01bd5358b453fed99ccbe8381d7a84b1fd159f57620364462e1dcf'
REQUIRED = {GATE, 'plans/ANN02_regimes.md', *('scripts/'+s+'.py' for s in
            ('regime_data','regime_train','regime_eval','pinn_data','pinn_train','pinn_evaluate'))}
INDICES = tuple(f'{i:02d}' for i in range(30))
JOBS = tuple(m[3:]+'.npz' for m in ann.MODELS)


def design(root):
    path=root/'design.json'
    doc=json.loads(path.read_bytes())
    pins=doc['pins']
    require(REQUIRED<=pins.keys() and pins[GATE]==GATE_SHA,'Missing or changed design anchors')
    for name,value in pins.items():
        require(not Path(name).is_absolute() and 'test.npz' not in Path(name).parts,
                'Development files only')
        require(sha(EXT/name)==value,'Changed dependency '+name)
    require(set(doc['train'])==set(INDICES),'Expected 30 training inputs')
    dates=json.loads((EXT/GATE).read_bytes())['dates']
    require(len(dates)==30 and len({d['date'] for d in dates})==30,'Invalid regime gate')
    require(all(sum(row['group']==g for row in dates)==10 for g in range(3))
            and all(row['group']==int(row['vix']>=20)+int(row['vix']>=30) for row in dates),
            'Unexpected VIX assignment')
    return sha(path),doc,dates


def snapshot(root):
    """Hash all 450 training archives. No dependency on any test observation."""
    key,doc,dates=design(root)
    laws={}
    for i,date in zip(INDICES,dates,strict=True):
        folder=root/i
        train=sha(folder/'train.npz')
        require(train==doc['train'][i],'Training input changed for '+i)
        require({p.name for p in (folder/'jobs').glob('*.npz')}==set(JOBS),
                'Expected 15 jobs for '+i)
        jobs={name:sha(folder/'jobs'/name) for name in JOBS}
        laws[i]=dict(stage='ANN02',design_sha256=key,law_index=int(i),law_date=date['date'],group=date['group'],
                     law_params=date['params'][1:],train_sha256=train,jobs=jobs,
                     gate_sha256=GATE_SHA,source_sha256=doc['pins']['scripts/pinn_train.py'],
                     regime_sha256=doc['pins']['scripts/regime_train.py'])
    return dict(stage='ANN02',design_sha256=key,laws=laws)


def seal(path,doc):
    """Atomic creation. Interrupted freezes may resume with identical inputs."""
    if path.exists():
        require(json.loads(path.read_bytes())==doc,'Conflicting freeze '+path.name)
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending=Path(tmp)/'sealed'
        pending.write_text(json.dumps(doc,sort_keys=True)+'\n')
        os.link(pending,path)


def require_freeze(root):
    root=Path(root)
    saved=json.loads((root/'freeze.json').read_bytes())
    require(saved==snapshot(root),'Invalid global freeze or changed fit')
    for i,law in saved['laws'].items():
        require(json.loads((root/i/'freeze.json').read_bytes())==law,'Invalid local freeze '+i)
    return saved


@contextmanager
def configured(law):
    import regime_data
    data=ann.data
    before=data.PARAMS,dict(data.DESIGN)
    try:
        date=regime_data.configure(law['law_index'])
        require(date['date']==law['law_date'] and list(data.PARAMS)==law['law_params']
                and data.DESIGN=={'train':(582011,14),'val':(582012,11),'test':(582013,10)}
                and (data.R,data.Q,data.K)==(.03,.015,100.),'Wrong numerical design')
        yield
    finally:
        data.PARAMS,data.DESIGN=before


def law_inputs(z,law,prefix):
    require(z[prefix+'law_index'].item()==law['law_index'],'Law index mismatch')
    np.testing.assert_array_equal(z[prefix+'law_params'],law['law_params'])


def development(folder,law):
    z=load(folder/'train.npz')
    require(all(k.startswith(('train_','val_')) for k in z),'Development data only')
    law_inputs(z,law,'train_')
    for split in ('train','val'):
        ann.check_split(z,split)
    ann.data.distinct(z['train_x'],z['val_x'])
    x=z['val_x'].astype(np.float32).astype(float)
    y=z['val_y'].astype(np.float32).astype(float)
    models=[]
    for j,name in enumerate(JOBS):
        meta,layers=ann.checkpoint(load(folder/'jobs'/name),j,law)
        require(all(meta[k]==law[k] for k in
                    ('law_index','law_date','law_params','gate_sha256','regime_sha256'))
                and meta['threads']==1,'Wrong training law, provenance or thread count')
        mse=np.mean((ann.forward(layers,x,0)-y)**2)
        require(abs(np.sqrt(mse)-np.sqrt(meta['best_val_mse']))<=2e-6,'Validation mismatch')
        models.append((meta,layers,mse))
    return z,models


def freeze(root):
    root=Path(root)
    initial=snapshot(root)
    if not (root/'freeze.json').exists():
        require(not any((root/i/p).exists() for i in INDICES for p in ('test.npz','result')),
                'Reserved files precede the global freeze')
    for i,law in initial['laws'].items():
        with configured(law):
            development(root/i,law)
    require(initial==snapshot(root),'Changed development inputs during freeze')
    for i,law in initial['laws'].items():
        seal(root/i/'freeze.json',law)
    seal(root/'freeze.json',initial)
    return require_freeze(root)


def forward(layers,x,order=1,*,params):
    """Analytic NumPy Hessian in (x,v,tau). v is the state, not fitted v0."""
    if order!=2:
        return ann.forward(layers,x,order)
    kappa,theta,xi,rho=params
    x=np.asarray(x,float)
    scale=np.array([.5,4.,2.])
    z=x*scale-1.
    jac=np.broadcast_to(np.diag(scale)[:,None,:],(3,len(x),3))
    hess=np.zeros_like(jac)
    for i,(w,b) in enumerate(layers):
        z=z@w+b
        jac=jac@w
        hess=hess@w
        if i==len(layers)-1:
            break
        z=np.tanh(z)
        slope=1-z*z
        dx,dv=jac[:2]
        hess=slope*(hess-2*z*np.stack([dx*dx,dx*dv,dv*dv]))
        jac=slope*jac
    value=z[:,0]
    dx,dv,dt=jac[:,:,0]
    xx,xv,vv=hess[:,:,0]
    s,v,_=x.T
    residual=(dt+ann.R*value-(ann.R-ann.Q)*s*dx-kappa*(theta-v)*dv
              -.5*v*(s*s*xx+2*rho*xi*s*xv+xi*xi*vv))
    return value,dx,residual


def grids():
    out={}
    for i,key in enumerate(('interior','payoff','left','right','zero','upper')):
        x=qmc.Sobol(3,scramble=True,seed=582014+i).random_base2(12 if not i else 10)
        x*=np.array([4.,.5,1.])
        if i:
            axis,value=((2,0.),(0,0.),(0,4.),(1,0.),(1,.5))[i-1]
            x[:,axis]=value
        out[key]=x
    return out


def evaluator(params):
    """Isolate ANN01's references to forward and grids from the notebook kernel."""
    spec=importlib.util.spec_from_file_location('_ann02_comparison',ann.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.forward=partial(forward,params=params)
    module.checks_grid=grids
    return module


def identity(folder):
    return dict(global_freeze=sha(folder.parent/'freeze.json'),freeze=sha(folder/'freeze.json'),
                test=sha(folder/'test.npz'),evaluator=sha(Path(__file__)))


def compute(folder,law,torch):
    with configured(law):
        train,models=development(folder,law)
        test=load(folder/'test.npz')
        law_inputs(test,law,'')
        ev=evaluator(law['law_params'])
        panel,diag,timing=ev.evaluated(train,test,models,folder,torch)
        require(len(panel['common'])==1024 and panel['common'].all(),
                'Incomplete 21-method comparison. Inspect failures before publication')
        return panel,diag,timing


def evaluate(root,index):
    root=Path(root)
    key=f'{index:02d}'
    law=require_freeze(root)['laws'][key]
    folder=root/key
    target=folder/'result'
    require(not target.exists(),'Already evaluated. Use --verify')
    source=identity(folder)
    pred,diag,timing=compute(folder,law,True)
    tables=dict(ann.scores(pred),diagnostics=diag,timing=timing)
    with TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/'result'
        dest.mkdir()
        np.savez_compressed(dest/'predictions.npz',**pred)
        for name,table in tables.items():
            table.to_csv(dest/(name+'.csv'),index=False)
        receipt=dict(stage='ANN02',law_index=index,inputs=source,
                     files={p.name:sha(p) for p in sorted(dest.iterdir())})
        (dest/'complete.json').write_text(json.dumps(receipt,sort_keys=True)+'\n')
        require_freeze(root)
        require(identity(folder)==source,'Inputs changed during evaluation')
        dest.rename(target)


def review(root,index):
    """NumPy-only verification, including all 15 histories and paired estimates."""
    root=Path(root)
    key=f'{index:02d}'
    law=require_freeze(root)['laws'][key]
    folder=root/key
    result=folder/'result'
    receipt=json.loads((result/'complete.json').read_bytes())
    names={'predictions.npz',*(k+'.csv' for k in ann.TABLES)}
    require(receipt['stage']=='ANN02' and receipt['law_index']==index and
            receipt['inputs']==identity(folder) and set(receipt['files'])==names,
            'Wrong evaluation release')
    for name,h in receipt['files'].items():
        require(sha(result/name)==h,'Altered output '+name)
    expected,diag,timing=compute(folder,law,False)
    pred=load(result/'predictions.npz')
    require(pred.keys()==expected.keys(),'Prediction schema mismatch')
    for key,a in pred.items():
        if a.dtype.kind=='f':
            np.testing.assert_allclose(a,expected[key],atol=1e-10,rtol=1e-10,equal_nan=True)
        else:
            np.testing.assert_array_equal(a,expected[key])
    tables={name:pd.read_csv(result/(name+'.csv'),float_precision='round_trip') for name in ann.TABLES}
    seconds=tables['timing'].inference_seconds
    require((np.isfinite(seconds)&(seconds>0)).all(),'Invalid inference time')
    timing.loc[len(ann.BASE):,'inference_seconds']=seconds.iloc[len(ann.BASE):].to_numpy()
    for name,check in dict(ann.scores(pred),diagnostics=diag,timing=timing).items():
        pd.testing.assert_frame_equal(check,tables[name],check_dtype=False,rtol=1e-8,atol=1e-9)
    return pred,tables


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=DEFAULT)
    cli.add_argument('--index',type=int,choices=range(30))
    mode=cli.add_mutually_exclusive_group(required=True)
    for action in ('freeze','evaluate','verify'):
        mode.add_argument('--'+action,action='store_true')
    args=cli.parse_args()
    if args.freeze:
        if args.index is not None:
            cli.error('--freeze always covers all 30 laws')
        freeze(args.root)
        print('Verified and sealed 450 fits',sha(args.root/'freeze.json'))
    else:
        if args.index is None:
            cli.error('Use --index for evaluation or verification')
        if args.evaluate:
            evaluate(args.root,args.index)
        panel,_=review(args.root,args.index)
        print('Verified ANN02',args.index,int(panel['common'].sum()),'common states')
