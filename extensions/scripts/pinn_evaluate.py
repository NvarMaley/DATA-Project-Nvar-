"""Frozen ANN01 comparisons. OpenAI Codex assisted with implementation.

--check-freeze validates development data and models only. The default
operation uses the separately generated test observations and PyTorch.
--verify replays analytically with NumPy, without importing PyTorch.
Prices in the prediction archive are divided by strike. The tables use
currency units at K=100 for price errors and dimensionless deltas. In the
diagnostics table payoff and spot faces use normalised prices. Interior and
variance-face residuals are normalised prices per year. Finite-difference
checks are in delta units. No prediction is clipped.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import qmc

import pinn_data as data

DEFAULT = data.ROOT/'extensions/evidence/pinn'
K, R, Q = 100., .03, .015
BASE = ('scalar','guarded','mlp','pde','pde_mid','pde_coarse')
ARMS = ('data','boundary','pde0.1','pde1','pde10')
SEEDS = (571201,571202,571203)
MODELS = tuple(f'job{i:02d}' for i in range(15))
METHODS = BASE+MODELS
SUBSETS = ('all','in_support','out_of_support')
TABLES = ('metrics','coverage','contrasts','seed_ranges','diagnostics','timing')
BATCHES = dict(supervised=1024, interior=4096, terminal=1024, boundary=1024)
HERE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as z:
        require(len(z.files)==len(set(z.files)), 'Duplicate archive members')
        return dict(z)


def frozen(folder):
    """No test access, even indirectly, until the complete freeze has passed."""
    doc=json.loads((folder/'freeze.json').read_text())
    names={m[3:]+'.npz' for m in MODELS}
    require(set(doc['jobs'])==names and {p.name for p in (folder/'jobs').glob('*.npz')}==names,
            'Require exactly 15 frozen jobs')
    require(sha(HERE/'pinn_train.py')==doc['source_sha256'],'Training code changed')
    require(sha(folder/'train.npz')==doc['train_sha256'],'Training data changed')
    if 'design_sha256' in doc:
        design=folder/'design.json'
        require(sha(design)==doc['design_sha256'],'Changed training design')
        plan=json.loads(design.read_text())
        require(plan['steps']==2000 and plan['trial_count']==15,'Unregistered trial budget')
        pins=plan['pins']
        require(pins['scripts/pinn_train.py']==doc['source_sha256'] and
                pins['evidence/pinn/train.npz']==doc['train_sha256'],'Changed design inputs')
        for name in ('scripts/pinn_data.py','plans/ANN01_pinn.md','tests/test_pinn_train.py'):
            require(sha(HERE.parent/name)==pins[name],'Changed development dependency '+name)
    for name,h in doc['jobs'].items():
        require(sha(folder/'jobs'/name)==h,'Changed job '+name)
    return doc


def checkpoint(z, i, doc):
    meta=json.loads(z['meta'].item())
    arm=i%5
    expected=dict(job=i,arm=ARMS[arm],weight=(0.,0.,.1,1.,10.)[arm],seed=SEEDS[i//5],
                  steps=2000,train_count=16384,val_count=2048,batches=BATCHES,
                  data_sha256=doc['train_sha256'],source_sha256=doc['source_sha256'])
    require(all(meta[k]==v for k,v in expected.items()),'Unexpected job identity or budget')
    require(all(np.isfinite(meta[k]) and meta[k]>0 for k in
                ('threads','seconds','cpu_seconds','peak_rss_mib')),'Training costs')
    cols=z['columns'].tolist()
    log=z['history']
    require(log.shape==(2000,len(cols)) and len(set(cols))==len(cols),'History shape')
    h=dict(zip(cols,log.T))
    steps=np.arange(1,2001)
    np.testing.assert_array_equal(h['step'],steps)
    np.testing.assert_allclose(h['lr'],1e-5+.000495*(1+np.cos(np.pi*(steps-1)/1999)),rtol=1e-12)
    active={'data','grad_data','total','grad_norm','seconds','val_mse'}
    if arm:
        active.update(('terminal','left','right','grad_terminal','grad_boundary'))
    if arm>=2:
        active.update(('interior','zero','upper','grad_pde'))
    require(active<=h.keys() and np.all(np.diff(h['seconds'])>=0),'Missing diagnostics')
    for k,x in h.items():
        if k in ('step','lr'):
            continue
        periodic=(k.startswith('grad_') and k!='grad_norm') or k=='val_mse'
        mask=(steps%25==0 if periodic else np.ones(len(steps),bool)) & (k in active)
        require(np.isnan(x[~mask]).all() and np.isfinite(x[mask]).all() and (x[mask]>=0).all(),
                'Unexpected or nonfinite history '+k)
    total=h['data'].copy()
    if arm:
        total+=h['terminal']+.5*(h['left']+h['right'])
    if arm>=2:
        total+=meta['weight']*(h['interior']+.5*(h['zero']+h['upper']))
    np.testing.assert_allclose(total,h['total'],rtol=1e-6,atol=1e-12)
    best=int(np.nanargmin(h['val_mse']))
    require(meta['best_step']==best+1 and meta['best_val_mse']==h['val_mse'][best],
            'Not the first minimum validation MSE')
    layers=[]
    for j,(a,b) in enumerate([(3,128)]+[(128,128)]*3+[(128,1)]):
        w=z[f'net.{2*j}.weight']
        bias=z[f'net.{2*j}.bias']
        require(w.shape==(b,a) and bias.shape==(b,) and all(x.dtype==np.float32 and
                np.isfinite(x).all() for x in (w,bias)),'Invalid network tensors')
        layers.append((w.T.astype(float),bias.astype(float)))
    return meta,layers


def forward(layers,x,order=1):
    """Analytic derivatives in physical coordinates. Last axis indexes units."""
    x=np.asarray(x,float)
    scale=np.array([.5,4.,2.])
    z=x*scale-1.
    if order:
        jac=np.broadcast_to(np.diag(scale)[:,None,:],(3,len(x),3))
    if order==2:
        hess=np.zeros_like(jac)
    for i,(w,b) in enumerate(layers):
        z=z@w+b
        if order:
            jac=jac@w
        if order==2:
            hess=hess@w
        if i==len(layers)-1:
            break
        z=np.tanh(z)
        slope=1.-z*z
        if order==2:
            dx,dv=jac[:2]
            hess=slope*(hess-2*z*np.stack((dx*dx,dx*dv,dv*dv)))
        if order:
            jac=slope*jac
    value=z[:,0]
    if not order:
        return value
    dx,dv,dt=jac[:,:,0]
    if order==1:
        return value,dx
    xx,xv,vv=hess[:,:,0]
    s,v,_=x.T
    residual=dt+R*value-(R-Q)*s*dx-2*(.04-v)*dv-.5*v*(s*s*xx-.42*s*xv+.09*vv)
    return value,dx,residual


def check_split(z,split):
    x=z[split+'_x']
    np.testing.assert_array_equal(x,data.states(split))
    require(z[split+'_seed'].item()==data.DESIGN[split][0],'Sobol seed')
    for name in ('y','delta'):
        a=z[split+'_'+name]
        require(a.shape==(len(x),) and np.isfinite(a).all(),'Reference label')
    require(z[split+'_ood'].dtype==bool,'Expected boolean support flags')
    np.testing.assert_array_equal(z[split+'_ood'],data.support(data.inputs(x,True)))


def verify_development(folder):
    doc=frozen(folder)
    z=load(folder/'train.npz')
    for split in ('train','val'):
        check_split(z,split)
    data.distinct(z['train_x'],z['val_x'])
    x=z['val_x'].astype(np.float32).astype(float)
    y=z['val_y'].astype(np.float32).astype(float)
    models=[]
    for i,m in enumerate(MODELS):
        path=folder/'jobs'/(m[3:]+'.npz')
        meta,layers=checkpoint(load(path),i,doc)
        mse=np.mean((forward(layers,x,0)-y)**2)
        # Float32 training versus Float64 evaluation. Bound the RMSE discrepancy
        # in normalised price units, allowing for different CPU reductions.
        require(abs(np.sqrt(mse)-np.sqrt(meta['best_val_mse']))<=2e-6,'Stored validation mismatch')
        models.append((meta,layers,mse))
    return z,models


def forwards(x):
    carry=np.exp(-Q*x[:,2])
    return x[:,0]*carry-np.exp(-R*x[:,2]),carry


def admissible(x,y,d,put=False):
    """Use the benchmark's absolute tolerances without filtering the comparison."""
    f,carry=forwards(x)
    sign=-1 if put else 1
    high=np.exp(-R*x[:,2]) if put else x[:,0]*carry
    return (np.isfinite(y)&np.isfinite(d)&(y*K>=np.maximum(sign*f*K,0)-data.TOL_P)
            &(y*K<=K*high+data.TOL_P)&(sign*d>=-data.TOL_D)&(sign*d<=carry+data.TOL_D))


def fields(x,y,d,p=None,e=None):
    f,carry=forwards(x)
    if p is None:
        p,e=y-f,d-carry
    require(all(a.shape==(len(x),) for a in (y,d,p,e)),'Wrong output length')
    valid=np.isfinite([y,d,p,e]).all(axis=0)
    return dict(y=y,delta=d,put_y=p,put_delta=e,valid=valid,parity=y-p-f,
                delta_parity=d-e-carry,legal=np.column_stack((admissible(x,y,d),admissible(x,p,e,True))))


def pack(x,ood,names,rows):
    require(len(names)==len(set(names))==len(rows) and ood.shape==(len(x),9),'Panel shape')
    panel={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    return dict(panel,methods=np.array(names),x=x,ood=ood,in_support=~ood.any(1),
                common=panel['valid'].all(0))


def checks_grid():
    """Disjoint randomisations for residual diagnostics, independent of test labels."""
    out={}
    for i,key in enumerate(('interior','payoff','left','right','zero','upper')):
        z=qmc.Sobol(3,scramble=True,seed=581014+i).random_base2(12 if not i else 10)
        z*=np.array([4.,.5,1.])
        if i:
            axis,value=((2,0.),(0,0.),(0,4.),(1,0.),(1,.5))[i-1]
            z[:,axis]=value
        out[key]=z
    return out


def diagnostics(m,layers,x,delta,grids):
    result=dict(method=m)
    for name,g in grids.items():
        if name in ('interior','zero','upper'):
            error=forward(layers,g,2)[2]
        else:
            target={'payoff':np.maximum(g[:,0]-1,0.),'left':0.,'right':forwards(g)[0]}[name]
            error=forward(layers,g,0)-target
        require(np.isfinite(error).all(),'Invalid diagnostic')
        result[name+'_rms']=np.sqrt(np.mean(error**2))
        result[name+'_max']=np.max(abs(error))
    for h,label in ((1e-4,'fd'),(5e-5,'fd_half')):
        shift=np.array([h,0.,0.])
        deriv=(forward(layers,x+shift,0)-forward(layers,x-shift,0))/(2*h)
        err=np.abs(deriv-delta)
        use=np.isfinite(err)
        result[label+'_n']=int(use.sum())
        result[label+'_max']=err[use].max() if use.any() else np.nan
        result[label+'_mae']=err[use].mean() if use.any() else np.nan
    return result


def torch_predictions(model,x):
    import torch
    state=torch.from_numpy(x.astype(np.float64)).requires_grad_(True)
    value=model(state)
    gradient,=torch.autograd.grad(value.sum(),state)
    return value.detach().numpy(),gradient[:,0].detach().numpy()


def evaluated(train,test,models,folder,use_torch):
    check_split(test,'test')
    x=test['test_x']
    data.distinct(train['train_x'],train['val_x'],x)
    require(test['mlp_sha256'].item()==data.MODEL_SHA==sha(data.MODEL),'Unexpected MLP')
    for name,grid in data.GRIDS.items():
        np.testing.assert_array_equal(test[name+'_grid'],grid)
    np.testing.assert_array_equal(test['test_y'],test['scalar_y'])
    np.testing.assert_array_equal(test['test_delta'],test['scalar_delta'])
    np.testing.assert_array_equal(~test['test_ood'].any(1),test['in_support'])
    rows,diag,timing=[],[],[]
    for m in BASE:
        row=fields(x,*(test[m+'_'+k] for k in ('y','delta','put_y','put_delta')))
        np.testing.assert_array_equal(row['legal'],test[m+'_legal'])
        # CPUs can differ by a few ulps in vector exponentials.
        for key in ('parity','delta_parity'):
            np.testing.assert_allclose(row[key],test[m+'_'+key],rtol=0,atol=1e-13)
        rows.append(row)
        elapsed=float(test[m+'_seconds'].item())
        require(np.isfinite(elapsed) and elapsed>0,'Invalid baseline time')
        scope={'scalar':'call and put, ordinary and tight integrations',
               'guarded':'paired call and put batch with shared surfaces'}.get(m,'independent call and put')
        timing.append(dict(method=m,inference_seconds=elapsed,scope=scope))
    grids=checks_grid()
    if use_torch:
        import pinn_train
        import torch
        torch.set_num_threads(1)
    for m,(meta,layers,mse) in zip(MODELS,models,strict=True):
        y,d=forward(layers,x)
        elapsed=np.nan
        if use_torch:
            model=pinn_train.load_model(folder/'jobs'/(m[3:]+'.npz'))
            with torch.no_grad():
                val=model(torch.tensor(train['val_x'],dtype=torch.float32)).double()
                target=torch.tensor(train['val_y'],dtype=torch.float32).double()
                actual=(val-target).square().mean().item()
            require(abs(np.sqrt(actual)-np.sqrt(meta['best_val_mse']))<=2e-6,'Torch validation mismatch')
            model.double()
            start=perf_counter()
            a,b=torch_predictions(model,x)
            f,c=forwards(x)
            put,put_delta=a-f,b-c
            elapsed=perf_counter()-start
            np.testing.assert_allclose(y,a,rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(d,b,rtol=1e-10,atol=1e-11)
            row=fields(x,a,b,put,put_delta)
        else:
            row=fields(x,y,d)
        rows.append(row)
        rec=diagnostics(m,layers,x,row['delta'],grids)
        rec.update(seed=meta['seed'],arm=meta['arm'],weight=meta['weight'],best_step=meta['best_step'],
                   val_mse=meta['best_val_mse'],replayed_val_mse=mse)
        diag.append(rec)
        timing.append(dict(method=m,inference_seconds=elapsed,scope='call and parity put',
                           train_seconds=meta['seconds'],cpu_seconds=meta['cpu_seconds'],
                           threads=meta['threads'],peak_rss_mib=meta['peak_rss_mib']))
    panel=pack(x,test['test_ood'],METHODS,rows)
    panel['guarded_fallback']=test['guarded_flags']!=''
    require(panel['guarded_fallback'].shape==(len(x),2),'Guard status dimensions')
    return panel,pd.DataFrame(diag),pd.DataFrame(timing)


def pairs():
    for i,seed in enumerate(SEEDS):
        for label,a,b in (('primary',3,1),('boundary-data',1,0),
                          ('pde0.1-boundary',2,1),('pde10-boundary',4,1)):
            yield label,seed,MODELS[5*i+a],MODELS[5*i+b]
    for a,b in (('pde_mid','pde_coarse'),('pde','pde_mid'),('pde','pde_coarse')):
        yield a+'-'+b,0,a,b


def scores(panel):
    """Intersect all prices and deltas on both sides. Keep illegal finite values."""
    names=panel['methods'].tolist()
    require(tuple(names)==METHODS,'Wrong method order')
    masks={'all':np.ones(len(panel['x']),bool),'in_support':panel['in_support'],
           'out_of_support':~panel['in_support']}
    metrics,coverage,contrasts=[],[],[]
    for group,use in masks.items():
        common=use & panel['common']
        n=int(common.sum())
        for j,name in enumerate(names):
            subset=use & panel['valid'][j]
            row=dict(method=name,subset=group,scheduled=int(use.sum()),finite=int(subset.sum()),
                     paired_scalar=int((subset & panel['valid'][0]).sum()),common=n,
                     call_legal=int((use & panel['legal'][j,:,0]).sum()),
                     put_legal=int((use & panel['legal'][j,:,1]).sum()),
                     parity_max=K*abs(panel['parity'][j,subset]).max() if subset.any() else np.nan,
                     delta_parity_max=abs(panel['delta_parity'][j,subset]).max() if subset.any() else np.nan)
            coverage.append(row)
        for side,prefix in (('C',''),('P','put_')):
            levels=[panel[prefix+k][:,common]*factor for k,factor in (('y',K),('delta',1))]
            errors=[np.abs(v-v[:1]) for v in levels]
            for j,name in enumerate(names):
                row=dict(method=name,subset=group,side=side,n=n)
                for key,dif in zip(('price','delta'),errors):
                    e=dif[j]
                    row[key+'_mae']=e.mean() if n else np.nan
                    row[key+'_rmse']=np.sqrt(np.mean(e**2)) if n else np.nan
                    row[key+'_max']=e.max() if n else np.nan
                metrics.append(row)
            for label,seed,a,b in pairs():
                i,j=names.index(a),names.index(b)
                row=dict(subset=group,side=side,comparison=label,seed=seed,first=a,reference=b,n=n)
                for key,v,e in zip(('price','delta'),levels,errors):
                    row[key+'_gap']=np.mean(e[i]-e[j]) if n else np.nan
                    row[key+'_distance']=np.mean(abs(v[i]-v[j])) if n else np.nan
                contrasts.append(row)
    comparisons=pd.DataFrame(contrasts)
    by_seed=comparisons[comparisons.seed.ne(0)]
    ranges=by_seed.groupby(['subset','side','comparison'],sort=False,as_index=False).agg(
        seeds=('price_gap','count'),price_min=('price_gap','min'),price_max=('price_gap','max'),
        delta_min=('delta_gap','min'),delta_max=('delta_gap','max'))
    return dict(metrics=pd.DataFrame(metrics),coverage=pd.DataFrame(coverage),contrasts=comparisons,
                seed_ranges=ranges)


def identity(folder):
    return dict(freeze=sha(folder/'freeze.json'),test=sha(folder/'test.npz'),
                evaluator=sha(Path(__file__)),controls=sha(HERE/'pinn_data.py'))


def run(folder):
    folder=Path(folder)
    result=folder/'result'
    require(not result.exists(),'Use --verify for an existing result')
    train,models=verify_development(folder)
    source=identity(folder)
    pred,diag,timing=evaluated(train,load(folder/'test.npz'),models,folder,True)
    tables=dict(scores(pred),diagnostics=diag,timing=timing)
    with TemporaryDirectory(dir=folder) as temp:
        dest=Path(temp)/'result'
        dest.mkdir()
        np.savez_compressed(dest/'predictions.npz',**pred)
        for k,v in tables.items():
            v.to_csv(dest/(k+'.csv'),index=False)
        receipt=dict(stage='ANN01',inputs=source,files={f.name:sha(f) for f in sorted(dest.iterdir())})
        (dest/'complete.json').write_text(json.dumps(receipt,sort_keys=True)+'\n')
        frozen(folder)
        require(identity(folder)==source,'Changed inputs during evaluation')
        dest.rename(result)


def review(folder=DEFAULT):
    """Return (prediction arrays, DataFrames) for the no-Torch notebook route."""
    folder=Path(folder)
    train,models=verify_development(folder)
    result=folder/'result'
    receipt=json.loads((result/'complete.json').read_text())
    names={'predictions.npz',*(k+'.csv' for k in TABLES)}
    require(receipt['stage']=='ANN01' and receipt['inputs']==identity(folder)
            and set(receipt['files'])==names,'Wrong evaluation release')
    for name,h in receipt['files'].items():
        require(sha(result/name)==h,'Altered output '+name)
    expected,diag,timing=evaluated(train,load(folder/'test.npz'),models,folder,False)
    pred=load(result/'predictions.npz')
    require(pred.keys()==expected.keys(),'Unexpected prediction schema')
    for key,a in pred.items():
        if a.dtype.kind=='f':
            np.testing.assert_allclose(a,expected[key],atol=1e-10,rtol=1e-10,equal_nan=True)
        else:
            np.testing.assert_array_equal(a,expected[key])
    tables={name:pd.read_csv(result/(name+'.csv'),float_precision='round_trip') for name in TABLES}
    seconds=tables['timing'].inference_seconds
    require((np.isfinite(seconds)&(seconds>0)).all(),'Nonpositive observed inference time')
    timing.loc[len(BASE):,'inference_seconds']=seconds.iloc[len(BASE):].to_numpy()
    for name,check in dict(scores(pred),diagnostics=diag,timing=timing).items():
        pd.testing.assert_frame_equal(check,tables[name],check_dtype=False,rtol=1e-8,atol=1e-9)
    return pred,tables


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder',type=Path,default=DEFAULT)
    options=cli.add_mutually_exclusive_group()
    options.add_argument('--verify',action='store_true')
    options.add_argument('--check-freeze',action='store_true')
    args=cli.parse_args()
    if args.check_freeze:
        verify_development(args.folder)
        print('Verified all development checkpoints',sha(args.folder/'freeze.json'))
    else:
        if not args.verify:
            run(args.folder)
        arrays,_=review(args.folder)
        print('Verified methods',len(arrays['methods']),'common states',int(arrays['common'].sum()))
