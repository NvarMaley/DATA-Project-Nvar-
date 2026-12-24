"""Synthetic convergence audit. OpenAI Codex assisted."""
from dataclasses import replace
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
from .pde import operators,solve,extract
from .heston_cases import ROOT,fixtures,digest
from .heston_scalar import adaptive


def audit():
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    parent = ROOT/'runs/preparation/07_pde'
    parent.mkdir(exist_ok=True,parents=True)
    staging = TemporaryDirectory(dir=parent)
    folder = Path(staging.name)/'tables'
    folder.mkdir(exist_ok=True,parents=True)
    base = fixtures()[6]
    grids = {'base':(80,40,40)}
    for axis, factors in {'x':(1,0,0),'v':(0,1,0),'time':(0,0,1),'joint':(1,1,1)}.items():
        for m in (2,4):
            grids[axis+str(m)] = tuple(n*m**p for n,p in zip(grids['base'],factors))
    grids.update(expanded=(480,240,160),damped=(80,40,40))
    rows, edges, controls = [],[],[]
    x,v,mixed,a,b = operators(base,80,40,1.)
    test = np.outer(v,x).ravel()
    cross = (mixed@test).reshape(len(v),len(x))[:,1:-1]
    controls.append(('mixed',abs(cross-base.rho*base.xi*v[:,None]).max(),1e-11))
    zero = (b@test).reshape(len(v),len(x))[0,1:-1]
    controls.append(('zero drift',abs(zero-base.kappa*base.theta*x[1:-1]).max(),1e-11))
    for side in ('C','P'):
        for model in ('Heston','constant'):
            o = replace(base,side=side,name=base.name[:-1]+side)
            if model=='constant':
                o = replace(o,xi=0.)
            ref = adaptive(o,tight=True)
            if ref['warnings']:
                raise ArithmeticError(ref['warnings'])
            for label,(nx,nv,nt) in grids.items():
                scale = 1.5 if label=='expanded' else 1.
                grid = solve(o,nx,nv,nt,scale,label=='damped')
                x,v,u = grid
                low,high = u.min(),u.max()
                price,delta = extract(grid,o.spot,o.strike,o.v0)
                h = o.spot*1e-5
                bump = (extract(grid,o.spot+h,o.strike,o.v0)[0]-
                        extract(grid,o.spot-h,o.strike,o.v0)[0])/(2*h)
                rows.append(dict(key=o.name,model=model,side=side,grid=label,nx=nx,nv=nv,nt=nt,
                    dx=x[1]-x[0],dv=v[1],dt=o.t/nt,minimum=low,maximum=high,
                    price=price,delta=delta,reference_price=ref['price'],reference_delta=ref['delta'],
                    price_error=price-ref['price'],delta_error=delta-ref['delta'],bump_gap=abs(delta-bump)))
                cp = 1 if side=='C' else -1
                asym = np.maximum(cp*(o.strike*np.exp(x[[0,-1]]-o.q*o.t)-o.strike*np.exp(-o.r*o.t)),0.)
                edges.append(dict(model=model,side=side,grid=label,
                    endpoint_gap=abs(u[:,[0,-1]]-asym).max(),
                    top_second_difference=abs(u[-1]-2*u[-2]+u[-3]).max(),
                    strike_second_difference=abs(np.diff(u[nv//20,nx//2-1:nx//2+2],2)[0])))
                if model=='Heston' and label in ('base','joint2','joint4','expanded'):
                    for ratio,var in ((.99,.04),(1.01,.04),(1.,0.),(1.,.001)):
                        state = replace(o,spot=o.strike*ratio,v0=var)
                        exact = adaptive(state,tight=True)
                        if exact['warnings']:
                            raise ArithmeticError(exact['warnings'])
                        p,d = extract(grid,state.spot,o.strike,var)
                        edges.append(dict(model=model,side=side,grid=label,ratio=ratio,v0=var,
                                          price_gap=p-exact['price'],delta_gap=d-exact['delta']))
    table = pd.DataFrame(rows)
    bounds = pd.DataFrame(edges)
    orders = []
    for (model,side), block in table.groupby(['model','side']):
        data = block.set_index('grid')
        for field in ('price','delta'):
            for axis in ('x','v','time','joint'):
                e = data.loc[['base',axis+'2',axis+'4'],field+'_error'].to_numpy()
                changes = np.diff(e)
                orders.append(dict(model=model,side=side,quantity=field,axis=axis,
                    first=e[0],second=e[1],third=e[2],oscillation=changes.prod()<0,
                    sign_change=bool(np.any(e[1:]*e[:-1]<0)),
                    order12=np.log2(abs(e[0]/e[1])) if min(abs(e[:2]))>1e-12 else np.nan,
                    order24=np.log2(abs(e[1]/e[2])) if min(abs(e[1:]))>1e-12 else np.nan,
                    self_order=np.log2(abs(changes[0]/changes[1])) if min(abs(changes))>1e-12 else np.nan))
            controls.append((model+side+' '+field+' refinement',abs(data.loc['joint4',field+'_error']),
                             abs(data.loc['base',field+'_error'])))
            controls.append((model+side+' '+field+' extension',
                             abs(data.loc['expanded',field]-data.loc['joint4',field]),
                             .01 if field=='price' else 1e-4))
    for label,block in table.groupby('grid'):
        for model,pair in block.groupby('model'):
            cf,pt = pair.sort_values('side').to_dict('records')
            factor = np.exp(-base.q*base.t)
            controls.extend([(model+label+' parity price',abs(cf['price']-pt['price']-
                base.spot*factor+base.strike*np.exp(-base.r*base.t)),.01),
                (model+label+' parity delta',abs(cf['delta']-pt['delta']-factor),1e-5)])
    controls.extend([('endpoints',bounds.endpoint_gap.max(),1e-9),
                     ('spot conversion',table.bump_gap.max(),1e-7)])
    checks = pd.DataFrame(controls,columns=['check','error','limit'])
    checks['passed'] = checks.error<=checks.limit
    trends = pd.DataFrame(orders)
    for name,frame in [('grid',table),('boundary',bounds),('checks',checks),('orders',trends)]:
        frame.to_csv(folder/(name+'.csv'),index=False)
    fig,axes = plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,field,unit in zip(axes,['price','delta'],['index points','shares per unit']):
        for key,block in table.groupby(['model','side']):
            curve = block.set_index('grid').loc[['base','joint2','joint4']]
            ax.loglog([1,2,4],curve[field+'_error'].abs(),marker='o',label=' '.join(key))
        ax.set(xticks=[1,2,4],xticklabels=['1','2','4'],xlabel='Joint refinement factor',
               ylabel='Absolute '+field+' error ('+unit+')')
        ax.grid(alpha=.25)
    axes[0].legend()
    fig.savefig(folder/'pde_convergence.pdf', metadata={'CreationDate':None})
    fig.savefig(ROOT/'docs/figures/07_pde.png',dpi=150)
    plt.close(fig)
    manifest = {f.name:digest(f) for f in [Path(__file__),Path(__file__).with_name('pde.py'),
                Path(__file__).with_name('heston_cases.py'),Path(__file__).with_name('heston_scalar.py'),
                *sorted(folder.glob('*.csv')),folder/'pde_convergence.pdf']}
    (folder/'receipt.json').write_text(json.dumps(manifest,indent=2))
    target = parent/digest(folder/'receipt.json')
    if target.exists():
        for file in folder.iterdir():
            if digest(file)!=digest(target/file.name):
                raise ValueError('Receipt mismatch')
    else:
        folder.rename(target)
    staging.cleanup()
    return table,bounds,trends,checks,target
