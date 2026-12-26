"""Synthetic PINN development labels and separately invoked post-freeze controls.

x = S/K, y = C/K, so dy/dx is spot delta. All price-like outputs, including
parity and convergence gaps, are in units of K. No clipping or row selection.
Developed with OpenAI Codex.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.interpolate import RectBivariateSpline
from scipy.sparse.linalg import splu
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from spxv2 import heston_scalar as hs
from spxv2.heston_batch import guarded, legal
from spxv2.heston_cases import Option, TOL_D, TOL_P
from spxv2.mlp_fit import reload_trial
from spxv2.pde import HV, operators
from spxv2.stage import digest
from spxv2.synthetic_design import support, SPOT

K, R, Q = 100., .03, .015
PARAMS = (2., .04, .3, -.7)
LOW, HIGH = [.65, .01, 30/365], [1.4, .16, .75]
DESIGN = {'train': (581011, 14), 'val': (581012, 11), 'test': (581013, 10)}
GRIDS = {'pde_coarse': (80,40,40), 'pde_mid': (160,80,80), 'pde': (320,160,160)}
MODEL = ROOT/'evidence/mlp/14.npz'
MODEL_SHA = 'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'


def states(split):
    seed, m = DESIGN[split]
    return qmc.scale(qmc.Sobol(3, scramble=True, seed=seed).random_base2(m), LOW, HIGH)


def distinct(*parts):
    x = np.concatenate(parts).astype(np.float32)
    if not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x):
        raise ValueError('Nonfinite or repeated state at training precision')


def inputs(x, neural=False):
    spot = np.full(len(x), SPOT) if neural else K*x[:,0]
    strike = SPOT/x[:,0] if neural else np.full(len(x), K)
    return np.column_stack((spot, strike, x[:,2], np.tile([R,Q], (len(x),1)),
                            x[:,1], np.tile(PARAMS, (len(x),1))))


def options(x, side):
    return [Option(side+str(i), *row, side) for i,row in enumerate(inputs(x))]


def compiler():
    # Compile the original callback in a private temporary folder, even in a clean clone.
    before = hs.BASE
    try:
        hs.BASE = Path(tempfile.gettempdir())
        return hs.ScalarCompiler()
    finally:
        hs.BASE = before


def reference(opts, cc):
    """Require numerical agreement of ordinary and tighter adaptive quadrature."""
    pairs = []
    for o in opts:
        a, b = (hs.adaptive(o, cc, tight=t) for t in (False, True))
        if any(z['warnings'] or not legal(o,z['price'],z['delta']) for z in (a,b)):
            raise ArithmeticError('Unresolved scalar reference '+o.name)
        dp, dd = b['price']-a['price'], b['delta']-a['delta']
        if abs(dp)>TOL_P or abs(dd)>TOL_D:
            raise ArithmeticError('Unstable scalar reference '+o.name)
        pairs.append((b['price']/K, b['delta'], dp/K, dd, b['error_price']/K,
                      b['error_delta'], b['cap'], b['neval']))
    return np.asarray(pairs).T


def label_fields(prefix, z):
    names = ('y','delta','refinement_y','refinement_delta','error_estimate_y',
             'error_estimate_delta','cap','neval')
    return {prefix+'_'+k: a for k,a in zip(names,z,strict=True)}


def development(cc):
    x, v = states('train'), states('val')
    distinct(x,v)
    out = {}
    for split,rows in [('train',x),('val',v)]:
        out[split+'_x'] = rows
        out[split+'_ood'] = support(inputs(rows, True))
        out[split+'_seed'] = DESIGN[split][0]
        out.update(label_fields(split, reference(options(rows,'C'),cc)))
    return out


def adi(rows, side, grid):
    """Stream chapter 07 HV sweeps over maturities with two implicit half-steps.

    Same log-spot domain [-1,1] and variance domain [0,.8] as the base solver.
    Tensor cubic splines at the two adjacent levels, then linear time interpolation.
    """
    nx,nv,nt = grid
    o = options(rows[:1],side)[0]
    x,v,mixed,a,b = operators(o,nx,nv,1.)
    dt = HIGH[2]/nt
    logx = np.log(rows[:,0])
    if (not np.isfinite(rows).all() or np.any(rows<LOW) or np.any(rows>HIGH)
            or np.any(rows[:,2]<dt) or side not in ('C','P')):
        raise ValueError('Invalid PDE evaluation request')
    sign = 1 if side=='C' else -1
    s = K*np.exp(x)
    u = np.tile(np.maximum(sign*(s-K),0.),nv+1)
    shape = (nv+1,nx+1)
    def impose(y,t):
        ends = np.maximum(sign*(s[[0,-1]]*np.exp(-Q*t)-K*np.exp(-R*t)),0.)
        y.reshape(shape)[:,[0,-1]] = ends
        return y
    ident = sparse.eye(len(u),format='csc')
    step = HV*dt
    lx = splu((ident-step*a).tocsc(),permc_spec='NATURAL')
    perm = np.arange(len(u)).reshape(shape).T.flatten()
    lv = splu((ident-step*b[perm,:][:,perm]).tocsc(),permc_spec='NATURAL')
    def sweep(y,anchor,t):
        z = lx.solve(impose(y-step*(a@anchor),t))
        out = np.empty_like(z)
        out[perm] = lv.solve((z-step*(b@anchor))[perm])
        return out
    def total(y):
        return mixed@y + a@y + b@y
    implicit = splu((ident-dt/2*(mixed+a+b)).tocsc())
    for half in (1,2):
        u = implicit.solve(impose(u,half*dt/2))
    del implicit
    result = np.zeros((2,len(rows)))
    weights = np.zeros(len(rows))
    levels = rows[:,2]/dt
    for i in range(1,nt+1):
        if i>1:
            predictor = u + dt*total(u)
            first = sweep(predictor,u,i*dt)
            u = sweep(predictor + .5*dt*total(first-u),first,i*dt)
        if not np.isfinite(u).all():
            raise ArithmeticError('Nonfinite ADI surface')
        w = 1.-np.abs(levels-i)
        use = w>0
        if use.any():
            surface = RectBivariateSpline(v,x,u.reshape(shape))
            args = rows[use,1], logx[use]
            result[0,use] += w[use]*surface.ev(*args)/K
            result[1,use] += w[use]*surface.ev(*args,dy=1)/(K*rows[use,0])
            weights[use] += w[use]
    if not np.allclose(weights,1.,rtol=0,atol=1e-12):
        raise ArithmeticError('Missing maturity interpolation weight')
    return result


def neural(rows, side, model):
    # Homogeneity maps (100x,100) to (2500,2500/x). Spot delta is degree zero.
    features = inputs(rows,True)
    price,delta = model(features,side)
    return np.array([price/features[:,1],delta])


def record(out, name, rows, values, elapsed):
    (c,d),(p,e) = values
    if not np.isfinite(values).all():
        raise ArithmeticError('Nonfinite prediction in '+name)
    forward = rows[:,0]*np.exp(-Q*rows[:,2])-np.exp(-R*rows[:,2])
    bounds = np.column_stack([[legal(o,px*K,dt) for o,px,dt in
                               zip(options(rows,side),price,delta,strict=True)]
                              for side,(price,delta) in zip('CP',values,strict=True)])
    data = dict(y=c,delta=d,put_y=p,put_delta=e,parity=c-p-forward,
                delta_parity=d-e-np.exp(-Q*rows[:,2]),legal=bounds,seconds=elapsed)
    out.update({name+'_'+k: v for k,v in data.items()})


def comparisons(rows, cc):
    """Single-pass batch timings include both sides, excluding model load and compilation."""
    if digest(MODEL) != MODEL_SHA:
        raise ValueError('Unexpected supervised model')
    model = reload_trial(MODEL)
    out = dict(test_x=rows,test_ood=support(inputs(rows,True)),mlp_sha256=MODEL_SHA)
    out['in_support'] = ~out['test_ood'].any(axis=1)
    contracts = [options(rows,s) for s in 'CP']
    tick = perf_counter()
    refs = [reference(opts,cc) for opts in contracts]
    record(out,'scalar',rows,[z[:2] for z in refs],perf_counter()-tick)
    for prefix,z in zip(('scalar','scalar_put'),refs):
        out.update(label_fields(prefix,z))
    out.update(test_y=out['scalar_y'],test_delta=out['scalar_delta'])
    tick = perf_counter()
    result,events,_ = guarded(contracts[0]+contracts[1],cc)
    elapsed = perf_counter()-tick
    if not all(a['valid'] for a in result):
        raise ArithmeticError('Unresolved guarded contract, no partial comparison')
    fast = np.array([(a['price']/K,a['delta']) for a in result]).reshape(2,len(rows),2)
    record(out,'guarded',rows,fast.transpose(0,2,1),elapsed)
    flags = {event[0]:event[1] for event in events}
    out['guarded_flags'] = np.array([[flags.get(o.name,'') for o in side] for side in contracts]).T
    tick = perf_counter()
    values = [neural(rows,side,model) for side in 'CP']
    record(out,'mlp',rows,values,perf_counter()-tick)
    for name,grid in GRIDS.items():
        tick = perf_counter()
        values = [adi(rows,side,grid) for side in 'CP']
        record(out,name,rows,values,perf_counter()-tick)
        out[name+'_grid'] = grid
    return out


def reserved(cc):
    rows = states('test')
    distinct(states('train'),states('val'),rows)
    return dict(comparisons(rows,cc),test_seed=DESIGN['test'][0])


def save(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        np.savez_compressed(tmp,**data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train',type=Path)
    group.add_argument('--test',type=Path,help='Reserved comparison only after training and model freeze')
    args = parser.parse_args()
    target = args.train or args.test
    if target.exists():
        raise FileExistsError(target)
    data = (development if args.train else reserved)(compiler())
    save(target,data)
    print(target,digest(target))
