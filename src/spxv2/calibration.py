"""Session calibration with independent physical-call budgets. OpenAI Codex assisted."""
from dataclasses import replace
from time import perf_counter,process_time
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
from .stage import ROOT,digest
from .heston_cases import Option
from .heston_scalar import adaptive
from .heston_batch import guarded

CONFIG = json.loads((ROOT/'config/acceptance.json').read_text())
C = CONFIG['calibration']
ORDER = ['v0','kappa','theta','xi','rho']
BOX = np.array([CONFIG['bounds'][k] for k in ORDER])
STARTS = np.array(C['start_vectors'])
assert CONFIG['parameter_order']==ORDER and STARTS.shape==(3,5)


def weights(spreads):
    w = 1/np.maximum(spreads,C['spread_floor_index_points'])**2
    return w/w.sum()


def adequate(count,terms,role):
    if role not in ('fit','score'):
        raise ValueError(role)
    return count>=C['min_'+role+'_quotes'] and terms>=C['min_'+role+'_expiries']


def contracts(frame):
    return [Option(str(i),float(row.spot),float(row.k),row.days/365,row.rate,row.carry,
                   *STARTS[0],row.side) for i,row in enumerate(frame.itertuples())]


def prices(template,params,engine,compiler):
    # The validation adapter binds a price-only MLP to this fit panel.
    # Share the identical call budget, Jacobian and objective across engines.
    if engine=='mlp':
        return compiler(params),0
    v,k,t,x,r = params
    batch = [replace(o,v0=v,kappa=k,theta=t,xi=x,rho=r) for o in template]
    if engine=='guarded':
        result,log,_ = guarded(batch,compiler)
        if not all(row['valid'] for row in result):
            raise ArithmeticError('quarantine')
        return np.array([row['price'] for row in result]),len(log)
    if engine not in ('scalar','tight'):
        raise ValueError(engine)
    values = []
    for o in batch:
        result = adaptive(o,compiler,tight=engine=='tight')
        if result['warnings']:
            raise ArithmeticError(str(result['warnings']))
        values.append(result['price'])
    return np.array(values),0


class Exhausted(Exception):
    pass


def restart(options,mid,scale,engine,compiler,box,index):
    before,cpu = perf_counter(),process_time()
    lo,hi = box.T
    x0 = (STARTS[index]-lo)/(hi-lo)
    cache,events,spectra = {},[],{}
    best = None
    def request(x,kind):
        nonlocal best
        key = x.tobytes()
        row = dict(request=len(events)+1,kind=kind,x=x.tolist(),actual=False,
                   wall=0.,cpu=0.,fallback=0,loss=None,status='cache')
        events.append(row)
        if key not in cache:
            if len(cache)>=C['max_calls_per_start']:
                row['status']='budget_stop'
                raise Exhausted
            row.update(actual=True,status='failed')
            begin,clock = perf_counter(),process_time()
            try:
                prediction,row['fallback'] = prices(options,lo+x*(hi-lo),engine,compiler)
                residual = (prediction-mid)*scale
                if not np.isfinite(residual).all():
                    raise ArithmeticError('invalid residual')
                cache[key] = residual
                row['status']='priced'
            finally:
                row.update(wall=perf_counter()-begin,cpu=process_time()-clock)
        error = cache[key]
        row['loss'] = float(np.linalg.norm(error))
        if kind=='objective' and (best is None or row['loss']<best[0]):
            best = row['loss'],x.copy()
        return error

    def jac(x):
        base = request(x,'anchor')
        columns = []
        for j in range(5):
            h = C['jacobian_box_step']
            if x[j]+h>1:
                h = -h
            trial = x.copy()
            trial[j] += h
            columns.append((request(trial,'probe_'+ORDER[j])-base)/h)
        matrix = np.column_stack(columns)
        spectra[x.tobytes()] = np.linalg.svd(matrix,compute_uv=False).tolist()
        return matrix

    reason = ''
    try:
        ans = least_squares(lambda x:request(x,'objective'),x0,jac=jac,method='trf',
            bounds=(0.,1.),max_nfev=C['max_calls_per_start'],**{k:C[k] for k in ('ftol','gtol','xtol')})
        status = 'converged' if ans.success else 'solver_limit'
        reason = str(ans.message)
    except Exhausted:
        status = 'budget'
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
        status,reason = 'numerical',str(exc)[:160]
    result = dict(start=index,initial=x0.tolist(),exit=status,reason=reason,
        actual=sum(e['actual'] for e in events),requests=len(events),wall=perf_counter()-before,
        cpu=process_time()-cpu,events=events,loss=None,params=None,spectrum=None)
    if best is not None:
        loss,x = best
        sv = spectra.get(x.tobytes())
        cond = sv[0]/sv[-1] if sv and sv[-1]>0 else None
        result.update(loss=loss,params=(lo+x*(hi-lo)).tolist(),spectrum=sv,condition=cond,
            weak=None if not sv else cond is None or cond>=C['jacobian_condition_threshold'],
            boundary=bool(np.minimum(x,1-x).min()<=C['bound_margin_fraction']),
            feller=bool(2*result_param(box,x,1)*result_param(box,x,2)>=result_param(box,x,3)**2))
    return result


def result_param(box,x,j):
    return box[j,0]+x[j]*(box[j,1]-box[j,0])


def fit(frame,engine,compiler,variant='base'):
    box = BOX.copy()
    if variant=='wide':
        box[3,1]=3.
    if not adequate(len(frame),frame.expiry.nunique(),'fit'):
        return dict(status='insufficient',starts=[],params=None)
    template = contracts(frame)
    scale = np.sqrt(weights(frame.ask.to_numpy()-frame.bid.to_numpy()))
    if variant=='equal':
        scale = np.full(len(frame),1/np.sqrt(len(frame)))
    starts = [restart(template,frame.mid.to_numpy(),scale,engine,compiler,box,i) for i in range(3)]
    usable = [s for s in starts if s['loss'] is not None and s['exit']!='numerical']
    if not usable:
        return dict(status='failed',starts=starts,params=None)
    winner = min(usable,key=lambda s:(s['loss'],s['start']))
    near = [s['params'] for s in usable if s['loss']-winner['loss']<=max(
        C['comparable_start_loss_floor_index_points'],winner['loss']*C['comparable_start_loss_fraction'])]
    span = float(np.max(np.ptp(near,axis=0)/(box[:,1]-box[:,0])))
    converged = [s for s in usable if s['exit']=='converged']
    return dict(status=winner['exit'],params=winner['params'],selected=winner['start'],
        loss=winner['loss'],span=span,unstable=span>C['normalized_start_span_threshold'],
        converged_only=min((s['loss'],s['start']) for s in converged) if converged else None,starts=starts)
