"""Notebook 13 matched-budget calibration search. OpenAI Codex assisted."""
from time import perf_counter
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.stats import qmc
import numpy as np
from .gp_design import Exact
from .synthetic_design import BOX, SEEDS

BUDGETS = (25, 50, 100)
METHODS = ('ei', 'ei_explore', 'random', 'trf')


class LimitReached(Exception):
    pass


def improvement(best, mean, sd):
    """Expected reduction of a loss, including zero posterior uncertainty."""
    gap, sigma = np.broadcast_arrays(best-np.asarray(mean,float),np.asarray(sd,float))
    if not np.isfinite(gap).all() or not np.isfinite(sigma).all() or (sigma<0).any():
        raise ValueError('Invalid posterior')
    z = np.divide(gap,sigma,out=np.zeros_like(gap),where=sigma>0)
    return np.where(sigma==0,np.maximum(gap,0),
                    gap*ndtr(z)+sigma*np.exp(-.5*z*z)/np.sqrt(2*np.pi))


def allocate(residuals, seed=SEEDS['extensions'], *, iterations=20):
    """Use only fit residuals. Score observations cannot enter the acquisition function."""
    initial, exploration, candidates = np.random.SeedSequence([seed,13]).spawn(3)
    first = qmc.LatinHypercube(5,seed=np.random.default_rng(initial)).random(10)
    random = np.random.default_rng(exploration).random((90,5))
    rows=[]
    dimension=None
    for method in METHODS:
        stream = np.random.default_rng(candidates)
        records=[]
        started=perf_counter()
        def charge(unit, origin, **details):
            nonlocal dimension
            if len(records)>=100:
                raise LimitReached
            unit=np.array(unit,dtype=float,copy=True)
            if unit.shape!=(5,) or not np.isfinite(unit).all() or (unit<0).any() or (unit>1).any():
                raise ValueError('Invalid search point')
            x=BOX[:,0]+unit*np.ptp(BOX,axis=1)
            row=dict(method=method,call=len(records)+1,origin=origin,
                     unit=unit.tolist(),params=x.tolist(),**details)
            tick=perf_counter()
            try:
                value=np.asarray(residuals(x.copy()),dtype=float)
                if value.ndim!=1 or not len(value) or (dimension is not None and len(value)!=dimension):
                    raise ValueError('Fit universe changed')
                if not np.isfinite(value).all() or not np.isfinite(np.linalg.norm(value)):
                    raise ArithmeticError('Nonfinite objective')
                dimension=len(value)
                row.update(status='ok',loss=float(np.linalg.norm(value)))
            except (ArithmeticError,np.linalg.LinAlgError) as error:
                row.update(status='failed',loss=None,reason=type(error).__name__)
                value=None
            row.update(pricing_s=perf_counter()-tick,elapsed_s=perf_counter()-started)
            records.append(row)
            return value
        for point in first:
            charge(point,'initial')
        def good():
            return [row for row in records if row['status']=='ok']
        if not good():
            raise ArithmeticError('No priced initial surface')
        if method=='trf':
            def request(unit):
                result=charge(unit,'solver')
                if result is None:
                    raise FloatingPointError('Failed solver probe')
                return result
            while len(records)<100:
                best=min(good(),key=lambda row:row['loss'])
                start=best['unit'] if len(records)==10 else random[len(records)-10]
                try:
                    least_squares(request,start,method='trf',bounds=(0.,1.),
                                  max_nfev=100,jac='2-point')
                except LimitReached:
                    break
                except (FloatingPointError,np.linalg.LinAlgError):
                    continue
        else:
            for step in range(90):
                if method=='random':
                    charge(random[step],'random')
                    continue
                tick=perf_counter()
                pool=stream.random((2048,5))
                observed=good()
                x=np.array([row['unit'] for row in observed])
                y=np.array([row['loss'] for row in observed])
                try:
                    gp=Exact(x,y,kind='matern52',iterations=iterations)
                    mean,sd=gp.predict(pool,observation=True)
                    gain=improvement(y.min(),mean,sd)
                    explore=method=='ei_explore' and (step+1)%5==0
                    index=0 if explore else int(np.argmax(gain))
                    details=dict(mu=float(mean[index]),sd=float(sd[index]),
                                 expected_gain=float(gain[index]),fit=gp.info())
                    origin='uniform' if explore else 'acquisition'
                except (ArithmeticError,np.linalg.LinAlgError) as error:
                    origin='failed_acquisition'
                    details=dict(failure=type(error).__name__)
                    index=0
                charge(pool[index],origin,acquisition_s=perf_counter()-tick,**details)
        if len(records)!=100:
            raise RuntimeError('Wrong number of charged requests')
        incumbent=None
        for row in records:
            if row['status']=='ok' and (incumbent is None or row['loss']<incumbent['loss']):
                incumbent=row
            row['best_call']=incumbent['call'] if incumbent else None
            row['best_loss']=incumbent['loss'] if incumbent else None
            rows.append(row)
    return rows


def evaluate_locked(rows, score):
    """Freeze every choice before independent scoring. Count score calls separately."""
    if len(rows)!=400:
        raise ValueError('Incomplete ledger')
    books={}
    for method in METHODS:
        block=[r for r in rows if r['method']==method]
        if [r['call'] for r in block]!=list(range(1,101)):
            raise ValueError('Misordered requests')
        if np.any(np.diff([r['elapsed_s'] for r in block])<0):
            raise ValueError('Invalid elapsed costs')
        books[method]=block
    for book in books.values():
        if [r['unit'] for r in book[:10]]!=[r['unit'] for r in books['ei'][:10]]:
            raise ValueError('Different initial vectors')
    choices=[]
    for budget in BUDGETS:
        seconds=min(book[budget-1]['elapsed_s'] for book in books.values())
        for method,book in books.items():
            for mode,subset in [('calls',book[:budget]),('time',[r for r in book if r['elapsed_s']<=seconds])]:
                ok=[r for r in subset if r['status']=='ok']
                winner=min(ok,key=lambda r:(r['loss'],r['call'])) if ok else None
                choices.append(dict(method=method,mode=mode,budget=budget,
                    wall_limit=seconds if mode=='time' else None,requests=len(subset),
                    failures=len(subset)-len(ok),winner=winner['call'] if winner else None,
                    params=tuple(winner['params']) if winner else None,
                    fit_loss=winner['loss'] if winner else None))
    for item in choices:
        item['score_calls']=int(item['params'] is not None)
        item['score_loss']=None
        if item['params'] is not None:
            try:
                value=float(score(np.asarray(item['params'])))
                if np.isfinite(value) and value>=0:
                    item['score_loss']=value
            except (ArithmeticError,np.linalg.LinAlgError):
                pass
    return choices


def diagnostics(rows):
    """Evaluate prequential intervals only where a posterior was recorded before pricing."""
    from scipy.special import ndtri
    result=[]
    for method in METHODS:
        for budget in BUDGETS:
            batch=[r for r in rows if r['method']==method and r['call']<=budget]
            if len(batch)!=budget:
                raise ValueError('Incomplete prefix')
            eligible=[r for r in batch if 'mu' in r and r['status']=='ok']
            for level in (.50,.90,.95):
                z=ndtri((1+level)/2)
                hits=sum(abs(r['loss']-r['mu'])<=z*r['sd'] for r in eligible)
                result.append(dict(method=method,budget=budget,level=level,
                    priced_predictions=len(eligible),hits=int(hits),
                    coverage=hits/len(eligible) if eligible else None,
                    mean_width=float(np.mean([2*z*r['sd'] for r in eligible])) if eligible else None,
                    selection_s=sum(r.get('acquisition_s',0.) for r in batch),
                    pricing_s=sum(r['pricing_s'] for r in batch),
                    setup_and_solver_s=batch[-1]['elapsed_s']-sum(r['pricing_s'] for r in batch),
                    failed_acquisitions=sum(r['origin']=='failed_acquisition' for r in batch)))
    return result
