"""Development-only paired calibration labels for notebook 10. Codex assisted."""
import numpy as np
import pandas as pd
from .heston_cases import Option, TOL_P, TOL_D, BUMPS
from .heston_scalar import adaptive
from .heston_batch import guarded, legal
from .synthetic_design import design, input_hash

def label_pair(row,key,compiler):
    """Integrate OTM directly. Cross-check both sides and four fixed-strike spot bumps."""
    call = Option(str(key)+'C',*row,'C')
    put = Option(str(key)+'P',*row,'P')
    stock = call.spot*np.exp(-call.q*call.t)
    bond = call.strike*np.exp(-call.r*call.t)
    # +1 for OTM call, -1 for OTM put.
    sign = 1 if stock<=bond else -1
    option = call if sign==1 else put
    values = np.full((2,2),np.nan)
    gaps = np.full(4,np.nan)
    flags = []
    diagnostics = dict(otm=option.side,cap=0,fallbacks=0,price_gap=np.nan,delta_gap=np.nan)
    try:
        ref = adaptive(option,compiler)
        diagnostics['cap'] = ref['cap']
        flags.extend(ref['warnings'])
        main = np.array([ref['price'],ref['delta']])
        other = main-sign*np.array([stock-bond,stock/call.spot])
        values[:] = (main,other) if sign==1 else (other,main)
        direct,rescues,_ = guarded([call,put],compiler)
        diagnostics['fallbacks'] = len(rescues)
        if not all(z['valid'] for z in direct):
            flags.append('guard')
        else:
            diff = abs(values-np.array([[z['price'],z['delta']] for z in direct]))
            diagnostics.update(price_gap=float(diff[:,0].max()),delta_gap=float(diff[:,1].max()))
            if diff[:,0].max()>TOL_P or diff[:,1].max()>TOL_D:
                flags.append('independent_price_or_delta')
        if not all(legal(o,*v) for o,v in zip((call,put),values)):
            flags.append('bounds')
        for j,h in enumerate(BUMPS):
            up,down = [adaptive(option,compiler,shift=s*h) for s in (1,-1)]
            if up['warnings'] or down['warnings']:
                flags.append('bump_integration')
            gaps[j] = abs((up['price']-down['price'])/(2*h*call.spot)-ref['delta'])
        if not np.isfinite(gaps).all() or min(gaps)>TOL_D:
            flags.append('bump_disagreement')
        if not np.isfinite(values).all():
            flags.append('nonfinite')
    except (ArithmeticError,ValueError) as exc:
        flags.append(type(exc).__name__)
    return values,gaps,diagnostics,'|'.join(sorted(set(flags)))



def development_chunk(split, start, stop, compiler):
    """Derive each ordered slice internally to prevent split substitution."""
    if split not in ('train', 'validation'):
        raise ValueError('Reserved split')
    source = design()[split]
    if not 0 <= start < stop <= len(source['pair']):
        raise ValueError('Invalid development slice')
    part = {key: array[start:stop].copy() for key, array in source.items()}
    part['input_sha256'] = input_hash(part)
    return part, _price_split(part, compiler, split)


def _price_split(part,compiler,split):
    n = len(part['X'])
    values = np.empty((n,2,2))
    differences = np.empty((n,4))
    diagnostics = []
    for i,(x,key) in enumerate(zip(part['X'],part['pair'])):
        values[i],differences[i],diag,reason = label_pair(x,key,compiler)
        diagnostics.append(dict(split=split,pair=key,reason=reason,**diag))
        if i and i%4096==0:
            print(split,i,'/',n,flush=True)
    flags = np.array([r['reason'] for r in diagnostics])
    part.update(price=values[:,:,0],delta=values[:,:,1],valid=np.repeat((flags=='')[:,None], 2, axis=1),reason=flags,bump_gap=differences)
    X = part['X']
    price_parity = values[:,0,0]-values[:,1,0]-(X[:,0]*np.exp(-X[:,4]*X[:,2])-X[:,1]*np.exp(-X[:,3]*X[:,2]))
    delta_parity = values[:,0,1]-values[:,1,1]-np.exp(-X[:,4]*X[:,2])
    if np.any((abs(price_parity)>TOL_P)|(abs(delta_parity)>TOL_D)):
        raise ValueError('Parity reconciliation')
    evidence = pd.DataFrame(diagnostics)
    evidence['price_parity'] = price_parity
    evidence['delta_parity'] = delta_parity
    for j,h in enumerate(BUMPS):
        evidence['bump_'+str(h)] = differences[:,j]
    return evidence


