"""ANN02 numerical inputs, one synthetic law per process. OpenAI Codex assisted.

The ANN01 code and model are read-only. A context-local quadrature adapter
subdivides only panels where QUADPACK flags a warning. It leaves the original
ordinary versus tight agreement and admissibility requirements in force.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np
import pinn_data as data

GATE = data.ROOT/'extensions/evidence/17b/gate.json'
GATE_SHA = '7d06af086a01bd5358b453fed99ccbe8381d7a84b1fd159f57620364462e1dcf'
DESIGN = dict(train=(582011,14),val=(582012,11),test=(582013,10))


def configure(index):
    """Set the law in ANN01 utilities. Current variance still comes from each state."""
    if type(index) is not int or not 0 <= index < 30:
        raise ValueError('Law index must be 0 through 29')
    if data.digest(GATE) != GATE_SHA:
        raise ValueError('Unexpected chapter 17b gate')
    dates = json.loads(GATE.read_text())['dates']
    if len(dates)!=30 or len({d['date'] for d in dates})!=30:
        raise ValueError('Expected 30 distinct dates')
    if (sorted(d['group'] for d in dates)!=[0]*10+[1]*10+[2]*10 or
            any(d['prior']>=d['date'] or d['group']!=int(d['vix']>=20)+int(d['vix']>=30)
                for d in dates)):
        raise ValueError('Invalid prior-date volatility groups')
    row = dates[index]
    law = tuple(row['params'][1:])
    if len(law)!=4 or not np.isfinite(law).all() or min(law[:3])<=0 or abs(law[-1])>=1:
        raise ValueError('Invalid Heston law')
    data.PARAMS = law
    data.DESIGN = DESIGN.copy()
    return row


def panel(quad, callback, lo, hi, stats, depth=0, **kwargs):
    """Recheck a flagged integral using both two and four subintervals.

    Child panels retain the same per-panel tolerance. Compare their sums,
    include disagreement in the reported error, and count rejected evaluations.
    Refuse persistent warnings, nonfinite results and inconsistent refinements.
    """
    value,err,info,*warning = quad(callback,lo,hi,**kwargs)
    if not math.isfinite(value+err):
        raise ArithmeticError('Nonfinite quadrature panel')
    if not warning:
        return value,err,info
    if depth>=4:
        raise ArithmeticError(f'Persistent integration warning [{lo},{hi}] {warning[0]}')
    stats[0] += 1
    stats[1] = max(stats[1],depth+1)
    estimates = []
    count = info['neval']
    for n in (2,4):
        h = (hi-lo)/n
        pieces = [panel(quad,callback,lo+j*h,lo+(j+1)*h,stats,depth+1,**kwargs)
                  for j in range(n)]
        count += sum(d['neval'] for _,_,d in pieces)
        estimates.append((math.fsum(v for v,_,_ in pieces),math.fsum(e for _,e,_ in pieces)))
    (a,ea),(b,eb) = estimates
    gap = abs(a-b)
    if gap>max(ea+eb,4*kwargs['epsabs'],kwargs['epsrel']*abs(b)):
        raise ArithmeticError('Inconsistent panel refinements')
    return b,eb+gap,dict(neval=count)


@contextmanager
def refinement():
    """A single-process scope shared by scalar labels and guarded fallback."""
    original = data.hs.quad
    stats = [0,0]
    def checked(callback,lo,hi,**kwargs):
        return panel(original,callback,lo,hi,stats,**kwargs)
    try:
        data.hs.quad = checked
        yield stats
    finally:
        data.hs.quad = original


def generate(index, path, reserved=False):
    path = Path(path)
    filename = 'test.npz' if reserved else 'train.npz'
    if path.name!=filename or path.parent.name!=f'{index:02d}':
        raise ValueError('Use ROOT/NN/'+filename+' with the matching law index')
    if path.exists():
        raise FileExistsError(path)
    if reserved:
        from regime_eval import require_freeze
        require_freeze(path.parent.parent)
    row = configure(index)
    cc = data.compiler()
    with refinement() as stats:
        arrays = (data.reserved if reserved else data.development)(cc)
    prefix = '' if reserved else 'train_'
    arrays[prefix+'law_index'] = np.int64(index)
    arrays[prefix+'law_params'] = np.asarray(row['params'][1:],dtype=np.float64)
    arrays[('test_' if reserved else 'train_')+'quadrature_retries'] = np.asarray(stats,dtype=np.int64)
    data.save(path,arrays)
    print(json.dumps(dict(index=index,date=row['date'],file=filename,
                          refined_panels=stats[0],max_depth=stats[1],sha256=data.digest(path))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=int,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--train',type=Path)
    group.add_argument('--test',type=Path)
    args = parser.parse_args()
    generate(args.index,args.train or args.test,args.test is not None)
