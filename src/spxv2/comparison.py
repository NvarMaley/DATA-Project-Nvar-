"""Paired loss and operational-cost controls. OpenAI Codex assisted with implementation."""
from collections import defaultdict
from math import isfinite
from statistics import median

import numpy as np

from .evidence import tail


def holm(pvalues):
    """Adjust within one registered family, retaining original input order."""
    if not pvalues or any(not isfinite(p) or not 0 <= p <= 1 for p in pvalues):
        raise ValueError("One valid p-value per planned contrast is required")
    adjusted = [None] * len(pvalues)
    level = 0.0
    for j,i in enumerate(sorted(range(len(pvalues)),key=pvalues.__getitem__)):
        level = min(1.0, max(level,(len(pvalues)-j)*pvalues[i]))
        adjusted[i] = level
    return adjusted


def loss_grid(rows, expected, methods):
    """Align the independent scenario register before sorting. Fail closed on unpriced losses."""
    if len(methods) != len(set(methods)) or len(methods) != 3:
        raise ValueError('Three engines required')
    keys = list(expected)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Missing or duplicate scenario in independent inventory')
    lookup = {}
    for run_seed, path, method, loss in rows:
        key = (run_seed,path,method)
        if key in lookup or method not in methods or not isfinite(loss):
            raise ValueError('Duplicate, invalid loss or unknown method')
        lookup[key]=loss
    if set(lookup) != {(seed,path,method) for seed,path in keys for method in methods}:
        raise ValueError('Unmatched loss population')
    return np.array([[lookup[seed,path,m] for m in methods] for seed,path in keys],dtype=float)


def paired_es(rows, expected, methods, confidence, replicates, seed):
    """Compare the three ES estimates. Resample whole paired paths within each seed."""
    keys = list(expected)
    grid = loss_grid(rows,keys,methods)
    units = defaultdict(list)
    for i,(experiment,path) in enumerate(keys):
        units[experiment].append(i)
    pairs = [(2,1),(2,0),(1,0)]
    def diffs(a):
        estimates = [tail(list(v),confidence)['es'] for v in a.T]
        return np.array([estimates[i]-estimates[j] for i,j in pairs])
    if not isinstance(replicates,int) or replicates<2:
        raise ValueError('Insufficient bootstrap count')
    rng = np.random.default_rng(seed)
    original = diffs(grid)
    draws = np.empty((replicates,3))
    for b in range(replicates):
        selected = np.concatenate([rng.choice(ix,len(ix),replace=True) for ix in units.values()])
        draws[b] = diffs(grid[selected])
    lo,hi = np.quantile(draws,[0.025,0.975],axis=0)
    raw = [(1+int(np.sum(abs(draws[:,k]-d)>=abs(d))))/(replicates+1)
           for k,d in enumerate(original)]
    return [dict(candidate=methods[i],reference=methods[j],difference_usd=float(original[k]),
                 ci95_usd=[float(lo[k]),float(hi[k])],p_raw=raw[k],p_holm=adjusted)
            for k,((i,j),adjusted) in enumerate(zip(pairs,holm(raw)))]


def paired_cost(observations, methods):
    """One comparable workload per rotation. Charge setup separately, once."""
    matched = defaultdict(dict)
    for block,engine,seconds in observations:
        if engine not in methods or engine in matched[block] or not isfinite(seconds) or seconds<=0:
            raise ValueError("Invalid engine timing")
        matched[block][engine]=seconds
    if not matched or any(set(r)!=set(methods) for r in matched.values()):
        raise ValueError("Unmatched timing block")
    return {f'{methods[i]}_over_{methods[j]}':median(
        r[methods[i]]/r[methods[j]] for r in matched.values()) for i,j in [(1,2),(0,2),(0,1)]}


def chunks(total, block):
    """Enumerate exact work ranges including a final partial batch."""
    if type(total) is not int or type(block) is not int or min(total,block) < 1:
        raise ValueError('Invalid streaming size')
    for first in range(0,total,block):
        yield first,min(first+block,total)
