"""Paired simulated path bootstrap, stratified by random stream. Codex assisted."""
import numpy as np

def upper_mean(x,level):
    mass=len(x)*(1-level)
    count=int(np.floor(mass))
    ordered=np.partition(x,len(x)-count-1)
    return (ordered[len(x)-count:].sum()+(mass-count)*ordered[-count-1])/mass

def interval(net,seeds,seed=271010,replicates=2000):
    if net.shape!=(2,len(seeds)) or not np.isfinite(net).all():
        raise ValueError('Matched, finite losses required')
    groups=[np.flatnonzero(seeds==s) for s in np.unique(seeds)]
    rng=np.random.default_rng(seed)
    gaps=np.empty(replicates)
    for i in range(replicates):
        ids=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        gaps[i]=upper_mean(net[1,ids],.95)-upper_mean(net[0,ids],.95)
    return np.quantile(gaps,[.025,.975])
