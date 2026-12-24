"""Risk-neutral full truncation. OpenAI Codex assisted."""
from time import perf_counter
import json
import numpy as np
from .stage import ROOT

PLAN = json.loads((ROOT/'config/mc08.json').read_text())
FIELDS = ('call','put','call_delta','put_delta')
METHODS = ('plain','antithetic','control','combined')


def generator(phase,rep,case):
    return np.random.default_rng(np.random.SeedSequence(
        [PLAN['root'],8,PLAN['phases'][phase],rep,case]))


def evolve(o,z):
    dt = o.t/len(z)
    v = np.full(z.shape[2],float(o.v0))
    log_return = np.zeros_like(v)
    negatives = 0
    for a,b in z:
        active = np.maximum(v,0.)
        shock = np.sqrt(active*dt)
        log_return += (o.r-o.q-active/2)*dt + shock*a
        v += o.kappa*(o.theta-active)*dt + o.xi*shock*(o.rho*a+np.sqrt(1-o.rho**2)*b)
        negatives += np.count_nonzero(v<0)
    return np.exp(log_return),v,negatives


def contributions(o,growth):
    terminal = o.spot*growth
    disc = np.exp(-o.r*o.t)
    call = terminal>o.strike
    put = terminal<o.strike
    return disc*np.column_stack([np.maximum(terminal-o.strike,0),
        np.maximum(o.strike-terminal,0),growth*call,-growth*put,
        terminal-o.spot*np.exp((o.r-o.q)*o.t)])


def units(sample,paired):
    if paired:
        plus,minus = np.split(sample,2)
        return (plus+minus)/2
    return sample


def fit(sample):
    centered = sample-sample.mean(axis=0)
    control = centered[:,-1]
    var = np.mean(control**2)
    if np.ptp(sample[:,-1])==0:
        return np.zeros(4)
    return (centered[:,:4]*control[:,None]).mean(axis=0)/var


def estimate(sample,beta):
    return sample[:,:4]-sample[:,4:]*beta


def simulate(o,phase,rep,case,pairs,levels):
    # Stream both independent halves; negate the first for its paired partner.
    rng = generator(phase,rep,case)
    collected = {n:[] for n in levels}
    for start in range(0,pairs,2048):
        size = min(2048,pairs-start)
        z = rng.standard_normal((256,2,2*size))
        for n in levels:
            block = 256//n
            shocks = z.reshape(n,block,2,-1).sum(axis=1)/np.sqrt(block)
            raw,variance,negative = evolve(o,shocks)
            opposite,_,_ = evolve(o,-shocks[:,:,:size])
            collected[n].append((raw[:size],raw[size:],opposite,variance,negative))
    for n,chunks in collected.items():
        first,second,opposite,v,counts = zip(*chunks)
        plus = np.concatenate(first)
        plain = np.column_stack((plus,np.concatenate(second))).ravel()
        anti = np.column_stack((plus,np.concatenate(opposite))).ravel()
        yield n,plain,anti,np.concatenate(v),sum(counts)


def timed(o,n,paths,method,beta,case,rep):
    rng = generator('timing',rep,case)
    start = perf_counter()
    pair = method in ('antithetic','combined')
    if pair:
        draws = rng.standard_normal((n,2,paths//2))
        z = np.empty((n,2,paths))
        z[:,:,::2] = draws
        z[:,:,1::2] = -draws
    else:
        z = rng.standard_normal((n,2,paths))
    sample = contributions(o,evolve(o,z)[0])
    if pair:
        sample = sample.reshape(-1,2,5).mean(axis=1)
    values = estimate(sample,beta) if method in ('combined','control') else sample[:,:4]
    values.mean(axis=0)
    values.std(axis=0,ddof=1)
    return perf_counter()-start
