"""Expiry-cached Heston quadrature. OpenAI Codex assisted."""
from collections import defaultdict
from math import exp,pi,log,isfinite
from time import perf_counter
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre
from .heston_cases import SCALE,TOL_P,TOL_D
from .heston_scalar import validate,deterministic,adaptive


@lru_cache(maxsize=24)
def rule(n,cap,scale):
    if type(n)!=int or n<2 or not isfinite(cap) or not isfinite(scale) or min(scale,cap)<=0:
        raise ValueError('Unsupported grid')
    x,w=roots_legendre(n)
    b=np.log1p(cap/scale)/2
    u=scale*np.expm1((x+1)*b)
    weights=w*b*(scale+u)/(pi*u)
    u.setflags(write=False)
    weights.setflags(write=False)
    return u,weights


def kernels(o,n,cap):
    u,w=rule(n,cap,SCALE)
    j=np.array([[1.],[0.]])
    y=u[None,:]
    a=y*y+1j*(1.-2*j)*y
    b=o.kappa-o.rho*o.xi*(j+1j*y)
    d=np.sqrt(b*b+o.xi**2*a)
    d=np.where(d.real<0,-d,d)
    h=-np.expm1(-d*o.t)/(2*d)
    diff=np.empty_like(b)
    positive=b.real>=0
    np.divide(-o.xi**2*a,b+d,out=diff,where=positive)
    diff[~positive]=(b-d)[~positive]
    z=diff*h
    log=np.log1p(z)
    # Recover high relative accuracy for tiny vol of vol without subtracting nearly equal numbers.
    small=np.abs(z)<.001
    l=z[small]
    log[small]=l*(1+l*(-.5+l*(1/3+l*(-.25+l*(.2+l*(-1/6+l/7))))))
    c=(o.kappa*o.theta/o.xi**2)*(diff*o.t-2*log)
    v=-a*h/(1+z)
    cf=np.exp(c+v*o.v0)
    envelope=float(np.max(np.abs(cf[:,-1])))
    margin=float(np.min(np.abs(1+z)))
    jumps=int(np.sum(np.abs(np.diff(np.angle(1+z),axis=1))>pi))
    if not np.isfinite(cf).all() or not isfinite(margin):
        raise ArithmeticError('Nonfinite kernel')
    return u,w*cf,envelope,margin,jumps


def legal(o,price,delta):
    df=exp(-o.r*o.t)
    cash=o.spot*exp(-o.q*o.t)
    strike=o.strike*df
    direction=1 if o.side=='C' else -1
    low=max(direction*(cash-strike),0)
    high=cash if o.side=='C' else strike
    return (isfinite(price) and isfinite(delta) and low-TOL_P<=price<=high+TOL_P and
            -TOL_D<=delta*direction<=cash/o.spot+TOL_D)


def fixed(batch,n=256,cap=400):
    """Full key covers spot, time, curves, state and all model parameters. No price clipping."""
    data=list(batch)
    if len({x.name for x in data})!=len(data):
        raise ValueError('Duplicate request identity')
    by_key=defaultdict(list)
    answer={}
    for row in data:
        validate(row)
        by_key[row.surface()].append(row)
    for key,chunk in by_key.items():
        base=chunk[0]
        if base.t==0 or base.xi==0 or (base.v0==0 and base.kappa*base.theta==0):
            for o in chunk:
                px,dt=deterministic(o)
                answer[o.name]=dict(price=float(px),delta=float(dt),envelope=0.,margin=1.,jumps=0,
                                  valid=legal(o,px,dt),branch='limit')
            continue
        try:
            with np.errstate(divide='raise',invalid='raise',over='raise'):
                u,cache,last,margin,jumps=kernels(base,n,cap)
                a=base.spot*exp(-base.q*base.t)
                disc=exp(-base.r*base.t)
                freqs=np.asarray([log(o.spot/o.strike)+(o.r-o.q)*o.t for o in chunk])
                phases=np.exp(1j*freqs[:,None]*u)
                p1,p2=(.5+np.sum((phases*c).imag,axis=1) for c in cache)
                for i,o in enumerate(chunk):
                    side=1 if o.side=='C' else -1
                    first=p1[i] if side==1 else 1-p1[i]
                    second=p2[i] if side==1 else 1-p2[i]
                    v=side*(a*first-disc*o.strike*second)
                    d=side*a/o.spot*first
                    answer[o.name]=dict(price=float(v),delta=float(d),envelope=last,margin=margin,
                       jumps=jumps,valid=bool(legal(o,v,d)),branch='quadrature')
        except (FloatingPointError,ArithmeticError,OverflowError,ValueError):
            for o in chunk:
                answer[o.name]=dict(price=None,delta=None,envelope=None,margin=None,jumps=None,valid=False,
                                    branch='kernel_failure')
    for o in data:
        answer[o.name]['origin']=(o.name,o.surface(),o.strike,o.side,n,cap)
    return [answer[o.name] for o in data]


def guarded(batch,compiler,high=None,low=None,strict=False):
    """No oracle differences are used to decide a fallback."""
    tick=perf_counter()
    batch=list(batch)
    if len({o.name for o in batch})!=len(batch):
        raise ValueError('Repeating request key')
    if high is None:
        high=fixed(batch,1024 if strict else 512,1600 if strict else 800)
    if low is None:
        low=fixed(batch,512 if strict else 256,800 if strict else 400)
    if len(high)!=len(low) or len(high)!=len(batch):
        raise ValueError('Unaligned numerical controls')
    evidence=[]
    result=[]
    for o,h,l in zip(batch,high,low):
        validate(o)
        key=(o.name,o.surface(),o.strike,o.side)
        if h.get('origin')!=key+((1024,1600) if strict else (512,800)) or l.get('origin')!=key+((512,800) if strict else (256,400)):
            raise ValueError('Wrong cached contract or quadrature grid')
        issues=[]
        if not h['valid'] or not l['valid']:
            issues.append('bounds_or_kernel')
        if h['branch']=='quadrature':
            if h['jumps'] or h['margin']<1e-10:
                issues.append('logarithm')
            if h['envelope']>1e-12:
                issues.append('tail')
            if l['price'] is None or abs(h['price']-l['price'])>TOL_P/5 or abs(h['delta']-l['delta'])>TOL_D/5:
                issues.append('refinement')
        if issues:
            start=perf_counter()
            try:
                resolved=adaptive(o,compiler,tight=True)
            except (FloatingPointError,ArithmeticError,OverflowError,ValueError) as issue:
                result.append(dict(price=None,delta=None,valid=False,branch='quarantine'))
                evidence.append([o.name,'|'.join(issues+[type(issue).__name__]),
                                 perf_counter()-start,False,0,0])
                continue
            elapsed=perf_counter()-start
            valid=not resolved['warnings'] and legal(o,resolved['price'],resolved['delta'])
            result.append(dict(price=resolved['price'],delta=resolved['delta'],valid=valid,branch='adaptive' if valid else 'quarantine'))
            evidence.append([o.name,'|'.join(issues),elapsed,valid,resolved['cap'],resolved['neval']])
        else:
            result.append(dict(h))
    return result,evidence,perf_counter()-tick
