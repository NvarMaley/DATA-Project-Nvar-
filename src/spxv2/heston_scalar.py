"""Independent adaptive single-option Heston controls. OpenAI Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import lru_cache
from math import exp,log,pi,sqrt,expm1,isfinite
from time import perf_counter
from cmath import exp as cexp,log as clog,sqrt as csqrt
from scipy import LowLevelCallable
from scipy.integrate import quad,solve_ivp
from scipy.special import ndtr
import ctypes
import os
import platform
import subprocess
import numpy as np
from .heston_cases import BASE,TOL_P,TOL_D,SCALE


def validate(o):
    if not all(map(isfinite,(*o.surface(),o.strike))) or min(o.spot,o.strike)<=0 or min(
          o.v0,o.t,o.kappa,o.theta,o.xi)<0 or abs(o.rho)>1 or o.side not in ('C','P'):
        raise ValueError('Inadmissible price request')


def mean_variance(o,shift=0):
    b=o.kappa-shift*o.rho*o.xi
    z=b*o.t
    if abs(z)<1e-5:
        h=o.t*(1-z/2+z*z/6-z**3/24)
        budget=o.t*o.t*(.5-z/6+z*z/24-z**3/120)
    else:
        h=-expm1(-z)/b
        budget=(o.t-h)/b
    return o.v0*h+o.kappa*o.theta*budget


def deterministic(o):
    f=o.spot*exp((o.r-o.q)*o.t)
    df=exp(-o.r*o.t)
    x=sqrt(mean_variance(o))
    cp=1 if o.side=='C' else -1
    if not x:
        spread=cp*(f-o.strike)
        return df*max(spread,0.),cp*exp(-o.q*o.t)*(.5 if spread==0 else float(spread>0))
    h=log(f/o.strike)/x+.5*x
    return (cp*df*(f*ndtr(cp*h)-o.strike*ndtr(cp*(h-x))),
            cp*exp(-o.q*o.t)*ndtr(cp*h))


def log1p_cf(z):
    if abs(z)>.001:
        return clog(1+z)
    ans=power=z
    for i in range(2,8):
        power*=-z
        ans+=power/i
    return ans


def affine(o,u,j):
    """Characteristic functions under the bond and reinvested-stock numeraires."""
    a=u*u+1j*(1-2*j)*u
    b=o.kappa-o.rho*o.xi*(j+1j*u)
    if o.xi==0:
        return -.5*a*mean_variance(o),1+0j
    d=csqrt(b*b+o.xi**2*a)
    z=d*o.t
    h=.5*o.t*(1-z/2+z*z/6-z**3/24) if abs(z)<1e-5 else (1-cexp(-z))/(2*d)
    m=-o.xi**2*a/(b+d) if b.real>=0 and b+d!=0 else b-d
    arg=1+m*h
    coeff=-a*h/arg
    bias=o.kappa*o.theta*((m*o.t-2*log1p_cf(m*h))/o.xi**2)
    return bias+coeff*o.v0,arg


def raw_cf(o,z):
    # This path evaluates the shifted moment itself. It never injects phi(-i)=F.
    exponent,_=affine(o,z,0)
    return cexp(1j*z*(log(o.spot)+(o.r-o.q)*o.t)+exponent)


def ode_transform(o,z):
    """Integrate the original unshifted system at a complex argument."""
    def derivative(t,y):
        b=y[1]
        return (o.kappa*o.theta*b,.5*o.xi**2*b*b+(1j*o.rho*o.xi*z-o.kappa)*b-.5*(z*z+1j*z))
    result=solve_ivp(derivative,[0,o.t],[0j,0j],method='DOP853',rtol=2e-12,atol=2e-14)
    if not result.success:
        raise ArithmeticError('Riccati control diverged')
    c,b=result.y[:,-1]
    return cexp(c+b*o.v0)


def scalar_python(o,j):
    logfk=log(o.spot/o.strike)+(o.r-o.q)*o.t
    def g(u):
        if u==0:
            return logfk+(j-.5)*mean_variance(o,j)
        return cexp(1j*u*logfk+affine(o,u,j)[0]).imag/u
    return g


class ScalarCompiler:
    def __init__(self):
        start=perf_counter()
        compiler=os.environ.get('CXX','clang++')
        source=Path(__file__).with_name('heston_callback.cpp')
        self.compiler=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]
        with TemporaryDirectory(dir=BASE) as name:
            p=Path(name)/'callback.so'
            subprocess.run([compiler,'-std=c++17','-O3','-fPIC','-ffp-contract=off',
               '-dynamiclib' if platform.system()=='Darwin' else '-shared',str(source),'-o',str(p)],
               check=True,capture_output=True)
            self.lib=ctypes.CDLL(str(p))
        self.cost=perf_counter()-start
        self.integrand=self.lib.integrand06
        self.integrand.argtypes=[ctypes.c_double,ctypes.c_void_p]
        self.integrand.restype=ctypes.c_double

    def callback(self,o,j):
        state=(ctypes.c_double*11)(o.spot,o.strike,o.t,o.r,o.q,o.v0,o.kappa,o.theta,o.xi,o.rho,j)
        adapter=LowLevelCallable(self.integrand,ctypes.cast(state,ctypes.c_void_p))
        return adapter,state


def discounted(o,one,two):
    a=o.spot*exp(-o.q*o.t)
    b=o.strike*exp(-o.r*o.t)
    return (a*one-b*two,exp(-o.q*o.t)*one) if o.side=='C' else (b*(1-two)-a*(1-one),exp(-o.q*o.t)*(one-1))


def adaptive(o,compiler=None,tight=False,shift=0.):
    """No common strike evaluation. A selected limit is reported as such."""
    validate(o)
    if shift<=-1:
        raise ValueError('Nonpositive spot')
    if shift:
        from dataclasses import replace
        o=replace(o,spot=o.spot*(1+shift))
    if o.xi==0 or o.t==0 or (o.v0==0 and o.kappa*o.theta==0):
        px,delta=deterministic(o)
        return dict(price=float(px),delta=float(delta),cap=0,warnings=[],neval=0,
                    tail64=0.,tail128=0.,residual=0.,error_price=0.,error_delta=0.,
                    end_modulus=0.,algorithm='deterministic',messages=[])
    start=[0.,32.,64.,96.,128.,192.,256.] if tight else [0.,64.,128.,256.]
    probs=[]
    scraps=[]
    errors=[]
    messages=[]
    flags=[]
    n=0
    end=0
    cut=0
    for j in (1,0):
        callback,state=compiler.callback(o,j) if compiler else (scalar_python(o,j),None)
        prior={}
        area=0.
        se=0.
        lo=0.
        hi=0.
        while True:
            if hi<256:
                hi=next(z for z in start if z>lo)
            else:
                hi=lo*2
            tol=2e-14 if tight else 4e-13
            # Tight runs use smaller panels and a separate call on each half.
            edges=[lo,(lo+hi)/2,hi] if tight and lo>=256 else [lo,hi]
            if tight and lo<256:
                edges=[lo+i*(hi-lo)/8 for i in range(9)]
            for left,right in zip(edges,edges[1:]):
                value,err,diag,*warning=quad(callback,left,right,epsabs=tol,epsrel=tol,
                        limit=3600 if tight else 1800,full_output=1)
                n+=diag['neval']
                if warning:
                    messages.append((j,left,right,str(warning[0]).splitlines()[0].strip()))
                    flags.append('integration_warning')
                if not isfinite(value+err):
                    raise ArithmeticError('Nonfinite panel')
                area+=value
                se+=err
            prior[hi]=area
            envelope=exp(affine(o,hi,j)[0].real)
            if hi>=256 and envelope<(2e-16 if tight else 2e-14):
                break
            if hi>=262144:
                flags.append('open_tail')
                break
            lo=hi
        probs.append(.5+area/pi)
        scraps.append([(prior[128]-prior[64])/pi,(prior[256]-prior[128])/pi,(area-prior[256])/pi])
        errors.append(se/pi)
        cut=max(cut,hi)
        end=max(end,envelope)
    price,delta=discounted(o,*probs)
    a=o.spot*exp(-o.q*o.t)
    b=o.strike*exp(-o.r*o.t)
    impact=[a*scraps[0][i]-b*scraps[1][i] for i in range(3)]
    return dict(price=price,delta=delta,cap=int(cut),warnings=sorted(set(flags)),messages=messages,neval=n,
          tail64=impact[0],tail128=impact[1],residual=impact[2],end_modulus=end,
          error_price=a*errors[0]+b*errors[1],error_delta=exp(-o.q*o.t)*errors[0],
          algorithm=('cpp' if compiler else 'python')+('_tight' if tight else '_adaptive'))
