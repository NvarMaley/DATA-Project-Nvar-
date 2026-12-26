"""Exact ARD Gaussian processes for extensions 12 and 13. OpenAI Codex assisted.

Course basis: ADA lecture 10 (posterior regression), lecture 11 (active design).
All posterior scales here describe latent function values, conditional on the fit.
"""
from pathlib import Path
from hashlib import sha256
from tempfile import NamedTemporaryFile
import json, os, platform, resource, sys
from time import perf_counter
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from spxv2.stage import ROOT, digest

EXT = ROOT / 'extensions'
LEVELS = (.50,.90,.95)
JITTER = (1e-10,1e-8,1e-6)


def local(path):
    p = Path(path).resolve()
    if not p.is_relative_to(EXT.resolve()) or p == EXT.resolve():
        raise ValueError('Write only under extensions/')
    return p


def publish(path, data):
    path = local(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def encode(item):
    return json.dumps(item,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def signature(stage):
    paths = [EXT/'plans'/f'{stage}.md',Path(__file__),ROOT/'config/acceptance.json',
             ROOT/'evidence/mlp/14.npz',ROOT/'requirements.txt',ROOT/'python.sh']
    paths += [EXT/'scripts'/('gp12.py' if stage==12 else 'search13.py')]
    paths += [ROOT/'src/spxv2'/f for f in ('heston_scalar.py','heston_cases.py','heston_callback.cpp',
                'mlp_fit.py','mlp_design.py','stage.py','synthetic_design.py','heston_batch.py')]
    if stage==12:
        paths += [ROOT/'scripts/retrain.py',ROOT/'src/spxv2/synthetic_queue.py',ROOT/'evidence/summary.json']
        proof=json.loads(paths[-1].read_text())['proof']
        paths += [ROOT/'evidence'/proof/'ledger.json']
    else:
        paths += [ROOT/'scripts/export15.py',ROOT/'evidence/09/manifest.json']
        paths += [ROOT/'src/spxv2'/f for f in ('calibration.py','calibration_run.py','heston_batch.py','market15.py')]
    return sha256(encode({str(p.relative_to(ROOT)):digest(p) for p in paths})).hexdigest()


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)


def environment():
    import scipy
    return dict(os=platform.system(),machine=platform.machine(),python=platform.python_version(),
                numpy=np.__version__,scipy=scipy.__version__,peak_rss_mib=memory())


def compiler(dest):
    from spxv2 import heston_scalar
    heston_scalar.BASE=local(dest)/'build'
    heston_scalar.BASE.mkdir(parents=True,exist_ok=True)
    return heston_scalar.ScalarCompiler()


def kernel(x,y,theta,kind):
    """Return kernel and negative twice derivative w.r.t. squared ARD distance."""
    length=np.exp(theta[:-2])
    r2=cdist(x/length,y/length,'sqeuclidean')
    amp=np.exp(2*theta[-2])
    if kind=='rbf':
        k=amp*np.exp(-.5*r2)
        return k,k
    if kind!='m52':
        raise ValueError(kind)
    r=np.sqrt(5*r2)
    s=amp*np.exp(-r)
    return s*(1+r+r*r/3), (5/3)*s*(1+r)


class GP:
    """Train-only scale, likelihood fit and reusable Cholesky posterior."""
    def __init__(self,x,y,kind='m52',theta=None,optimise=True,constant=True,maxiter=45,
                 fixed_inputs=False):
        start=perf_counter()
        x,y=np.asarray(x,float),np.asarray(y,float)
        if x.ndim!=2 or y.shape!=(len(x),) or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Bad fit arrays')
        self.kind=kind
        self.offset=0. if fixed_inputs else x.mean(0)
        self.scale=np.ones(x.shape[1]) if fixed_inputs else x.std(0)
        self.active=self.scale>1e-12
        if not self.active.any():
            raise ValueError('Constant inputs')
        self.x=self.features(x)
        self.center=float(y.mean()) if constant else 0.
        self.yscale=max(float(y.std()),1e-10)
        self.y=(y-self.center)/self.yscale
        self.failures=[]
        self.clipped=0
        d=self.x.shape[1]
        if theta is None:
            theta=np.r_[np.full(d,np.log(.35 if fixed_inputs else 1.5)),0.,np.log(.001)]
        if theta.shape!=(d+2,):
            raise ValueError('Incompatible hyperparameters')
        self.optimisation='fixed'
        self.nit=0
        self.success=True
        if optimise:
            ans=minimize(self.nll,theta,jac=True,method='L-BFGS-B',
                         bounds=[(-4,4)]*d+[(-6,6),(-12,-1)],
                         options=dict(maxiter=maxiter,ftol=1e-8))
            self.optimisation=str(ans.message)
            self.nit=int(ans.nit)
            self.success=bool(ans.success)
            if not np.isfinite(ans.fun):
                raise ArithmeticError('Nonfinite marginal likelihood')
            theta=ans.x
        self.theta=theta.copy()
        self.L,self.alpha,self.jitter,_,_=self.factor(theta)
        self.seconds=perf_counter()-start

    def features(self,x):
        return (np.asarray(x)-self.offset)[:,self.active]/self.scale[self.active]

    def factor(self,theta):
        k,radial=kernel(self.x,self.x,theta,self.kind)
        for jitter in JITTER:
            a=k.copy()
            a.flat[::len(a)+1]+=np.exp(2*theta[-1])+jitter*np.exp(2*theta[-2])
            try:
                l=cholesky(a,lower=True,check_finite=True)
            except np.linalg.LinAlgError:
                self.failures.append(jitter)
                continue
            alpha=cho_solve((l,True),self.y)
            return l,alpha,jitter,k,radial
        raise np.linalg.LinAlgError('Jitter budget exhausted')

    def nll(self,theta):
        l,alpha,jitter,k,radial=self.factor(theta)
        val=.5*self.y@alpha+np.log(l.diagonal()).sum()+.5*len(l)*np.log(2*np.pi)
        z=cho_solve((l,True),np.eye(len(l)))-np.outer(alpha,alpha)
        trace=np.trace(z)
        grad=np.empty_like(theta)
        grad[-1]=trace*np.exp(2*theta[-1])
        grad[-2]=np.sum(z*k)+trace*jitter*np.exp(2*theta[-2])
        z*=.5*radial
        for j,col in enumerate(self.x.T):
            grad[j]=np.sum(z*(col[:,None]-col[None,:])**2)*np.exp(-2*theta[j])
        return float(val),grad

    def predict(self,x,delta=False):
        u=self.features(x)
        k,g=kernel(u,self.x,self.theta,self.kind)
        c=np.exp(2*self.theta[-2])
        if delta:
            if not self.active[0]:
                raise ValueError('No moneyness sensitivity')
            inv=np.exp(-2*self.theta[0])
            # y - dy/dlog(K/S), including physical input standardisation.
            k=k+g*(u[:,0,None]-self.x[:,0])*inv/self.scale[0]
            c*=1+(5/3 if self.kind=='m52' else 1)*inv/self.scale[0]**2
        v=solve_triangular(self.L,k.T,lower=True,check_finite=False)
        variance=c-np.einsum('ij,ij->j',v,v)
        if np.any(variance < -1e-8*c):
            raise ArithmeticError('Negative posterior variance')
        self.clipped+=int(np.count_nonzero(variance<1e-15*c))
        mean=self.center+self.yscale*(k@self.alpha)
        sd=self.yscale*np.sqrt(np.maximum(variance,1e-15*c))
        if not (np.isfinite(mean).all() and np.isfinite(sd).all()):
            raise ArithmeticError('Invalid posterior')
        return mean,sd

    def report(self):
        return dict(kernel=self.kind,n=len(self.x),dense_bytes=int(self.L.nbytes),
                    length=np.exp(self.theta[:-2]).tolist(),active=self.active.tolist(),
                    mean=self.center,output_scale=self.yscale,amplitude=self.yscale*np.exp(self.theta[-2]),
                    noise_sd=self.yscale*np.exp(self.theta[-1]),jitter=self.jitter,
                    failed_jitter=self.failures,variance_floors=self.clipped,optimisation=self.optimisation,success=self.success,
                    iterations=self.nit,fit_seconds=self.seconds)


def improvement(best,mean,sd):
    mean,sd=np.broadcast_arrays(np.asarray(mean,float),np.asarray(sd,float))
    if np.any(sd<0):
        raise ValueError('Negative scale')
    gap=best-mean
    z=np.divide(gap,sd,out=np.zeros_like(gap),where=sd>0)
    val=gap*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return np.maximum(0.,np.where(sd>0,val,gap))
