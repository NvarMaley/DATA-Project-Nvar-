"""American exercise estimates on causal SPY scenarios. OpenAI Codex assisted."""
import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.special import ndtr


@lru_cache(None)
def library():
    compiler=os.environ.get('CXX') or shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise FileNotFoundError('A C++17 compiler is required')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'exercise.so'
        subprocess.run([compiler,'-std=c++17','-O3','-shared','-fPIC','-ffp-contract=off',
                        str(Path(__file__).with_name('exercise19.cpp')),'-o',str(path)],check=True)
        call=ctypes.CDLL(str(path)).solve_batch
        a=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
        call.argtypes=[ctypes.c_int,ctypes.c_int,a,a]
        call.restype=ctypes.c_int
        return call


def solve(x):
    x=np.ascontiguousarray(x,dtype='float64')
    if x.ndim!=2 or x.shape[1]<8 or not np.isfinite(x).all():
        raise ValueError('Invalid state')
    if (np.any(x[:,5:8]!=np.floor(x[:,5:8])) or (x[:,5]>3650).any()
            or (x[:,6:8]<0).any() or (x[:,7]>30).any() or (8+2*x[:,7]>x.shape[1]).any()
            or not np.isin(x[:,4],[-1,1]).all() or (x[:,8::2]!=np.floor(x[:,8::2])).any()
            or (x[:,6]>x[:,5]).any() or (x[:,6]<1).any() or (x[:,:3]<=0).any()):
        raise ValueError('Invalid event grid')
    y=np.empty((len(x),4))
    bad=library()(len(x),x.shape[1],x,y)
    if bad:
        raise ValueError(f'Invalid solver input at row {bad-1}')
    return y


def checks():
    a=np.array([[100,k,.2,.04,side,90,1,0,0,0] for k in (90,100,110) for side in (1,-1)])
    y=solve(a)
    t=90/365
    k=a[:,1]
    d1=(np.log(100/k)+.06*t)/(.2*np.sqrt(t))
    sign=a[:,4]
    exact=sign*(100*ndtr(sign*d1)-k*np.exp(-.04*t)*ndtr(sign*(d1-.2*np.sqrt(t))))
    np.testing.assert_allclose(y[:,3],exact,atol=.01,rtol=0)
    assert (y[::2,2]>=100-k[::2]-.01).all()
    np.testing.assert_allclose(y[::2,2],y[::2,3],atol=.01,rtol=0)
    assert (y[:,2]>=y[:,3]-1.e-6).all()
    a[0,7:]=[1,0,5]
    jump=solve(a[:1])[0]
    assert jump[2]<10 and jump[2]>=jump[3]-1.e-6
    return float(abs(y[:,3]-exact).max()),float(jump[2])


if __name__=='__main__':
    import time
    print('European error and cum-dividend continuation',checks())
    a=np.tile([250.,240.,.21,.024,1,110,1,2,5,1.1,95,1.12],(1000,1))
    start=time.perf_counter()
    print(solve(a)[0],time.perf_counter()-start)
