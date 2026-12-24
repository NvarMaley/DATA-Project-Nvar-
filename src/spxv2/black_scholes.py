"""Compiled Black–Scholes batch and independent analytical evidence. OpenAI Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import math
import ctypes
import numpy as np
import platform
import os
from .stage import ROOT,digest

OUTCOMES=('success','invalid','no_carry','expired','below','above','boundary',
          'unbracketed','flat_vega','no_convergence','reprice_failed')


class Engine:
    def __init__(self):
        src=Path(__file__).with_name('iv_kernel.cpp')
        folder=ROOT/'runs/iv'
        folder.mkdir(mode=0o700,parents=True,exist_ok=True)
        if folder.is_symlink():
            raise PermissionError('Private stage only')
        with TemporaryDirectory(dir=folder) as workspace:
            lib=Path(workspace)/'bs.so'
            compiler=os.environ.get('CXX','clang++')
            self.version=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]
            subprocess.run([compiler,'-O3','-std=c++17','-ffp-contract=off',
                            '-dynamiclib' if platform.system()=='Darwin' else '-shared',
                            '-fPIC',str(src),'-o',str(lib)],check=True,capture_output=True)
            self.library=ctypes.CDLL(str(lib))
        self.runner=self.library.bs_batch
        matrix=np.ctypeslib.ndpointer(np.float64,ndim=2,flags='C_CONTIGUOUS')
        self.runner.argtypes=[ctypes.c_size_t,matrix,matrix]
        self.runner.restype=None
        self.key=digest(src)

    def evaluate(self,rows):
        matrix=np.ascontiguousarray(rows,dtype=np.float64)
        if matrix.ndim!=2 or matrix.shape[1]!=8:
            raise ValueError('Expected eight numeric fields per option')
        out=np.empty((len(matrix),7),dtype=np.float64)
        self.runner(len(matrix),matrix,out)
        return out

    def quote(self,spot,strike,t,r,q,sigma,side):
        if side not in ('C','P') or not all(map(math.isfinite,(spot,strike,t,r,q,sigma))) or min(spot,strike)<=0 or min(t,sigma)<0:
            raise ValueError('Malformed Black–Scholes inputs')
        f=spot*math.exp((r-q)*t)
        d=math.exp(-r*t)
        result=self.evaluate([[spot,f,strike,d,t,1 if side=='C' else -1,0,sigma]])[0]
        if result[0]!=0:
            raise ValueError('Invalid numerical price')
        return tuple(result[2:5])
