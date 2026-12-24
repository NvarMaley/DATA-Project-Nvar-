"""Public-only CPU and compiler check. OpenAI Codex assisted."""
from dataclasses import replace
from importlib.metadata import version
from math import exp
import platform
import sys
from time import perf_counter
from spxv2.heston_cases import BASE, ROOT, TOL_P, TOL_D, fixtures
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.heston_batch import guarded


def check():
    if sys.version_info[:2] != (3,12):
        raise RuntimeError('Expected Python 3.12')
    for spec in ('requirements-preparation.txt','handoff/requirements.txt'):
        for line in (ROOT/spec).read_text().splitlines():
            if line.strip() and not line.startswith('#'):
                package,pin = line.split('==')
                if version(package)!=pin:
                    raise RuntimeError('Install '+line)
    BASE.mkdir(mode=0o700,parents=True,exist_ok=True)
    compiler = ScalarCompiler()
    print(platform.system(),platform.machine(),platform.python_version(),compiler.compiler)
    call = fixtures()[6]
    put = replace(call,name='pc_put',side='P')
    batch = [call,put]
    before = perf_counter()
    scalar = [adaptive(o,compiler,tight=True) for o in batch]
    elapsed = perf_counter()-before
    fast,events,wall = guarded(batch,compiler)
    for o,a,b in zip(batch,scalar,fast,strict=True):
        if a['warnings'] or not b['valid'] or abs(a['price']-b['price'])>TOL_P or abs(a['delta']-b['delta'])>TOL_D:
            raise ValueError('Heston disagreement')
        print(o.side,'price',a['price'],'delta',a['delta'])
    stock = call.spot*exp(-call.q*call.t)
    forward = stock-call.strike*exp(-call.r*call.t)
    for pair in (scalar,fast):
        if abs(pair[0]['price']-pair[1]['price']-forward)>TOL_P or abs(
                pair[0]['delta']-pair[1]['delta']-stock/call.spot)>TOL_D:
            raise ValueError('Put-call parity')
    if abs(scalar[0]['price']-101.4667899330093)>TOL_P or abs(scalar[0]['delta']-.5775598376011617)>TOL_D:
        raise ValueError('Notebook 06 reference mismatch')
    print('Two public contracts. Seconds:',elapsed,wall,'Fallbacks:',len(events))


if __name__=='__main__':
    check()
