"""Exploratory grid and diffusion controls. OpenAI Codex assisted."""
import argparse
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import scipy
import numpy as np
from gp_core import EXT, ROOT, digest, encode, publish
from spxv2.heston_cases import BASE, Option
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.heston_batch import legal
from spxv2.hedge_ledger import coupled_paths, ledger
from spxv2.mlp_fit import reload_trial

OUT = EXT/'runs/r17'
SRC = ROOT/'evidence/confirmation'
MODEL = ROOT/'evidence/mlp/14.npz'
PIN = {
    'evidence/confirmation/params.json':'5ccbf0ae6e4c10e05b3e49a08e33f534e3b12e411e8e8946eced9b0b48c4a1e2',
    'evidence/confirmation/deltas.npz':'24cbb43d4be767fc18123bb3dae86ac6bd2f6785c7d51a38e327b4cb1dff44e0',
    'evidence/confirmation/hedge16.npz':'b5dece51576a1a06bb677e826cdfe0929f8902851aef6d902521788f51b0e6b9',
    'evidence/G1/release.json':'22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415',
    'evidence/mlp/14.npz':'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'}
LABELS = ['Classical 30','MLP 30','Classical 60','MLP 60','Classical 120','MLP 120',
          'Projection 1e-6','Projection 2e-6']


def fingerprint():
    for k,v in PIN.items():
        if digest(ROOT/k) != v:
            raise ValueError(k)
    src = [Path(__file__).resolve(), EXT/'scripts/gp_core.py', EXT/'plans/17-diagnostics.md']
    src += [ROOT/'src/spxv2'/k for k in ('heston_cases.py','heston_scalar.py','heston_batch.py',
            'heston_callback.cpp','hedge_ledger.py','mlp_fit.py','mlp_design.py','synthetic_design.py','stage.py')]
    return sha256(encode({**PIN, **{str(k.relative_to(ROOT)):digest(k) for k in src}})).hexdigest()


def price(option, compiler):
    for tight in (False,True):
        try:
            ans = adaptive(option,compiler,tight=tight)
        except (ArithmeticError,ValueError):
            continue
        if not ans['warnings'] and legal(option,ans['price'],ans['delta']):
            return ans['price'],ans['delta'],int(tight)
    return np.nan,np.nan,2


def compute(job, cc, model, delta, h, spec):
    group, block = divmod(job,40)
    rule = spec['rule']
    seed = rule['hedging_seeds'][group]
    start = block*250
    ids = np.arange(start,start+250)
    ix = group*10000+ids
    np.testing.assert_array_equal(h['path'][ix],ids)
    np.testing.assert_array_equal(h['seeds'][ix],seed)
    p = spec['params']
    K, r, q = rule['spot'],rule['rate'],rule['carry']
    positions = np.full((8,250,30),np.nan)
    positions[:2] = delta[[0,2]][:,ix]
    status = np.zeros((5,250,30),np.int8)
    losses = np.full((8,2,250),np.nan)
    error = np.zeros(8)
    for steps,s,v in coupled_paths(K,p,r,q,seed,start+250):
        spot = s[ids,::steps//30]
        raw = v[ids,::steps//30]
        index = {30:0,60:2,120:4}[steps]
        for t in range(30):
            n = 250 if t else 1
            X = np.column_stack((spot[:n,t],np.full(n,K),np.full(n,(30-t)/365),
                 np.full(n,r),np.full(n,q),np.maximum(raw[:n,t],0.),np.tile(p[1:],(n,1))))
            if steps!=30:
                positions[index+1,:,t] = model(X,'C')[1]
            for j,row in enumerate(X):
                o = Option(str(j),*row,'C')
                base,d,flag = price(o,cc)
                if steps == 30:
                    status[0,j,t] = flag
                    if flag == 2 or abs(d-positions[0,j,t]) > 1e-7:
                        raise ValueError(('Classical reference drift',job,j,t))
                    for k,bump in enumerate((1e-6,2e-6)):
                        shifted,_,status[k+1,j,t] = price(replace(o,v0=o.v0+bump),cc)
                        positions[6+k,j,t] = positions[0,j,t]+p[4]*p[3]*(shifted-base)/(bump*o.spot)
                else:
                    slot = 3 if steps==60 else 4
                    positions[index,j,t] = d
                    status[slot,j,t] = flag
            if t == 0:
                positions[:,:,0] = positions[:,0:1,0]
                status[:,:,0] = status[:,0:1,0]
        for method in ([0,1,6,7] if steps==30 else [index,index+1]):
            good = np.isfinite(positions[method]).all(1)
            if not good.any():
                continue
            for fee in (0,1):
                cash = ledger(spot[good],positions[method,good],float(h['premium']),K,r,q,fee_bps=fee)
                losses[method,fee,good] = cash['loss']
                error[method] = max(error[method],abs(cash['discrepancy']).max())
    np.testing.assert_allclose(losses[:2],h['losses'][[0,2],0][:,:,ix],atol=1e-7,rtol=1e-11)
    return dict(job=job,seed=seed,path=ids,positions=positions,status=status,losses=losses,error=error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,nargs='+',default=list(range(120)))
    args = parser.parse_args()
    key = fingerprint()
    spec = json.loads((SRC/'params.json').read_text())
    BASE.mkdir(parents=True,exist_ok=True)
    cc = ScalarCompiler()
    model = reload_trial(MODEL)
    with np.load(SRC/'hedge16.npz') as z:
        h = dict(z)
    with np.load(SRC/'deltas.npz') as z:
        delta = z['delta']
        for field in ('seeds','path'):
            np.testing.assert_array_equal(z[field],h[field])
    for job in args.jobs:
        if not 0<=job<120:
            raise ValueError(job)
        target = OUT/f'{job:03}.npz'
        if target.exists():
            with np.load(target) as z:
                if str(z['source'])!=key or int(z['job'])!=job:
                    raise ValueError(target)
                for field in z.files:
                    z[field]
        else:
            record = compute(job,cc,model,delta,h,spec)
            buf = io.BytesIO()
            np.savez_compressed(buf,**record,source=key,compiler=cc.compiler,python=platform.python_version(),
                                scipy=scipy.__version__,numpy=np.__version__)
            publish(target,buf.getvalue())
        proof = encode(dict(job=job,sha256=digest(target),source=key))
        receipt = target.with_suffix('.json')
        if receipt.exists():
            if receipt.read_bytes()!=proof:
                raise ValueError(receipt)
        else:
            publish(receipt,proof)
        print(job,digest(target),flush=True)


if __name__=='__main__':
    main()
