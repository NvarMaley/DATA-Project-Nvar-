"""Matched European short-call hedging under Q. OpenAI Codex assisted."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from spxv2.stage import ROOT
from spxv2.hedge_ledger import coupled_paths, ledger
from spxv2.heston_cases import BASE, Option
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.heston_batch import guarded, legal
from spxv2.mlp_fit import reload_trial

RATE, CARRY = .03, .015
SPOT = 2500.


def parameters():
    fits = pd.read_csv(ROOT/'evidence/calibration/fits.csv', float_precision='round_trip')
    fit = fits[(fits.period=='development') & (fits.status=='converged')]
    day = fit.groupby('date').size().loc[lambda s:s==2].index.min()
    row = fit[(fit.date==day) & (fit.engine=='guarded')].iloc[0]
    return row[['v0','kappa','theta','xi','rho']].to_numpy(float)


def pilot(count):
    params = parameters()
    seed = json.loads((ROOT/'config/acceptance.json').read_text())['seeds']['hedging'][0]
    steps, spot, raw = next(coupled_paths(SPOT,params,RATE,CARRY,seed,count))
    BASE.mkdir(exist_ok=True,parents=True)
    compiler = ScalarCompiler()
    predict = reload_trial(ROOT/'evidence/mlp/14.npz')
    deltas = np.full((3,count,steps),np.nan)
    failed = np.zeros((2,steps),int)
    for day in range(steps):
        X = np.column_stack([spot[:,day],np.full(count,SPOT),np.full(count,(30-day)/365),
                             np.full(count,RATE),np.full(count,CARRY),np.maximum(raw[:,day],0),
                             np.tile(params[1:],(count,1))])
        options = [Option(str(i),*row,'C') for i,row in enumerate(X)]
        scalar = [adaptive(o,compiler) for o in options]
        fast, _, _ = guarded(options,compiler)
        if day==0:
            premium = scalar[0]['price']
        for i,o in enumerate(options):
            s = scalar[i]
            if not s['warnings'] and legal(o,s['price'],s['delta']):
                deltas[0,i,day]=s['delta']
            if fast[i]['valid']:
                deltas[1,i,day]=fast[i]['delta']
        failed[:,day]=np.isnan(deltas[:2,:,day]).sum(axis=1)
        deltas[2,:,day]=predict(X,'C')[1]
    print('Rejected evaluations by day',failed.tolist())
    keep=np.isfinite(deltas).all(axis=(0,2))
    print('Matched paths',keep.sum(),'of',count,'negative variance states',int((raw<0).sum()))
    if keep.any():
        for engine,delta in zip(('scalar','guarded','MLP'),deltas):
            result=ledger(spot[keep],delta[keep],premium,SPOT,RATE,CARRY)
            print(engine,'maximum cash error',abs(result['discrepancy']).max())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=32)
    pilot(parser.parse_args().count)
