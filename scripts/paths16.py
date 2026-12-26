"""Screen development hedge states on disjoint ranges. OpenAI Codex assisted."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from functools import lru_cache
from pathlib import Path
import json
import os
import numpy as np
from hedge16 import RATE, CARRY, SPOT, parameters
from spxv2.stage import ROOT
from spxv2.hedge_ledger import coupled_paths
from spxv2.heston_cases import BASE, Option
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.heston_batch import guarded, legal
from spxv2.mlp_fit import reload_trial

SEEDS = json.loads((ROOT/'config/acceptance.json').read_text())['seeds']['hedging']
WIDTH = 250


@lru_cache(maxsize=1)
def resources():
    return ScalarCompiler(), reload_trial(ROOT/'evidence/mlp/14.npz'), parameters()


def run(job, grid=30):
    if not 0 <= job < 120:
        raise ValueError('Unexpected path range')
    seed_index, block = divmod(job,40)
    start = block*WIDTH
    compiler, model, params = resources()
    seed = SEEDS[seed_index]
    # Draw the identical prefix of the seed stream, then retain this block only.
    # Refine only simulation. Hedge at the same daily times on each grid.
    steps, spots, raw = next(item for item in coupled_paths(SPOT,params,RATE,CARRY,seed,start+WIDTH) if item[0]==grid)
    spots,raw=spots[:,::grid//30],raw[:,::grid//30]
    steps=30
    spots, raw = spots[start:], raw[start:]
    delta = np.full((3,WIDTH,steps),np.nan)
    rejected = np.zeros((2,WIDTH,steps),bool)
    retry = np.zeros((WIDTH,steps),bool)
    fallback = np.zeros((WIDTH,steps),bool)
    for day in range(steps):
        n = WIDTH if day else 1
        X = np.column_stack([spots[:n,day], np.full(n,SPOT), np.full(n,(30-day)/365),
                             np.full(n,RATE), np.full(n,CARRY), np.maximum(raw[:n,day],0),
                             np.tile(params[1:],(n,1))])
        options = [Option(str(i),*row,'C') for i,row in enumerate(X)]
        scalar = [adaptive(o,compiler) for o in options]
        fast, events, _ = guarded(options,compiler)
        for i,o in enumerate(options):
            s=scalar[i]
            if s['warnings'] or not legal(o,s['price'],s['delta']):
                retry[i,day]=True
                s=adaptive(o,compiler,tight=True)
            rejected[0,i,day] = bool(s['warnings']) or not legal(o,s['price'],s['delta'])
            rejected[1,i,day] = not fast[i]['valid']
            if day==0:
                if rejected[0,i,day]:
                    raise ArithmeticError('No valid scalar premium after retry')
                premium = s['price']
            if not rejected[0,i,day]:
                delta[0,i,day]=s['delta']
            if not rejected[1,i,day]:
                delta[1,i,day]=fast[i]['delta']
        for event in events:
            fallback[int(event[0]),day]=True
        delta[2,:n,day]=model(X,'C')[1]
        if day==0:
            delta[:,:,0]=delta[:,0:1,0]
            rejected[:,:,0]=rejected[:,0:1,0]
            retry[:,0]=retry[0,0]
            fallback[:,0]=fallback[0,0]
    folder='development16' if grid==30 else f'grid{grid}'
    path=ROOT/'runs'/folder/f'{job:03d}.npz'
    tmp=path.with_suffix('.pending')
    with tmp.open('xb') as stream:
        np.savez_compressed(stream,seed=seed,start=start,spots=spots,variance=raw,
                            delta=delta,rejected=rejected,retry=retry,fallback=fallback,premium=premium)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
    return job,int(rejected.sum())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('first',type=int)
    parser.add_argument('stop',type=int)
    parser.add_argument('--grid',type=int,choices=(30,60,120),default=30)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    BASE.mkdir(parents=True,exist_ok=True)
    (ROOT/'runs'/('development16' if args.grid==30 else f'grid{args.grid}')).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for job in as_completed([pool.submit(run,i,args.grid) for i in range(args.first,args.stop)]):
            print(job.result(),flush=True)
