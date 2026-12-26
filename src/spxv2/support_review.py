"""Post hoc confirmation diagnostics. No training or pricing. OpenAI Codex assisted.

Rebuild after confirm.py with --pack BLOCKS/16 --out NEW.npz. For a fresh
calibration also pass --params PARAMS.json and --ledger MERGED/hedge16.npz.
Without arguments the replay uses only published evidence.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .hedge_ledger import coupled_paths, ledger, tail
from .stage import ROOT, digest
from .synthetic_design import CFG, support

FOLDER = ROOT/'evidence/confirmation'
PLAN = json.loads((ROOT/'config/evaluation.json').read_text())['confirmation']


def _streams(params_file):
    spec = json.loads(params_file.read_text())
    if spec['rule'] != PLAN or spec['freeze_sha256'] != digest(ROOT/'evidence/G1/release.json'):
        raise ValueError('Unexpected confirmation plan')
    for i, seed in enumerate(PLAN['hedging_seeds']):
        _, spot, var = next(coupled_paths(PLAN['spot'], spec['params'], PLAN['rate'],
                                        PLAN['carry'], seed, count=10000))
        yield i, seed, spot, var, spec['params']


def _pack(folder, params_file):
    """Check every block against its receipt and the regenerated stream before packing."""
    key = digest(params_file)
    delta = np.empty((3, 30000, 30))
    for i, seed, spot, var, _ in _streams(params_file):
        for block in range(40):
            job = 40*i + block
            path = folder/f'{job:03}.npz'
            receipt = json.loads((folder.parent/'receipts'/f'{job:03}.json').read_text())
            if (receipt['job'], receipt['params_sha256'], receipt['hedge']) != (job, key, digest(path)):
                raise ValueError(f'Incorrect receipt for block {job}')
            part = slice(250*block, 250*(block+1))
            with np.load(path, allow_pickle=False) as z:
                if z['seed'] != seed or z['start'] != part.start or z['delta'].shape != (3,250,30):
                    raise ValueError(f'Unexpected path IDs in block {job}')
                np.testing.assert_allclose(z['spots'], spot[part], rtol=1e-12, atol=1e-9)
                np.testing.assert_allclose(z['variance'], var[part], rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(np.isnan(z['delta'][:2]), z['rejected'])
                delta[:,250*job:250*(job+1)] = z['delta']
    return dict(delta=delta, params_sha256=key, seeds=np.repeat(PLAN['hedging_seeds'],10000),
                path=np.tile(np.arange(10000),3))


def _means(diff, seeds, seed, draws):
    """Resample paired differences within streams, preserving stratum sizes."""
    groups = [diff[seeds == s] for s in np.unique(seeds)]
    rng = np.random.default_rng(seed)
    means = [sum(rng.choice(g, len(g)).sum() for g in groups)/len(diff) for _ in range(draws)]
    return float(diff.mean()), np.quantile(means, [.025, .975]).tolist()


def support_review(deltas=FOLDER/'deltas.npz', *, params=FOLDER/'params.json',
                   hedge=FOLDER/'hedge16.npz'):
    """Evaluate a hybrid on the original three-way matched paths. All gaps are USD."""
    with np.load(hedge, allow_pickle=False) as z:
        net, premium, rejected = z['losses'][:,0,1], float(z['premium']), z['rejected']
        seeds, path = z['seeds'], z['path']
    with np.load(deltas, allow_pickle=False) as z:
        if str(z['params_sha256']) != digest(params):
            raise ValueError('Delta parameters differ')
        np.testing.assert_array_equal(z['path'], path)
        np.testing.assert_array_equal(z['seeds'], seeds)
        delta = z['delta']
    np.testing.assert_array_equal(path, np.tile(np.arange(10000),3))
    np.testing.assert_array_equal(seeds, np.repeat(PLAN['hedging_seeds'],10000))
    if delta.shape != (3,30000,30) or np.isinf(delta).any() or not np.isfinite(delta[[0,2]]).all():
        raise ValueError('Unexpected hedge decisions')
    np.testing.assert_array_equal(np.argwhere(np.isnan(delta)), rejected)
    np.testing.assert_array_equal(np.isfinite(net), np.isfinite(delta).all(axis=2))
    keep = np.isfinite(net).all(axis=0)
    if not keep.any() or keep.all():
        raise ValueError('Both matched and excluded paths are needed for this diagnostic')
    hybrid = np.full(len(keep), np.nan)
    counts = dict(decisions=0, outside=0, variance=0, maturity=0, moneyness=0)
    for i, seed, spot, var, theta in _streams(params):
        # Same day-zero to day-29 feature order as scripts/paths16.py.
        X = np.empty((10000,30,10))
        X[:,:,0] = spot[:,:-1]
        X[:,:,1] = PLAN['spot']
        X[:,:,2] = np.arange(30,0,-1)/365
        X[:,:,3:5] = PLAN['rate'], PLAN['carry']
        X[:,:,5] = np.maximum(var[:,:-1],0.)
        X[:,:,6:] = theta[1:]
        flags = support(X.reshape(-1,10)).reshape(10000,30,9)
        if flags[:,:,[2,3,5,6,7,8]].any():
            raise ValueError('Unexpected rate, carry or structural parameter extrapolation')
        outside = flags.any(axis=2)
        counts['decisions'] += outside.size
        counts['outside'] += int(outside.sum())
        for name, j in [('variance',4),('maturity',1),('moneyness',0)]:
            counts[name] += int(flags[:,:,j].sum())
        group = seeds == seed
        matched = keep[group]
        def cash(positions, mask):
            return ledger(spot[mask], positions[mask], premium, PLAN['spot'], PLAN['rate'],
                          PLAN['carry'], fee_bps=1, interval=1, multiplier=PLAN['multiplier'])['loss']
        for m, positions in enumerate(delta[:,group]):
            valid = np.isfinite(net[m,group])
            np.testing.assert_allclose(cash(positions, valid), net[m,group][valid],
                                       rtol=1e-10, atol=1e-6)
        # Recompute turnover and funding at every switch, including entry and liquidation.
        positions = np.where(outside, delta[1,group], delta[2,group])
        hybrid[group & keep] = cash(positions, matched)
    ref = tail(net[1,keep], .95)['es']
    report = dict(counts, matched=int(keep.sum()), excluded=int((~keep).sum()),
                  hybrid_gap=tail(hybrid[keep], .95)['es']-ref,
                  primary_gap=tail(net[2,keep], .95)['es']-ref,
                  seed=PLAN['bootstrap'], replicates=CFG['bootstrap']['replicates'])
    # Only the scalar and MLP losses are observable on all 30,000 paths.
    for label, mask in [('matched', keep), ('full', np.ones_like(keep)), ('excluded', ~keep)]:
        report[label+'_mean'], report[label+'_ci'] = _means(
            net[2,mask]-net[0,mask], seeds[mask], report['seed'], report['replicates'])
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pack', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--params', type=Path, default=FOLDER/'params.json')
    cli.add_argument('--ledger', type=Path, default=FOLDER/'hedge16.npz')
    args = cli.parse_args()
    if bool(args.pack) != bool(args.out):
        cli.error('Provide --pack and --out together')
    if args.pack:
        data = _pack(args.pack, args.params)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('xb') as stream:
            np.savez_compressed(stream, **data)
    print(json.dumps(support_review(args.out or FOLDER/'deltas.npz',
                                    params=args.params, hedge=args.ledger), indent=2))
