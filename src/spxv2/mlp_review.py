"""Reconstruct development model comparisons from stored inference weights. Codex assisted."""
from dataclasses import asdict
import json
import numpy as np
from .mlp_design import anchor, linear_benchmark, candidate_grid, residual_grid, complete_grid, select_trial
from .mlp_fit import prepare, reload_trial, fit_scaler


def metrics(predict, sample, delta):
    X, side = sample['X'], sample['side']
    price, hedge = predict(X, side)
    if price.shape != sample['price'].shape or hedge.shape != delta.shape:
        raise ValueError('Incorrect prediction dimensions')
    if not np.isfinite(price).all() or not np.isfinite(hedge).all():
        raise ArithmeticError('Nonfinite prediction')
    err = price - sample['price']
    diff = hedge - delta
    return dict(price_mae=float(abs(err).mean()), delta_mae=float(abs(diff).mean()),
                price_rmse=float(np.sqrt(np.mean(err**2))),
                delta_rmse=float(np.sqrt(np.mean(diff**2))),
                observations=len(err))


def evaluate(parts, directory):
    train, val = parts['train'], parts['validation']
    sample, hold = prepare(train, val)
    keep = val['valid'].all(axis=1)
    delta = val['delta'][keep].ravel()
    if not np.isfinite(delta).all():
        raise ValueError('Invalid validation reference')
    controls = dict(black_scholes=metrics(anchor, hold, delta),
                    linear=metrics(linear_benchmark(sample['X'],sample['side'],sample['price']),hold,delta))
    rows = []
    def review(trial):
        path = directory / f'{trial.id:02d}.npz'
        fit = prepare(train, val, trial.fraction)[0]
        scaler = fit_scaler(fit['X'],fit['side'])
        with np.load(path,allow_pickle=False) as saved:
            if bool(saved['rehearsal']) or json.loads(str(saved['config']))!=asdict(trial):
                raise ValueError('Unexpected checkpoint configuration')
            np.testing.assert_allclose(saved['center'],scaler.center,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(saved['scale'],scaler.scale,rtol=1e-12,atol=1e-12)
            history = saved['history']
            if not np.isfinite(history).all() or int(saved['best_epoch'])!=1+history[:,2].argmin():
                raise ValueError('Invalid early stopping record')
            row = dict(trial=trial,id=trial.id,status='ok',split='validation',
                       epochs=len(history),best_epoch=int(saved['best_epoch']))
        row.update(metrics(reload_trial(path),hold,delta))
        rows.append(row)
    for trial in (*candidate_grid(),*residual_grid()):
        review(trial)
    winners = [select_trial(rows,kind)['id'] for kind in ('direct','residual')]
    for trial in complete_grid(*winners):
        if trial.use!='screen':
            review(trial)
    rows.sort(key=lambda row:row['id'])
    return controls,rows,select_trial(rows)['id']
