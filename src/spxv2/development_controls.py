"""Notebook 11 paired development controls. OpenAI Codex assisted."""
import numpy as np

from .mlp_design import anchor, check_development, linear_benchmark, paired_rows


def controls(train, validation):
    """Audit identities first, train on valid training pairs and score held-out sides."""
    rows = [paired_rows(f['X'], f['group'], f['pair'], f['split']) for f in (train, validation)]
    identity = check_development(*rows)
    coverage = {}
    for frame, block in zip((train, validation), rows):
        valid = np.asarray(frame['valid'])
        shape = (len(frame['pair']), 2)
        if valid.shape != shape or valid.dtype.kind != 'b':
            raise ValueError('Expected per-side Boolean flags')
        mask = np.repeat(valid.all(axis=1), 2)
        if not mask.any():
            raise ValueError('No complete usable pairs')
        for key in ('price', 'delta'):
            values = np.asarray(frame[key])
            if values.shape != shape or not np.isfinite(values.ravel()[mask]).all():
                raise ValueError('Unusable target marked valid')
            block[key] = values.ravel()
        coverage[block['split']] = dict(total=len(mask), used=int(mask.sum()),
                                        excluded=int((~mask).sum()))
        for key in ('X', 'side', 'price', 'delta'):
            block[key] = block[key][mask]
    fit, score = rows
    fitted = linear_benchmark(fit['X'], fit['side'], fit['price'])
    metrics = []
    for model, predictor in [('linear', fitted), ('Black-Scholes', anchor)]:
        price, delta = predictor(score['X'], score['side'])
        for side in ('C', 'P', 'both'):
            keep = score['side'] == side if side != 'both' else np.ones(len(price), bool)
            errors = {}
            for key, prediction in [('price', price), ('delta', delta)]:
                gap = prediction[keep] - score[key][keep]
                if not np.isfinite(gap).all():
                    raise ValueError('Nonfinite prediction')
                errors[key+'_mae'] = float(np.mean(abs(gap)))
                errors[key+'_rmse'] = float(np.sqrt(np.mean(gap**2)))
            metrics.append(dict(model=model, side=side, n=int(keep.sum()), **errors))
    return identity, coverage, metrics
