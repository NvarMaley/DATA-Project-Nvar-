"""Validation-only market comparison, 2020–22. OpenAI Codex assisted.

Daily archives carry independent fit and score panels. Columns are line ID,
side (+1 call, -1 put), spot, strike, days, rate, carry, bid, ask, midpoint,
compatibility. Archived predictions follow the score order including missing
rows. Every output keeps every score key, including unpriced sides.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from scipy.special import expit

from .calibration import fit, adequate, STARTS
from .heston_cases import BASE, Option, TOL_P
from .heston_scalar import ScalarCompiler, adaptive
from .mlp_design import Scaler, anchor
from .mlp_fit import reload_trial
from .stage import ROOT, digest
from .synthetic_design import BOX, support

MODEL = ROOT/'evidence/mlp/14.npz'
SHA = 'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'


def validation_day(day):
    d = date.fromisoformat(day)
    if d.isoformat() != day or not 2020 <= d.year <= 2022:
        raise PermissionError('Only ISO validation days in 2020–22 are accepted')


def validate(data):
    validation_day(str(data['date']))
    source = str(data['source'])
    fit, score = data['fit'], data['score']
    if source not in ('missing', 'observed') or (source == 'missing' and (fit.size or score.size)):
        raise ValueError('Invalid source coverage')
    for panel in (fit, score):
        if panel.ndim != 2 or panel.shape[1] != 11 or panel.dtype != np.float64:
            raise ValueError('Expected an n by 11 float64 panel')
        line, side, spot, strike, days, rate, carry, bid, ask, mid, ok = panel.T
        if (not np.isfinite(panel[:, [0,1,2,3,4,7,8,9,10]]).all()
                or np.isinf(panel).any() or not np.isin(side, [-1,1]).all()
                or not np.isin(ok, [0,1]).all() or np.any(line != np.floor(line))
                or np.any(line < 0) or np.any(line >= 2**53)
                or np.any(days != np.floor(days)) or np.any(panel[:, 2:5] <= 0)
                or np.any(bid < 0) or np.any(ask < bid)
                or not np.allclose(mid, (bid+ask)/2, atol=1e-8, rtol=1e-10)
                or len(np.unique(2*line.astype(np.int64)+(side>0))) != len(panel)):
            raise ValueError('Bad quote or repeated side')
        if np.any((ok == 1) & ~(np.isfinite(rate) & np.isfinite(carry))):
            raise ValueError('Compatible row lacks pricing inputs')
    if not fit[:, 10].all() or np.intersect1d(fit[:, 0], score[:, 0]).size:
        raise ValueError('Incompatible fit row or fit/score pair overlap')
    available = np.isfinite(score[:, 5:7]).all(axis=1)
    for name in ('guarded', 'scalar'):
        p = data[name]
        if p.shape != (len(score),) or np.any(np.isinf(p)) or np.isfinite(p[~available]).any():
            raise ValueError('Misaligned archived prices')
        if np.isfinite(p).any() and not np.array_equal(np.isfinite(p), available):
            raise ValueError('Partial archived session')
    params = data['guarded_params']
    if params.shape != (5,) or not (np.isnan(params).all() or
            ((params >= BOX[:, 0]-1e-12) & (params <= BOX[:, 1]+1e-12)).all()):
        raise ValueError('Invalid guarded fit')
    if np.isnan(params).any() and np.isfinite(data['guarded']).any():
        raise ValueError('Guarded prices without fit')
    return available


def matrix(panel, params):
    x = np.empty((len(panel), 10))
    x[:, :5] = panel[:, 2:7]
    x[:, 2] /= 365.
    x[:, 5:] = params
    return x


@lru_cache(maxsize=1)
def model():
    if digest(MODEL) != SHA:
        raise ValueError('Unexpected selected MLP weights')
    with np.load(MODEL, allow_pickle=False) as z:
        cfg = json.loads(str(z['config']))
        if (cfg['id'], cfg['kind'], cfg['activation']) != (14, 'residual', 'silu'):
            raise ValueError('Unexpected trial specification')
        layers = [(z[f'w{i}'], z[f'b{i}']) for i in range(cfg['depth']+1)]
        return reload_trial(MODEL), Scaler(z['center'], z['scale']), layers


def objective_prices(panel):
    """Price-only pass for model 14. Cache fixed features, never score targets."""
    _, scaler, layers = model()
    x = matrix(panel, STARTS[0])
    side = panel[:, 1]
    features = scaler.transform(x, side)
    def predict(params):
        x[:, 5:] = params
        features[:, 4:9] = (params-scaler.center[4:9])/scaler.scale[4:9]
        a = features
        for w, b in layers[:-1]:
            a = a@w+b
            a *= expit(a)
        w, b = layers[-1]
        return x[:, 0]*(a@w+b)[:, 0]+anchor(x, side)[0]
    return predict


def refit(panel):
    """Calibrate only to fit rows. Distinct day counts equal distinct expiries within a session."""
    if not adequate(len(panel), len(np.unique(panel[:, 4])), 'fit'):
        return dict(status='insufficient', starts=[], params=None)
    frame = pd.DataFrame(panel, columns=['line','side','spot','k','days','rate','carry',
                                        'bid','ask','mid','compatible'])
    frame['expiry'] = frame.days
    frame['side'] = np.where(frame.side > 0, 'C', 'P')
    return fit(frame, 'mlp', objective_prices(panel))


@lru_cache(maxsize=1)
def compiler():
    BASE.mkdir(parents=True, exist_ok=True)
    return ScalarCompiler()


def scalar_at_guarded(x, side):
    """The same adaptive pricing and session-level warning policy as stage 09."""
    values = np.full(len(x), np.nan)
    if not len(x):
        return values, 'no_inputs'
    engine = compiler()
    try:
        for i, row in enumerate(x):
            option = Option(str(i), *row, 'C' if side[i] > 0 else 'P')
            result = adaptive(option, engine)
            if result['warnings'] or not np.isfinite(result['price']):
                raise ArithmeticError(str(result['warnings']))
            values[i] = result['price']
    except (ArithmeticError, ValueError) as exc:
        return np.full(len(x), np.nan), str(exc)[:160]
    return values, 'priced'


def assess(data):
    """Keep independent own fits separate from the shared guarded parameters."""
    available = validate(data)
    score = data['score']
    sample = score[available]
    side = sample[:, 1]
    day, source = str(data['date']), str(data['source'])
    start, cpu = perf_counter(), process_time()
    result = refit(data['fit'])
    if source == 'missing':
        result['status'] = 'missing'
    receipt = dict(date=day, source=source, model_sha256=SHA, fit=result,
                   wall=perf_counter()-start, cpu=process_time()-cpu,
                   n_fit=len(data['fit']), n_score=len(score), available=int(available.sum()),
                   compatible=int(score[:, 10].sum()), scalar_fixed='no_parameters')
    own = np.full((3, len(score)), np.nan)
    fixed = np.full_like(own, np.nan)
    own[0], own[1], fixed[1] = data['scalar'], data['guarded'], data['guarded']
    for name, out, params in [('own', own, result['params']),
                              ('fixed', fixed, data['guarded_params'])]:
        report = dict(status='no_parameters', outside_support=0, violations=0)
        receipt[name] = report
        if params is None or not np.isfinite(params).all():
            continue
        if not len(sample):
            report['status'] = 'no_inputs'
            continue
        x = matrix(sample, params)
        report['outside_support'] = int(support(x).any(axis=1).sum())
        if name == 'fixed':
            out[0, available], receipt['scalar_fixed'] = scalar_at_guarded(x, side)
        prediction = model()[0](x, side)[0]
        if not np.isfinite(prediction).all():
            report['status'] = 'pricing_failure'
            continue
        # Retain extrapolations and out-of-bounds predictions in the loss panel.
        stock = x[:, 0]*np.exp(-x[:, 4]*x[:, 2])
        bond = x[:, 1]*np.exp(-x[:, 3]*x[:, 2])
        lower = np.maximum(side*(stock-bond), 0.)
        upper = np.where(side > 0, stock, bond)
        violations = (prediction < lower-TOL_P) | (prediction > upper+TOL_P)
        out[2, available] = prediction
        report.update(status='priced', violations=int(violations.sum()))
    for name, out in [('own', own), ('fixed', fixed)]:
        matched = np.isfinite(out).all(axis=0)
        receipt[name].update(matched=int(matched.sum()),
                             matched_compatible=int((matched & (score[:, 10] == 1)).sum()))
    return dict(date=day, source=source, line=score[:, 0].astype(np.int64),
                side=score[:, 1].astype(np.int8), compatible=score[:, 10].astype(bool),
                available=available, mid=score[:, 9], bid=score[:, 7], ask=score[:, 8],
                own=own, fixed=fixed, receipt=receipt)


def run(path, folder):
    validation_day(path.stem)
    if path.is_symlink() or path.suffix != '.npz':
        raise ValueError('Expected a regular validation archive')
    target = folder/path.name
    if target.resolve() == path.resolve():
        raise ValueError('Separate input and output folders required')
    with path.open('rb') as stream:
        from hashlib import file_digest
        sha = file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if str(archive['date']) != path.stem:
                raise ValueError('Date differs from archive name')
            output = assess(dict(archive))
    receipt = output['receipt']
    receipt.update(input_sha256=sha)
    output['receipt'] = json.dumps(receipt, allow_nan=False, separators=(',', ':'))
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        tmp = Path(stream.name)
        np.savez_compressed(stream, **output)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(target)
    return path.stem, receipt['fit']['status'], receipt['own']['matched'], receipt['fixed']['matched']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    files = sorted(args.input.glob('*.npz')) if args.input.is_dir() else [args.input]
    if not files or args.workers < 1:
        parser.error('Expected validation files and a positive worker count')
    for path in files:
        validation_day(path.stem)
    args.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run, path, args.output) for path in files]
        for job in as_completed(jobs):
            print(*job.result(), flush=True)


if __name__ == '__main__':
    main()
