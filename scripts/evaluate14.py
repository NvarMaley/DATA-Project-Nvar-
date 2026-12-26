"""Stage 14 synthetic accuracy and stress. OpenAI Codex assisted.

Use validation for rehearsals. Reserved labels and all three predictions require
a dated release covering the source, selected model and exact design. All arrays
are pair-major. Prediction axes are pair, method, side (C/P), price/delta.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from spxv2.stage import ROOT, digest
from spxv2.heston_batch import guarded, legal
from spxv2.heston_cases import BASE, Option, TOL_D, TOL_P
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.mlp_fit import reload_trial
from spxv2.synthetic_design import CFG, SEEDS, design, input_hash
from spxv2.synthetic_labels import label_pair

METHODS = ('scalar', 'guarded', 'mlp')
TARGETS = ('price', 'delta')
MODEL = 'evidence/mlp/14.npz'
MODEL_SHA = 'f6c0ec4a8ed47d3563b748c82a2591511749b5cb2e61933e9b7905834e1f27db'
LIMITS = np.array([CFG['benchmark']['initial_price_mae_tolerance_index_points'],
                   CFG['benchmark']['initial_delta_mae_tolerance']])


def required_files():
    modules = ('__init__.py', 'stage.py', 'heston_batch.py', 'heston_cases.py',
               'heston_scalar.py', 'heston_callback.cpp', 'mlp_design.py', 'mlp_fit.py',
               'synthetic_design.py', 'synthetic_labels.py')
    return ('scripts/evaluate14.py', 'config/acceptance.json', MODEL,
            *(f'src/spxv2/{name}' for name in modules))


def release_for(split, pilot, path):
    if split == 'validation' and path is None:
        return None
    if split not in ('test', 'stress') or pilot or path is None:
        raise PermissionError('Use validation for pilots. Reserved evaluation requires release.')
    manifest = json.loads(path.read_text())
    if manifest.get('stage')!='G1' or manifest.get('approved') is not True:
        raise PermissionError('Missing approval')
    when = datetime.fromisoformat(manifest['released_at'])
    if (when.tzinfo is None or when > datetime.now(timezone.utc)
            or not isinstance(manifest['splits'], list) or split not in manifest['splits']):
        raise PermissionError('Invalid release time or scope')
    for name in required_files():
        if manifest['files'].get(name) != digest(ROOT/name):
            raise PermissionError(f'Changed or omitted release dependency {name}')
    return manifest['inputs'][split]


@lru_cache(maxsize=1)
def resources():
    if digest(ROOT/MODEL) != MODEL_SHA:
        raise ValueError('Selected network changed')
    BASE.mkdir(exist_ok=True, parents=True)
    return ScalarCompiler(), reload_trial(ROOT/MODEL)


def evaluate_chunk(part):
    compiler, predict = resources()
    n = len(part['pair'])
    reference = np.full((n, 2, 2), np.nan)
    prediction = np.full((n, 3, 2, 2), np.nan)
    valid = np.zeros((n, 3, 2), dtype=bool)
    bump_gap = np.full((n, 4), np.nan)
    reason, flags = [], []
    options = []
    for i, (x, key) in enumerate(zip(part['X'], part['pair'])):
        reference[i], bump_gap[i], _, why = label_pair(x, key, compiler)
        reason.append(why)
        for j, cp in enumerate(('C', 'P')):
            option = Option(f'{key}{cp}', *x, cp)
            options.append(option)
            try:
                value = adaptive(option, compiler)
                prediction[i, 0, j] = value['price'], value['delta']
                valid[i, 0, j] = not value['warnings'] and legal(option, *prediction[i, 0, j])
                flags.append('|'.join(value['warnings']))
            except (ArithmeticError, ValueError) as exc:
                flags.append(type(exc).__name__)
    direct, events, _ = guarded(options, compiler)
    fallback = {event[0] for event in events}
    for k, value in enumerate(direct):
        i, j = divmod(k, 2)
        prediction[i, 1, j] = value['price'], value['delta']
        valid[i, 1, j] = value['valid']
    x = np.repeat(part['X'], 2, axis=0)
    both = predict(x, np.tile([1., -1.], n))
    prediction[:, 2] = np.column_stack(both).reshape(n, 2, 2)
    # Keep finite neural predictions even when they violate an economic bound.
    valid[:, 2] = np.isfinite(prediction[:, 2]).all(axis=-1)
    return dict(**part, reference=reference, prediction=prediction, valid=valid,
                reason=np.asarray(reason), bump_gap=bump_gap, flags=np.asarray(flags).reshape(n, 2),
                fallback=np.array([o.name in fallback for o in options]).reshape(n, 2))


def errors(diff):
    if not len(diff):
        return None
    x = np.abs(diff)
    return dict(mae=float(x.mean()), rmse=float(np.sqrt(np.mean(x*x))),
                median=float(np.median(x)), p95=float(np.quantile(x, .95)),
                p99=float(np.quantile(x, .99)), maximum=float(x.max()))


def inference(groups, mask, absolute):
    """Sample whole surfaces with replacement. Preserve the matched-side denominator."""
    _, group = np.unique(groups, return_inverse=True)
    n = int(group.max())+1
    total = np.zeros((n, 3, 2))
    count = np.zeros(n)
    np.add.at(total, group, np.where(mask[:, None, :, None], absolute, 0.).sum(axis=2))
    np.add.at(count, group, mask.sum(axis=1))
    if not count.sum():
        return None
    rng = np.random.default_rng(SEEDS['bootstrap'])
    replicates = CFG['bootstrap']['replicates']
    draws = np.empty((replicates, 3, 2))
    for i in range(replicates):
        sample = rng.integers(n, size=n)
        denominator = count[sample].sum()
        if not denominator:
            raise ArithmeticError('Bootstrap draw lacks matched sides')
        draws[i] = total[sample].sum(axis=0)/denominator
    observed = total.sum(axis=0)/count.sum()
    upper = np.quantile(draws[:, 2], .95, axis=0)
    result = dict(groups=n, replicates=replicates, mlp_mae=observed[2].tolist(),
                  mlp_upper95=upper.tolist(), contrasts={})
    for a, b in ((2, 1), (2, 0), (1, 0)):
        key = METHODS[a]+'_minus_'+METHODS[b]
        interval = np.quantile(draws[:, a]-draws[:, b], [.025, .975], axis=0)
        result['contrasts'][key] = dict(mae_difference=(observed[a]-observed[b]).tolist(),
                                       ci95=interval.T.tolist())
    return result


def summary(data, split):
    """Use shared successful keys for comparison and disclose every exclusion."""
    x, pred, ref = data['X'], data['prediction'], data['reference']
    n = len(x)
    if (pred.shape != (n, 3, 2, 2) or ref.shape != (n, 2, 2)
            or data['valid'].shape != (n, 3, 2) or len(set(data['pair'])) != n):
        raise ValueError('Misaligned synthetic evaluation')
    valid = data['valid']
    if np.any(valid & ~np.isfinite(pred).all(axis=-1)):
        raise ValueError('Invalid prediction marked successful')
    reference_ok = data['reason'] == ''
    if not np.isfinite(ref[reference_ok]).all():
        raise ValueError('Invalid reference marked successful')
    matched = reference_ok[:, None] & valid.all(axis=1)
    absolute = abs(pred-ref[:, None])
    stock = x[:, 0]*np.exp(-x[:, 4]*x[:, 2])
    bond = x[:, 1]*np.exp(-x[:, 3]*x[:, 2])
    sign = np.array([1., -1.])
    lower = np.maximum((stock-bond)[:, None]*sign, 0.)
    upper = np.column_stack((stock, bond))
    delta_limit = np.exp(-x[:, 4]*x[:, 2])
    report = dict(split=split, pairs=n, sides=2*n, matched=int(matched.sum()),
                  reference_sides=int(reference_ok.sum()*2), fallback=int(data['fallback'].sum()),
                  methods={}, limits=LIMITS.tolist(), joint_target=None)
    for j, name in enumerate(METHODS):
        price, delta = pred[:, j, :, 0], pred[:, j, :, 1]
        price_bad = (price < lower-TOL_P) | (price > upper+TOL_P)
        delta_bad = (delta*sign < -TOL_D) | (delta*sign > delta_limit[:, None]+TOL_D)
        parity_price = abs(price[:, 0]-price[:, 1]-(stock-bond)) > TOL_P
        parity_delta = abs(delta[:, 0]-delta[:, 1]-delta_limit) > TOL_D
        available = reference_ok[:, None] & valid[:, j]
        params = dict(priced=int(valid[:, j].sum()), reference_overlap=int(available.sum()),
                      nonfinite=int((~np.isfinite(pred[:, j]).all(axis=-1)).sum()),
                      price_violations=int(price_bad.sum()), delta_violations=int(delta_bad.sum()),
                      price_parity_failures=int(parity_price.sum()),
                      delta_parity_failures=int(parity_delta.sum()))
        for k, label in enumerate(TARGETS):
            params[label] = errors(absolute[:, j, :, k][matched])
            params[label+'_available'] = errors(absolute[:, j, :, k][available])
        report['methods'][name] = params
    report['paired'] = inference(data['group'], matched, absolute)
    if split == 'test' and report['paired'] is not None:
        estimates = report['paired']
        report['joint_target'] = dict(
            point_pass=bool(np.all(estimates['mlp_mae'] < LIMITS)),
            upper95_pass=bool(np.all(estimates['mlp_upper95'] < LIMITS)))
    return report


def execute(split, folder, workers=1, pilot=False, release=None):
    if workers < 1:
        raise ValueError('Positive worker count required')
    expected = release_for(split, pilot, release)
    if release is not None:
        from release14 import verify
        verify(release)
    folder.mkdir(exist_ok=True, parents=True)
    name = split+('_pilot' if pilot else '')
    output = folder/(name+'.npz')
    report_path = folder/(name+'.json')
    if release is not None:
        if output.exists() or report_path.exists():
            raise FileExistsError('Use a separate replay directory for reserved results')
        with (folder/(name+'.access.jsonl')).open('a') as stream:
            stream.write(json.dumps(dict(split=split, opened_at=datetime.now(timezone.utc).isoformat(),
                                         release_sha256=digest(release)))+'\n')
            stream.flush()
            os.fsync(stream.fileno())
    if release is None:
        source = design()[split]
    else:
        # Frozen float64 vectors avoid last-bit differences across architectures.
        with np.load(release.parent/(split+'.npz'),allow_pickle=False) as z:
            source=dict(z)
        if len(source['pair'])!={'test':9600,'stress':1024}[split]:
            raise ValueError('Unexpected held-out count')
    if release is not None and expected != input_hash(source):
        raise PermissionError('Design differs from frozen input')
    if pilot:
        source = {k:v[:64] for k, v in source.items()}
    chunks = [{k:v[i:i+256] for k, v in source.items()} for i in range(0, len(source['X']), 256)]
    blocks = []
    with ProcessPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(evaluate_chunk, chunks)):
            for k, v in chunks[i].items():
                np.testing.assert_array_equal(result[k], v)
            blocks.append(result)
            print(split, i+1, '/', len(chunks), 'chunks', flush=True)
    data = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    report = summary(data, split)
    report.update(pilot=pilot, input_sha256=input_hash(data), model_sha256=MODEL_SHA,
                  release_sha256=digest(release) if release else None)
    if report['input_sha256'] != input_hash(source):
        raise ValueError('Input reconciliation failed')
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        np.savez_compressed(stream, **data, split=split, pilot=pilot)
        tmp = Path(stream.name)
    tmp.replace(output)
    report['sha256'] = digest(output)
    with NamedTemporaryFile(mode='w', dir=folder, delete=False) as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        tmp = Path(stream.name)
    tmp.replace(report_path)
    print(split, report['matched'], '/', report['sides'], 'matched sides', flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['validation', 'test', 'stress'])
    parser.add_argument('folder', type=Path)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--release', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    execute(**vars(args))
