"""Paired, single-host inference rehearsal on synthetic validation inputs.

The clock starts with a common float64 economic matrix and side vector.
It includes method-specific conversion, network scaling, model evaluation,
fallback and numeric output assembly. Both numerical solvers produce a delta
internally with every price. The price-only MLP omits tangent propagation.
Generation, setup, training, full calibration and risk are separate workloads.
OpenAI Codex assisted with implementation.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns, process_time_ns

import numpy as np
import scipy
from scipy.special import expit

from spxv2.heston_batch import guarded
from spxv2.heston_cases import BASE, Option
from spxv2.heston_scalar import ScalarCompiler, adaptive
from spxv2.market15 import SHA, model
from spxv2.mlp_design import anchor
from spxv2.synthetic_design import CFG, SEEDS, design, input_hash

BENCH = CFG['benchmark']
SIZES = sorted([BENCH['primary_batch_size'], *BENCH['secondary_batch_sizes']])
METHODS = ('scalar', 'guarded', 'mlp')
TASKS = ('price', 'price_delta')
GEOMETRIES = ('heterogeneous', 'homogeneous')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')


def workload():
    """Choose one side per sampled validation pair without filtering on success."""
    validation = design()['validation']
    rng = np.random.default_rng([SEEDS['synthetic'], 14])
    ids = rng.permutation(len(validation['X']))[:max(SIZES)]
    x = validation['X'][ids].copy()
    side = np.where(np.arange(len(x)) % 2, -1., 1.)
    common = x.copy()
    common[:, 2:] = x[0, 2:]
    return input_hash(validation), {'heterogeneous': x, 'homogeneous': common}, side


def order(rep):
    """Cycle through all six permutations with each method once per position per triplet."""
    base = METHODS if rep % 6 < 3 else METHODS[::-1]
    i = rep % 3
    return base[i:] + base[:i]


def only_price(x, side, network):
    _, scaler, layers = network
    a = scaler.transform(x, side)
    for w, b in layers[:-1]:
        a = a@w+b
        a *= expit(a)
    w, b = layers[-1]
    return x[:, 0]*(a@w+b)[:, 0]+anchor(x, side)[0]


def evaluate(method, task, x, side, compiler, network):
    """Return a dense output, failed count and adaptive fallback count."""
    joint = task == 'price_delta'
    if method == 'mlp':
        result = (np.column_stack(network[0](x, side)) if joint
                  else only_price(x, side, network)[:, None])
        return result, int((~np.isfinite(result).all(axis=1)).sum()), 0
    batch = [Option(str(i), *row, 'C' if cp > 0 else 'P')
             for i, (row, cp) in enumerate(zip(x, side))]
    if method == 'guarded':
        values, events, _ = guarded(batch, compiler)
        failed = sum(not v['valid'] for v in values)
        fallbacks = len(events)
    elif method == 'scalar':
        values = [adaptive(o, compiler) for o in batch]
        failed = sum(bool(v['warnings']) for v in values)
        fallbacks = 0
    else:
        raise ValueError('Unknown method')
    result = (np.array([(v['price'], v['delta']) for v in values], dtype=float) if joint
              else np.array([v['price'] for v in values], dtype=float)[:, None])
    return result, failed, fallbacks


def measure(method, task, x, side, compiler, network):
    wall, cpu = perf_counter_ns(), process_time_ns()
    output, failures, fallbacks = evaluate(method, task, x, side, compiler, network)
    elapsed_cpu = process_time_ns()-cpu
    elapsed_wall = perf_counter_ns()-wall
    if output.shape != (len(x), 1 if task == 'price' else 2) or min(elapsed_cpu, elapsed_wall) <= 0:
        raise ArithmeticError('Missing output or clock resolution')
    return dict(method=method, cpu_ns=elapsed_cpu, wall_ns=elapsed_wall,
                failures=failures, fallbacks=fallbacks,
                nonfinite=int((~np.isfinite(output).all(axis=1)).sum()),
                output_sha256=sha256(output.astype('<f8', copy=False).tobytes()).hexdigest())


def compare(rows, repeats):
    """Bootstrap paired rotation ratios, conditional on a fixed input workload."""
    if len(rows) != len(METHODS)*repeats:
        raise ValueError('Incomplete timing block')
    entries = {(r['rotation'], r['method']):r for r in rows}
    if set(entries) != {(i, m) for i in range(repeats) for m in METHODS}:
        raise ValueError('Expected one observation per rotation and method')
    for method in METHODS:
        if len({r['output_sha256'] for r in rows if r['method'] == method}) != 1:
            raise ValueError('Predictions changed between rotations')
    cpu = np.array([[entries[i, m]['cpu_ns'] for m in METHODS] for i in range(repeats)])
    if np.any(cpu <= 0):
        raise ValueError('Invalid CPU timing')
    draws = np.random.default_rng(SEEDS['bootstrap']).integers(
        repeats, size=(CFG['bootstrap']['replicates'], repeats))
    ratios = {}
    for a, b in ((1,2), (0,2), (0,1)):
        q = cpu[:, a]/cpu[:, b]
        lo, hi = np.quantile(np.median(q[draws], axis=1), [.025, .975])
        ratios[METHODS[a]+'_over_'+METHODS[b]] = dict(
            median=float(np.median(q)), ci95=[float(lo), float(hi)])
    return dict(cpu_ratios=ratios, complete_coverage=all(
        not r['failures'] and not r['nonfinite'] for r in rows))


def save(report, path):
    if path is not None:
        tmp = path.with_suffix(path.suffix+'.pending')
        tmp.write_text(json.dumps(report, allow_nan=False, sort_keys=True))
        tmp.replace(path)


def rehearse(path, pilot=False):
    if any(os.environ.get(name, '1') != '1' for name in THREADS):
        raise RuntimeError('Use python.sh with one numerical thread')
    sizes = [1, 8] if pilot else SIZES
    warmups = 1 if pilot else BENCH['warmup_repetitions']
    repeats = 3 if pilot else BENCH['timing_repetitions']
    BASE.mkdir(parents=True, exist_ok=True)
    start = perf_counter_ns()
    fingerprint, panels, side = workload()
    setup = dict(inputs_wall_ns=perf_counter_ns()-start)
    start = perf_counter_ns()
    compiler = ScalarCompiler()
    setup['compiler_wall_ns'] = perf_counter_ns()-start
    start = perf_counter_ns()
    network = model()
    setup['model_wall_ns'] = perf_counter_ns()-start
    report = dict(phase='validation', pilot=pilot, complete=False, model_sha256=SHA,
                  validation_sha256=fingerprint, setup=setup, sizes=sizes, warmups=warmups,
                  repetitions=repeats, compiler=compiler.compiler, platform=platform.platform(),
                  machine=platform.machine(), processor=platform.processor(),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  threads={key:os.environ.get(key) for key in THREADS},
                  settings=[], blocks=[], primary=None)
    for n in sizes:
        for geometry in GEOMETRIES:
            x, cp = panels[geometry][:n], side[:n]
            key = sha256(np.column_stack((x, cp)).astype('<f8').tobytes()).hexdigest()
            for task in TASKS:
                setting = dict(size=n, geometry=geometry, task=task, input_sha256=key)
                rows = []
                for rep in range(-warmups, repeats):
                    for position, method in enumerate(order(rep)):
                        row = measure(method, task, x, cp, compiler, network)
                        if rep >= 0:
                            rows.append(dict(**setting, rotation=rep, position=position, **row))
                summary = compare(rows, repeats)
                report['settings'].append(dict(**setting, **summary))
                report['blocks'].extend(rows)
                if n == BENCH['primary_batch_size'] and geometry == 'heterogeneous' and task == 'price':
                    report['primary'] = summary
                save(report, path)
                print(n, geometry, task, len(report['blocks']), 'timed blocks', flush=True)
    expected = len(sizes)*len(TASKS)*len(GEOMETRIES)*len(METHODS)*repeats
    if len(report['blocks']) != expected or (not pilot and (expected != 960 or report['primary'] is None)):
        raise ValueError('Incomplete rehearsal')
    report['complete'] = True
    save(report, path)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rehearse(args.output, args.pilot)
