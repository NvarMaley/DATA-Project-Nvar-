"""G1 conditional simulation. Use --select FITS_DIR --out params.json first.

Then --params params.json --first 0 --stop 120 --workers N --out DIR.
Finally --params params.json --merge DIR --out SEPARATE_EVIDENCE_DIR.
No development artifact is rewritten. OpenAI Codex assisted.
"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import numpy as np

from spxv2.stage import ROOT, digest
from spxv2.heston_cases import BASE
from spxv2.heston_scalar import ScalarCompiler
from spxv2.mlp_fit import reload_trial

MANIFEST = ROOT/'evidence/G1/release.json'
MODEL = ROOT/'evidence/mlp/14.npz'
PLAN = ROOT/'config/evaluation.json'
RULE = json.loads(PLAN.read_text())['confirmation']
SCRIPTS = ROOT/'scripts'
ENGINES = ('scalar', 'guarded')


def gate():
    """Workers receive the public release record, without any held-out panels."""
    record = json.loads(MANIFEST.read_text())
    if record['stage'] != 'G1' or record['approved'] is not True:
        raise PermissionError('G1 release required')
    required = [PLAN, MODEL, ROOT/'config/acceptance.json']
    required += [SCRIPTS/(m+'.py') for m in ('confirm','risk17','paths16','hedge16')]
    required += [ROOT/'src/spxv2'/name for name in (
        'stage.py','hedge_ledger.py','heston_cases.py','heston_batch.py','heston_scalar.py',
        'heston_callback.cpp','mlp_fit.py','mlp_design.py')]
    for path in required:
        if record['files'][path.relative_to(ROOT).as_posix()] != digest(path):
            raise PermissionError('Changed confirmation dependency '+path.name)
    return digest(MANIFEST)


def first_eligible(schedule, read, start):
    """Stop at the first joint success. Never skip an unfinished scheduled date."""
    history = []
    for day in sorted(d for d in schedule if d >= start):
        records, hashes = read(day)
        if set(records) != set(ENGINES) or set(hashes) != set(ENGINES):
            raise ValueError('Missing comparison engine on '+day)
        statuses = {m:records[m]['status'] for m in ENGINES}
        history.append(dict(date=day, statuses=statuses, sha256=hashes))
        if all(statuses[m] == 'converged' for m in ENGINES):
            return dict(date=day, params=records['guarded']['params'], history=history)
    return dict(date=None, params=None, history=history)


def select(folder, out):
    from release14 import verify
    from score23 import inventory, quotes
    freeze = gate()
    verify()
    release = ROOT/'runs/bundle23/release.json'
    if json.loads(release.read_text())['freeze_sha256'] != freeze:
        raise PermissionError('Wrong market release')
    args = SimpleNamespace(release=release, sha256=digest(release), fits=folder,
                           panels=ROOT/'runs/panels23')
    schedule = inventory(args)
    def read(day):
        _, _, records, hashes = quotes(args, schedule[day])
        return records, hashes
    result = first_eligible(schedule, read, '2023-02-01')
    result.update(freeze_sha256=freeze, release_sha256=args.sha256, rule=RULE)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open('x') as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True, indent=2)
    print('Chosen date', result['date'], 'verified dates', len(result['history']), digest(out))


def read_params(path):
    freeze = gate()
    data = json.loads(path.read_text())
    if data['freeze_sha256'] != freeze or data['rule'] != RULE:
        raise PermissionError('Different confirmation release')
    history = data['history']
    joint = [r['date'] for r in history if all(r['statuses'][m]=='converged' for m in ENGINES)]
    if (not history or history[0]['date'] != '2023-02-01' or
            [r['date'] for r in history] != sorted({r['date'] for r in history}) or
            joint != [data['date']] or data['date'] != history[-1]['date']):
        raise ValueError('No verified first joint convergence')
    params = np.asarray(data['params'], dtype=float)
    settings = json.loads((ROOT/'config/acceptance.json').read_text())
    low, high = np.array([settings['bounds'][k] for k in settings['parameter_order']]).T
    if params.shape != (5,) or not np.all((low-1e-12 <= params) & (params <= high+1e-12)):
        raise ValueError('Invalid parameter vector')
    return params


def isolated(name, seeds):
    """Instantiate frozen kernels in private namespaces, changing only specified seed constants.

    The original risk and ledger modules contain literal development seeds. Restrict
    the substitution to integer constants and fail on any change of occurrence count.
    """
    path = SCRIPTS/(name+'.py')
    tree = ast.parse(path.read_text(), filename=str(path))
    seen = {k:0 for k in seeds}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in seeds:
            seen[node.value] += 1
            node.value = seeds[node.value]
    if any(count != (3 if k==271005 else 1) for k, count in seen.items()):
        raise RuntimeError('Unexpected seed locations in '+name)
    module = ModuleType('confirmation_'+name)
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    return module


def kernels(params, rule):
    paths = isolated('paths16', {})
    risk = isolated('risk17', {271008:rule['outer'], 271009:rule['inner']})
    for module in (paths, risk):
        if (module.SPOT, module.RATE, module.CARRY, module.WIDTH) != (
                rule['spot'],rule['rate'],rule['carry'],250):
            raise ValueError('Contract or block size changed')
        module.parameters = lambda: params.copy()
    paths.SEEDS = rule['hedging_seeds']
    @lru_cache(maxsize=1)
    def resources():
        return ScalarCompiler(), reload_trial(MODEL), params.copy()
    paths.resources = resources
    return paths, risk


def destinations(folder, job):
    return (folder/'16'/f'{job:03}.npz', folder/'17'/f'{job:03}.npz',
            folder/'receipts'/f'{job:03}.json')


def worker(path, expected, folder, job):
    params = read_params(path)
    if digest(path) != expected:
        raise ValueError('Parameters changed')
    h, r = kernels(params, RULE)
    BASE.mkdir(parents=True, exist_ok=True)
    hedge, risk, receipt = destinations(folder, job)
    with TemporaryDirectory(dir=folder) as tmp:
        h.ROOT = Path(tmp)
        r.DEST = Path(tmp)/'risk'
        hedges = h.ROOT/'runs/development16'
        hedges.mkdir(parents=True)
        r.DEST.mkdir()
        _, rejected = h.run(job)
        _, missing = r.run(job)
        record = dict(job=job, params_sha256=expected, hedge_rejected=rejected, risk_missing=missing)
        for name, src, dst in [('hedge',hedges/hedge.name,hedge),('risk',r.DEST/risk.name,risk)]:
            record[name] = digest(src)
            os.link(src, dst)
        proof = Path(tmp)/'receipt.json'
        proof.write_text(json.dumps(record, sort_keys=True))
        os.link(proof, receipt)
    return job, rejected, missing


def dispatch(path, folder, first, stop, workers):
    if not 0 <= first < stop <= 120 or workers < 1:
        raise ValueError('Invalid allocation')
    read_params(path)
    expected = digest(path)
    for dst in destinations(folder, first):
        dst.parent.mkdir(parents=True, exist_ok=True)
    for j in range(first, stop):
        if any(p.exists() or p.is_symlink() for p in destinations(folder, j)):
            raise FileExistsError('Existing confirmation block '+str(j))
    with ProcessPoolExecutor(min(workers, stop-first)) as pool:
        jobs = [pool.submit(worker, path, expected, folder, j) for j in range(first, stop)]
        for job in as_completed(jobs):
            print(*job.result(), flush=True)


def merge(path, folder, out):
    from release14 import verify
    verify()
    params = read_params(path)
    key = digest(path)
    for j in range(120):
        hedge, risk, receipt = destinations(folder, j)
        row = json.loads(receipt.read_text())
        if (row['job'],row['params_sha256'],row['hedge'],row['risk']) != (
                j,key,digest(hedge),digest(risk)):
            raise ValueError('Changed block '+str(j))
    out.mkdir(parents=True, exist_ok=True)
    names = ('hedge16.npz','risk17.npz')
    if any((out/name).exists() for name in names):
        raise FileExistsError('Use a fresh confirmation evidence directory')
    first = RULE['hedging_seeds'][0]
    if RULE['hedging_seeds'] != list(range(first, first+3)):
        raise ValueError('Nonconsecutive hedge seeds')
    ledger = isolated('ledger16', {271005:first, 271008:first+3})
    risk = isolated('merge17', {})
    risk.outer = kernels(params, RULE)[1].outer
    risk.DEST = folder/'17'
    with TemporaryDirectory(dir=out) as tmp:
        ledger.ROOT = risk.ROOT = Path(tmp)
        ledger.parameters = risk.parameters = lambda: params.copy()
        (ledger.ROOT/'runs').mkdir()
        (ledger.ROOT/'runs/development16').symlink_to((folder/'16').resolve(), target_is_directory=True)
        evidence = ledger.ROOT/'evidence'
        evidence.mkdir()
        ledger.build()
        risk.build()
        for name in names:
            os.link(evidence/name, out/name)
            print(name, digest(out/name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--select', type=Path)
    parser.add_argument('--params', type=Path)
    parser.add_argument('--merge', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--stop', type=int, default=120)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.select and not args.params and not args.merge:
        select(args.select, args.out)
    elif args.params and args.merge and not args.select:
        merge(args.params, args.merge, args.out)
    elif args.params and not args.select:
        dispatch(args.params, args.out, args.first, args.stop, args.workers)
    else:
        parser.error('Choose --select, --params or --params with --merge')
