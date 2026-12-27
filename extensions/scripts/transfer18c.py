"""18c · Frozen policy transfer on the 17b paths. OpenAI Codex assisted.

No optimisation or option calibration. Each file preserves the original
stream/path order, the two covariance bumps and all unavailable observations.
The deployment inputs are the compact 17b results and the sealed policies.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

import policies18 as p
from spxv2.mlp_fit import reload_trial

ROOT = p.ROOT
OUT = ROOT/'extensions/evidence/18c'
MODELS = OUT/'weights/final.npz'
OLD = ROOT/'extensions/evidence/18/final.npz'
BASE = ROOT/'extensions/evidence/17b'
MLP = ROOT/'evidence/mlp/14.npz'
GATE = '7d06af086a01bd5358b453fed99ccbe8381d7a84b1fd159f57620364462e1dcf'
RELEASE = '91abaaef03a8ea5761a07b3d437d9a46f4970808c41f6471d0b9d706cdf40b72'
ARCHIVE = 'd1acca93e1962ace2dd60d347e35436d11e2f4712cf1c419bc7a442565bb2d21'
POLICY_CODE = '6f49394da1839e55191d44e5a864fc11c16a02b3df6664fd2937a126f2ff6044'
# Validation-selected widths and first original job of each selected triple.
ARMS = ('lstm_es', 'lstm_mse', 'ff_es', 'rl_es', 'rl_mse')
WIDTH = (64, 32, 131, 64, 32)
FIRST = (3, 6, 15, 21, 24)
BASELINES = ('scalar', 'guarded', 'mlp', 'projection1', 'projection2', 'half', 'unhedged')
METHODS = BASELINES + tuple(name for name in ARMS for _ in range(10))
SEEDS = (-1,)*7 + tuple(range(10))*5
N = 30000
TOL = 1e-6


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def filename(index):
    require(type(index) is int and 0 <= index < 30, 'Invalid 17b date index')
    return f'date_{index:02d}.npz'


def source(index):
    """Relative paths and hashes for a worker. The model archive is pinned separately."""
    files = ['python.sh', 'config/acceptance.json', 'evidence/mlp/14.npz',
             'extensions/scripts/transfer18c.py', 'extensions/scripts/policies18.py',
             'extensions/evidence/18/final.npz', 'extensions/evidence/17b/gate.json',
             'extensions/evidence/17b/result/complete.json', 'extensions/evidence/17b/result/blocks.csv',
             'extensions/evidence/17b/result/'+filename(index)]
    files += ['src/spxv2/'+name+'.py' for name in ('__init__','stage','hedge_ledger','mlp_fit','mlp_design')]
    return {f:p.digest(ROOT/f) for f in files}


def reference(index):
    """Authenticate compact inputs, reconcile the 120 blocks and retain coverage masks."""
    name = filename(index)
    proof = source(index)
    require(proof['extensions/evidence/17b/gate.json'] == GATE
            and proof['extensions/evidence/17b/result/complete.json'] == RELEASE
            and proof['extensions/scripts/policies18.py'] == POLICY_CODE
            and proof['extensions/evidence/18/final.npz'] == ARCHIVE, 'Historical release mismatch')
    gate = json.loads((BASE/'gate.json').read_text())
    result = BASE/'result'
    receipt = json.loads((result/'complete.json').read_text())
    require(receipt['gate'] == GATE and len(gate['dates']) == 30, 'Calendar mismatch')
    for rel, sha in gate['source'].items():
        if rel in proof:
            require(proof[rel] == sha, '17b source mismatch: '+rel)
    for f in ('blocks.csv', name):
        require(receipt['files'][f] == proof['extensions/evidence/17b/result/'+f], '17b release changed')
    entry = gate['dates'][index]
    require(entry['seeds'] == [571100 + 3*index + j for j in range(3)], 'Simulation seed mismatch')
    with np.load(result/name, allow_pickle=False) as z:
        loss, fees = z['loss'], z['fees']
    require(loss.shape == fees.shape == (5,N) and np.isfinite(loss[2]).all()
            and np.array_equal(np.isnan(loss), np.isnan(fees))
            and not np.isinf(loss).any() and not np.isinf(fees).any()
            and (fees[np.isfinite(fees)] >= 0).all(), 'Invalid historical losses')
    with (result/'blocks.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['date'] == entry['date']]
    require(len(rows) == 120, 'Missing blocks')
    premium = float(rows[0]['premium'])
    require(np.isfinite(premium) and premium > 0, 'Invalid initial premium')
    for j, row in enumerate(rows):
        require(int(row['job']) == 120*index+j and row['status'] == 'ok'
                and int(row['group']) == entry['group'] and int(row['stream']) == j//40
                and int(row['seed']) == entry['seeds'][j//40] and int(row['decisions']) == 7500
                and float(row['premium']) == premium and 0 <= float(row['cash_error']) <= TOL,
                'Block identity or cash mismatch')
        for k, method in enumerate(BASELINES[:5]):
            count = np.isfinite(loss[k, j*250:(j+1)*250]).sum()
            require(count == int(row[method+'_available']), 'Historical coverage mismatch')
    return dict(entry, index=index, premium=premium, source=proof), loss, fees, rows


def read_models(path, sha):
    """Check dimensions, common training scaler and exact retention of the 15 earlier fits."""
    require(p.digest(path) == sha and p.digest(OLD) == ARCHIVE, 'Weight fingerprint mismatch')
    models = []
    expected = set()
    with np.load(path, allow_pickle=False) as z, np.load(OLD, allow_pickle=False) as old:
        for name, width, start in zip(ARMS, WIDTH, FIRST, strict=True):
            shapes = {'scale': (2,4), 'head.weight': (1,width), 'head.bias': (1,)}
            if name == 'ff_es':
                shapes.update({'first.weight': (width,7), 'first.bias': (width,),
                               'second.weight': (width,width), 'second.bias': (width,)})
            else:
                shapes.update({'cell.weight_ih': (4*width,7), 'cell.weight_hh': (4*width,width),
                               'cell.bias_ih': (4*width,), 'cell.bias_hh': (4*width,)})
            for seed in range(10):
                network = {}
                for field, shape in shapes.items():
                    key = f'{name}_{seed}_{field}'
                    expected.add(key)
                    value = z[key]
                    require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
                            'Invalid weights: '+key)
                    if seed < 3:
                        require(np.array_equal(value, old[f'{start+seed}_{field}']), 'Original policy changed')
                    network[field] = value
                scale = network.pop('scale')
                require((scale[1] > 0).all(), 'Invalid scale')
                if models:
                    np.testing.assert_allclose(scale, models[0][0], rtol=1e-12, atol=1e-12)
                models.append((scale, network))
        require(set(z.files) == expected and len(z.files) == len(expected), 'Weight inventory')
    require(p.digest(path) == sha, 'Models changed during read')
    return models


def dollars(account):
    """One bp net losses and financed fees, both at maturity in USD per contract."""
    funding = np.exp(p.R*np.arange(30,-1,-1)/365)
    fees = account['fees'] @ funding * 100
    loss = account['loss']
    require(np.isfinite(loss).all() and np.isfinite(fees).all() and (fees >= 0).all()
            and np.max(np.abs(account['discrepancy'])) <= TOL, 'Invalid account')
    return loss, fees


def check_paths(spots, raw, entry, rows, baseline, model):
    """Verify every block's projected-zero count and reprice the first path per block."""
    count = len(rows)
    require(spots.shape == raw.shape == (250*count,31) and (spots > 0).all()
            and np.isfinite(spots).all() and np.isfinite(raw).all(), 'Invalid simulation')
    np.testing.assert_array_equal((raw[:,:30] <= 0).reshape(count,-1).sum(1), [int(r['zero']) for r in rows])
    s, v = spots[::250], raw[::250]
    inputs = np.column_stack((s[:,:30].ravel(), np.full(count*30,p.K),
                np.tile(np.arange(30,0,-1)/365,count), np.full(count*30,p.R), np.full(count*30,p.Q),
                np.maximum(v[:,:30].ravel(),0.), np.tile(entry['params'][1:],(count*30,1))))
    positions = model(inputs,'C')[1].reshape(count,30)
    check = p.ledger(s, positions, entry['premium'], p.K, p.R, p.Q, fee_bps=1.)
    checks = np.stack(dollars(check))
    discrepancy = float(np.max(np.abs(checks-baseline[:,::250])))
    require(discrepancy <= TOL, 'Archived MLP path mismatch')
    return discrepancy


def simulate(entry, rows, baseline):
    paths = []
    error = 0.
    model = reload_trial(MLP)
    for j, seed in enumerate(entry['seeds']):
        steps, spots, raw = next(p.coupled_paths(p.K,entry['params'],p.R,p.Q,seed,count=10000))
        require(steps == 30, 'Wrong grid')
        err = check_paths(spots,raw,entry,rows[40*j:40*(j+1)],baseline[:,10000*j:10000*(j+1)],model)
        error = max(err,error)
        paths.append(spots)
    return np.vstack(paths), error


def evaluate(spots, premium, models, batch=2000):
    """Two static controls then one deterministic deployment per fitted policy.

    replay() independently checks forward trading cash against the stage 16 ledger.
    The ledger also verifies the terminal value obtained by financing each flow.
    """
    n = len(spots)
    loss, fees = np.empty((2,2+len(models),n))
    for start in range(0,n,batch):
        cut = slice(start, min(n,start+batch))
        s = spots[cut]
        for j, holding in enumerate((.5,0.)):
            account = p.ledger(s,np.full((len(s),30),holding),premium,p.K,p.R,p.Q,fee_bps=1.)
            loss[j,cut], fees[j,cut] = dollars(account)
        for j, (scale, weights) in enumerate(models, start=2):
            raw, pos, account = p.replay(s,premium,scale,weights,fee=1.,delay=False)
            require(np.isfinite(raw).all() and (np.abs(pos) <= 1).all(), 'Policy action failure')
            loss[j,cut], fees[j,cut] = dollars(account)
    return loss, fees


def ids():
    return dict(method=np.asarray(METHODS), seed=np.asarray(SEEDS),
                stream=np.repeat(np.arange(3),10000), path=np.tile(np.arange(10000),3))


def signature(arrays):
    """Digest output arrays independently of ZIP metadata."""
    hasher = hashlib.sha256()
    for name, a in sorted(arrays.items()):
        for x in (name, a.dtype.str, str(a.shape)):
            hasher.update(x.encode()+b'\0')
        hasher.update(a.tobytes())
    return hasher.hexdigest()


def verify(path, index, sha):
    """Validate a completed local or downloaded file against the dated evidence."""
    entry, loss, fees, _ = reference(index)
    with np.load(path,allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        arrays = {k:z[k] for k in z.files if k != 'meta'}
    require(all(meta[k] == v for k,v in entry.items()) and meta['models_sha256'] == sha
            and meta['stage'] == '18c' and meta['fee_bp'] == 1 and meta['days'] == 30
            and 0 <= meta['mlp_max_error'] <= TOL and meta['checked_paths'] == 120
            and np.isfinite(meta['seconds']) and meta['seconds'] > 0, 'Wrong transfer metadata')
    keys = ids()
    require(set(arrays) == {*keys, 'loss', 'fees', 'valid'}
            and meta['output_sha256'] == signature(arrays), 'Output fingerprint')
    for k,v in keys.items():
        np.testing.assert_array_equal(arrays[k], v)
    for key, old in [('loss',loss), ('fees',fees)]:
        a = arrays[key]
        require(a.dtype == np.float64 and a.shape == (57,N) and np.isfinite(a[5:]).all(), 'Invalid '+key)
        np.testing.assert_array_equal(a[:5], old)
    valid = arrays['valid']
    require(valid.dtype == np.bool_ and np.array_equal(valid,np.isfinite(arrays['loss']))
            and np.array_equal(valid,np.isfinite(arrays['fees']))
            and (arrays['fees'][valid] >= 0).all() and (arrays['fees'][6] == 0).all(), 'Invalid coverage')
    return meta


def publish(path, arrays, meta, check):
    """Check the complete temporary archive, then link it once without replacing results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp)/path.name
        with partial.open('xb') as f:
            np.savez_compressed(f,**arrays,meta=json.dumps(meta,sort_keys=True,allow_nan=False))
            f.flush()
            os.fsync(f.fileno())
        check(partial)
        os.link(partial,path)


def run(index, models, sha, out=OUT):
    start = perf_counter()
    dest = Path(out)/filename(index)
    if dest.exists():
        raise FileExistsError(dest)
    entry, loss, fees, rows = reference(index)
    networks = read_models(models,sha)
    spots, err = simulate(entry,rows,np.stack([loss[2],fees[2]]))
    values, costs = evaluate(spots,entry['premium'],networks)
    result = dict(**ids(),loss=np.vstack([loss,values]),fees=np.vstack([fees,costs]))
    result['valid'] = np.isfinite(result['loss'])
    meta = dict(**entry,stage='18c',fee_bp=1,days=30,models_sha256=sha,
                mlp_max_error=err,checked_paths=120,seconds=perf_counter()-start,
                output_sha256=signature(result))
    publish(dest,result,meta,lambda path:verify(path,index,sha))
    return meta


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--index', type=int, required=True)
    cli.add_argument('--models',type=Path,default=MODELS)
    cli.add_argument('--sha',required=True,help='SHA-256 of the frozen 50-policy archive')
    cli.add_argument('--out',type=Path,default=OUT)
    cli.add_argument('--verify',action='store_true')
    args = cli.parse_args()
    if args.verify:
        require(p.digest(args.models) == args.sha,'Wrong model digest')
        report = verify(args.out/filename(args.index),args.index,args.sha)
    else:
        report = run(args.index,args.models,args.sha,args.out)
    print(json.dumps(report,sort_keys=True,allow_nan=False))

