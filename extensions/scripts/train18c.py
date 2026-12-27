"""18c. Extra training seeds at the previously selected widths. OpenAI Codex assisted.

Use PYTHONPATH=src and single-thread BLAS. Run train --job J --out DIR for each
J in 0..34, then merge --out DIR once. No transfer data enter these operations.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import FunctionType

import numpy as np
import policies18 as p

ROOT = p.ROOT
OLD = ROOT / 'extensions/evidence/18'
SELECTION = OLD / 'selection/selection.json'
TRAINING = OLD / 'selection/training.json'
ARCHIVE = OLD / 'final.npz'
PINS = {
    SELECTION: 'b3548fec1631479b208adc91b4a506cc83c3f9074ca1613b68b75c39e215d797',
    TRAINING: '35150952a66685b0836093f3f9aff39f5c554620661ea533358dba702321b37a',
    ARCHIVE: 'd1acca93e1962ace2dd60d347e35436d11e2f4712cf1c419bc7a442565bb2d21',
}
WIDTHS = (64, 32, 64, 64, 32)  # nominal widths, ff 64 maps to 131 hidden units
JOBS = tuple((a,b,w,k) for (a,b),w in zip(p.ARMS, WIDTHS, strict=True) for k in range(10))
NEW = tuple(j for j in JOBS if j[-1] >= 3)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source():
    paths = [Path(__file__).resolve(), Path(p.__file__).resolve(), SELECTION,
             ROOT/'src/spxv2/__init__.py', ROOT/'src/spxv2/hedge_ledger.py',
             ROOT/'evidence/risk17.npz', ROOT/'evidence/hedge16.npz']
    return {str(path.relative_to(ROOT)): p.digest(path) for path in paths}


def plan():
    require(p.digest(SELECTION) == PINS[SELECTION], 'Changed original selection')
    freeze = json.loads(SELECTION.read_text())
    hashes = source()
    require({Path(k).name:v for k,v in hashes.items() if Path(k).name in freeze['inputs']}
            == freeze['inputs'], 'Development source mismatch')
    selected = {a+'_'+b:[p.JOBS.index((a,b,w,k)) for k in range(3)]
                for (a,b),w in zip(p.ARMS,WIDTHS,strict=True)}
    require(selected == freeze['chosen'] and len(set(JOBS)) == 50 and len(NEW) == 35,
            'Width or roster drift')
    # A seed is deliberately paired across policies. Distinct seeds within an arm
    # must never collide, including the uint32 seed consumed by torch.manual_seed.
    keys = [(0,i) for i in range(10)] + [(1,0)] + [(2,s) for s in range(10)]
    keys += [(3,s,i) for s in range(10) for i in range(400)]
    streams = {p.stream(*key).generate_state(4).tobytes() for key in keys}
    initial = [int(p.stream(2,s).generate_state(1)[0]) for s in range(10)]
    require(len(streams) == len(keys) and len(set(initial)) == 10, 'Seed collision')
    return dict(source=hashes, chosen=selected, torch_seeds=initial)


def fields(arm):
    kind,_,width,_ = arm
    if kind == 'ff':
        h = {32:67,64:131}[width]
        dims = {'first.weight':(h,7),'first.bias':(h,), 'second.weight':(h,h),'second.bias':(h,)}
    else:
        h = width
        dims = {'cell.weight_ih':(4*h,7),'cell.weight_hh':(4*h,h),
                'cell.bias_ih':(4*h,), 'cell.bias_hh':(4*h,)}
    return {**dims,'head.weight':(1,h),'head.bias':(1,), 'scale':(2,4)}


def network(data, arm, prefix, scale=None):
    weights = {}
    for name,shape in fields(arm).items():
        value = scale if name == 'scale' and scale is not None else data[prefix+name]
        require(value.shape == shape and value.dtype == np.float64 and np.isfinite(value).all(),
                'Invalid network field '+name)
        weights[name] = value
    require((weights['scale'][1] > 0).all(), 'Invalid normalisation')
    return weights


def check_meta(meta, arm, job, fresh):
    require(tuple(meta['arm']) == arm and meta['job'] == job and
            meta['inputs'] == json.loads(SELECTION.read_text())['inputs'], 'Wrong job identity')
    count = sum(int(np.prod(shape)) for k,shape in fields(arm).items() if k != 'scale')
    require(meta['parameters'] == count, 'Wrong parameter count')
    checkpoints = meta['checkpoints']
    require([r['paths'] for r in checkpoints] == list(p.CHECKS), 'Missing checkpoint')
    for row in checkpoints:
        require(np.isfinite([row[k] for k in ('seconds','threshold','es95','es99','mean_loss',
                                                'turnover','saturate')]).all() and
                row['seconds'] > 0 and 0 <= row['saturate'] <= 1, 'Invalid validation')
    if fresh:
        updates = np.asarray(meta['updates'])
        require(updates.shape == (400,4) and np.isfinite(updates).all() and
                (updates[:,2] >= 0).all(), 'Invalid updates')
        np.testing.assert_array_equal(updates[:,0], np.arange(1,401))
        np.testing.assert_allclose(updates[[0,40,120],3],
                                   [1.,checkpoints[0]['threshold'],checkpoints[1]['threshold']])
        require(meta['episodes_checked'] == (100000 if arm[0]=='rl' else 0), 'Reward checks missing')


def validation(weights, valid, premium, record):
    net = weights.copy()
    _,actions,account = p.replay(valid,premium,net.pop('scale'),net)
    loss = account['loss']
    turnover = account['turnover'].sum(1)*100
    values = [loss.mean(), p.tail(loss,.95)['es'], p.tail(loss,.99)['es'],
              turnover.mean(), (abs(actions)>.99).mean()]
    expected = [record[k] for k in ('mean_loss','es95','es99','turnover','saturate')]
    np.testing.assert_allclose(values,expected,rtol=1e-10,atol=1e-6)
    return loss,turnover


def fingerprint(arrays):
    """Bind each numeric checkpoint and the scaler to the worker receipt."""
    return {key:hashlib.sha256(value.tobytes()).hexdigest()
            for key,value in arrays.items() if key != 'meta'}


def compact(raw, job, stamp):
    """Verify the full transient episode log before retaining compact checkpoints."""
    arm = NEW[job]
    params,premium,_ = p.inputs()
    valid = p.block(params,1,0)
    with np.load(raw,allow_pickle=False) as data:
        meta = json.loads(data['meta'].item())
        meta.update(source=stamp,seconds=meta['checkpoints'][-1]['seconds'],
                    episodes_checked=0, raw_sha256=p.digest(raw))
        scale = data['scale']
        np.testing.assert_allclose(scale,p.scaler(p.block(params,0,0)),atol=1e-12,rtol=1e-12)
        if arm[0]=='rl':
            for step,(_,cost,_,threshold) in enumerate(meta['updates']):
                if step%40 == 0:
                    batch = p.block(params,0,step//40)
                spot = batch.reshape(40,250,31)[step%40]
                draw,reward = data[f'u{step}'],data[f'reward{step}']
                require(draw.shape==(250,30) and reward.shape==(250,) and
                        np.isfinite(draw).all() and np.isfinite(reward).all(), 'Bad RL batch')
                loss = p.ledger(spot,np.tanh(draw),premium,p.K,p.R,p.Q)['loss']/10000
                expected = threshold+20*np.maximum(loss-threshold,0) if arm[1]=='es' else loss**2
                np.testing.assert_allclose(-reward,expected,rtol=1e-9,atol=1e-9)
                np.testing.assert_allclose(-reward.mean(),cost,rtol=1e-11,atol=1e-12)
                meta['episodes_checked'] += len(draw)
        check_meta(meta,arm,job,True)
        result = {'scale':scale}
        for row in meta['checkpoints']:
            n = row['paths']
            weights = network(data,arm,f'{n}_',scale)
            loss,turnover = validation(weights,valid,premium,row)
            np.testing.assert_allclose(loss,data[f'loss{n}'],rtol=0,atol=1e-6)
            np.testing.assert_allclose(turnover,data[f'turnover{n}'],rtol=0,atol=1e-5)
            result.update({f'{n}_{k}':v for k,v in weights.items() if k!='scale'})
        meta['arrays'] = fingerprint(result)
        result['meta'] = json.dumps(meta,allow_nan=False)
        return result


def train(job,out):
    require(job in range(len(NEW)), 'Invalid job')
    stamp = plan()['source']
    dest = Path(out)/'jobs'/f'{job:02d}.npz'
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    # Reuse the exact function with a process-local roster, leaving p.JOBS untouched.
    worker = FunctionType(p.train.__code__,dict(vars(p),JOBS=NEW))
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        worker(job,Path(tmp))
        result = compact(Path(tmp)/dest.name,job,stamp)
        require(source()==stamp,'Source changed during training')
        p.save(dest,result)


def inspect_job(data,job,stamp):
    require(job in range(len(NEW)), 'Invalid job')
    arm = NEW[job]
    meta = json.loads(data['meta'].item())
    check_meta(meta,arm,job,True)
    require(meta['source']==stamp and meta['seconds']==meta['checkpoints'][-1]['seconds'],
            'Worker source or timing mismatch')
    keys = {'meta','scale'} | {f'{n}_{k}' for n in p.CHECKS for k in fields(arm) if k!='scale'}
    require(set(data.files)==keys and len(data.files)==len(keys), 'Invalid checkpoint keys')
    require(meta['arrays']==fingerprint(data), 'Changed checkpoint bytes')
    for n in p.CHECKS:
        weights = network(data,arm,f'{n}_',data['scale'])
    return meta,weights


def verify(path,job):
    with np.load(path,allow_pickle=False) as data:
        return inspect_job(data,job,source())[0]


def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def read_weights(directory):
    directory = Path(directory)
    receipt = json.loads((directory/'receipt.json').read_text())
    require(receipt['plan']==plan() and receipt['parents']=={str(k.relative_to(ROOT)):v
            for k,v in PINS.items()},'Release mismatch')
    for name in ('final.npz','training.json','validation.csv'):
        require(receipt['files'][name]==p.digest(directory/name),'Changed '+name)
    result = {}
    with np.load(directory/'final.npz',allow_pickle=False) as data:
        for arm in JOBS:
            a,b,_,s = arm
            method = a+'_'+b
            result[method,s] = network(data,arm,f'{method}_{s}_')
        require(len(data.files)==sum(map(len,result.values())),'Unexpected weights')
    return result


def merge(out):
    out = Path(out)
    dest = out/'weights'
    if dest.exists():
        raise FileExistsError(dest)
    stamp = plan()
    require(all(p.digest(path)==value for path,value in PINS.items()),'Historical data changed')
    paths = {f'{i:02d}.npz':out/'jobs'/f'{i:02d}.npz' for i in range(len(NEW))}
    require({q.name for q in (out/'jobs').glob('*.npz')}==set(paths),'Unexpected job inventory')
    old = json.loads(TRAINING.read_text())
    params,premium,_ = p.inputs()
    scale = p.scaler(p.block(params,0,0))
    valid = p.block(params,1,0)
    ledger,history,arrays,hashes = [],[],{},{}
    with np.load(ARCHIVE,allow_pickle=False) as archive:
        for arm in JOBS:
            a,b,w,k = arm
            method = a+'_'+b
            if k<3:
                job = p.JOBS.index(arm)
                meta = old[job]
                check_meta(meta,arm,job,False)
                weights = network(archive,arm,f'{job}_')
            else:
                job = NEW.index(arm)
                name = f'{job:02d}.npz'
                hashes[name] = p.digest(paths[name])
                with np.load(paths[name],allow_pickle=False) as data:
                    meta,weights = inspect_job(data,job,stamp['source'])
            np.testing.assert_allclose(weights['scale'],scale,rtol=1e-12,atol=1e-12)
            validation(weights,valid,premium,meta['checkpoints'][-1])
            history.append(dict(method=method,seed=k,origin='18' if k<3 else '18c',**meta))
            ledger.extend(dict(method=method,seed=k,width=w,hidden_width=weights['head.weight'].shape[1],origin='18' if k<3 else '18c',
                               job=job,parameters=meta['parameters'],**r) for r in meta['checkpoints'])
            arrays.update({f'{method}_{k}_{key}':v for key,v in weights.items()})
    require(len(ledger)==150 and hashes=={k:p.digest(v) for k,v in paths.items()},'Job set drift')
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)/'weights'
        stage.mkdir()
        p.save(stage/'final.npz',arrays)
        write(stage/'training.json',history)
        with (stage/'validation.csv').open('x',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(ledger[0]))
            writer.writeheader()
            writer.writerows(ledger)
        write(stage/'receipt.json',dict(plan=stamp,jobs=hashes,
              parents={str(k.relative_to(ROOT)):v for k,v in PINS.items()},
              files={k:p.digest(stage/k) for k in ('final.npz','training.json','validation.csv')}))
        read_weights(stage)
        os.rename(stage,dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['train','merge'])
    parser.add_argument('--job',type=int)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    if args.mode=='train':
        train(args.job,args.out)
    elif args.job is None:
        merge(args.out)
    else:
        parser.error('merge takes no job argument')
