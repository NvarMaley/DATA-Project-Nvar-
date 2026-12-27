"""18c compact review or full single-host reconstruction. OpenAI Codex assisted.

./python.sh extensions/scripts/rebuild18c.py
./python.sh extensions/scripts/rebuild18c.py --full [--root runs/rebuild18c]

The default verifies published jobs, weight provenance, historical support and
all six tables from retained bootstrap draws. It needs neither Torch nor the
large, dated 18c loss ledgers. The full option needs the training environment.
It preserves the 17b ledgers and the 15 originally selected policies as inputs.
It recomputes the other 35 policies, all 30 transfers and 300,000 resamples.
Rerun the same command to resume. Existing incompatible results stop the run.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import train18c as train
import transfer18c as transfer
import inference18c as inference

from train18c import require

PUBLISHED = inference.OUT
DEFAULT_REBUILD = train.ROOT/'runs/rebuild18c'


def verify_weights(root):
    """Follow all 50 weight sets back to their selected or newly trained job."""
    folder = root/'weights'
    weights = train.read_weights(folder)
    receipt = json.loads((folder/'receipt.json').read_text())
    require(all(train.p.digest(path)==value for path,value in train.PINS.items()),
            'Changed chapter 18 input')
    jobs = root/'jobs'
    names = {f'{j:02d}.npz' for j in range(len(train.NEW))}
    require(set(receipt['jobs']) == names == {p.name for p in jobs.glob('*.npz')},
            'Expected precisely 35 retained jobs')
    original = json.loads(train.TRAINING.read_text())
    history = json.loads((folder/'training.json').read_text())
    with (folder/'validation.csv').open(newline='') as stream:
        records = list(csv.DictReader(stream))
    require(len(weights)==len(history)==50 and len(records)==150,'Incomplete training register')
    with np.load(train.ARCHIVE,allow_pickle=False) as archive:
        for index,arm in enumerate(train.JOBS):
            kind,objective,width,seed = arm
            method = kind+'_'+objective
            if seed < 3:
                origin = '18'
                job = train.p.JOBS.index(arm)
                meta = original[job]
                train.check_meta(meta,arm,job,False)
                fitted = train.network(archive,arm,f'{job}_')
            else:
                origin = '18c'
                job = train.NEW.index(arm)
                filename = jobs/f'{job:02d}.npz'
                require(train.p.digest(filename)==receipt['jobs'][filename.name],
                        'Changed training job '+filename.name)
                with np.load(filename,allow_pickle=False) as z:
                    meta,fitted = train.inspect_job(z,job,receipt['plan']['source'])
            require(history[index]==dict(method=method,seed=seed,origin=origin,**meta),
                    'Training history mismatch')
            for field,value in fitted.items():
                np.testing.assert_array_equal(value,weights[method,seed][field])
            for i,row in enumerate(meta['checkpoints']):
                expected = dict(method=method,seed=seed,width=width,
                                hidden_width=fitted['head.weight'].shape[1],
                                origin=origin,job=job,parameters=meta['parameters'],**row)
                require(records[3*index+i]=={k:str(v) for k,v in expected.items()},
                        'Training checkpoint mismatch')
    sha = receipt['files']['final.npz']
    transfer.read_models(folder/'final.npz',sha)
    return sha


def verify(root=PUBLISHED, *, raw=False):
    """Recompute aggregate statistics, checking historical masks independently."""
    root = Path(root)
    sha = verify_weights(root)
    require(inference.METHODS==transfer.METHODS and inference.SEEDS==transfer.SEEDS
            and inference.digest(inference.GATE)==transfer.GATE, 'Transfer contract changed')
    tables = inference.merge(root,sha=sha,verify=True,full=raw)
    for d in range(30):
        entry,loss,fees,_ = transfer.reference(d)
        common = np.isfinite(loss[:4]).all(axis=0)
        sizes = common.reshape(3,-1).sum(axis=1)
        row = tables['coverage'].iloc[d]
        require(row['date']==entry['date'] and row['matched']==common.sum(),
                'Historical path coverage changed')
        np.testing.assert_array_equal(row[['n0','n1','n2']].to_numpy(dtype=int),sizes)
        rows = tables['seeds'].loc[tables['seeds']['index']==d]
        for i in range(5):
            side = rows.iloc[i]
            mask = common & np.isfinite(loss[i])
            require(side['method']==transfer.METHODS[i] and side['matched']==mask.sum()
                    and side['available']==np.isfinite(loss[i]).sum(), 'Baseline support changed')
            if mask.any():
                x,cost = loss[i,mask][None,:],fees[i,mask]
                expected = [inference.risk(x)[0],inference.risk(x,100)[0],x.mean(),cost.mean(),
                            inference.risk(x-cost)[0],inference.risk(x+4*cost)[0]]
                np.testing.assert_allclose(side[list(inference.METRICS)].to_numpy(dtype=float),
                                           expected,atol=1e-8,rtol=1e-10)
    return tables


def rebuild(root=DEFAULT_REBUILD):
    """Start or resume in an independent output tree, without editing the release."""
    root = Path(root).resolve()
    if root.is_relative_to(train.ROOT):
        require(root.is_relative_to(train.ROOT/'runs') and root!=train.ROOT/'runs',
                'Choose a new subdirectory of runs or an external directory')
    require(not train.ROOT.is_relative_to(root), 'Output must be separate from the checkout')
    root.mkdir(parents=True,exist_ok=True)
    require(not any(path.is_symlink() for path in root.iterdir()),'Unexpected linked output')
    train.plan()
    for i in range(30):
        transfer.reference(i)
    for job in range(len(train.NEW)):
        path = root/'jobs'/f'{job:02d}.npz'
        if not path.exists():
            train.train(job,root)
        train.verify(path,job)
        print(f'Checked new fit {job+1}/35',flush=True)
    if not (root/'weights').exists():
        train.merge(root)
    sha = verify_weights(root)
    for d in range(30):
        ledger = root/transfer.filename(d)
        if not ledger.exists():
            transfer.run(d,root/'weights/final.npz',sha,root)
        transfer.verify(ledger,d,sha)
        archive = inference.packed(root,d)
        if not archive.exists():
            inference.calculate(root,d,sha,inference.GATE,0,inference.DRAWS)
        info,_ = inference.load(archive,inference.identity(inference.GATE,d,sha))
        require(info['source']==inference.digest(ledger) and (info['first'],info['stop'])==(0,inference.DRAWS),
                'Different ledger or incomplete bootstrap')
        print(f'Checked transfer and bootstrap {d+1}/30',flush=True)
    if not (root/'result').exists():
        inference.merge(root,sha=sha,full=True)
    return verify(root,raw=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,help='Evidence folder to verify or separate reconstruction directory')
    parser.add_argument('--full',action='store_true',help='Retrain new seeds and rebuild transfers and bootstrap')
    args = parser.parse_args()
    folder = args.root or (DEFAULT_REBUILD if args.full else PUBLISHED)
    result = rebuild(folder) if args.full else verify(folder)
    print('Verified',len(result['coverage']),'dates and',len(result['contrasts']),'comparisons in',folder)
