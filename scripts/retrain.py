"""Rebuild nineteen development checkpoints in protocol order. OpenAI Codex assisted."""
import argparse
import json
import numpy as np
from spxv2.stage import ROOT, digest
from spxv2.synthetic_queue import jobs, audit
from spxv2.replay_inputs import development_inputs
from spxv2.mlp_fit import fit_trial, prepare
from spxv2.mlp_schedule import schedule


def archived_frames():
    """Read the registered labels irrespective of the training host's compiler."""
    proof = json.loads((ROOT/'evidence/summary.json').read_text())['proof']
    folder = ROOT/'evidence'/proof
    ledger = json.loads((folder/'ledger.json').read_text())
    receipts = ledger['batches']
    source = development_inputs(folder,ledger)
    chunks = {'train':[], 'validation':[]}
    for job, row in zip(jobs(),receipts,strict=True):
        split,start,stop = job
        path = folder/split/f'{start:05d}-{stop:05d}.npz'
        if (row['split'],row['start'],row['stop'])!=job or digest(path)!=row['sha256']:
            raise ValueError('Mismatched development batch '+str(job))
        if audit(path,job,proof,source[split])!=row['valid_sides']:
            raise ValueError('Invalid pair count')
        with np.load(path,allow_pickle=False) as z:
            chunks[split].append({k:z[k] for k in ('X','group','pair','valid','price','delta')})
        if digest(path)!=row['sha256']:
            raise ValueError('Changed development batch')
    frames = {}
    for split,parts in chunks.items():
        frames[split] = dict({k:np.concatenate([p[k] for p in parts]) for k in parts[0]},split=split)
    prepare(frames['train'],frames['validation'])
    return frames


def registered_fit(train, validation, trial, *, rehearsal):
    import keras
    keras.config.set_floatx('float64')
    return fit_trial(train,validation,trial,rehearsal=rehearsal)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    frames = archived_frames()
    for split, data in frames.items():
        print(split, len(data['pair']), 'pairs', int(data['valid'].sum()), 'valid sides')
    if not args.check_inputs:
        rows, winner = schedule(frames['train'], frames['validation'], ROOT/'runs/refit11',
                                fit=registered_fit, rehearsal=False, workers=args.workers, resume=args.resume)
        print('Completed trials', len(rows), 'selected validation ID', winner)
