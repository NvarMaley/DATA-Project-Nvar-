"""Bind each completed fit to its development inputs. OpenAI Codex assisted."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import numpy as np


def fingerprint(train, validation, rehearsal, fit):
    h = sha256()
    for name in ('mlp_fit.py', 'mlp_design.py', 'mlp_schedule.py', 'mlp_receipts.py'):
        h.update(Path(__file__).with_name(name).read_bytes())
    h.update(json.dumps([rehearsal, fit.__module__, fit.__qualname__]).encode())
    for frame in (train, validation):
        h.update(frame['split'].encode())
        for key in ('X', 'group', 'pair', 'price', 'valid'):
            array = np.ascontiguousarray(frame[key])
            if array.dtype.hasobject:
                raise ValueError('Object data not permitted')
            h.update(json.dumps([key, array.shape, array.dtype.str]).encode())
            h.update(array.tobytes())
    return h.hexdigest()


def record(path, row, proof):
    checkpoint = path.with_suffix('.npz')
    digest = sha256(checkpoint.read_bytes()).hexdigest() if row['status']=='ok' else None
    payload = dict(proof=proof, weights=digest, row=dict(row, trial=asdict(row['trial'])))
    with NamedTemporaryFile(mode='w', dir=path.parent) as stream:
        json.dump(payload, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def restore(path, trial, proof, rehearsal):
    saved = json.loads(path.read_text())
    row = saved['row']
    if (saved['proof'] != proof or row['trial'] != json.loads(json.dumps(asdict(trial)))
            or row['id'] != trial.id or row['split'] != 'validation'
            or row['rehearsal'] is not rehearsal):
        raise ValueError('Checkpoint inputs or trial changed')
    if row['status']=='ok':
        if sha256(path.with_suffix('.npz').read_bytes()).hexdigest() != saved['weights']:
            raise ValueError('Checkpoint digest mismatch')
    elif row['status']!='failed' or saved['weights'] is not None or row['price_mae'] is not None:
        raise ValueError('Invalid failure receipt')
    return dict(row, trial=trial)
