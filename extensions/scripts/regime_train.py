"""ANN02 one-law trainer. Reuse the frozen ANN01 code with isolated PDE coefficients.

The initial variance is an input coordinate. Only kappa, theta, xi and rho
are fixed by the historical calibration. This worker reads no evaluation data.
Run one process per job. OpenAI Codex assisted with implementation.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
GATE = HERE.parent/'evidence/17b/gate.json'
TRAINER = HERE/'pinn_train.py'
GATE_SHA = '7d06af086a01bd5358b453fed99ccbe8381d7a84b1fd159f57620364462e1dcf'
TRAINER_SHA = '3ecd8f5c0225a257bfc155ee3ddf673396cd6ca832a18c5fc8685d13893574d1'
STEPS = 2000
COUNTS = (16384, 2048)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def law(index):
    if type(index) is not int or not 0 <= index < 30:
        raise ValueError('Invalid chronological calibration index')
    raw = GATE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != GATE_SHA:
        raise ValueError('Unexpected historical roster')
    entry = json.loads(raw)['dates'][index]
    return dict(law_index=index, law_date=entry['date'], law_params=entry['params'][1:],
                gate_sha256=GATE_SHA, regime_sha256=digest(Path(__file__)))


def configured(index):
    """Use a private module so ANN01 and previous ANN02 laws remain unchanged."""
    info = law(index)
    if digest(TRAINER) != TRAINER_SHA:
        raise ValueError('Unexpected ANN01 training code')
    spec = importlib.util.spec_from_file_location('_ann02_trainer', TRAINER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.KAPPA, module.THETA, module.XI, module.RHO = info['law_params']
    return module, info


def check_input(path, info):
    sha = digest(path)
    with np.load(path, allow_pickle=False) as z:
        if len(set(z.files)) != len(z.files) or any(
                not k.startswith(('train_', 'val_')) for k in z.files):
            raise ValueError('Expected only development arrays')
        i, params = z['train_law_index'], z['train_law_params']
        if (i.shape != () or i.dtype.kind not in 'iu' or int(i) != info['law_index']
                or not np.array_equal(params, info['law_params'])):
            raise ValueError('Calibration identity mismatch')
        for prefix, n in zip(('train', 'val'), COUNTS):
            if z[prefix+'_x'].shape != (n, 3) or z[prefix+'_y'].shape != (n,):
                raise ValueError('Unexpected supervised sample size')
    return sha


def train(index, job, threads, data, out):
    """Write one immutable enriched checkpoint with the original training schema."""
    if threads != 1 or type(job) is not int or not 0 <= job < 15:
        raise ValueError('Use one thread and a job from 0 through 14')
    out, data = Path(out), Path(data)
    if out.exists():
        raise FileExistsError(out)
    worker, info = configured(index)
    data_sha = check_input(data, info)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        raw = Path(temp)/'ann01.npz'
        worker.train(job, data, STEPS, raw, threads)
        with np.load(raw, allow_pickle=False) as z:
            values = dict(z)
        meta = json.loads(values['meta'].item())
        if (meta['source_sha256'] != TRAINER_SHA or meta['data_sha256'] != data_sha
                or digest(data) != data_sha or law(index) != info):
            raise ValueError('Training inputs changed')
        meta.update(info)
        values['meta'] = json.dumps(meta, sort_keys=True, allow_nan=False)
        with (Path(temp)/'ann02.npz').open('xb') as f:
            np.savez_compressed(f, **values)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, out)
    return meta


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--index', type=int, choices=range(30), required=True)
    cli.add_argument('--job', type=int, choices=range(15), required=True)
    cli.add_argument('--threads', type=int, choices=(1,), default=1)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    train(**vars(cli.parse_args()))
