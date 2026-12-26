"""Restartable development surface jobs for stage 10. OpenAI Codex assisted."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np

from .stage import digest
from .synthetic_design import design, input_hash, SETTINGS
from .synthetic_labels import development_chunk
from .heston_cases import TOL_P, TOL_D

FILES = ('synthetic_queue.py', 'synthetic_design.py', 'synthetic_labels.py',
         'heston_scalar.py', 'heston_cases.py', 'heston_batch.py', 'heston_callback.cpp')


def version(compiler):
    sources = {name: digest(Path(__file__).with_name(name)) for name in FILES}
    sources.update(settings=digest(SETTINGS), compiler=compiler.compiler)
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def jobs(groups=16):
    """Keep both sides and all sixteen cells together, including the last short batch."""
    if type(groups) is not int or groups < 1:
        raise ValueError('Expected positive integer group count')
    data = design()
    for split in ('train', 'validation'):
        size = len(data[split]['pair'])
        for start in range(0, size, 16 * groups):
            yield split, start, min(size, start + 16 * groups)


def audit(path, job, proof, source):
    split, start, stop = job
    if split not in ('train', 'validation') or start % 16 or stop % 16:
        raise ValueError('Expected complete development groups')
    expected = {k: v[start:stop] for k, v in source.items()}
    with np.load(path, allow_pickle=False) as data:
        if (str(data['proof']) != proof or str(data['split']) != split
                or str(data['input_sha256']) != input_hash(expected)):
            raise ValueError('Wrong run or partition')
        for key, a in expected.items():
            np.testing.assert_array_equal(data[key], a)
        n = stop - start
        price, delta, valid = data['price'], data['delta'], data['valid']
        reason = data['reason']
        if reason.shape != (n,) or valid.dtype != bool or valid.shape != (n, 2):
            raise ValueError('Missing validity record')
        if not np.array_equal(valid, np.repeat((reason == '')[:, None], 2, axis=1)):
            raise ValueError('Inconsistent pair flags')
        x = data['X']
        carry = np.exp(-x[:, 4]*x[:, 2])
        forward = x[:, 0]*carry - x[:, 1]*np.exp(-x[:, 3]*x[:, 2])
        for values, target, tolerance in ((price, forward, TOL_P), (delta, carry, TOL_D)):
            if values.shape != (n, 2) or not np.isfinite(values[valid]).all():
                raise ValueError('Invalid side values')
            if np.any(abs(values[:, 0]-values[:, 1]-target)[valid[:, 0]] > tolerance):
                raise ValueError('Paired parity failure')
        gaps = data['bump_gap']
        if gaps.shape != (n, 4) or not np.all(np.min(gaps[valid[:, 0]], axis=1) <= TOL_D):
            raise ValueError('Bump checks')
        return int(valid.sum())


def run_chunk(directory, job, compiler):
    """Hold a per-job lock, audit before publication and recheck every resumed job."""
    import fcntl
    split, start, stop = job
    if split not in ('train', 'validation'):
        raise ValueError('Reserved split')
    source = design()[split]
    if not 0 <= start < stop <= len(source['pair']) or start % 16 or stop % 16:
        raise ValueError('Invalid group boundaries')
    proof = version(compiler)
    folder = Path(directory) / proof / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{start:05d}-{stop:05d}.npz'
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return path, audit(path, job, proof, source), 'reused'
        part, evidence = development_chunk(split, start, stop, compiler)
        if version(compiler) != proof:
            raise RuntimeError('Implementation changed during pricing')
        with tempfile.NamedTemporaryFile(dir=folder) as stream:
            np.savez_compressed(stream, **part, proof=proof, split=split,
                                **{'audit_'+k: v.to_numpy() for k, v in evidence.items()
                                   if k not in ('reason','split','otm')},
                                audit_otm=evidence.otm.to_numpy(dtype='U1'))
            stream.flush()
            os.fsync(stream.fileno())
            valid = audit(stream.name, job, proof, source)
            os.link(stream.name, path)
        return path, valid, 'created'
