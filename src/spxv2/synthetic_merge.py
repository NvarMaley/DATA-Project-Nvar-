"""Fail-closed development ledger for stage 10. OpenAI Codex assisted."""
from pathlib import Path

import numpy as np

from .stage import digest
from .synthetic_design import design, input_hash
from .synthetic_queue import audit, jobs, version


def reconcile(directory, compiler, groups=16):
    """Return the two development frames only after checking every expected interval."""
    proof = version(compiler)
    root = Path(directory) / proof
    expected = design()
    plan = list(jobs(groups))
    paths = {root / split / f'{start:05d}-{stop:05d}.npz': (split, start, stop)
             for split, start, stop in plan}
    actual = set(root.rglob('*.npz'))
    if actual != set(paths):
        raise ValueError(f'{len(paths.keys()-actual)} missing, {len(actual-paths.keys())} unexpected batches')
    receipts = []
    frames = {}
    for split in ('train', 'validation'):
        source = expected[split]
        arrays = {}
        cursor = 0
        for path, job in paths.items():
            name, start, stop = job
            if name != split:
                continue
            if start != cursor or stop <= start:
                raise ValueError('Overlapping or missing intervals')
            before = digest(path)
            count = audit(path, job, proof, source)
            with np.load(path, allow_pickle=False) as batch:
                for key in (*source, 'price', 'delta', 'valid', 'reason', 'bump_gap'):
                    arrays.setdefault(key, []).append(batch[key])
            if before != digest(path):
                raise RuntimeError('Batch changed during reconciliation')
            receipts.append(dict(split=split, start=start, stop=stop, valid_sides=count,
                                 sha256=before))
            cursor = stop
        if cursor != len(source['pair']):
            raise ValueError('Incomplete partition')
        frame = {key: np.concatenate(rows) for key, rows in arrays.items()}
        if input_hash(frame) != input_hash(source):
            raise ValueError('Reconstructed inputs differ')
        frame.update(split=split, input_sha256=input_hash(source))
        frames[split] = frame
    if set(root.rglob('*.npz')) != actual or version(compiler) != proof:
        raise RuntimeError('Batch set or source changed during reconciliation')
    return frames, receipts
