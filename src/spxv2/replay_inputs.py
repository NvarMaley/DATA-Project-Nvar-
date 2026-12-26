"""Reconcile saved synthetic inputs with a local random design. Codex assisted."""
import numpy as np
from .stage import digest
from .synthetic_design import design, input_hash


def development_inputs(base, ledger):
    """Check exact stored bytes and IDs. Only regenerated rates and carry may differ."""
    parts=design()
    for split in ('train','validation'):
        x=parts[split]['X']
        cursor=0
        for record in ledger['batches']:
            if record['split']!=split:
                continue
            start,stop=record['start'],record['stop']
            if start!=cursor or not start<stop<=len(x):
                raise ValueError('Incorrect interval in development ledger')
            path=base/split/f'{start:05d}-{stop:05d}.npz'
            if digest(path)!=record['sha256']:
                raise ValueError('Changed label archive')
            with np.load(path,allow_pickle=False) as batch:
                for key in ('group','cell','pair'):
                    np.testing.assert_array_equal(batch[key],parts[split][key][start:stop])
                saved=batch['X']
            local=x[start:stop]
            np.testing.assert_array_equal(saved[:,[0,1,2,5,6,7,8,9]],local[:,[0,1,2,5,6,7,8,9]])
            np.testing.assert_allclose(saved[:,3:5],local[:,3:5],rtol=0,atol=3e-17)
            local[:]=saved
            cursor=stop
        if cursor!=len(x) or input_hash(parts[split])!=ledger['inputs'][split]:
            raise ValueError('Development input identity changed')
    return parts
