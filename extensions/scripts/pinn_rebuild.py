"""Rebuild the independent PINN appendix in an empty directory. OpenAI Codex assisted."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import pinn_evaluate as pe

HERE = Path(__file__).resolve().parent
ORIGINAL = pe.DEFAULT.resolve()


def commit(path, value):
    with NamedTemporaryFile(dir=path.parent) as handle:
        handle.write((json.dumps(value, indent=2, sort_keys=True)+'\n').encode())
        handle.flush()
        os.fsync(handle.fileno())
        os.link(handle.name, path)


def seal(folder):
    """Verify every recorded budget and checkpoint before opening the new test."""
    import numpy as np
    if any((folder/key).exists() for key in ('test.npz', 'result', 'freeze.json')):
        raise ValueError('Seal a new, unevaluated run only')
    names = [f'{j:02d}.npz' for j in range(15)]
    if {p.name for p in (folder/'jobs').glob('*.npz')} != set(names):
        raise ValueError('Require all 15 jobs exactly once')
    doc = dict(train_sha256=pe.sha(folder/'train.npz'),
               source_sha256=pe.sha(HERE/'pinn_train.py'),
               jobs={n:pe.sha(folder/'jobs'/n) for n in names})
    z = pe.load(folder/'train.npz')
    for key in ('train','val'):
        pe.check_split(z,key)
    pe.data.distinct(z['train_x'],z['val_x'])
    x,y = (z['val_'+k].astype(np.float32).astype(float) for k in ('x','y'))
    for i,n in enumerate(names):
        m,layers=pe.checkpoint(pe.load(folder/'jobs'/n), i, doc)
        rmse=np.sqrt(np.mean((pe.forward(layers,x,0)-y)**2))
        pe.require(abs(rmse-np.sqrt(m['best_val_mse']))<=2e-6,'Validation mismatch')
    commit(folder/'freeze.json',doc)


def evaluate(folder):
    pe.verify_development(folder)
    if not (folder/'test.npz').exists():
        subprocess.run([sys.executable,'-B',str(HERE/'pinn_data.py'),'--test',str(folder/'test.npz')],check=True)
    pe.verify_development(folder)
    if not (folder/'result').exists():
        pe.run(folder)
    pe.review(folder)


def rebuild(folder):
    folder=folder.resolve()
    if folder==ORIGINAL or ORIGINAL in folder.parents:
        raise ValueError('Choose an independent output location')
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'jobs').mkdir()
    subprocess.run([sys.executable,'-B',str(HERE/'pinn_data.py'),'--train',str(folder/'train.npz')],check=True)
    for job in range(15):
        name=f'{job:02d}.npz'
        recorded=json.loads(str(pe.load(ORIGINAL/'jobs'/name)['meta']))
        subprocess.run([sys.executable,'-B',str(HERE/'pinn_train.py'),'--job',str(job),
                        '--steps','2000','--threads',str(recorded['threads']),
                        '--data',str(folder/'train.npz'),'--out',str(folder/'jobs'/name)],check=True)
    seal(folder)
    evaluate(folder)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True,help='A new directory for the full run')
    rebuild(cli.parse_args().out)
