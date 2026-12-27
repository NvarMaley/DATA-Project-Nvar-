"""Rebuild ANN02 sequentially in a NEW directory, or resume a previous rebuild.

Use the same Python environment with PyTorch, SciPy and a C++17 compiler.
Run --root NEW_DIR for the full study. --stage NAME runs one stage only.
Interruptions resume at completed file boundaries. A failed or changed
artifact blocks publication and is never overwritten. OpenAI Codex assisted.
"""
import argparse
from contextvars import ContextVar
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import regime_eval as ev
import regime_train as trainer
from regime_eval import require, sha

STAGES = ('labels','design','train','freeze','test','evaluate','summary','verify')
HERE = Path(__file__).resolve().parent
LOCK = ContextVar('lock',default=())


def validate_labels(root,key):
    """Check identities, common draws, support, moment bounds and numerical agreement."""
    path = root/key/'train.npz'
    index = int(key)
    info = trainer.law(index)
    fingerprint = trainer.check_input(path,info)
    z = ev.load(path)
    with ev.configured(info):
        p = ev.ann.data
        p.distinct(z['train_x'],z['val_x'])
        for split in ('train','val'):
            ev.ann.check_split(z,split)
            x,y,d = (z[split+'_'+k] for k in ('x','y','delta'))
            require(ev.ann.admissible(x,y,d).all(),'Unresolved reference '+key)
            for k,limit in [('refinement_y',p.TOL_P/p.K),('refinement_delta',p.TOL_D)]:
                gap = z[split+'_'+k]
                require(gap.shape==y.shape and np.all(np.abs(gap)<=limit),'Refinement '+key)
            for k in ('error_estimate_y','error_estimate_delta','cap','neval'):
                val = z[split+'_'+k]
                require(val.shape==y.shape and np.isfinite(val).all() and np.all(val>=0),
                        'Invalid diagnostic '+key)
    require(sha(path)==fingerprint,'Labels changed '+key)
    return fingerprint


def clean_start(root):
    require(not (root/'freeze.json').exists() and not (root/'summary').exists()
            and not any((root/i/k).exists() for i in ev.INDICES
                        for k in ('freeze.json','test.npz','result')),
            'Cannot start or modify development after a freeze or evaluation')


def make_design(root):
    """Seal exactly the 30 validated training files and the required sources."""
    root = Path(root)
    path = root/'design.json'
    if not path.exists():
        clean_start(root)
        require(not any((root/i/'jobs').exists() and any((root/i/'jobs').glob('*.npz'))
                        for i in ev.INDICES),'Existing fits without a design')
    pins = {name:sha(ev.EXT/name) for name in sorted(ev.REQUIRED)}
    require(pins[ev.GATE]==ev.GATE_SHA and pins['scripts/pinn_train.py']==trainer.TRAINER_SHA,
            'Unexpected roster or training code')
    train = {key:validate_labels(root,key) for key in ev.INDICES}
    doc = dict(stage='ANN02',pins=pins,train=train,steps=2000,threads=1,trial_count=450)
    require(all(sha(ev.EXT/k)==h for k,h in pins.items()) and
            all(sha(root/i/'train.npz')==h for i,h in train.items()),'Changed design inputs')
    ev.seal(path,doc)
    require(ev.design(root)[1]==doc,'Wrong design receipt')
    return doc


def run(script,*args):
    env = os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
        env[k] = '1'
    cmd = [sys.executable,'-B',str(HERE/(script+'.py')),*map(str,args)]
    print('Running',*cmd,flush=True)
    subprocess.run(cmd,env=env,check=True,pass_fds=LOCK.get())


def labels(root):
    if (root/'design.json').exists():
        make_design(root)
        return
    clean_start(root)
    for i in ev.INDICES:
        target = root/i/'train.npz'
        if not target.exists():
            run('regime_data','--index',int(i),'--train',target)
        validate_labels(root,i)


def train(root):
    require((root/'design.json').is_file(),'Run design first')
    design = make_design(root)
    if (root/'freeze.json').exists():
        ev.require_freeze(root)
        return
    # An interrupted freeze may already have local seals. Never add a fit then.
    if any((root/i/'freeze.json').exists() for i in ev.INDICES):
        ev.snapshot(root)
        return
    clean_start(root)
    for i in ev.INDICES:
        folder = root/i
        d = folder/'train.npz'
        law = trainer.law(int(i))
        law.update(train_sha256=design['train'][i],source_sha256=trainer.TRAINER_SHA)
        for j,name in enumerate(ev.JOBS):
            out = folder/'jobs'/name
            if not out.exists():
                require(sha(d)==law['train_sha256'],'Changed input '+i)
                run('regime_train','--index',int(i),'--job',j,'--threads',1,'--data',d,'--out',out)
            meta,_ = ev.ann.checkpoint(ev.load(out),j,law)
            require(meta['threads']==1 and all(meta[k]==v for k,v in trainer.law(int(i)).items()),
                    'Unexpected training provenance '+str(out))


def reserved(root):
    ev.require_freeze(root)
    for i in ev.INDICES:
        target = root/i/'test.npz'
        if not target.exists():
            require(not (root/i/'result').exists(),'Missing evaluated inputs '+i)
            run('regime_data','--index',int(i),'--test',target)


def evaluate(root):
    ev.require_freeze(root)
    require(all((root/i/'test.npz').is_file() for i in ev.INDICES),'Finish the test stage first')
    for i in ev.INDICES:
        action = '--verify' if (root/i/'result').exists() else '--evaluate'
        run('regime_eval','--root',root,'--index',int(i),action)


def summary(root):
    ev.require_freeze(root)
    require(all((root/i/'result/complete.json').is_file() for i in ev.INDICES),
            'Missing results')
    if not (root/'summary').exists():
        run('regime_summary','--root',root)
    verify(root)


def verify(root):
    run('regime_summary','--root',root,'--verify')


def rebuild(root, stage):
    root = Path(root).resolve()
    require(not root.is_relative_to((ev.EXT/'evidence').resolve()),
            'Use a separate output folder outside the archived evidence')
    actions = dict(labels=labels,design=make_design,train=train,freeze=ev.freeze,
                   test=reserved,evaluate=evaluate,summary=summary,verify=verify)
    if stage in ('labels','all'):
        root.mkdir(parents=True,exist_ok=True)
    fd = os.open(root,os.O_RDONLY)
    token = LOCK.set((fd,))
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A surviving subprocess retains the lock if its parent is interrupted.
        for name in (STAGES[:-1] if stage=='all' else [stage]):
            print('Stage',name,root,flush=True)
            actions[name](root)
    finally:
        LOCK.reset(token)
        os.close(fd)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path)
    cli.add_argument('--stage',choices=(*STAGES,'all'),default='all')
    args = cli.parse_args()
    rebuild(args.root,args.stage)
