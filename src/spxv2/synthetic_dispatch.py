"""Stage 10 development batch runner. OpenAI Codex assisted."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from multiprocessing import get_context
import fcntl
import json
import os
import time

from .heston_cases import BASE
from .heston_scalar import ScalarCompiler
from .synthetic_queue import jobs, run_chunk, version
from .synthetic_merge import reconcile


def initialise(proof):
    global compiler
    compiler = ScalarCompiler()
    if version(compiler) != proof:
        raise RuntimeError('Compiler or source changed between workers')


def price(folder, job):
    path, valid, status = run_chunk(folder, job, compiler)
    return dict(split=job[0], start=job[1], stop=job[2], valid_sides=valid,
                status=status, filename=path.name)


def publish(path, data):
    temp = path.with_suffix('.pending')
    with temp.open('w') as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def dispatch(folder, workers):
    """Schedule only training and validation. Re-audit prior files before counting them."""
    if type(workers) is not int or not 1 <= workers <= (os.cpu_count() or 1):
        raise ValueError('Invalid CPU count')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    BASE.mkdir(parents=True, exist_ok=True)
    with (folder/'allocation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference = ScalarCompiler()
        proof = version(reference)
        plan = list(jobs())
        if len(set(plan)) != 213 or sum(b-a for _,a,b in plan)!=54400:
            raise ValueError('Incorrect development plan')
        state = dict(proof=proof, started=time.time(), workers=workers, total=len(plan),
                     completed=0, pairs=0, valid_sides=0, status='running')
        report = folder/'progress.json'
        publish(report, state)
        with ProcessPoolExecutor(workers, mp_context=get_context('spawn'),
                                 initializer=initialise, initargs=(proof,)) as pool:
            tasks = {pool.submit(price, folder, job):job for job in plan}
            for future in as_completed(tasks):
                record = future.result()
                if (record['split'],record['start'],record['stop'])!=tasks[future]:
                    raise ValueError('Unexpected interval returned')
                state['completed'] += 1
                state['pairs'] += record['stop']-record['start']
                state['valid_sides'] += record['valid_sides']
                state.update(last=record, updated=time.time())
                publish(report, state)
        frames, receipts = reconcile(folder, reference)
        if len(receipts)!=213 or sum(r['valid_sides'] for r in receipts)!=state['valid_sides']:
            raise ValueError('Ledger differs from worker receipts')
        publish(folder/proof/'ledger.json', dict(batches=receipts, proof=proof,
                inputs={k:v['input_sha256'] for k,v in frames.items()}))
        state.update(status='reconciled', updated=time.time())
        publish(report, state)
        return state
