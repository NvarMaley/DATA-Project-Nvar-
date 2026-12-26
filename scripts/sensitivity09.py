"""Resume an explicit set of C04 refits. OpenAI Codex assisted."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse
import multiprocessing as mp
import os
import json
from pathlib import Path
from spxv2.calibration_sensitivity import compute, jobs, proof
from spxv2.stage import digest

def run(tasks,workers):
    if not tasks or len(tasks)!=len(set(tasks)) or not 1<=workers<=os.cpu_count():
        raise ValueError('Missing tasks, overlap or invalid CPU allocation')
    allowed = {m:set(jobs(m)) for m in {t[0] for t in tasks}}
    if not all(t in allowed[t[0]] for t in tasks):
        raise ValueError('Unauthorised task')
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(compute,t):t for t in tasks}
        for f in as_completed(pending):
            path = Path(f.result())
            print(json.dumps(dict(key=pending[f],sha256=digest(path),run=path.parents[2].name)),flush=True)

if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('month')
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--plan',type=Path)
    args = parser.parse_args()
    work = jobs(args.month)
    if args.plan:
        spec = json.loads(args.plan.read_text())
        if spec['proof']!=proof() or spec['month']!=args.month:
            raise ValueError('Task signature drift')
        work = [tuple(k) for k in spec['tasks']]
    run(work,args.workers)
