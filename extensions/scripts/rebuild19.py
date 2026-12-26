"""Recreate all SPY labels and learned decisions on one machine. OpenAI Codex assisted."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
from pathlib import Path
import panel19 as p


def verify_raw(raw):
    receipts=json.loads((p.AUDIT/'receipt.json').read_text())['sources']
    for year in p.YEARS:
        if p.digest(raw/f'options_{year}.parquet')!=receipts[str(year)]:
            raise ValueError(f'Unexpected SPY archive {year}')
    if p.digest(raw/'underlying_prices.parquet')!='847e60a441eb10969d87cd4a6da604257b782d9076168f68d5730b84096c79db':
        raise ValueError('Unexpected underlying share history')
    p.clock()


def month(task):
    raw,out,m=task
    d=out/m
    if not d.exists():
        p.compute(raw,m,out)
    r=json.loads((d/'receipt.json').read_text())
    if r['month']!=m or r['proof']!=p.proof() or p.digest(d/'labels.parquet')!=r['sha']:
        raise ValueError('Changed monthly output '+m)
    return r


def rebuild(raw,out,workers=1):
    if not 1<=workers<=5:
        raise ValueError('Use one to five workers on a single host')
    verify_raw(raw)
    p.checks()
    dest=out/'classifiers'
    panels=out/'panels'
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(month,((raw,panels,m) for m in p.MONTHS)):
            print(record['month'],record['labels'],flush=True)
    # Never grow an already initialised native pool. Some OpenBLAS builds
    # can fault on large triangular products after a runtime increase.
    import learn19 as e
    from threadpoolctl import threadpool_info
    pools=[int(t.get('num_threads') or 1) for t in threadpool_info() if t['user_api'] in ('blas','openmp')]
    threads=max(1,min([workers,*pools])) if pools else 1
    print('Classifier threads',threads,flush=True)
    stamp=None
    for stage in ('train','freeze','evaluate','verify'):
        if stage!='verify' and (dest/stage).exists():
            key=p.digest(dest/stage/'receipt.json')
            if stage=='freeze':
                if not (out/'frozen.sha256').exists():
                    raise ValueError('An external freeze is missing. Restore its independently saved digest before resuming.')
                if (out/'frozen.sha256').read_text().strip()!=key:
                    raise ValueError('Mismatched validation receipt')
                stamp=key
            e.verify(dest,stage,stamp)
        else:
            key=e.execute(stage,panels,dest,stamp,threads)
            if stage=='freeze':
                stamp=key
                with (out/'frozen.sha256').open('x') as f:
                    f.write(key+'\n')
                    f.flush()
                    os.fsync(f.fileno())
        print(stage,key,flush=True)
    return dest


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--raw',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=1)
    args=cli.parse_args()
    rebuild(args.raw,args.out,args.workers)
