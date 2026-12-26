"""Offline reconstruction from the public 09 aggregate ledger. OpenAI Codex assisted."""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(root=ROOT):
    link='09_calibration.ipynb'
    source=root/'notebooks'/link
    public=root/'executed'/link
    entries=[r for r in json.loads((root/'executed/index.json').read_text()) if r['notebook']==link]
    if len(entries)!=1 or checksum(source)!=entries[0]['source_sha256'] or checksum(public)!=entries[0]['public_sha256']:
        raise ValueError('Notebook or public manifest drift')
    src=json.loads(source.read_text())
    book=json.loads(public.read_text())
    cells=[c for c in book['cells'] if c['cell_type']=='code']
    original=[c for c in src['cells'] if c['cell_type']=='code']
    text=[]
    if len(cells)!=entries[0]['code_cells'] or len(original)!=len(cells):
        raise ValueError('Cell count mismatch')
    for i,(a,b) in enumerate(zip(original,cells,strict=True),1):
        if a['source']!=b['source'] or a['outputs'] or a['execution_count'] is not None or b['execution_count']!=i:
            raise ValueError('Execution order or source mismatch')
        for o in b['outputs']:
            if o['output_type']=='error':
                raise ValueError('Notebook contains a failure')
            if o['output_type']=='stream' and o['name']=='stdout':
                text.append(''.join(o['text']))
    stream='\n'.join(text)
    markers=[line for line in stream.splitlines() if line.startswith("{'calendar':")]
    if len(markers)!=1:
        raise ValueError('One baseline receipt required')
    ledger=ast.literal_eval(markers[0])
    if (ledger['calendar']!=3272 or ledger['statuses']!=2*ledger['calendar']
            or ledger['receipts']!=ledger['statuses'] or ledger['eligible']!=6268
            or ledger['attempts']!=3*ledger['eligible'] or ledger['actual']>ledger['requests']
            or ledger['pending']!=0 or ledger['full'] is not True):
        raise ValueError('Incomplete base calibration')
    receipts=cost_rows(stream,ledger)
    ledger['cost_rows']=receipts
    summary={}
    for line in stream.splitlines():
        if not line.rstrip().endswith('eligible compatible'):
            continue
        fields=line.split()
        if len(fields)!=15:
            raise ValueError('Unexpected score row')
        method,mode=fields[:2]
        key=(method,mode)
        if key in summary:raise ValueError('Repeated metric row')
        days,observed,priced=map(int,fields[2:5])
        mae,rmse,spread,quote_mae=map(float,fields[5:9])
        missing,total=map(int,fields[9:11])
        low,high=map(float,fields[11:13])
        if (days!=756 or observed!=743 or not 0<priced<=observed or
            not all(math.isfinite(x) for x in (mae,rmse,spread,quote_mae,low,high))
            or not 0<=spread<=1 or min(mae,rmse,quote_mae)<0 or not 0<=missing<total
            or not 0<=low<=high<=1 or abs(high-low-missing/total)>2e-6):
            raise ValueError('Unreconciled validation coverage')
        summary[key]=dict(engine=method,mode=mode,days=days,observed=observed,priced=priced,
                          coverage=priced/observed,mae=mae,rmse=rmse,spread=spread,
                          unpriced=missing,total=total)
    if set(summary)!={(e,m) for e in ('guarded','scalar') for m in ('fit','transfer')}:
        raise ValueError('Missing engine or population')
    if len({row['total'] for row in summary.values()})!=1:
        raise ValueError('Population drift')
    return ledger,[summary[k] for k in sorted(summary)]


def cost_rows(stream,ledger):
    """Parse the complete three-exit CPU table and reconcile it with the ledger."""
    tables=stream.split('CPU_seconds')
    if len(tables)!=2:
        raise ValueError('One cost table required')
    result=[]
    engine=None
    for line in tables[1].strip().splitlines()[1:7]:
        parts=line.split()
        if len(parts)==6:
            engine=parts.pop(0)
        if engine not in ('guarded','scalar') or len(parts)!=5:
            raise ValueError('Unexpected cost table layout')
        status=parts[0]
        attempts,calls,requests=map(int,parts[1:4])
        cpu=float(parts[-1])
        if (not math.isfinite(cpu) or cpu<0 or min(attempts,calls,requests)<0
            or calls>requests or calls>100*attempts):
            raise ValueError('Invalid cost record')
        result.append(dict(engine=engine,status=status,starts=attempts,
                           physical=calls,requests=requests,cpu_seconds=cpu))
    keys={(e,k) for e in ('guarded','scalar') for k in ('budget','converged','numerical')}
    if {(r['engine'],r['status']) for r in result}!=keys:
        raise ValueError('Incomplete cost breakdown')
    for field,key in [('starts','attempts'),('physical','actual'),('requests','requests')]:
        if sum(r[field] for r in result)!=ledger[key]:
            raise ValueError('Cost mismatch: '+field)
    return result


def build(folder,root=ROOT):
    receipt,rows=extract(root)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'validation09.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cost=receipt['cost_rows']
    with (folder/'cost09.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(cost[0]))
        writer.writeheader()
        writer.writerows(cost)
    lines=['# Calibration validation, 2020–2022','',
           'Source: executed/09_calibration.ipynb, public aggregate output. This is a review of the baseline only.',
           'MAE uses index points. Coverage divides priced sessions by observed sessions. Populations differ across engines.',
           'No conclusion about a paired advantage follows from these rows alone.','',
           '| Engine | Mode | Priced / observed | Session coverage | MAE | RMSE |',
           '|---|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| {engine} | {mode} | {priced} / {observed} | {coverage:.2%} | {mae:.4f} | {rmse:.4f} |'.format(**row))
    lines+=['','The ledger records {attempts:,} starts, {actual:,} physical evaluations and {requests:,} requests.'.format(**receipt),
            'Sensitivity results (C04) are outside this baseline table.']
    lines+=['','## Recorded baseline processor use','',
            '| Method | Restarts | Physical calls | CPU hours |',
            '|---|---:|---:|---:|']
    for engine in ('guarded','scalar'):
        entries=[r for r in cost if r['engine']==engine]
        hours=sum(r['cpu_seconds'] for r in entries)/3600
        lines.append(f"| {engine} | {sum(r['starts'] for r in entries):,} | {sum(r['physical'] for r in entries):,} | {hours:.2f} |")
    lines+=['','CPU hours sum per-start process time from displayed, rounded values. They exclude C04 and do not measure elapsed time or a matched speed ratio.']
    (folder/'validation09.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'runs'/'offline09')
    args=parser.parse_args()
    build(args.output)
