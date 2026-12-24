"""Supplementary quote receipts. OpenAI Codex assisted."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import duckdb
from .stage import ROOT, digest
from .market_audit import sessions_file, curve_at


def audit_partitions(report):
    """Recheck source keys, raw-field absence, exact calendar balance and publication limitations."""
    scope=json.loads((ROOT/'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads(
            (ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Preparation evidence only')
    base=ROOT/'runs/quotes'
    db=duckdb.connect()
    db.execute("set threads=2")
    db.execute("set memory_limit='1300MB'")
    stamp=datetime.now(timezone.utc).isoformat()
    columns=None
    total=retained=0
    parents=set()
    counts={}
    with sessions_file().open() as stream:
        for r in csv.DictReader(stream):
            if r['day']<'2023':
                m=r['day'][:7].replace('-','')
                counts[m]=counts.get(m,0)+int(r['pairs'])
    with (base/'manifest.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['verified_utc','month','member','source_sha256','raw_hash','ledger_hash',
                    'input','eligible','null_counts','schema'])
        for m,n in sorted(counts.items()):
            folder=base/'monthly'/m
            if m >= '202301' or folder.is_symlink() or folder.parent.is_symlink():
                raise PermissionError('Foreign partition')
            state=json.loads((folder/'receipt.json').read_text())
            raw,ledger=[folder/(name+'.parquet') for name in ('raw','ledger')]
            if raw.is_symlink() or ledger.is_symlink() or [digest(raw),digest(ledger)]!=state['hashes']:
                raise ValueError('Digest mismatch')
            db.execute("create or replace temp view q as select * from read_parquet('"+
                       str(ledger).replace("'","''")+"')")
            schema=db.execute('describe q').fetchall()
            if columns is None:
                columns=schema
            if schema!=columns:
                raise ValueError('Schema drift')
            nulls=db.execute('select '+','.join('count(*)-count("'+r[0]+'")' for r in schema)+' from q').fetchone()
            sides,good,lo,hi,wrong=db.execute("""select count(*),count(*) filter(where first_reason='eligible'),
                min(line),max(line),count(*) filter(where strftime(d,'%Y%m')<>? or d is null or side not in ('C','P'))
                from q""",[m]).fetchone()
            if (sides,lo,hi,wrong)!=(2*n,2,n+1,0) or good!=state['summary']['first'].get('eligible',0):
                raise ValueError('Receipt imbalance')
            if db.execute("""select count(*) from (select line from q group by line having
                            count(*)<>2 or count(distinct side)<>2)""").fetchone()[0]:
                raise ValueError('Side imbalance')
            total+=sides
            retained+=good
            parents.add(state['meta']['archive'])
            w.writerow([stamp,m,state['meta']['member'],state['meta']['sha256'],*state['hashes'],
                        sides,good,json.dumps(dict(zip([r[0] for r in schema],nulls))),json.dumps(schema)])
    if (total,retained)!=(report['raw'],report['retained']):
        raise ValueError('Independent totals')
    parameters=db.execute('select d,obs,b0,b1,b2,b3,t1,t2,release_time from read_parquet(?)',
                          [str(base/'curve_inputs.parquet')]).fetchall()
    worst=0.0
    for day,obs,*data in parameters:
        if obs>=day or data[-1] is not None:
            raise ValueError('Timing assumptions changed')
        for days in (7,14,30,90,180,365):
            r,df=curve_at(data[:-1],days/365)
            diff=abs(df-math.exp(-r*days/365))
            if not math.isfinite(df) or df<=0 or diff>1e-14:
                raise ValueError('Invalid knot')
            worst=max(diff,worst)
    db.close()
    evidence = [('D05','monthly_headers_and_lineage',len(counts)),
                ('D05','distinct_authorised_archives',len(parents)),
                ('D06','sides_without_valid_midpoint_retained',report['screens']['invalid_retained']),
                ('D07','accounted',total),('D07','retained',retained),
                ('D07','removed',total-retained),('D08','max_decimal_error',report['max_error']),
                ('D08','knots_and_boundaries',6*len(parameters)),('D08','max_discount_error',worst),
                ('D08','unknown_release_dates',len(parameters))]
    with (base/'checks.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['criterion','metric','value'])
        w.writerows(evidence)
    return evidence
