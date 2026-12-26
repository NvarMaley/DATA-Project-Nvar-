"""Check the 02–04 boundary and reproduce both prepared panels. OpenAI Codex assisted."""
import argparse
import json
import shutil
import duckdb
import numpy as np
import pandas as pd
from spxv2.stage import ROOT,digest
from spxv2.calibration_run import verified,population
from spxv2.market_forward import run_forward

def audit(rebuild=False):
    db=duckdb.connect(config={'threads':2,'memory_limit':'1300MB'})
    daily=verified('daily.parquet')
    db.read_parquet(str(daily)).create_view('days')
    if rebuild:
        run_forward()
    source=ROOT/'runs/forward'
    months=[f'{y}{m:02d}' for y in range(2010,2023) for m in range(1,13)]
    counts=[]
    for m in months:
        for role in ('fit','score'):
            path=population(m,role)
            db.read_parquet(str(path)).create_view(role,replace=True)
            if rebuild:
                new=source/'partitions'/m/path.name
                if digest(new)!=digest(path):
                    db.read_parquet(str(new)).create_view('again',replace=True)
                    for left,right in [(role,'again'),('again',role)]:
                        if db.sql(f'select count(*) from (from {left} except all from {right})').fetchone()[0]:
                            raise ValueError('Rebuild differs from recorded panel '+m+' '+role)
        if db.sql('select count(*) from fit inner join score using(d,line)').fetchone()[0]:
            raise ValueError('A pair is in both roles')
        n=db.sql("""select count(*),count(*) filter(where role!='fit' or not compatible
            or weight<=0 or not isfinite(weight) or fwd<=0 or not isfinite(carry)
            or abs(carry-(rate-ln(fwd/spot)*365/days))>1e-10) from fit""").fetchone()
        k=db.sql("""select count(*),count(*) filter(where compatible),
            count(*) filter(where verdict='no_forward'),count(*) filter(where verdict in ('below','above')),
            count(*) filter(where role!='score' or compatible is distinct from (verdict in ('interior','boundary')))
            from score""").fetchone()
        if n[1] or k[4]:
            raise ValueError('Invalid fit or score eligibility')
        if db.sql("""with f as (select d,count(*) as a,sum(weight) as w from fit group by d),
            s as (select d,count(*) as b,count(*) filter(where compatible) as c from score group by d),
            ref as (select * from days where strftime(d,'%Y%m')='"""+m+"""')
            select count(*) from ref full join f using(d) full join s using(d)
            where retained_fit is null or coalesce(a,0)<>retained_fit or coalesce(b,0)<>score_total
            or coalesce(c,0)<>score_ok or abs(w-1)>1e-10""").fetchone()[0]:
            raise ValueError('Session denominator or weight mismatch '+m)
        counts.append([m,n[0],*k[:4]])
    if rebuild:
        shutil.copyfile(daily,source/'daily.parquet')
    db.close()
    return pd.DataFrame(counts,columns=['month','fit','score','compatible','no_forward','outside'])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--rebuild',action='store_true')
    print(audit(parser.parse_args().rebuild).iloc[:,1:].sum())
