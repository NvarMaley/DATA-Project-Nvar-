"""SPY universe audit and point-in-time model inputs. OpenAI Codex assisted."""
import argparse
import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'extensions/inputs/19'
PREFIX='ADA_SPY_2008_2025/'
YEARS=list(range(2008,2026))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def phase(y):
    return 'fit' if y<=2019 else 'validation' if y<=2022 else 'embargo' if y==2023 else 'evaluation'


def annual(z,year,con,work):
    meta=json.loads(z.read(PREFIX+'integrity.json'))['years'][str(year)]
    raw=z.read(PREFIX+'raw/'+meta['file'])
    if sha(raw)!=meta['sha256']:
        raise ValueError('Annual data digest')
    with tempfile.NamedTemporaryFile(dir=work,suffix='.parquet') as f:
        f.write(raw)
        f.flush()
        con.read_parquet(f.name).create_view('surface',replace=True)
        frame=con.sql("""SELECT date,type,count(*) AS n,
          count(distinct contract_id) AS unique_ids,
          count_if(symbol != 'SPY' OR year(date::DATE) != %d) AS wrong,
          count_if(bid>0 AND ask>=bid AND strike>0 AND expiration>=date
            AND type in ('call','put')) AS basic,
          count_if(contract_id != 'SPY'||strftime(expiration::DATE,'%%y%%m%%d')||
            upper(left(type,1))||lpad(round(strike*1000)::BIGINT::VARCHAR,8,'0')) AS irregular,
          count_if(expiration=date) AS same_day,
          count_if(expiration>'2025-12-12') AS censored
          FROM surface GROUP BY date,type ORDER BY date,type"""%year).df()
        con.execute('DROP VIEW surface')
    if (frame.n.sum()!=meta['rows'] or frame.basic.sum()!=meta['valid_bid_ask_strike_and_expiry']
        or frame.wrong.sum()!=0 or (frame.n!=frame.unique_ids).any()):
        raise ValueError(f'Integrity check failed for {year}')
    frame['year']=year
    frame['phase']=phase(year)
    return frame,meta['sha256']


def universe(archive,other,out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True,parents=True)
    stage=Path(tempfile.mkdtemp(dir=out.parent))
    con=duckdb.connect(config={'threads':2,'memory_limit':'550MB'})
    with zipfile.ZipFile(archive) as z,zipfile.ZipFile(other) as rates:
        raw=z.read(PREFIX+'spy_underlying_daily.csv')
        curve=rates.read('ADA_data_complement_2026-12-07/raw/gsw_nominal_yield_curve.csv')
        d=pd.read_csv(io.BytesIO(raw),parse_dates=['date']).sort_values('date')
        if not d.date.is_unique or not (d.close>0).all() or not (d.split_coefficient==1).all():
            raise ValueError('Review share basis')
        d['vol']=np.log((d.close+d.dividend_amount)/d.close.shift()).shift().rolling(21).std()*np.sqrt(252)
        rates=pd.read_csv(io.BytesIO(curve),skiprows=9,usecols=['Date','SVENY01'],parse_dates=['Date'])
        rates=rates.dropna().sort_values('Date').rename(columns={'Date':'rate_day'})
        d=pd.merge_asof(d,rates,left_on='date',right_on='rate_day',allow_exact_matches=False)
        d['r']=d.SVENY01/100
        d['rate_lag']=(d.date-d.rate_day).dt.days
        d['year']=d.date.dt.year
        d['cash']=d.dividend_amount.gt(0)
        for q in range(1,5):
            m=d.cash & d.date.dt.quarter.eq(q)
            d[f'q{q}']=d.dividend_amount.where(m).ffill().shift()
            d[f'vintage{q}']=d.date.where(m).ffill().shift()
        d=d[d.year>=2008].copy()
        if not all((d[k]<d.date).all() for k in ['rate_day']+[f'vintage{q}' for q in range(1,5)]):
            raise ValueError('Missing or noncausal proxy')
        if not (d.vol>0).all() or d.rate_lag.max()>10:
            raise ValueError('Check dates and volatility')
        d['date']=d.date.dt.strftime('%Y-%m-%d')
        d['next']=d.date.shift(-1)
        d.loc[d.index[-1],'next']='2025-12-15'
        d.drop(columns=['open','high','low','adjusted_close','volume','SVENY01']).to_csv(stage/'clock.csv',index=False)
        records=[]
        hashes={'stock':sha(raw),'curve':sha(curve)}
        for year in YEARS:
            f,hashes[str(year)]=annual(z,year,con,stage)
            print(year,f.n.sum(),flush=True)
            records.append(f)
        frame=pd.concat(records,ignore_index=True)
        frame['spot_missing']=~frame.date.isin(d.date)
        frame.to_csv(stage/'dates.csv',index=False)
        a=frame.groupby(['year','phase'],as_index=False).agg(rows=('n','sum'),basic=('basic','sum'),
            dates=('date','nunique'),irregular=('irregular','sum'),same_day=('same_day','sum'),censored=('censored','sum'))
        a['missing_stock_rows']=frame.n.where(frame.spot_missing,0).groupby(frame.year).sum().to_numpy()
        a['cash_events']=d.groupby('year').cash.sum().to_numpy()
        a['max_rate_age']=d.groupby('year').rate_lag.max().to_numpy()
        a['verified_cash_notices']=0
        a['verified_deliverables']=0
        a.to_csv(stage/'checks.csv',index=False)
        if a.rows.sum()!=24681665 or a.dates.sum()!=4514 or a.basic.sum()!=22920896:
            raise ValueError('Population drift')
        (stage/'receipt.json').write_text(json.dumps(dict(sources=hashes,files={p.name:sha(p.read_bytes())
            for p in stage.glob('*.csv')}),indent=2))
        os.rename(stage,out)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('data',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    universe(args.data/'ADA_SPY_2008_2025.zip',args.data/'ADA_data_complement_2026-12-07.zip',args.out)
