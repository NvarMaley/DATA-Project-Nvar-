"""Replicate the 2022H2 overlap audit with local provider archives. OpenAI Codex assisted."""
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
from spy19 import PREFIX,sha


def check(data):
    with zipfile.ZipFile(data/'ADA_data_figees_2026-12-07.zip') as base, zipfile.ZipFile(
            data/'ADA_SPY_2008_2025.zip') as spy:
        source='ADA_data_figees/raw/'
        raw=base.read(source+'stocks_sample_2022H2.zip')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            stock=pd.read_csv(z.open('day_by_symbol/SPY_day.csv'),usecols=['date','close','dividend'])
        mirror=pd.read_csv(spy.open(PREFIX+'spy_underlying_daily.csv'))
        d=stock.merge(mirror,on='date',validate='1:1')
        rec=dict(stock_sha=sha(raw),days=len(d),max_spot_gap=float(abs(d.close_x-d.close_y).max()),
                 max_cash_gap=float(abs(d.dividend.fillna(0)-d.dividend_amount).max()),
                 ex_dates=d.loc[d.dividend_amount>0,'date'].tolist())
        if rec['ex_dates']!=['2022-09-16','2022-12-16'] or d[['close_x','close_y','dividend_amount']].isna().any().any():
            raise ValueError('Missing stock reference or cash dates')
        if len(d)!=127 or rec['max_spot_gap']>.011 or rec['max_cash_gap']>.001:
            raise ValueError('Raw share mismatch')
        raw=base.read(source+'options_sample_2022H2.zip')
        rec['quote_sha']=sha(raw)
        with tempfile.TemporaryDirectory() as temp:
            ref=Path(temp)/'ref.csv'
            panel=Path(temp)/'options.parquet'
            panel.write_bytes(spy.read(PREFIX+'raw/options_2022.parquet'))
            expected=json.loads(spy.read(PREFIX+'integrity.json'))['years']['2022']['sha256']
            if sha(panel.read_bytes())!=expected:
                raise ValueError('Changed source year')
            with zipfile.ZipFile(io.BytesIO(raw)) as z, ref.open('wb') as f:
                f.write(b'contract,day,bid,ask,style,settlement\n')
                for path in sorted(n for n in z.namelist() if n.startswith('day_by_date/') and n.endswith('.csv')):
                    with z.open(path) as stream:
                        head=stream.readline().decode().strip().split(',')
                        ix=[head.index(n) for n in ['contract','quote_date','bid','ask','style','settlement_time']]
                        for line in stream:
                            if line.startswith(b'SPY') and b',SPY,' in line:
                                cols=line.split(b',')
                                f.write(b','.join(cols[i] for i in ix)+b'\n')
            con=duckdb.connect(config={'threads':2,'memory_limit':'450MB'})
            count,matched,within,style,pm,unique=con.execute("""SELECT count(*),count(s.contract_id),
                count_if(abs(r.bid+r.ask-s.bid-s.ask)<.03),count_if(r.style='A'),
                count_if(r.settlement='PM'),count(distinct (r.day,r.contract))
                FROM read_csv_auto(?) r LEFT JOIN read_parquet(?) s ON
                r.contract=s.contract_id AND r.day=s.date::DATE WHERE r.bid>0 AND r.ask>=r.bid""",
                [str(ref),str(panel)]).fetchone()
            joined="""WITH a AS (SELECT * FROM read_csv_auto(?) WHERE bid>0 AND ask>=bid),
              b AS (SELECT * FROM read_parquet(?) WHERE date BETWEEN '2022-07-01' AND '2022-12-31')
              SELECT count_if(a.contract IS NULL),count_if(a.contract IS NULL AND b.bid>0 AND b.ask>=b.bid),
              count_if(a.bid=b.bid AND a.ask=b.ask),max(abs(a.bid-b.bid)),max(abs(a.ask-b.ask)),
              max(CASE WHEN b.contract_id IS NULL THEN a.contract END),
              max(CASE WHEN b.contract_id IS NULL THEN a.day::VARCHAR END)
              FROM a FULL OUTER JOIN b ON a.contract=b.contract_id AND a.day=b.date::DATE"""
            extra,extra_valid,equal,bd,ad,missing,date=con.execute(joined,[str(ref),str(panel)]).fetchone()
            rec.update(mirror_extra=extra,mirror_extra_valid=extra_valid,equal_bid_and_ask=equal,
                       max_bid_gap=bd,max_ask_gap=ad,missing_reference_id=missing,missing_date=date)
            if style!=count or pm!=count or missing is None or equal!=matched or extra_valid!=0:
                raise ValueError('Check style, settlement and orphan counts')
            con.close()
            rec.update(valid=count,matched=matched,within_015=within,american=style,pm=pm,unique=unique)
            if (count,matched,within,unique)!=(1003911,1003910,1003910,1003911):
                raise ValueError(rec)
        return rec


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=check(a.data)
    print(d)
    with tempfile.NamedTemporaryFile(dir=a.out.parent) as f:
        f.write(json.dumps(d,indent=2).encode())
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name,a.out)
