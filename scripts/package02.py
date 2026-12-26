"""Package only historical pretest members and receipts. OpenAI Codex assisted."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import csv
import json
from shutil import copyfile
import subprocess
import argparse
import duckdb
import pandas as pd
from spxv2.stage import digest, ROOT


def package(work, archive_root, catalogue, sessions, target):
    if not __debug__:
        raise RuntimeError('Assertions required')
    target.mkdir(parents=True,exist_ok=False)
    (target/'source').mkdir()
    names = {f'{year}{month:02d}' for year in range(2010,2023) for month in range(1,13)}
    quotes = work/'runs/quotes'
    sources, histories = {}, {}
    inventory = pd.read_csv(sessions).query("day<'2023-01-01'")
    scheduled = pd.read_csv(ROOT/'evidence/01/calendar.csv').query("day<'2023-01-01'")
    fields = ['day','period','status']
    assert inventory[fields].equals(scheduled[fields])
    inventory.to_csv(target/'sessions.csv',index=False)
    for filename in ['summary.json','checks.csv','manifest.csv','discounts.csv','curve_inputs.parquet']:
        copyfile(quotes/filename,target/filename)
    db = duckdb.connect(config={'threads':1})
    db.execute("COPY (SELECT quote_date,close FROM read_parquet(?) WHERE quote_date >= DATE '2009-12-01' AND quote_date < DATE '2023-01-01' ORDER BY quote_date) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
               [str(target/'prior_vix.parquet'),str(work/'data/market/vix_cboe.parquet')])
    db.execute("COPY (SELECT * FROM read_csv(?,header=true)) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
               [str(target/'breakdown.parquet'),str(quotes/'breakdown.csv')])
    db.close()
    extra = archive_root/'ADA_data_complement_2026-12-07.zip'
    assert digest(extra)==json.loads((target/'summary.json').read_text())['curve_hash']
    with ZipFile(extra) as z:
        curve, = [x for x in z.namelist() if x.endswith('/gsw_nominal_yield_curve.csv')]
        lines = z.read(curve).decode('utf-8-sig').splitlines()
    rows = csv.DictReader(lines[next(i for i,s in enumerate(lines) if s.startswith('Date,')):])
    fields = 'Date BETA0 BETA1 BETA2 BETA3 TAU1 TAU2 SVENY01'.split()
    with (target/'gsw.csv').open('w',newline='') as out:
        writer = csv.DictWriter(out,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(r for r in rows if '2009-12-01'<=r['Date']<'2023-01-01')
    for key,row in sorted(json.loads(catalogue.read_text()).items()):
        if not set(row['months'])<=names:
            continue
        assert row['months'] and Path(row['member']).name==key
        with ZipFile(archive_root/row['source']) as pack:
            data = pack.read(row['member'])
        assert sha256(data).hexdigest()==row['sha256'] and len(data)==row['size']
        with TemporaryDirectory() as directory:
            path = Path(directory)/'quotes.7z'
            path.write_bytes(data)
            members = subprocess.check_output(['bsdtar','-tf',str(path)],text=True).splitlines()
            assert sorted(members)==sorted('spx_eod_'+m+'.txt' for m in row['months'])
        row['parts'] = []
        size = 40000000
        for pos in range(0,len(data),size):
            name = f'source/{key}.{pos//size:02d}'
            (target/name).write_bytes(data[pos:pos+size])
            row['parts'].append(name)
        sources[key] = row
        for m in row['months']:
            assert m not in histories
            history = json.loads((quotes/'monthly'/m/'receipt.json').read_text())
            assert history['meta']['archive']==key and history['meta']['source']==row['source']
            assert history['meta']['member']=='spx_eod_'+m+'.txt'
            histories[m] = history
    assert set(histories)==names and len(sources)==18
    for name,rows in [('archives',sources),('months',histories)]:
        (target/(name+'.json')).write_text(json.dumps(rows,sort_keys=True,indent=2)+'\n')
    hashes = {p.relative_to(target).as_posix():digest(p) for p in target.rglob('*') if p.is_file()}
    (target/'hashes.json').write_text(json.dumps(hashes,sort_keys=True,indent=2)+'\n')
    print('Verified files',len(hashes),'sha256',digest(target/'hashes.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('work','archive_root','catalogue','sessions','target'):
        parser.add_argument(arg,type=Path)
    package(**vars(parser.parse_args()))
