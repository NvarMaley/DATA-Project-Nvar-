"""Pack a previously completed 2010–22 calibration run, never a held-out run. Codex assisted."""
from pathlib import Path
import argparse
import gzip
import json
from shutil import copyfile
from zipfile import ZipFile, ZipInfo
import duckdb
import pandas as pd
from spxv2.stage import digest


def pack(forward, ledger, transfers, curves, target):
    target.mkdir(parents=True, exist_ok=False)
    db = duckdb.connect(config={'threads':1})
    calendar = db.read_parquet(str(forward/'daily.parquet')).order('d').df()
    calendar['d'] = calendar.d.astype(str)
    assert calendar.d.between('2010-01-01','2022-12-31').all()
    days = calendar[calendar.source_status!='off_calendar'].reset_index(drop=True)
    assert len(days)==3272 and days.d.is_unique
    history = db.read_parquet(str(curves)).project('d, obs, lag_vix, regime').filter(
        "d >= date '2020-01-01' and d < date '2023-01-01'").order('d').df()
    assert history.d.astype(str).tolist()==days.loc[days.period=='validation','d'].tolist()
    assert (history.obs.isna() | (history.obs<history.d)).all()
    history.to_csv(target/'regime.csv',index=False)
    copyfile(forward/'daily.parquet',target/'daily.parquet')
    complete = json.loads((forward/'complete.json').read_text())
    proof = None
    manifest = dict(source={}, files={}, days={})
    (target/'receipts').mkdir()
    for month, block in days.groupby(days.d.str.replace('-','').str[:6]):
        folder = forward/'partitions'/month
        assert digest(folder/'evidence.json') == complete['outputs'][month]
        files = json.loads((folder/'evidence.json').read_text())['files']
        dest = target/'inputs'/month
        dest.mkdir(parents=True)
        hashes = {}
        for role in ('fit','score'):
            path = folder/(role+'.parquet')
            assert digest(path)==files[path.name]
            table = db.read_parquet(str(path))
            assert table.filter("d is null or strftime(d,'%Y%m')!='"+month+
                "' or role is distinct from '"+role+"' or first_reason is distinct from 'eligible'").count('*').fetchone()[0]==0
            copyfile(path,dest/path.name)
            hashes[role] = digest(dest/path.name)
            assert hashes[role]==files[path.name]
        with ZipFile(target/'receipts'/(month+'.zip'),'x') as out:
            for row in block.itertuples():
                day = row.d
                for engine in ('scalar','guarded'):
                    name = engine+'/'+day+'.json.gz'
                    path = ledger/name
                    blob = path.read_bytes()
                    payload = gzip.decompress(blob)
                    assert b'/Users/' not in payload and b'/home/' not in payload
                    obj = json.loads(payload)
                    if proof is None:
                        proof = obj['proof']
                        assert proof['daily.parquet']==digest(target/'daily.parquet')
                        assert proof['complete.json']==digest(forward/'complete.json')
                    assert (obj['proof'],obj['date'],obj['engine'],obj['period'],obj['variant'],obj['inputs'])==(
                        proof,day,engine,row.period,'base',hashes)
                    assert obj['n']==row.retained_fit and len(obj['starts'])==3*int(row.fit_ready)
                    out.writestr(ZipInfo(name),blob)
                    manifest['days'][name] = digest(path)
                    if row.period=='validation':
                        old = days.iloc[row.Index-1].d
                        lag = transfers/name
                        held = json.loads(gzip.decompress(lag.read_bytes()))
                        assert held['prior']==old and held['source']==[digest(path),digest(ledger/engine/(old+'.json.gz'))]
                        out.writestr(ZipInfo('transfer/'+name),lag.read_bytes())
                        manifest['days']['transfer/'+name] = digest(lag)
        print(month,len(block),flush=True)
    manifest['source'] = proof
    for path in sorted(target.rglob('*')):
        if path.is_file():
            manifest['files'][path.relative_to(target).as_posix()] = digest(path)
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    db.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('forward','ledger','transfers','curves','target'):
        parser.add_argument(arg,type=Path)
    pack(**vars(parser.parse_args()))
