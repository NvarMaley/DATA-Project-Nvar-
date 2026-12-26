"""Package checked daily results, or restore them to an empty directory. Codex assisted."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
from hashlib import sha256
import argparse, json, io, gzip, shutil
import numpy as np
import pandas as pd
from spxv2.stage import ROOT, digest
import score23

MARKET = '8370771b7e2eca170c2e5fdc524b731e135e6736d5d9fae23127e2d6adc135a0'
TABLES = {'receipts.csv','sessions.csv','summary.csv','contrasts.csv'}
FOLDER = ROOT/'evidence/market23'

def tables(folder):
    done = json.loads((folder/'complete.json').read_text())
    if (done['stage']!='score23' or done['scheduled']!=250 or done['transfer'] is not True
        or done['proof']!=score23.signature() or done['release_sha256']!=MARKET
        or done['model_sha256']!=score23.market.SHA or set(done['files'])!=TABLES):
        raise ValueError('Wrong evaluation')
    for file,expected in done['files'].items():
        if digest(folder/file)!=expected:
            raise ValueError('Changed table '+file)
    rows = pd.read_csv(folder/'receipts.csv')
    if len(rows)!=250 or rows.date.tolist()!=sorted(set(rows.date)) or not rows.date.str.fullmatch(r'2023-\d\d-\d\d').all():
        raise ValueError('Invalid sessions')
    cal = pd.read_csv(ROOT/'evidence/01/calendar.csv')
    cal = cal[cal.day.str.startswith('2023-') & (cal.status!='off_calendar')]
    if rows.date.tolist()!=cal.day.tolist() or rows.source.tolist()!=cal.status.tolist():
        raise ValueError('Ledger differs from published calendar')
    return rows

def files(day):
    return [f'fits23/{m}/{day}.json.gz' for m in ('scalar','guarded')]+[
        f'score23/{m}/{day}.npz' for m in ('daily','transfer')]

def verify(folder=FOLDER, restore=None):
    from release14 import verify as gate
    gate()
    rows = tables(folder)
    proof = score23.signature()
    index = json.loads((folder/'archives.json').read_text())
    if set(index)!={f'2023-{m:02d}.zip' for m in range(1,13)}:
        raise ValueError('Incomplete year')
    daily = []
    prior = '2022-12-30'
    previous = score23.prior_params(None,prior,proof)
    for name in sorted(index):
        path = folder/name
        if digest(path)!=index[name]:
            raise ValueError('Archive checksum '+name)
        with ZipFile(path) as z:
            group = rows[rows.date.str.startswith(name[:7])]
            if group.empty or z.namelist()!=[f for d in group.date for f in files(d)]:
                raise ValueError('Unexpected archive inventory')
            for row in group.itertuples():
                names = files(row.date)
                blobs = [z.read(n) for n in names]
                hashes = [sha256(b).hexdigest() for b in blobs]
                if hashes[2:]!=[row.output_sha256,row.transfer_sha256] or row.prior!=prior:
                    raise ValueError('Wrong daily file or lag')
                current={}
                for m,blob in zip(('scalar','guarded'),blobs):
                    fit = json.loads(gzip.decompress(blob))
                    current[m]=fit['params']
                    if (fit['date'],fit['engine'],fit['release_sha256'],fit['status'])!=(
                            row.date,m,MARKET,getattr(row,m+'_status')):
                        raise ValueError('Wrong fit')
                for i,blob in enumerate(blobs[2:]):
                    with np.load(io.BytesIO(blob),allow_pickle=False) as zdata:
                        record=json.loads(str(zdata['receipt']))
                        if i and record['prior_params']!=previous:
                            raise ValueError('Wrong prior parameters')
                        if not i:
                            if record['params']!=current:
                                raise ValueError('Wrong numerical parameters')
                            current['mlp']=record['fit']['params']
                            mid,bid,ask,ok=[zdata[k] for k in ('mid','bid','ask','compatible')]
                            if len(mid)!=row.n_score or ok.sum()!=row.compatible or record['score_ready']!=row.score_ready:
                                raise ValueError('Quote inventory')
                            if len(set(zip(zdata['line'],zdata['side'])))!=len(mid):
                                raise ValueError('Duplicate line and side')
                        for panel in (('transfer',) if i else ('fixed','own')):
                            pred=zdata[panel]
                            for sample,mask in [('compatible',ok & row.score_ready),('all',np.ones(len(ok),bool))]:
                                stats=score23.stats(pred,mid,bid,ask,mask)
                                daily.append(dict(date=row.date,panel=panel,sample=sample,**stats))
                    if (record['date']!=row.date or record['release_sha256']!=MARKET
                        or record['proof']!=proof or record['model_sha256']!=score23.market.SHA
                        or record['fit_hashes']!=dict(zip(('scalar','guarded'),hashes[:2]))
                        or (i and record['prior']!=prior)):
                        raise ValueError('Wrong receipt')
                if restore:
                    for n,b in zip(names,blobs):
                        target=restore/n
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with target.open('xb') as f:
                            f.write(b)
                previous=current
                prior=row.date
    sessions=pd.DataFrame(daily)
    published=pd.read_csv(folder/'sessions.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(sessions,published,rtol=1e-10,atol=1e-9)
    print('Verified 500 fits and 500 daily and lagged prediction archives')

def package():
    source=ROOT/'runs'
    scores=source/'score23'
    rows=tables(scores)
    with TemporaryDirectory(dir=FOLDER.parent) as tmp:
        dst=Path(tmp)/'market23'
        dst.mkdir()
        for f in TABLES|{'complete.json'}:
            shutil.copyfile(scores/f,dst/f)
        index={}
        for month,group in rows.groupby(rows.date.str[:7]):
            path=dst/(month+'.zip')
            with ZipFile(path,'x') as z:
                for day in group.date:
                    for n in files(day):
                        z.writestr(ZipInfo(n),(source/n).read_bytes())
            if path.stat().st_size>40_000_000:
                raise ValueError('Split this month before publication')
            index[path.name]=digest(path)
        (dst/'archives.json').write_text(json.dumps(index,indent=2,sort_keys=True)+'\n')
        verify(dst)
        if FOLDER.exists():
            raise FileExistsError(FOLDER)
        dst.rename(FOLDER)

def restore_to(target):
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'restored'
        verify(FOLDER,restore=stage)
        for f in TABLES|{'complete.json'}:
            shutil.copyfile(FOLDER/f,stage/'score23'/f)
        stage.rename(target)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--pack',action='store_true')
    group.add_argument('--restore',type=Path)
    args=parser.parse_args()
    if args.pack:
        package()
    elif args.restore:
        restore_to(args.restore)
    else:
        verify()
