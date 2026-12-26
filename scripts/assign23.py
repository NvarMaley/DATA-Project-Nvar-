"""Partition the released market panels into auditable daily tasks. OpenAI Codex assisted."""
from pathlib import Path
import argparse,json
import duckdb
from spxv2.stage import ROOT,digest
from spxv2.reserved_inputs import DEST,release_record
from reserved15 import signature,assignment

PANELS=ROOT/'runs/panels23'
def build(release,key):
    from release14 import verify,MANIFEST
    verify()
    if release_record(release,key).get('freeze_sha256')!=digest(MANIFEST):
        raise PermissionError('Release does not reference this freeze')
    report=json.loads((DEST/'complete.json').read_text())
    if report['release_sha256']!=key:raise ValueError('Changed release')
    required={'daily.parquet'}|{f'partitions/2023{i:02}/{role}.parquet' for role in ('fit','score') for i in range(1,13)}
    if not required.issubset(report['files']):raise ValueError('Incomplete monthly file register')
    for name,h in report['files'].items():
        if digest(DEST/name)!=h:raise ValueError(name)
    db=duckdb.connect(config={'threads':1})
    days=db.read_parquet(str(DEST/'daily.parquet')).filter("source_status!='off_calendar'").order('d').df()
    if len(days)!=250 or not days.d.is_unique:raise ValueError("Calendar mismatch")
    tasks=[]
    if PANELS.exists():raise FileExistsError(PANELS)
    from tempfile import mkdtemp
    staging=Path(mkdtemp(dir=PANELS.parent,prefix='panels23-'))
    for row in days.itertuples():
        day=str(row.d)[:10]
        path=staging/day
        path.mkdir()
        inputs={}
        for role in ('fit','score'):
            table=DEST/'partitions'/day[:7].replace('-','')/(role+'.parquet')
            dest=path/table.name
            db.execute("copy (select * from read_parquet(?) where d=?::date order by line,side) to ? (format parquet, compression zstd)",[str(dest),str(table),day])
            inputs[role]=digest(dest)
        for engine in ('scalar','guarded'):
            tasks.append(dict(date=day,engine=engine,source_status=row.source_status,retained_fit=int(row.retained_fit),
                              score_total=int(row.score_total),score_ok=int(row.score_ok),inputs=inputs))
    target=staging/'tasks.json'
    target.write_text(json.dumps(dict(stage='G1',approved=True,year=2023,release_sha256=key,proof=signature(),tasks=tasks),sort_keys=True))
    assignment(target,digest(target))
    key=digest(target)
    staging.rename(PANELS)
    print('Tasks',len(tasks),'SHA-256',key)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--release',type=Path,required=True)
    ap.add_argument('--sha256',required=True)
    a=ap.parse_args()
    build(a.release,a.sha256)
