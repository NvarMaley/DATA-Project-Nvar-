"""Build the released 2023 data bundle from authenticated sources. OpenAI Codex assisted."""
import argparse,csv,json,subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryDirectory
from spxv2.reserved_inputs import MONTHS,FILES,CONFIG,source_hashes,release_record
from spxv2.stage import ROOT,digest
from release14 import verify,MANIFEST

SOURCE=ROOT/'evidence/2023'
TARGET=ROOT/'runs/bundle23'

def build(sha,archives=None):
    if digest(MANIFEST)!=sha:raise PermissionError('Unexpected G1 record')
    rec=verify()
    if TARGET.exists():raise FileExistsError(TARGET)
    SOURCE.mkdir(parents=True,exist_ok=True)
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    if archives:
        for name,h in rec['archives'].items():
            if digest(archives/name)!=h:raise ValueError('Provider archive changed')
        with (SOURCE/'opening.jsonl').open('a') as f:
            print(json.dumps(dict(opened_at=datetime.now(timezone.utc).isoformat(),release=sha)),file=f)
        with ZipFile(archives/'ADA_OptionsDX_SPX_2018_2023.zip') as z:
            for i in range(1,5):
                name=f'spx_eod_2023q{i}.7z'
                member,=[s for s in z.namelist() if s.endswith('/raw/'+name)]
                data=z.read(member)
                if (SOURCE/name).exists():
                    if (SOURCE/name).read_bytes()!=data:raise ValueError('Archive differs on resume')
                else:
                    temp=SOURCE/(name+'.pending')
                    temp.write_bytes(data)
                    temp.replace(SOURCE/name)
        with ZipFile(archives/'ADA_data_complement_2026-12-07.zip') as z:
            member,=[s for s in z.namelist() if s.endswith('/gsw_nominal_yield_curve.csv')]
            lines=z.read(member).decode('utf-8-sig').splitlines()
        rows=csv.DictReader(lines[next(i for i,s in enumerate(lines) if s.startswith('Date,')):])
        with (SOURCE/'gsw.pending').open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames='Date BETA0 BETA1 BETA2 BETA3 TAU1 TAU2 SVENY01'.split(),extrasaction='ignore')
            w.writeheader()
            w.writerows(r for r in rows if '2022-12-01'<=r['Date']<'2024-01-01')
        if (SOURCE/'gsw.csv').exists() and digest(SOURCE/'gsw.pending')!=digest(SOURCE/'gsw.csv'):
            raise ValueError('Curve file differs on resume')
        (SOURCE/'gsw.pending').replace(SOURCE/'gsw.csv')
    with TemporaryDirectory(dir=TARGET.parent) as tmp:
        work=Path(tmp)/'bundle'
        work.mkdir()
        with (ROOT/'evidence/01/calendar.csv').open() as source,(work/'calendar.csv').open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=['day','status'],extrasaction='ignore')
            w.writeheader()
            w.writerows(r for r in csv.DictReader(source) if r['day'].startswith('2023-') and r['status']!='off_calendar')
        (work/'gsw.csv').write_bytes((SOURCE/'gsw.csv').read_bytes())
        for q in range(4):
            path=SOURCE/f'spx_eod_2023q{q+1}.7z'
            members=subprocess.check_output(['bsdtar','-tf',str(path)],text=True).splitlines()
            if sorted(members)!=['spx_eod_'+m+'.txt' for m in MONTHS[q*3:q*3+3]]:
                raise ValueError('Unexpected member list')
            for member in members:
                with (work/member.removeprefix('spx_eod_')).open('xb') as f:
                    subprocess.run(['bsdtar','-xOf',str(path),member],stdout=f,check=True)
        record=dict(stage='G1',approved=True,year=2023,freeze_sha256=sha,config_sha256=digest(CONFIG),
                    source_sha256=source_hashes(),files={name:digest(work/name) for name in sorted(FILES)})
        text=json.dumps(record,indent=2,sort_keys=True)+'\n'
        reference=SOURCE/'release.json'
        if archives and not reference.exists():
            with reference.open('x') as f:f.write(text)
        if reference.read_text()!=text:raise ValueError('Released inputs differ from frozen bundle')
        (work/'release.json').write_text(text)
        release_record(work/'release.json',digest(reference))
        work.rename(TARGET)
    return digest(reference)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sha256',required=True)
    p.add_argument('--archives',type=Path)
    a=p.parse_args()
    print('Market input release',build(a.sha256,a.archives))
