"""Bounded extraction of the pretest SPX panel. OpenAI Codex assisted."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import subprocess
from .stage import ROOT,digest

SOURCE = ROOT/'evidence/02'
MONTHS = {f'{year}{m:02d}' for year in range(2010,2023) for m in range(1,13)}
RECEIPT = '24aa9e3b5c1b37c2a0ad98cdf2c473d7a74b331fa268268fe3f06c4ead394a41'
if digest(SOURCE/'hashes.json')!=RECEIPT:
    raise ValueError('Unexpected quote manifest')
HASHES = json.loads((SOURCE/'hashes.json').read_text())


def verified(name):
    if name not in HASHES:
        raise PermissionError('Unknown input')
    path = SOURCE/name
    if path.is_symlink() or digest(path)!=HASHES[name]:
        raise ValueError('Quote file changed '+name)
    return path


def allow(months,log):
    ok = bool(months) and set(months)<=MONTHS and len(months)==len(set(months))
    with log.open('a') as stream:
        stream.write(json.dumps(dict(months=months,allowed=ok,utc=datetime.now(timezone.utc).isoformat()))+'\n')
    if not ok:
        raise PermissionError('Reserved or unknown partition')


def verify_sources():
    """Validate the historical archive inventory and monthly provenance before extraction."""
    for name in HASHES:
        if not name.startswith('source/'):
            verified(name)
    rows = json.loads(verified('archives.json').read_text())
    records = json.loads(verified('months.json').read_text())
    if set(records)!=MONTHS or len(rows)!=18:
        raise ValueError('Wrong historical scope')
    seen = set()
    parts = set()
    for key,row in rows.items():
        if Path(row['member']).name!=key or sorted(row['months'])!=sorted(set(row['months'])):
            raise ValueError('Archive identity')
        if not row['months'] or not set(row['months'])<=MONTHS or seen.intersection(row['months']):
            raise PermissionError('Overlapping or unexpected archive month')
        seen.update(row['months'])
        h = sha256()
        size = 0
        for i,name in enumerate(row['parts']):
            if name!=f'source/{key}.{i:02d}' or name in parts:
                raise ValueError('Unexpected archive segment')
            parts.add(name)
            part = verified(name)
            size += part.stat().st_size
            with part.open('rb') as stream:
                for block in iter(lambda:stream.read(1024**2),b''):
                    h.update(block)
        if size!=row['size'] or h.hexdigest()!=row['sha256']:
            raise ValueError('Archive reconstruction failed')
        for m in row['months']:
            meta = records[m]['meta']
            if (meta['archive'],meta['source'],meta['member'])!=(key,row['source'],'spx_eod_'+m+'.txt'):
                raise ValueError('Monthly lineage mismatch')
    if seen!=MONTHS or parts!={n for n in HASHES if n.startswith('source/')}:
        raise ValueError('Incomplete archive coverage')
    return rows,records


def extract(rows,records,months,output):
    """Unpack one authenticated archive at a time in a fresh temporary directory."""
    allow(months,output/'reads.jsonl')
    tool = shutil.which('bsdtar')
    if tool is None:
        raise RuntimeError('The optional full rebuild needs bsdtar from libarchive-tools')
    for row in rows.values():
        todo = sorted(set(months).intersection(row['months']))
        if not todo:
            continue
        allow(row['months'],output/'reads.jsonl')
        with TemporaryDirectory(dir=output) as tmp:
            folder = Path(tmp)
            pack = folder/'quotes.7z'
            with pack.open('xb') as stream:
                for name in row['parts']:
                    with verified(name).open('rb') as part:
                        shutil.copyfileobj(part, stream)
            if digest(pack)!=row['sha256']:
                raise ValueError('Unexpected archive payload')
            listed = subprocess.check_output([tool,'-tf',str(pack)],text=True).splitlines()
            expected = ['spx_eod_'+m+'.txt' for m in row['months']]
            if sorted(listed)!=sorted(expected):
                raise ValueError('Unregistered archive members')
            requested = ['spx_eod_'+m+'.txt' for m in todo]
            subprocess.run([tool,'-xf',str(pack),'-C',str(folder),*requested],check=True)
            for m in todo:
                meta = records[m]['meta']
                source = folder/meta['member']
                if source.is_symlink() or digest(source)!=meta['sha256']:
                    raise ValueError('Corrupt monthly text')
                path = folder/(m+'.txt')
                source.replace(path)
                yield m,path
