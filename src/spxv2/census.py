"""Restricted date-only census of development and validation. OpenAI Codex assisted."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json
import os
import subprocess
from .stage import ROOT, digest
from .calendar import unique_mapping


def allow(months, log):
    valid = {f'{year}{month:02d}' for year in range(2010, 2023) for month in range(1, 13)}
    ok = bool(months) and set(months) <= valid and len(months) == len(set(months))
    with log.open('a') as stream:
        stream.write(json.dumps(dict(months=months, allowed=ok, utc=datetime.now(timezone.utc).isoformat())) + '\n')
    if not ok:
        raise PermissionError('Reserved or unknown partition')


def count_archive(path, months, log, expected):
    allow(months, log)
    if path.parent.parent.resolve() != log.parent.resolve() or path.parent.is_symlink():
        raise PermissionError('Unexpected scratch directory')
    if path.is_symlink() or path.name != 'sealed.7z' or not path.is_file():
        raise PermissionError('Invalid scratch file')
    if digest(path) != expected:
        raise ValueError('Scratch payload changed')
    profile = ('(version 1)(allow default)(deny network*)(deny file-write*)'
               '(deny file-read* (require-all (require-any (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/opt")) (require-not (literal '
               + json.dumps(str(path.resolve())) + '))))')
    isolated = ['/usr/bin/sandbox-exec', '-p', profile]
    if subprocess.run(isolated + ['/usr/bin/head', '-c', '1', ROOT / 'config/scope.json'],
                      capture_output=True).returncode == 0:
        raise RuntimeError('Sandbox bypass')
    members = subprocess.check_output(isolated + ['/usr/bin/bsdtar', '-tf', path], text=True).splitlines()
    if sorted(members) != sorted('spx_eod_' + m + '.txt' for m in months):
        raise ValueError('Unexpected inner directory')
    counts = Counter()
    for member in members:
        with subprocess.Popen(isolated + ['/usr/bin/bsdtar', '-xOf', path, member], stdout=subprocess.PIPE) as proc:
            try:
                header = proc.stdout.readline().strip().split(b',')
                if len(header) != 33 or header[2].strip() != b'[QUOTE_DATE]':
                    raise ValueError('Schema changed')
                for line in proc.stdout:
                    if not line.strip():
                        continue
                    if line.count(b',') != 32:
                        raise ValueError('Unexpected row width')
                    day = line.split(b',', 3)[2].strip().decode('ascii')
                    if date.fromisoformat(day).strftime('%Y%m') != member[8:14]:
                        raise ValueError('Wrong month')
                    counts[day] += 1
            except BaseException:
                proc.kill()
                raise
        if proc.returncode:
            raise ValueError('Decompression failure')
    return counts


def census(folder, receipt):
    scope = json.loads((ROOT / 'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT / 'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Restricted adapter only')
    raw = (folder / ('catalogue-' + receipt + '.json')).read_bytes()
    if sha256(raw).hexdigest() != receipt:
        raise ValueError('Catalogue drift')
    rows = json.loads(raw, object_pairs_hook=unique_mapping)
    root = Path(os.environ.get('SPX_ARCHIVES', Path.home() / 'Desktop/DATA'))
    if len(rows) != 22 or sorted(m for row in rows.values() for m in row['months']) != [
            f'{y}{m:02d}' for y in range(2010, 2024) for m in range(1, 13)]:
        raise ValueError('Unexpected month population')
    counts = Counter()
    log = folder / 'access.jsonl'
    def stage(pair):
        key, row = pair
        try:
            allow(row['months'], log)
        except PermissionError:
            if all(m.startswith('2023') for m in row['months']):
                return Counter()
            raise
        if row['source'] not in scope['sources'][:2] or Path(row['member']).name != key:
            raise PermissionError('Unlisted source')
        if (root / row['source']).is_symlink() or digest(root / row['source']) != row['parent']:
            raise ValueError('Untrusted container')
        with ZipFile(root / row['source']) as pack, TemporaryDirectory(dir=folder) as tmp:
            blob = pack.read(row['member'])
            if sha256(blob).hexdigest() != row['sha256']:
                raise ValueError('Payload drift')
            path = Path(tmp) / 'sealed.7z'
            path.write_bytes(blob)
            return count_archive(path, row['months'], log, row['sha256'])

    with ThreadPoolExecutor(max_workers=3) as pool:
        for partial in pool.map(stage, sorted(rows.items())):
            counts.update(partial)

    return counts
