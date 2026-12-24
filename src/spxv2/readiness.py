"""Private preparation evidence only. OpenAI Codex assisted."""
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from .stage import ROOT, digest

REFERENCE = '4d78979526bc5e28a2569899622075ad3cc305eeabcd71e9cc1e9660807bdfa5'


def fingerprint(paths):
    rows = {}
    snapshots = {}
    for path in paths:
        before = path.stat()
        key = path.name
        if key in rows or not path.is_file() or before.st_size <= 0:
            raise ValueError('Duplicate, empty or missing source')
        checksum = digest(path)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('Source changed during hashing')
        snapshots[path] = before
        rows[key] = dict(size=before.st_size, sha256=checksum)
    for path, old in snapshots.items():
        new = path.stat()
        if (old.st_dev, old.st_ino, old.st_size, old.st_mtime_ns, old.st_ctime_ns) != (
                new.st_dev, new.st_ino, new.st_size, new.st_mtime_ns, new.st_ctime_ns):
            raise ValueError('Source changed during inventory')
    return rows


def prepare():
    scope = json.loads((ROOT / 'config/scope.json').read_text())
    base = Path(os.environ.get('SPX_ARCHIVES', Path.home() / 'Desktop/DATA'))
    paths = [base / name for name in scope['sources']]
    paths.extend(ROOT / 'data' / name for name in scope['local'])
    folder = ROOT / 'runs' / 'inventory' / '00_protocol'
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.chmod(0o700)
    reference = folder / 'baseline.json'
    start = time.monotonic()
    rows = fingerprint(paths)
    if len(rows) != 9:
        raise ValueError('Unexpected source count')
    with TemporaryDirectory(dir=folder) as scratch:
        candidate = Path(scratch) / 'candidate'
        candidate.write_text(json.dumps(rows, sort_keys=True, indent=2))
        receipt = sha256(candidate.read_bytes()).hexdigest()
        if receipt != REFERENCE:
            raise ValueError('Source differs from recorded first inventory')
        try:
            os.link(candidate, reference)
        except FileExistsError:
            pass
        if candidate.read_bytes() != reference.read_bytes():
            raise ValueError('Source drift: review private baseline before proceeding')
    return dict(files=len(rows), bytes_checked=sum(r['size'] for r in rows.values()),
                receipt=receipt, elapsed_seconds=round(time.monotonic()-start, 2),
                free_gib=round(shutil.disk_usage(ROOT).free / 2**30, 2))
