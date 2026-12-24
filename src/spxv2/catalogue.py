"""Opaque archive verification only. OpenAI Codex assisted."""
import json
import os
from hashlib import file_digest, sha256
from pathlib import Path
from zipfile import ZipFile
from .stage import ROOT, digest
from .calendar import unique_mapping


def verify_catalogue(folder):
    payload = (folder / 'private_calendar.json').read_bytes()
    if sha256(payload).hexdigest() != folder.name:
        raise ValueError('Calendar receipt changed')
    audit = json.loads(payload, object_pairs_hook=unique_mapping)
    scope = json.loads((ROOT / 'config/scope.json').read_text())
    base = Path(os.environ.get('SPX_ARCHIVES', Path.home() / 'Desktop/DATA'))
    inventory = audit['inventory']
    months = audit['month_files']
    expected = {f'{y}{m:02d}' for y in range(2010, 2024) for m in range(1, 13)}
    if len(inventory) != 22 or set(months) != expected or set(months.values()) != set(inventory):
        raise ValueError('Incomplete ownership')
    rows = {}
    for name in scope['sources'][:2]:
        path = base / name
        parent = digest(path)
        with ZipFile(path) as pack:
            for member in pack.infolist():
                key = Path(member.filename).name
                if not key.lower().endswith('.7z'):
                    continue
                item = inventory[key]
                if key in rows or item['parent'] != parent or member.file_size != item['size']:
                    raise ValueError('Duplicate, misplaced or resized archive')
                with pack.open(member) as stream:
                    actual = file_digest(stream, 'sha256').hexdigest()
                if actual != item['declared_sha256'].lower():
                    raise ValueError('Internal SHA-256 mismatch')
                rows[key] = dict(source=name, member=member.filename, size=member.file_size,
                                 parent=parent, sha256=actual,
                                 months=sorted(m for m in months if months[m] == key))
        if digest(path) != parent:
            raise ValueError('Container changed')
    if set(rows) != set(inventory) or len({v['sha256'] for v in rows.values()}) != 22:
        raise ValueError('Missing or repeated content')
    content = json.dumps(rows, sort_keys=True, indent=2).encode()
    stamp = sha256(content).hexdigest()
    out = folder / ('catalogue-' + stamp + '.json')
    if not out.exists():
        with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400), "wb") as stream:
            stream.write(content)
    if out.read_bytes() != content:
        raise ValueError('Private catalogue altered')
    out.chmod(0o400)
    return dict(archives=len(rows), months=len(months), matched_hashes=len(rows),
                inner_extractions=0, receipt=stamp)
