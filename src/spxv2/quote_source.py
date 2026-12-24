"""Restricted adapter for licensed SPX inputs. OpenAI Codex assisted."""
from .census import (ROOT, allow, digest, Path, json, subprocess, TemporaryDirectory,
                     ZipFile, sha256, os, ThreadPoolExecutor, unique_mapping)
from datetime import date

def directory(path, months, log, expected):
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

    return isolated, members


def extract(folder, receipt, output):
    scope = json.loads((ROOT / 'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT / 'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Closed evaluation required')
    payload = (folder / ('catalogue-' + receipt + '.json')).read_bytes()
    if sha256(payload).hexdigest() != receipt:
        raise ValueError('Receipt changed')
    rows = json.loads(payload, object_pairs_hook=unique_mapping)
    root = Path(os.environ.get('SPX_ARCHIVES', Path.home() / 'Desktop/DATA'))
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    log = output / 'attempts.jsonl'

    def stage(item):
        key, row = item
        try:
            allow(row['months'], log)
        except PermissionError:
            if row['months'] and all(m.startswith('2023') for m in row['months']):
                return {}
            raise
        if row['source'] not in scope['sources'][:2] or Path(row['member']).name != key:
            raise PermissionError('Unknown input')
        source = root / row['source']
        if source.is_symlink() or digest(source) != row['parent']:
            raise ValueError('Container drift')
        result = {}
        with ZipFile(source) as pack, TemporaryDirectory(dir=output) as tmp:
            path = Path(tmp) / 'sealed.7z'
            path.write_bytes(pack.read(row['member']))
            isolated, members = directory(path, row['months'], log, row['sha256'])
            for member in members:
                month = member[8:14]
                allow([month], log)
                dest = output / (month + '.txt')
                if dest.is_symlink():
                    raise PermissionError('Unexpected link')
                scratch = Path(tmp) / 'pending'
                with scratch.open('xb') as stream:
                    subprocess.run(isolated + ['/usr/bin/bsdtar','-xOf',path,member],
                                   stdout=stream, check=True)
                with scratch.open('rb') as stream:
                    header = stream.readline().strip()
                    for line in stream:
                        if line.strip() and date.fromisoformat(line.split(b',',3)[2].strip().decode()).strftime('%Y%m') != month:
                            raise PermissionError('Mixed dates')
                result[month] = dict(archive=key, source=row['source'], member=member,
                                     header=header.decode(), sha256=digest(scratch))
                scratch.replace(dest)
        return result

    records = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(stage, sorted(rows.items())):
            if set(records) & set(batch):
                raise ValueError('Duplicate month')
            records.update(batch)
    if len(records) != 156:
        raise ValueError('Incomplete census')
    (output / 'inputs.json').write_text(json.dumps(records,sort_keys=True))
    return records
