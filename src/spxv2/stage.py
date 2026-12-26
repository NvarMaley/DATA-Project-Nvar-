"""Preparation-only stage records. OpenAI Codex drafted the reproducibility helpers."""
from datetime import datetime, timezone
from hashlib import sha256, file_digest
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, "sha256").hexdigest()


def describe(stage):
    """Validate the English contract using tracked inputs only. Never inspect market quotes."""
    config = ROOT / 'config'
    spec = json.loads((config / 'stages.json').read_text())[stage]
    phase = json.loads((config / 'phases.json').read_text())
    scope = json.loads((config / 'scope.json').read_text())
    settings = json.loads((config / 'acceptance.json').read_text())
    if scope['market_test_open'] or settings['status'] != 'proposed':
        raise RuntimeError('Review the frozen scientific runner separately before opening test inputs')
    for parent in spec['requires']:
        if not (ROOT / 'notebooks' / (parent + '.ipynb')).is_file():
            raise FileNotFoundError(parent)
    documents = [*config.glob('*.json'), ROOT / 'requirements.txt', ROOT / 'requirements-preparation.txt', ROOT / 'PROJECT_CHECKLIST.md',
                 *sorted((ROOT / 'docs').glob('*.md')), ROOT / 'report/PLAN.md', ROOT / 'notebooks' / (stage + '.ipynb'),
                 *sorted((ROOT / 'src/spxv2').glob('*.py'))]
    documents += [*sorted((ROOT/'scripts').glob('*.py')), *sorted((ROOT/'tests').glob('test*.py')), ROOT / 'python.sh', ROOT / 'README.md']
    documents.extend([ROOT / 'src/spxv2/comparison.py', ROOT / 'scripts/capacity.py',
                      ROOT / 'scripts/stream_check.py', ROOT / 'config/comparisons.json'])
    documents = list(dict.fromkeys(documents))
    return {
        'stage': stage, 'mode': 'preparation', 'scientific_result': False,
        'requires': spec['requires'], 'planned_output': spec['output'],
        'reserved_pass': stage in phase['reserved'], 'tasks': spec['tasks'],
        'periods': scope['periods'], 'methods': scope['methods'],
        'configuration': settings, 'python': sys.version.split()[0],
        'platform': platform.platform(),
        'packages': {pkg: version(pkg) for pkg in ('nbformat', 'nbclient', 'numpy', 'duckdb')},
        'hashes': {str(p.relative_to(ROOT)): digest(p) for p in documents},
    }


def save_record(record, checks):
    """Version records by content and retain the exact test evidence separately from research."""
    if record != describe(record['stage']):
        raise ValueError('The contract changed while preparing the stage')
    if not checks:
        raise ValueError('A preparation check is required')
    data = dict(record, checks=checks)
    contents = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    key = sha256(contents.encode()).hexdigest()
    out = ROOT / 'runs' / 'preparation' / record['stage'] / key
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'preparation.json'
    if path.exists():
        if path.read_text() != contents:
            raise ValueError('Corrupted preparation record')
    else:
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=out, mode='w', delete=False) as tmp:
            tmp.write(contents)
        Path(tmp.name).replace(path)
    if digest(path) != key:
        raise ValueError('Checksum mismatch')
    return {'record': str(path.relative_to(ROOT)), 'sha256': key, 'scientific_result': False}
