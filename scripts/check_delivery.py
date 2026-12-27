"""Check the student submission independently of the working repository. Codex assisted."""
from pathlib import Path
from hashlib import sha256, file_digest
import json
import re
import ast
import numpy as np
import nbformat

root = Path(__file__).resolve().parents[1]
# Verify published artifacts even when reviewing a downloaded archive without Git.
manifest=json.loads((root/'config/evidence_sha256.json').read_text())
if not manifest:
    raise ValueError('Empty evidence manifest')
for name,expected in manifest.items():
    path=root/name
    if not path.resolve().is_relative_to(root/'evidence') or path.is_symlink():
        raise ValueError('Unexpected evidence path '+name)
    with path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=expected:
            raise ValueError('Changed evidence '+name)
print('Verified',len(manifest),'published evidence files')
links = '\n'.join((root/name).read_text() for name in ('PROJECT_CHECKLIST.md','README.md','SOURCES.md'))
for target in re.findall(r'\]\(([^)]+)\)', links):
    if target.startswith(('https://','http://','#')):
        continue
    path=(root/target.split('#',1)[0]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(target)
allowed = {'00','01','02','03','04','05','06','07','08','09','10','11','12','13','14','15','16','17','17b','18a','18b','18c','19','20a','20b','C04','ANN01','ANN02','21','22','23','24','25','26'}
notebooks = set((root/'notebooks').glob('*.ipynb'))
linked = {root/name for name in re.findall(r'\]\((notebooks/[^)]+\.ipynb)\)',links)}
tree=ast.parse((root/'scripts/replay_delivery.py').read_text())
order,=[ast.literal_eval(node.iter) for node in ast.walk(tree)
        if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='name']
if len(order)!=len(set(order)) or set(order)!={p.stem for p in notebooks}:
    raise ValueError('Replay order and notebook inventory differ')
for manifest_path in ('extensions/replay.json','extensions/inventory.json'):
    registry=json.loads((root/manifest_path).read_text())
    for name,record in registry['notebooks'].items():
        path=root/name
        if path not in notebooks or sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Notebook digest changed '+name)
        if sum(c.cell_type=='code' for c in nbformat.read(path,as_version=4).cells)!=record['cells']:
            raise ValueError('Cell count changed '+name)
    if 'evidence' in registry:
        if set(registry['notebooks'])!={str(p.relative_to(root)) for p in notebooks}:
            raise ValueError('Incomplete notebook inventory')
        for name,digest in registry['evidence'].items():
            path=root/name
            if not path.resolve().is_relative_to(root/'extensions') or path.is_symlink():
                raise ValueError('Invalid supplementary path')
            with path.open('rb') as stream:
                if file_digest(stream,'sha256').hexdigest()!=digest:
                    raise ValueError('Changed study file '+name)
        print('Verified',len(registry['evidence']),'study files')
if linked != notebooks:
    raise ValueError('Notebook links differ from the submission tree')
for path in sorted(notebooks):
    if path.stem.split('_')[0] not in allowed or str(path.relative_to(root)) not in links:
        raise ValueError('Notebook outside the submission route')
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type!='markdown':
            continue
        for ref in re.findall(r'\]\(([^)]+)\)',cell.source):
            if ref.startswith(('https://','http://','#')):
                continue
            target=(path.parent/ref.split('#',1)[0]).resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f'Broken relative link in {path.name}: {ref}')
    code = [cell for cell in book.cells if cell.cell_type=='code']
    if not code or [c.execution_count for c in code]!=list(range(1,len(code)+1)) or any(o.output_type=='error' for c in code for o in c.outputs):
        raise ValueError('Invalid code or failed output')
    print(path.stem, len(code), 'code cells', sum(c.execution_count is not None for c in code), 'executed')
summary = json.loads((root/'evidence/summary.json').read_text())
folder = root/'evidence'/summary['proof']
ledger = json.loads((folder/'ledger.json').read_text())
files = set()
for batch in ledger['batches']:
    if batch['split'] not in ('train','validation'):
        raise ValueError('Reserved evidence in development')
    p = folder/batch['split']/f"{batch['start']:05d}-{batch['stop']:05d}.npz"
    if p in files or sha256(p.read_bytes()).hexdigest()!=batch['sha256']:
        raise ValueError('Duplicate or altered evidence')
    files.add(p)
if len(files)!=213 or set(folder.rglob('*.npz'))!=files:
    raise ValueError('Incomplete development data')
print('Verified',len(files),'synthetic development files')
models = root/'evidence/mlp'
checks = json.loads((models/'checksums.json').read_text())
if set(checks)!={f'{i:02d}.npz' for i in range(1,20)}:
    raise ValueError('Incomplete trial ledger')
for key,sha in checks.items():
    if sha256((models/key).read_bytes()).hexdigest()!=sha:
        raise ValueError('Model file differs from saved digest')
    with np.load(models/key,allow_pickle=False) as checkpoint:
        if bool(checkpoint['rehearsal']) or json.loads(str(checkpoint['config']))['id']!=int(key[:2]):
            raise ValueError('Trial identity or mode changed')
print('Verified 19 fitted development models')

# Match the development hedge archive to the study design and recorded failures.
hedge_seeds = json.loads((root/'config/acceptance.json').read_text())['seeds']['hedging']
with np.load(root/'evidence/hedge16.npz', allow_pickle=False) as hedge:
    seeds, paths = hedge['seeds'], hedge['path']
    losses, rejected = hedge['losses'], hedge['rejected']
    if any(a.dtype.kind not in 'iu' for a in (seeds, paths, rejected)):
        raise ValueError('Hedge identifiers must be integers')
    if (len(set(hedge_seeds)) != 3 or len(hedge_seeds) != 3
            or not np.array_equal(seeds, np.repeat(hedge_seeds, 10000))
            or not np.array_equal(paths, np.tile(np.arange(10000), 3))):
        raise ValueError('Missing, duplicated or misordered hedge paths')
    if losses.shape != (3, 2, 2, 30000) or losses.dtype.kind != 'f' or np.isinf(losses).any():
        raise ValueError('Invalid hedge loss panel')
    if (rejected.shape != (3, 3) or np.any(rejected < 0)
            or np.any(rejected >= [2, 30000, 30])):
        raise ValueError('Invalid hedge rejection ledger')
    identities = {(engine, seeds[i], paths[i], day) for engine, i, day in rejected}
    if identities != {(1, 271007, path, 29) for path in (5697, 5844, 9581)}:
        raise ValueError('Rejected hedge states differ from the recorded development run')
    missing = np.zeros(losses.shape, dtype=bool)
    for engine, i, day in rejected:
        for schedule, step in enumerate((1, 5)):
            if day % step == 0:
                missing[engine, schedule, :, i] = True
    if not np.array_equal(np.isnan(losses), missing):
        raise ValueError('Unavailable hedge losses disagree with rejection days')
    coverage = np.isfinite(losses).all(axis=0).sum(axis=-1)
    if not np.array_equal(coverage, [[29997, 29997], [30000, 30000]]):
        raise ValueError('Unexpected matched coverage by hedge schedule and fee')
print('Verified 30,000 hedge paths, three rejections and matched coverage')
