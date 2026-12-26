"""Check the student submission independently of the working repository. Codex assisted."""
from pathlib import Path
from hashlib import sha256
import json
import re
import numpy as np
import nbformat

root = Path(__file__).resolve().parents[1]
links = (root/'PROJECT_CHECKLIST.md').read_text() + (root/'README.md').read_text()
for target in re.findall(r'\]\(([^)]+)\)', links):
    if not (root/target).is_file():
        raise FileNotFoundError(target)
allowed = {'00','01','02','03','04','05','06','07','08','09','10','11','14','15','16','17','22','23','24','25','26'}
notebooks = set((root/'notebooks').glob('*.ipynb'))
linked = {root/name for name in re.findall(r'\]\((notebooks/[^)]+\.ipynb)\)',links)}
if linked != notebooks:
    raise ValueError('Notebook links differ from the submission tree')
for path in sorted(notebooks):
    if path.stem.split('_')[0] not in allowed or str(path.relative_to(root)) not in links:
        raise ValueError('Notebook outside the submission route')
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    code = [cell for cell in book.cells if cell.cell_type=='code']
    if not code or any(c.execution_count is None for c in code) or any(o.output_type=='error' for c in code for o in c.outputs):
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
print('Verified 19 development checkpoints')
