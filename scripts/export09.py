"""Export contract-free calibration evidence from an existing run. Codex assisted."""
from pathlib import Path
import hashlib, gzip, json, shutil, sys
import pandas as pd

root = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1])
target = root/'evidence/calibration'
target.mkdir(exist_ok=True)
records = []
for engine in ('scalar','guarded'):
    paths = sorted((folder/engine).glob('????-??-??.json.gz'))
    assert len(paths)==3272
    for path in paths:
        data = path.read_bytes()
        fit = json.loads(gzip.decompress(data))
        assert fit['engine']==engine and fit['date']<'2023-01-01'
        assert fit['date']+'.json.gz'==path.name
        runs = fit['starts']
        assert len(runs) in (0,3)
        assert all(s['actual']<=100 for s in runs)
        row = {k:fit.get(k) for k in ['date','engine','period','status','unstable','loss','selected','n']}
        row.update(sha256=hashlib.sha256(data).hexdigest(), starts=len(runs))
        row.update({k:sum(s[k] for s in runs) for k in ['actual','requests','cpu','wall']})
        row.update(zip(['v0','kappa','theta','xi','rho'],fit.get('params') or []))
        records.append(row)
ledger = pd.DataFrame(records)
assert len(ledger)==6544 and ledger.starts.sum()==18804
assert ledger.actual.sum()==1305354 and ledger.requests.sum()==1522433
ledger.to_csv(target/'fits.csv',index=False)
reports = list((folder.parent/'validation'/folder.name).glob('*/reports/sessions.csv'))
assert len(reports)==1
shutil.copyfile(reports[0],target/'sessions.csv')
print(ledger.groupby('engine')[['starts','actual','cpu']].sum())
shutil.copyfile(folder.parent/'validation'/folder.name/'compatible.csv',target/'compatible.csv')
