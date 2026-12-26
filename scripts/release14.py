"""Freeze approved research choices before scoring. OpenAI Codex assisted."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,json,subprocess
import numpy as np
from spxv2.stage import ROOT,digest
from spxv2.synthetic_design import design,input_hash
from evaluate14 import MODEL_SHA,MODEL,required_files

FOLDER=ROOT/'evidence/G1'
MANIFEST=FOLDER/'release.json'

def paths():
    names=set(required_files())
    names.update(['SCOPE.md','config/evaluation.json','evidence/01/calendar.csv','evidence/09/manifest.json',
                  'evidence/02/hashes.json','evidence/mlp/checksums.json','requirements.txt',
                  'evidence/14/validation.json','scripts/release14.py','scripts/prepare_reserved.py',
                  'scripts/reserved15.py','scripts/score23.py','scripts/bundle23.py','scripts/forward03.py',
                  'scripts/merge15.py','scripts/export15.py','scripts/time14.py','scripts/paths16.py',
                  'scripts/hedge16.py','scripts/ledger16.py','scripts/risk17.py','scripts/merge17.py',
                  'scripts/assign23.py','scripts/confirm.py'])
    names.update('src/spxv2/'+name+'.py' for name in (
        'market15','calibration','reserved_inputs','market_forward','market_clean','carry_curve',
        'quote_source','quotes','splits','overlap','hedge_review','hedge_ledger','mlp_review'))
    names.update(['python.sh','scripts/regime20.py','scripts/shap21.py','scripts/merge21.py',
                  'evidence/04/source/manifest.json','evidence/calibration/fits.csv','evidence/market15/receipts.csv',
                  'src/spxv2/calibration_run.py','src/spxv2/calibration_validation.py'])
    return sorted(names)

def verify(path=MANIFEST):
    rec=json.loads(path.read_text())
    if set(rec['files'])!=set(paths()) or set(rec['inputs'])!={'test','stress'} or rec['splits']!=['test','stress']:
        raise ValueError('Incomplete release')
    if rec['stage']!='G1' or rec['approved'] is not True or rec['files'][MODEL]!=MODEL_SHA:
        raise ValueError('Missing authority or model mismatch')
    for name,h in rec['files'].items():
        if digest(ROOT/name)!=h:raise ValueError('Changed after freeze: '+name)
    for split,h in rec['inputs'].items():
        with np.load(path.parent/(split+'.npz'),allow_pickle=False) as ds:
            if input_hash(ds)!=h:raise ValueError('Changed synthetic inputs')
    return rec

def freeze(folder):
    if MANIFEST.exists():raise FileExistsError('Do not overwrite the signed-off evaluation')
    if digest(ROOT/MODEL)!=MODEL_SHA:raise ValueError('Changed model')
    cfg=json.loads((ROOT/'config/evaluation.json').read_text())
    if not cfg['authorization']['date'] or cfg['model']['refit_network']:
        raise ValueError('Missing approval or tuning permitted')
    files={name:digest(ROOT/name) for name in paths()}
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','ls-files','--error-unmatch',*files],cwd=ROOT,stdout=subprocess.DEVNULL,check=True)
    subprocess.run(['git','diff','--quiet','HEAD','--',*files],cwd=ROOT,check=True)
    # Fingerprint compressed containers only. No quote contents or outcomes.
    archives={name:digest(folder/name) for name in ('ADA_OptionsDX_SPX_2018_2023.zip','ADA_data_complement_2026-12-07.zip')}
    d=design()
    FOLDER.mkdir(parents=True,exist_ok=True)
    splits=['test','stress']
    for split in splits:
        np.savez_compressed(FOLDER/(split+'.npz'),**d[split])
    rec=dict(stage='G1',approved=True,authorization=cfg['authorization'],exposure=cfg['exposure'],
             released_at=datetime.now(timezone.utc).isoformat(),commit=commit,files=files,
             archives=archives,splits=splits,inputs={s:input_hash(d[s]) for s in splits})
    with MANIFEST.open('x') as o:json.dump(rec,o,indent=2,sort_keys=True)
    verify()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze',type=Path)
    a=parser.parse_args()
    if a.freeze:freeze(a.freeze)
    verify()
    print('Verified release',digest(MANIFEST))
