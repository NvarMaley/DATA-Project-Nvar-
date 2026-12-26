"""Reconcile the frozen SPX release and the market windows. OpenAI Codex assisted."""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
G1='22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415'


def verify(path,expected):
    with path.open('rb') as handle:
        if hashlib.file_digest(handle,'sha256').hexdigest()!=expected:
            raise ValueError(f'Unexpected input {path.name}')


def run():
    gate=ROOT/'evidence/G1/release.json'
    verify(gate,G1)
    release=json.loads(gate.read_text())
    for name,digest in release['files'].items():
        verify(ROOT/name,digest)
    market=ROOT/'evidence/market23'
    verify(market/'complete.json','b539e4cd2f0d81623b79da05c589d2869d518dd9c87080a45a3091634243530f')
    receipt=json.loads((market/'complete.json').read_text())
    market_gate=ROOT/'evidence/2023/release.json'
    verify(market_gate,receipt['release_sha256'])
    if json.loads(market_gate.read_text())['freeze_sha256']!=G1:
        raise ValueError('Market release does not reference G1')
    if receipt['model_sha256']!=release['files']['evidence/mlp/14.npz']:
        raise ValueError('Frozen and scored network differ')
    for name,digest in receipt['files'].items():
        verify(market/name,digest)
    print('G1',release['released_at'],len(release['files']),'file hashes verified')
    sys.path.insert(0,str(ROOT/'scripts'))
    sys.path.insert(0,str(ROOT/'src'))
    from score23 import summaries
    daily=pd.read_csv(market/'sessions.csv',float_precision='round_trip')
    summary,contrasts=summaries(daily)
    for table,name in [(summary,'summary'),(contrasts,'contrasts')]:
        expected=pd.read_csv(market/(name+'.csv'),float_precision='round_trip')
        pd.testing.assert_frame_equal(table.reset_index(drop=True),expected,
                                      check_dtype=False,rtol=1e-10,atol=1e-11)
        print(name,len(table),'rows reconciled')
    fixed=contrasts.query("panel=='fixed' and block==5")
    print('Fixed panel. Compatible is the primary sample. All is a sensitivity.')
    print(fixed[['sample','window','pair','days','gap','lo','hi','descriptive']].to_string(index=False))
    return summary,contrasts


if __name__=='__main__':
    run()
