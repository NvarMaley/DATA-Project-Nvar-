"""Baseline-only handover after withdrawing C04. OpenAI Codex assisted."""
from pathlib import Path
import argparse
import json
import subprocess
from spxv2.stage import ROOT, digest
from spxv2.synthetic_dispatch import dispatch


def baseline(main):
    main = main.resolve()
    fleet = main/'private/cloud09/fleet'
    area = fleet/'evidence09'
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=main, text=True).strip()
    pin = json.loads((area/'publication-pin.json').read_text())
    base = json.loads((area/'baseline.json').read_text())
    note = main/'executed/09_calibration.ipynb'
    if (git('rev-parse','HEAD') != pin['id'] or git('status','--porcelain')
            or git('branch','--show-current') != 'main'
            or not (fleet/'control04/pause').is_file()
            or not (area/'pause-publication').is_file()
            or (area/'published.json').exists() or base['full'] is not False
            or base['source'] != digest(main/'notebooks/09_calibration.ipynb')
            or base['output'] != digest(note)):
        raise ValueError('Baseline evidence changed')
    for name, expected in pin['sources'].items():
        if digest(main/name)!=expected:
            raise ValueError('Calibration dependency changed')
    cells = json.loads(note.read_text())['cells']
    text = '\n'.join(''.join(o.get('text', [])) for c in cells for o in c.get('outputs', []))
    for token in ('Baseline reconciled: True', 'Sensitivity grid reconciled: False',
                  "'calendar': 3272", "'receipts': 6544", "'attempts': 18804", '743'):
        if token not in text:
            raise ValueError('Missing recorded baseline evidence '+token)
    if 'C04 stopped early' not in (ROOT/'PROJECT_CHECKLIST.md').read_text():
        raise ValueError('Scope change missing')
    return pin['id']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--main', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    revision = baseline(args.main)
    print('Verified baseline', revision, flush=True)
    if not args.check:
        print(dispatch(ROOT/'runs'/'development10'/revision, args.workers))
