"""Require a verified 09 release before stage 10 development. OpenAI Codex assisted."""
from pathlib import Path
import argparse
import json
import subprocess
from spxv2.stage import ROOT, digest
from spxv2.synthetic_dispatch import dispatch


def require_release(main):
    main = main.resolve()
    area = main/'private/cloud09/fleet/evidence09'
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=main, text=True).strip()
    if (area/'pause-publication').exists():
        raise ValueError('Paused handover')
    for name in ('published.json','all.json','restored-final.json','publication-pin.json'):
        if not (area/name).is_file():
            raise ValueError('Awaiting stage 09: '+name)
    def record(name):
        return json.loads((area/name).read_text())
    official = record('published.json')['head']
    restored = record('restored-final.json')
    release = record('all.json')
    report = main/'executed/09_calibration.ipynb'
    if (git('rev-parse','HEAD')!=official or git('branch','--show-current')!='main'
            or git('rev-parse','HEAD^')!=record('publication-pin.json')['id']
            or git('status','--porcelain') or not release['final']
            or release['notebook']!=digest(report) or not restored['final']
            or restored['results']!=63184
            or restored['index']!=digest(area.parent/'c04-archive-index.jsonl')):
        raise ValueError('Unverified calibration handover')
    for filename, sha in record('publication-pin.json')['sources'].items():
        if filename!='PROJECT_CHECKLIST.md' and digest(main/filename)!=sha:
            raise ValueError('Pinned calibration source changed')
    if '- [x] **C04**' not in (main/'PROJECT_CHECKLIST.md').read_text():
        raise ValueError('Unclosed C04')
    return official


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--main', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--check', action='store_true')
    args=parser.parse_args()
    release=require_release(args.main)
    if not args.check:
        print(dispatch(ROOT/'runs'/'development10'/release, args.workers))
