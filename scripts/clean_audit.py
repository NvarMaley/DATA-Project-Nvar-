"""Disposable checkout, integrity and isolated kernel diagnostics. OpenAI Codex assisted."""
import json
import subprocess as sp
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import os
import time
import re

ROOT=Path(__file__).resolve().parents[1]


def run(folder, command, env, seconds):
    start=time.monotonic()
    try:
        proc=sp.run(command,cwd=folder,env=env,capture_output=True,text=True,timeout=seconds)
    except sp.TimeoutExpired:
        return dict(status='timeout',seconds=round(time.monotonic()-start,2))
    text=re.sub(r'\x1b\[[0-9;]*m','',proc.stdout+'\n'+proc.stderr)
    errors=re.findall(r'^([A-Za-z0-9_]+(?:Error|Exception)):',text,re.M)
    return dict(status='pass' if not proc.returncode else 'failed',
                category=errors[-1] if errors else None,seconds=round(time.monotonic()-start,2))


def review():
    with TemporaryDirectory() as tmp:
        base=Path(tmp)
        checkout=base/'study'
        env=dict(PATH=os.environ['PATH'],HOME=str(base/'account'),SPX_PYTHON=sys.executable,
                 SPX_ARCHIVES=str(base/'unavailable'),PYTHONNOUSERSITE='1',LANG='en_US.UTF-8',
                 MPLCONFIGDIR=str(base/'plotting'),JUPYTER_CONFIG_DIR=str(base/'jupyter'))
        (base/'account').mkdir()
        sp.run(['git','clone','--quiet','--no-local',str(ROOT),str(checkout)],check=True,env=env)
        rev=sp.check_output(['git','rev-parse','HEAD'],cwd=checkout,text=True).strip()
        if any((checkout/p).exists() for p in ('data/raw','runs','private')):
            raise RuntimeError('Expected a checkout without private inputs or caches')
        results={}
        for name,cmd in [('manifest',['./python.sh','scripts/verify_evidence.py']),
                         ('reader',[sys.executable,'-I','scripts/read_results.py']),
                         ('review09',['./python.sh','scripts/run_review.py','09_calibration'])]:
            results[name]=run(checkout,cmd,env,90)
            print(name,results[name],flush=True)
        plan=json.loads((checkout/'config/stages.json').read_text())
        for name in ([] if '--public' in sys.argv else list(plan)[:10]):
            results[name]=run(checkout,['./python.sh','scripts/replay.py',name],env,300)
            print(name,results[name],flush=True)
        modified=sp.check_output(['git','status','--porcelain'],cwd=checkout,text=True)
        if modified:raise RuntimeError('Replay changed tracked inputs or added visible files')
        return dict(commit=rev,mode='preparation, installed interpreter, no licensed data',steps=results)


if __name__=='__main__':
    outcome=review()
    path=ROOT/'runs'/'review'/'clean-clone.json'
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(outcome,indent=2))
    sys.exit(int(any(r['status']!='pass' for r in outcome['steps'].values())))
