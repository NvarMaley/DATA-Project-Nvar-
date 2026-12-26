"""Replay verified extension notebooks in fresh kernels. OpenAI Codex assisted.

Install requirements.txt into the current Python environment. From a Git checkout
run python extensions/scripts/replay.py. Use --revision 807db41 to pin the first
release, or --working-tree on a source export without Git. The latter mode skips
archive isolation. No original notebook is overwritten. Add a new notebook's
path, SHA-256 and code-cell count in extensions/replay.json, and include any
additional tracked dependency paths in its paths list.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT=Path(__file__).resolve().parents[2]


def run(folder,manifest,timeout):
    from nbclient import NotebookClient
    import nbformat
    os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
    os.environ.pop('PYTHONPATH',None)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
              'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[k]='1'
    for name,record in manifest['notebooks'].items():
        f=folder/name
        if hashlib.sha256(f.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Notebook changed: '+name)
        notebook=nbformat.read(f,as_version=4)
        if any('REBUILD=True' in c.source.replace(' ','') for c in notebook.cells if c.cell_type=='code'):
            raise ValueError('Expected replay mode')
        start=time.perf_counter()
        NotebookClient(notebook,kernel_name='python3',timeout=timeout,
                       resources={'metadata':{'path':str(f.parent)}}).execute()
        cells=[c for c in notebook.cells if c.cell_type=='code']
        if len(cells)!=record['cells'] or not all(c.execution_count is not None and
                  all(o.output_type!='error' for o in c.outputs) for c in cells):
            raise ValueError('Incomplete execution: '+name)
        print(name,len(cells),'cells passed',round(time.perf_counter()-start,2),'seconds',flush=True)


def checkout(destination,revision,paths):
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=ROOT)
    commit=git('rev-parse','--verify','--end-of-options',revision+'^{commit}').decode().strip()
    objects=git('ls-tree','-r',commit,'--',*paths).decode().splitlines()
    expected={}
    for row in objects:
        info,name=row.split('\t',1)
        mode,kind,sha=info.split()
        if kind!='blob' or mode not in ('100644','100755'):
            raise ValueError('Expected regular tracked files')
        expected[name]=sha
    with subprocess.Popen(['git','archive','--format=tar',commit,'--',*paths],
                          stdout=subprocess.PIPE,cwd=ROOT) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as archive:
            for item in archive:
                if item.isdir():
                    continue
                if not item.isfile() or item.name not in expected:
                    raise ValueError('Unexpected archive member')
                archive.extract(item,destination,filter='data')
        if proc.wait():
            raise ValueError('Archive failed')
    # macOS can generate AppleDouble metadata even for plain CSV files
    # on exFAT. Keep it outside the data directories in this scratch tree.
    if sys.platform=='darwin':
        for name in expected:
            target=destination/name
            sidecar=target.with_name('._'+target.name)
            if sidecar.is_file() and sidecar.relative_to(destination).as_posix() not in expected:
                with sidecar.open('rb') as stream:
                    if stream.read(4)!=bytes.fromhex('00051607'):
                        raise ValueError('Unexpected metadata file')
                held=destination/'.replay-metadata'/name
                held.parent.mkdir(parents=True,exist_ok=True)
                sidecar.rename(held)
    for name,expected_id in expected.items():
        raw=(destination/name).read_bytes()
        got=hashlib.new('sha1' if len(expected_id)==40 else 'sha256',
                        b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if got!=expected_id:
            raise ValueError('Git object mismatch: '+name)
    print('Verified',len(expected),'tracked files at',commit,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument('--working-tree',action='store_true')
    choice.add_argument('--revision',default='HEAD')
    parser.add_argument('--timeout',type=int,default=600)
    args=parser.parse_args()
    if args.working_tree:
        manifest=json.loads((ROOT/'extensions/replay.json').read_text())
    else:
        # Pin the manifest to the same snapshot as the notebook bytes.
        args.revision=subprocess.check_output(
            ['git','rev-parse','--verify','--end-of-options',args.revision+'^{commit}'],
            cwd=ROOT,text=True).strip()
        source=args.revision
        # The first five notebooks predate their manifest by one release.
        if source=='807db418b7eea9d3cc0906a671cafba79d8fe4c4':
            source='853e34a19955b1d545a1346958048a98f6a76d0e'
        manifest=json.loads(subprocess.check_output(
            ['git','show',source+':extensions/replay.json'],cwd=ROOT))
    paths=manifest['paths']+list(manifest['notebooks'])
    if manifest['version']!=1 or not manifest['notebooks'] or any(
            Path(k).is_absolute() or '..' in Path(k).parts for k in paths):
        raise ValueError('Invalid replay manifest')
    if args.working_tree:
        run(ROOT,manifest,args.timeout)
    else:
        with tempfile.TemporaryDirectory(prefix='spx-replay-') as work:
            checkout(Path(work),args.revision,paths)
            run(Path(work),manifest,args.timeout)
