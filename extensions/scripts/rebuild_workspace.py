"""Isolate a fresh attribution calculation from the published 13/21 artifacts.

Use from a fresh kernel before importing the pricing modules. A rebuilt search
has its own receipt (including timings). Its attribution must reference this
same receipt at gate creation, merge and replay. OpenAI Codex assisted.
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tempfile

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def inputs(folder):
    file=folder/'complete.json'
    if not file.is_file():
        raise FileNotFoundError('First complete the numerical reconstruction in chapter 13 and merge all jobs.')
    if file.is_symlink() or (folder/'jobs').is_symlink():
        raise ValueError('Use a local chapter 13 output directory')
    info=json.loads(file.read_text())
    names={n+'.csv' for n in ('sessions','coverage','cost','calibration','contrasts')}
    if set(info.get('files',{}))!=names:
        raise ValueError('Incomplete search tables')
    for key in names:
        path=folder/key
        if path.is_symlink() or digest(path)!=info['files'][key]:
            raise ValueError('Search table changed '+key)
    expected={f'{i:04d}.json.gz' for i in range(2268)}
    if (info.get('stage')!=13 or set(info.get('tasks',{}))!=expected or
            {f.name for f in (folder/'jobs').glob('*.json.gz')}!=expected):
        raise ValueError('Chapter 21 requires all 2,268 chapter 13 traces. The compact release supports replay only.')
    for key in sorted(expected):
        if (folder/'jobs'/key).is_symlink() or digest(folder/'jobs'/key)!=info['tasks'][key]:
            raise ValueError('Search trace changed '+key)
    return digest(file)


def scaffold(dest):
    """Copy the small code tree so __file__ resolves to this workspace."""
    for name in ('src','scripts','extensions/scripts','extensions/plans','extensions/tests'):
        shutil.copytree(ROOT/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store'))
    for name in ('requirements.txt','python.sh'):
        shutil.copy2(ROOT/name,dest/name)
    (dest/'extensions/evidence').mkdir()
    for name in ('config','evidence','extensions/evidence/12'):
        (dest/name).symlink_to(ROOT/name,target_is_directory=True)


def prepare(folder):
    folder=Path(folder).resolve(strict=True)
    proof=inputs(folder)
    parent=ROOT/'runs'
    parent.mkdir(exist_ok=True)
    dest=Path(tempfile.mkdtemp(prefix='attribution-',dir=parent))
    scaffold(dest)
    # Snapshot only registered numerical outputs, never writable shared jobs.
    rebuilt=dest/'extensions/evidence/13'
    rebuilt.mkdir()
    for name in ('complete.json',*json.loads((folder/'complete.json').read_text())['files']):
        if Path(name).name!=name or name in ('.','..'):
            raise ValueError('Invalid search output name')
        shutil.copyfile(folder/name,rebuilt/name)
    (rebuilt/'jobs').mkdir()
    for i in range(2268):
        name=f'{i:04d}.json.gz'
        shutil.copyfile(folder/'jobs'/name,rebuilt/'jobs'/name)
    if inputs(rebuilt)!=proof or inputs(folder)!=proof:
        raise ValueError('Search snapshot changed')
    # worker21.gate independently reaggregates all tasks and reruns its tests.
    return dest


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--search',type=Path,default=ROOT/'extensions/rebuild13')
    print(prepare(cli.parse_args().search))
