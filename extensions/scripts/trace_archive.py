"""Package or audit the original chapter 13 and 21 jobs. OpenAI Codex assisted.

Use --audit for a read-only check of saved jobs, --reconcile for a fresh
temporary extraction and numerical aggregation. No calibration or valuation.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_STORED
import numpy as np
from gp_core import EXT, digest, publish


def require(condition, label):
    if not condition:
        raise ValueError(label)


def metadata(folder, stage):
    if stage == 13:
        doc = json.loads((folder/'complete.json').read_text())
        require(doc['stage']==13, 'Wrong study')
        inventory = doc['tasks']
        files = doc['files']
        require(set(files)=={s+'.csv' for s in ('coverage','cost','sessions','calibration','contrasts')},
                'Incomplete search tables')
        require(all(digest(folder/name)==h for name,h in files.items()), 'Changed search tables')
        names = [f'{i:04}.json.gz' for i in range(2268)]
    elif stage == 21:
        result = folder/'result'
        doc = json.loads((result/'complete.json').read_text())
        require(digest(folder/'gate.json')==doc['gate'], 'Gate mismatch')
        gate=json.loads((folder/'gate.json').read_text())
        require(gate['stage']==21 and gate['parent']==digest(folder.parent/'13/complete.json'),
                'Chapter 13 receipt mismatch')
        required={'blocks.csv','panel.npz','checks.csv','availability.csv','effects.csv','coalitions.csv',
                  'paths.csv','diagnostics.csv'}
        require(set(doc['files'])==required and all(digest(result/f)==doc['files'][f] for f in required),
                'Changed attribution tables')
        with (result/'blocks.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        require([int(r['job']) for r in rows]==list(range(120)), 'Block order mismatch')
        inventory = {f"{int(r['job']):03}.npz":r['sha'] for r in rows}
        names = [f'{i:03}.npz' for i in range(120)]
    else:
        raise ValueError('Unknown chapter')
    require(set(names)==set(inventory) and all(re.fullmatch('[0-9a-f]{64}',h) for h in inventory.values()),
            'Unexpected job manifest')
    return {name:inventory[name] for name in names}


def inspect_job(stage, name, raw, expected, gate=None):
    require(sha256(raw).hexdigest()==expected,'Job hash mismatch '+name)
    if stage==13:
        text = gzip.decompress(raw)
        rec = json.loads(text)
        require(rec['id']==int(name.split('.')[0]),'Task ID mismatch')
    else:
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            text = str(z['meta'].item()).encode()
            meta=json.loads(text)
            require(meta['job']==int(name.split('.')[0]),'Block ID mismatch')
            if gate is not None:
                require(meta['gate']==gate,'Block from an unrelated run')
    require(not any(mark in text for mark in (b'/Users/', b'/home/', b'/Volumes/', b'@', b'://')),
            'Inspect path or contact metadata before publication')


def chunks(inventory, width):
    names = list(inventory)
    for i in range(0,len(names),width):
        yield f'{i:04}-{min(i+width,len(names))-1:04}.zip',names[i:i+width]


def archive_bytes(folder, stage, names, inventory):
    buf=io.BytesIO()
    with ZipFile(buf,'w') as z:
        for name in names:
            path = folder/'jobs'/name
            require(path.is_file() and not path.is_symlink(),'Invalid job file')
            raw=path.read_bytes()
            inspect_job(stage,name,raw,inventory[name])
            info=ZipInfo(name)
            info.compress_type=ZIP_STORED
            z.writestr(info,raw)
    require(buf.tell()<48*1024**2,'Split the bundle before publication')
    return buf.getvalue()


def read_archive(path, stage, names, inventory, dest=None, gate=None):
    require(not path.is_symlink() and path.stat().st_size<48*1024**2,'Invalid archive')
    with ZipFile(path) as z:
        require(z.namelist()==names,'Missing, duplicate or unexpected job')
        for member in z.infolist():
            require(member.compress_type==ZIP_STORED and member.file_size<=16*1024**2,'Unexpected storage')
            name=member.filename
            require(re.fullmatch(r'[0-9]{4}\.json\.gz' if stage==13 else r'[0-9]{3}\.npz',name),
                    'Invalid member name')
            raw=z.read(member)
            inspect_job(stage,name,raw,inventory[name],gate)
            if dest is not None:
                with (dest/name).open('xb') as stream:
                    stream.write(raw)


def process(stage, pack=False, dest=None):
    folder=EXT/'evidence'/str(stage)
    inventory=metadata(folder,stage)
    gate=digest(folder/'gate.json') if stage==21 else None
    bundles=folder/'traces'
    sets=dict(chunks(inventory,189 if stage==13 else 40))
    if pack:
        require(not (folder/'jobs').is_symlink(),'Invalid job directory')
        for filename,names in sets.items():
            target=bundles/filename
            if not target.exists():
                publish(target,archive_bytes(folder,stage,names,inventory))
    require(not bundles.is_symlink() and {f.name for f in bundles.glob('*.zip')}==set(sets),'Bundle set mismatch')
    for filename,names in sets.items():
        read_archive(bundles/filename,stage,names,inventory,dest,gate)
    print('Verified',len(inventory),'unique jobs across',len(sets),'archives',flush=True)


def restore_search():
    """Prepare the original chapter 13 task set for a standalone chapter 21 reconstruction."""
    import shutil
    import search13
    folder=EXT/'evidence/13'
    dest=EXT/'rebuild13'
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('Use a fresh checkout. The rebuild directory already exists.')
    with TemporaryDirectory(dir=EXT,prefix='review-') as temp:
        work=Path(temp)/'search'
        (work/'jobs').mkdir(parents=True)
        process(13,dest=work/'jobs')
        for name in ('complete.json',*json.loads((folder/'complete.json').read_text())['files']):
            shutil.copyfile(folder/name,work/name)
        search13.merge(work,check=True)
        work.rename(dest)
    print('Restored verified chapter 13 jobs under extensions/rebuild13')


def reconcile(stage):
    import shutil
    folder=EXT/'evidence'/str(stage)
    with TemporaryDirectory(dir=EXT,prefix='review-') as temp:
        work=Path(temp)
        (work/'jobs').mkdir()
        process(stage,dest=work/'jobs')
        if stage==13:
            import search13
            from build_search13 import diagnostics
            import pandas as pd
            for name in ('complete.json',*json.loads((folder/'complete.json').read_text())['files']):
                shutil.copyfile(folder/name,work/name)
            search13.merge(work,check=True)
            pd.testing.assert_frame_equal(diagnostics(work),pd.read_csv(folder/'events.csv'))
        else:
            import merge21
            shutil.copyfile(folder/'gate.json',work/'gate.json')
            rebuilt=merge21.collect(work,work)
            with np.load(folder/'result/panel.npz',allow_pickle=False) as panel:
                require(set(rebuilt)==set(panel.files),'Panel columns')
                for k in panel.files:
                    np.testing.assert_array_equal(panel[k],rebuilt[k])
            merge21.review(folder,full=True)
    print('Reconciled archived tasks and published tables for chapter',stage)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chapter',type=int,choices=[13,21])
    action=parser.add_mutually_exclusive_group(required=True)
    for option in ('pack','audit','reconcile','restore-search'):
        action.add_argument('--'+option,action='store_true')
    args=parser.parse_args()
    if args.restore_search:
        if args.chapter!=13:
            parser.error('Only chapter 13 provides a search archive')
        restore_search()
    elif args.reconcile:
        reconcile(args.chapter)
    else:
        process(args.chapter,pack=args.pack)
