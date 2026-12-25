"""Private, owner-controlled baseline migration. OpenAI Codex assisted."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import time

import duckdb
from spxv2.calibration_run import BASE, ENGINES, calendar, signature, digest_key, load
from spxv2.forward_readers import fit_reader, score_reader
from spxv2.stage import ROOT, digest

STORE = Path.home()/'.spx-owner-handoff'
COUNTS = (3272, 3134, 743)
FORMAT = 'pretest-baseline-v1'


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def revision():
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    subprocess.run(['git','diff','--quiet','HEAD','--'],cwd=ROOT,check=True)
    return commit


def checked_file(base,relative):
    path = base/relative
    require(path.is_file() and not path.is_symlink() and path.resolve()==path.absolute(),relative)
    return path


def audit():
    """Read one result at a time. Never invoke the solver or the test-year reader."""
    proof = signature()
    key = digest_key(proof)
    days = calendar(duckdb.connect(config={'threads':1}))
    require((len(days),int(days.fit_ready.sum()),int(((days.period=='validation')&
        (days.source_status=='observed')).sum()))==COUNTS,'Pretest denominators')
    files = ['forward/complete.json','forward/daily.parquet']
    cases = {}
    counts = Counter()
    for day in days.itertuples():
        month = day.d.replace('-','')[:6]
        if month not in cases:
            cases[month] = {}
            for role,reader in [('fit',fit_reader),('score',score_reader)]:
                path = reader(month)
                cases[month][role] = digest(path)
                files.append(path.relative_to(ROOT/'runs').as_posix())
            for filename in ('evidence.json','roles.parquet','forwards.parquet','populations.parquet'):
                files.append('forward/partitions/'+month+'/'+filename)
        for engine in ENGINES:
            rel = f'calibration/{key}/{engine}/{day.d}.json.gz'
            path = ROOT/'runs'/rel
            if not path.exists():
                counts['pending' if day.fit_ready else 'unrecorded_exclusion']+=1
                continue
            obj = load(checked_file(ROOT/'runs',rel))
            require((obj['engine'],obj['date'],obj['period'],obj['variant'],obj['proof'],obj['inputs'],
                     obj['n'],len(obj['starts']))==(engine,day.d,day.period,'base',proof,cases[month],
                     day.retained_fit,3*int(day.fit_ready)), 'Invalid identity: '+rel)
            require(obj['score']['all_count']==day.score_total and
                    obj['score']['compatible_count']==day.score_ok,'Score reconciliation: '+rel)
            if day.fit_ready:
                require(obj['status'] in ('converged','budget','solver_limit','failed','numerical'),'Invalid fit: '+rel)
                counts['processed']+=1
            else:
                require(obj['status']==('missing' if day.source_status=='missing' else 'insufficient'),rel)
            for index,start in enumerate(obj['starts']):
                events = start['events']
                require(start['start']==index and len(events)==start['requests'] and
                        sum(x['actual'] for x in events)==start['actual']<=100 and
                        all(x['request']==i for i,x in enumerate(events,1)), 'Restart ledger: '+rel)
            counts[obj['status']]+=1
            files.append(rel)
    require(len(cases)==156 and signature()==proof,'Source drift')
    full = counts['processed']==6268 and not counts['unrecorded_exclusion']
    # Keep synthetic local evidence that is not embedded in the public notebooks.
    for name in ('heston','preparation/06_heston','preparation/07_pde','preparation/08_mc',
                 'preparation/09_calibration'):
        for f in sorted((ROOT/'runs'/name).rglob('*')):
            if f.is_file() and f.suffix in ('.csv','.pdf','.json'):
                files.append(f.relative_to(ROOT/'runs').as_posix())
    for engine in ENGINES:
        pilot = f'calibration/{key}/pilot/{engine}.json.gz'
        if (ROOT/'runs'/pilot).is_file():
            files.append(pilot)
    print('Calibrations:',counts['processed'],'/ 6268. Session records:',
          sum(n.startswith('calibration/') and '/pilot/' not in n for n in files),'/ 6544.',dict(counts),flush=True)
    print('Baseline complete:',full,'| Sensitivity and validation require separate review.',flush=True)
    if full:
        require(len(set(files))==len(files),'Duplicate path')
    return files,full


def add_bytes(archive,name,content):
    entry = tarfile.TarInfo(name)
    entry.size = len(content)
    entry.mode = 0o600
    archive.addfile(entry,io.BytesIO(content))


def pack(stream,files,commit):
    manifest = dict(format=FORMAT,revision=commit,files={})
    with tarfile.open(fileobj=stream,mode='w|') as archive:
        for name in files:
            path = checked_file(ROOT/'runs',name)
            content = path.read_bytes()
            manifest['files'][name] = hashlib.sha256(content).hexdigest()
            add_bytes(archive,name,content)
        add_bytes(archive,'manifest.json',json.dumps(manifest,sort_keys=True).encode())


def unpack(stream,folder,commit):
    # No extractall, symbolic links, absolute paths, duplicate keys or overwrites.
    hashes = {}
    manifest = None
    with tarfile.open(fileobj=stream,mode='r|') as archive:
        for item in archive:
            name = item.name
            path = Path(name)
            require(item.isfile() and not path.is_absolute() and '..' not in path.parts and
                    str(path)==name and '\\' not in name and name not in hashes and
                    manifest is None and item.size<=512*1024**2,'Unsafe archive entry')
            content = archive.extractfile(item).read()
            if name=='manifest.json':
                manifest = json.loads(content)
                continue
            require(path.parts[0] in ('calibration','forward','heston','preparation'),'Unexpected folder')
            out = folder/path
            out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with out.open('xb') as handle:
                handle.write(content)
            hashes[name] = hashlib.sha256(content).hexdigest()
    require(manifest==dict(format=FORMAT,revision=commit,files=hashes),'Changed transfer or Git revision')
    return hashes


def gpg(key):
    return ['gpg','--batch','--no-symkey-cache','--pinentry-mode','loopback',
            '--passphrase-file',str(key)]


def export(files):
    commit = revision()
    STORE.mkdir(mode=0o700,exist_ok=True)
    require(not STORE.is_symlink() and STORE.stat().st_mode & 0o077==0,'Owner-only directory required')
    target = STORE/commit
    require(not (STORE/(commit+'.key')).exists(),'Keep the existing key')
    require(not target.exists(),'A copy already exists for this commit')
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        folder = Path(tmp)
        key = folder/'owner.key'
        key.write_text(secrets.token_hex(32)+'\n')
        box = folder/'baseline.tar.gpg'
        with subprocess.Popen(gpg(key)+['--cipher-algo','AES256','--compress-algo','none',
                '--output',str(box),'--symmetric'],stdin=subprocess.PIPE) as proc:
            with proc.stdin as stream:
                pack(stream,files,commit)
            require(proc.wait()==0,'Encryption failed')
        require(commit==revision(),'Checkout changed')
        with subprocess.Popen(gpg(key)+['--decrypt',str(box)],stdout=subprocess.PIPE) as check:
            with check.stdout as stream:
                with tarfile.open(fileobj=stream,mode='r|') as archive:
                    for name in files:
                        item = archive.next()
                        require(item and item.name==name and item.isfile(), 'Archive order')
                        require(hashlib.sha256(archive.extractfile(item).read()).hexdigest()==
                                digest(checked_file(ROOT/'runs',name)), 'Archive content mismatch')
                    require(archive.next().name=='manifest.json' and archive.next() is None,'Archive trailer')
                while stream.read(65536):
                    pass
            require(check.wait()==0,'Archive decryption failed')
        (folder/'SHA256SUMS').write_text(digest(box)+'  baseline.tar.gpg\n')
        folder.rename(target)
        (target/'owner.key').rename(STORE/(commit+'.key'))
    print('Owner copy created under ~/.spx-owner-handoff/'+commit,flush=True)
    print('Keep the separate .key file private. No data uploaded.')


def restore(box,key,expected,*,allow_snapshot=False):
    require(digest(box)==expected,'Encrypted file SHA-256 mismatch')
    commit = revision()
    require(len(expected)==64 and key.is_file() and not key.is_symlink(),'Invalid restore inputs')
    target = ROOT/'runs'
    require(not target.is_symlink(),'Linked workspace')
    target.mkdir(exist_ok=True)
    # check.sh normally creates runs/preparation/10_synthetic on the destination.
    def destination(name):
        return target/name
    def clear(name):
        dest=destination(name)
        require(not dest.exists() and not dest.is_symlink(), 'Existing output: '+name)
    require(not (target/'preparation').is_symlink(),'Linked preparation folder')
    for part in ('calibration','forward'):
        clear(part)
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        staging=Path(tmp)
        with subprocess.Popen(gpg(key)+['--decrypt',str(box)],stdout=subprocess.PIPE) as proc:
            with proc.stdout as stream:
                members = unpack(stream,staging,commit)
                while stream.read(65536):
                    pass
            require(proc.wait()==0,'Failed authentication')
        # Reconcile the staged files against the normal readers on a fresh clone.
        # Roll back both imported directories if any invariant fails.
        require(commit==revision(),'Checkout changed')
        groups = ['forward','calibration']
        if (staging/'heston').exists():
            groups.append('heston')
        if (staging/'preparation').exists():
            allowed = {'06_heston','07_pde','08_mc','09_calibration'}
            for p in (staging/'preparation').iterdir():
                require(p.name in allowed and p.is_dir(),'Unapproved preparation output')
                groups.append('preparation/'+p.name)
        for name in groups:
            clear(name)
        published = []
        try:
            for name in groups:
                destination(name).parent.mkdir(parents=True,exist_ok=True)
                (staging/name).rename(destination(name))
                published.append(name)
            verified,complete = audit()
            require(set(verified)==set(members),'Unexpected files')
            require(complete or allow_snapshot,'Incomplete baseline')
        except BaseException:
            for name in reversed(published):
                destination(name).rename(staging/name)
            raise
    print('Verified', 'complete baseline' if complete else 'partial snapshot', 'restored. No calibration launched.')


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['status','watch','export','restore'])
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--key',type=Path)
    parser.add_argument('--sha256')
    args=parser.parse_args()
    if args.action=='restore':
        if not (args.archive and args.key and args.sha256):
            parser.error('Specify --archive, --key and --sha256')
        restore(args.archive,args.key,args.sha256)
        return
    if args.action=='watch':
        import fcntl
        revision()
        require(shutil.which('gpg') is not None,'Install GnuPG')
        STORE.mkdir(mode=0o700,exist_ok=True)
        lock = (STORE/'watch.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof=signature()
        ledger=BASE/digest_key(proof)
        while any(sum(1 for _ in (ledger/e).glob('*.json.gz'))<3272 for e in ENGINES):
            require(signature()==proof,'Calibration source changed')
            time.sleep(120)
    files,full=audit()
    if args.action!='status':
        require(full,'Missing sessions. Export blocked.')
        export(files)


if __name__=='__main__':
    main()
