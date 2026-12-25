"""Read an encrypted, versioned snapshot on a dedicated PC. OpenAI Codex assisted."""
from pathlib import Path
import hashlib
import argparse
from tempfile import TemporaryDirectory
import os
import json
import getpass
import re
from checkpoint import revision, require, restore, checked_file, ROOT


def assemble(folder,out,commit):
    index=json.loads(checked_file(folder,'snapshot.json').read_text())
    require(index['revision']==commit and index['format']=='pc09-v1','Check out the pinned source commit')
    parts=index['parts']
    require(1<=len(parts)<=64,'Unexpected chunk count')
    total=hashlib.sha256()
    with out.open('xb') as dst:
        for i,expected in enumerate(parts):
            part=checked_file(folder,f'part-{i:03d}.bin')
            require(0<part.stat().st_size<=40*1024**2,'Wrong chunk length')
            data=part.read_bytes()
            require(hashlib.sha256(data).hexdigest()==expected,'Damaged chunk')
            total.update(data)
            dst.write(data)
    require(total.hexdigest()==index['sha256'],'Archive digest mismatch')
    return total.hexdigest()


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    args=cli.parse_args()
    folder=args.folder.expanduser().resolve()
    require(not folder.is_relative_to(ROOT),'Download the snapshot outside this repository')
    require(not (ROOT/'runs'/'calibration').exists() and not (ROOT/'runs'/'forward').exists(),
            'Use a fresh checkout. Never restore onto a live Mac.')
    with TemporaryDirectory(dir=Path.home()) as tmp:
        box=Path(tmp)/'snapshot.gpg'
        checksum=assemble(folder,box,revision())
        print('Encrypted SHA-256:',checksum)
        require(input('Confirm using the SHA-256 from the owner: ').strip()==checksum,
                'Confirm the checksum first')
        secret=getpass.getpass('Owner key (hidden): ').strip()
        require(re.fullmatch('[0-9a-f]{64}',secret),'Expected 64 hex characters')
        key=Path(tmp)/'owner.key'
        key.write_text(secret+'\n')
        restore(box,key,checksum,allow_snapshot=True)


if __name__=='__main__':
    main()
