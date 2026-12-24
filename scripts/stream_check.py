"""Memory and restart rehearsal on invented keys. OpenAI Codex assisted with the restart and digest tests."""
import json
import shutil
import time
import resource
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import numpy as np
from spxv2.comparison import chunks

ROOT=Path(__file__).resolve().parents[1]


def write_rows(base, start, stop, columns):
    """The fixture copies deterministic scenario IDs across labels. It does not simulate prices."""
    ids=np.arange(start,stop,dtype='<i8')
    matrix=np.broadcast_to(ids[:,None],(len(ids),columns)).copy()
    p=base/f"{start}-{stop}.bin"
    expected=sha256(matrix.tobytes()).hexdigest()
    if p.exists():
        if sha256(p.read_bytes()).hexdigest()!=expected:
            raise ValueError('Checkpoint content mismatch')
    else:
        tmp=p.with_suffix('.partial')
        tmp.write_bytes(matrix.tobytes())
        tmp.replace(p)
    return p


def run():
    rules=json.loads((ROOT/'config/acceptance.json').read_text())
    outer=rules['risk']['outer']
    cols=max(rules['risk']['inner'])
    start_time=time.monotonic()
    target=ROOT/'runs'/'preparation'
    target.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(target).free < 64*2**20:
        raise RuntimeError('Less than 64 MiB scratch space')
    with TemporaryDirectory(dir=target) as tmp:
        base=Path(tmp)
        stop=256
        first=write_rows(base,0,stop,cols)
        original=first.stat().st_mtime_ns
        next_batch=base/'256-512.partial'
        next_batch.write_text('interrupted')
        if write_rows(base,0,stop,cols).stat().st_mtime_ns!=original:
            raise RuntimeError('Unexpected checkpoint rewrite')
        first.write_bytes(b'bad')
        try:
            write_rows(base,0,stop,cols)
        except ValueError:
            first.unlink()
        else:
            raise RuntimeError('Corrupt checkpoint accepted')
        def roll(size):
            fingerprint=sha256()
            count=0
            for lo,hi in chunks(outer,size):
                p=write_rows(base,lo,hi,cols)
                block=p.read_bytes()
                if len(block)!=(hi-lo)*cols*8:
                    raise RuntimeError('Wrong length')
                fingerprint.update(block)
                count+=len(block)//8
                p.unlink()
            return count,fingerprint.hexdigest()
        measured=roll(256)
        if next_batch.exists() or measured!=roll(127) or measured[0]!=outer*cols:
            raise RuntimeError('Non-reproducible blocks')
    result=dict(mode='preparation',scientific_result=False,integers_per_pass=measured[0],
                block_sizes=[256,127],max_raw_block_mib=256*cols*8/2**20,
                checksum=measured[1],elapsed_seconds=round(time.monotonic()-start_time,3),
                modified_cache_rejected=True, interrupted_partition_rebuilt=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_rss_mib"] = round(peak / (2**20 if sys.platform == "darwin" else 1024), 2)
    (target/'stream-check.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    run()
