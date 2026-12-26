"""Aggregate log diagnostics for stage 13. OpenAI Codex assisted."""
from collections import Counter
import gzip
import json
import pandas as pd
import search13 as s


def diagnostics(out):
    receipt=json.loads((out/'complete.json').read_text())
    if receipt['proof']!=s.signature(13) or receipt['parent']!=s.parent():
        raise ValueError('Unexpected input')
    counts=Counter()
    days=s.schedule()
    for i in range(3*len(days)):
        f=s.path(out,i)
        if s.digest(f)!=receipt['tasks'][f.name]:
            raise ValueError('Changed trace')
        doc=s.validate(json.loads(gzip.decompress(f.read_bytes())),i,days,receipt['parent'],receipt['proof'])
        for arm,h in doc['history'].items():
            key=(doc['engine'],arm)
            def add(name,n=1):
                counts[key+(name,)]+=n
            for a in h['exits']:
                add('local_'+a['status'])
            for r in h['rows']:
                add('request_'+r['mode'])
                add('pricing_fallbacks',r.get('fallback',0))
                add('failed_jitters',len(r.get('failed_jitter',[])))
                add('variance_floors',r.get('variance_floors',0))
                if 'jitter' in r:
                    add('jitter_'+str(r['jitter']))
            for a in h['audit']:
                for name in a['errors']:
                    add('failed_audit_'+name)
            if arm in ('ei','explore') and not any('mu' in r for r in h['rows']):
                add('no_gp_review')
    return pd.DataFrame([(*k,v) for k,v in sorted(counts.items())],columns=['engine','arm','event','count'])
