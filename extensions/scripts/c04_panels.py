"""C04 portable population and matched score audit. OpenAI Codex assisted."""
import gzip
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd
from spxv2.calibration import CONFIG, C, BOX, STARTS, ORDER, fit, adequate
from spxv2.calibration_run import (ROOT, ENGINES, digest, digest_key, fit_reader,
    score_reader, ScalarCompiler, evaluate, calendar, verified, PROOF)

MARKET = CONFIG['market']
EDGES = MARKET['maturity_edges_days']
VARIANTS = ('equal','wide','spread','otm','half','restricted','am','pm') + tuple(
    f'term{a}_{b}' for a,b in zip(EDGES,EDGES[1:]))
EXTRA = ('roles','am','pm')
FIELDS = ['d','expiry','line','side','k','spot','days','mid','bid','ask','rate','carry',
          'compatible','role','reporting_label','fingerprint','one_key','fwd']


def select(frame,variant,curves=None):
    if variant not in VARIANTS:
        raise ValueError('Unknown sensitivity')
    if variant in ('am','pm'):
        if curves is None:
            return frame.iloc[:0]
        out = frame[frame.one_key & (frame.reporting_label==variant.upper())].copy()
        curve = curves.set_index('expiry',verify_integrity=True)
        for field in ('fwd','carry'):
            out[field] = out.expiry.map(curve[field])
        out['rate'] = out.expiry.map(curve.rate_decimal)
        discount = out.expiry.map(curve.discount)
        call = out.side=='C'
        lower = discount*np.maximum(np.where(call,out.fwd-out.k,out.k-out.fwd),0.)
        upper = discount*np.where(call,out.fwd,out.k)
        out['compatible'] = (out.mid>=lower)&(out.mid<=upper)&np.isfinite(out.carry)
        return out
    if variant=='spread':
        return frame[(frame.ask-frame.bid)/frame.mid<=C['sensitivity_spread_max']]
    if variant=='otm':
        return frame[np.where(frame.side=='C',frame.k>=frame.fwd,frame.k<=frame.fwd)]
    if variant.startswith('term'):
        lo,hi = map(int,variant[4:].split('_'))
        return frame[(frame.days>=lo)&(frame.days<hi)]
    if variant in ('half','restricted'):
        unique = frame.drop_duplicates('fingerprint').sort_values('fingerprint').copy()
        if variant=='half':
            take = int(len(unique)*C['sensitivity_fit_key_fraction'])
            keys = unique.fingerprint.iloc[:take]
        else:
            bins = np.digitize(unique.k/unique.spot,MARKET['moneyness_edges'][1:-1])
            quota = {'fit':3,'score':2}
            keys = unique.loc[unique.groupby([unique.expiry,bins]).cumcount()<quota[frame.role.iloc[0]] if len(frame)
                              else np.zeros(0,dtype=bool),'fingerprint']
        return frame[frame.fingerprint.isin(keys)]
    return frame

DATA=ROOT/'extensions/evidence/C04'
AUX=DATA/'inputs'
if digest(AUX/'manifest.json')!='86f47453766f1bce91ba32e2ab9cebfaf144fffb17fe85853c8ec5885e508e70':
    raise ValueError('Changed C04 auxiliary manifest')
REGISTER=json.loads((AUX/'manifest.json').read_text())
ORIGINAL=REGISTER['source']
HISTORY='6c0fd928b03d7684a69132f84579ded59e0f90136e080ac5ddfe62aeefc6621a'
if digest_key(ORIGINAL)!=HISTORY:
    raise ValueError('Changed C04 source identity')


def dates():
    with duckdb.connect(config={'threads':1}) as db:
        days=calendar(db)
    days['month']=days.d.str[:7].str.replace('-','')
    return days


def variants(m):
    if m not in REGISTER['months']:
        raise ValueError('Only historical months are permitted')
    return [v for v in VARIANTS if v not in ('am','pm') or m>='202207']


def tasks(days):
    return [(r.d,e,v) for r in days.loc[days.fit_ready].itertuples()
            for v in variants(r.month) for e in ENGINES]


def specification(m):
    return {**REGISTER['months'][m],**{k:PROOF['files'][f'inputs/{m}/{k}.parquet'] for k in ('fit','score')}}


def fingerprint(db,source):
    """Same physical-observation key as 03. Recover from archived ordered panel fields."""
    rows=db.execute("""with keys as (
      select *,cast(json_array('SPX',expiry,tick,100,'European',reporting_label,
             case reporting_label when 'AM' then 'SPX' when 'PM' then 'SPXW'
                  else 'unresolved_series' end) as varchar) as contract_key
      from read_parquet(?))
      select * exclude(contract_key),sha256(?||':'||cast(json_array(d,local_stamp,contract_key)
        as varchar)) as fingerprint from keys order by d,line,side""",
        [str(source),str(MARKET['contract_split_seed'])]).df()
    threshold=int(MARKET['fit_fraction']*(2**64))
    role=rows.fingerprint.str[:16].map(lambda x:int(x,16)<threshold)
    if not (role==rows.role.eq('fit')).all() or rows.duplicated(['d','line','side']).any():
        raise ValueError('Contract split or pair identity drift')
    return rows[FIELDS]


def populations(m):
    paths=dict(fit=fit_reader(m),score=score_reader(m))
    for k in ('am','pm'):
        if k in specification(m):
            p=AUX/f'{m}-{k}.parquet'
            if digest(p)!=specification(m)[k]:
                raise ValueError('Changed settlement curve')
            paths[k]=p
    data={}
    with duckdb.connect(config={'threads':1}) as db:
        for role,p in paths.items():
            frame=fingerprint(db,p) if role in ('fit','score') else db.read_parquet(str(p)).df()
            data[role]={str(d)[:10]:g for d,g in frame.groupby('d')}
    return data


def panels(data,day,v):
    fit0=data['fit'][day]
    score0=data['score'].get(day,fit0.iloc[:0])
    if not set(fit0.fingerprint).isdisjoint(score0.fingerprint):
        raise ValueError('Cross-role contamination')
    curve=data.get(v,{}).get(day)
    inp=select(fit0,v,curve)
    inp=inp[inp.compatible]
    hold=select(score0,v,curve) if v in ('restricted','am','pm') else score0
    return fit0,score0,inp,hold

def signature():
    """Portable proof. Record the exact implementation that generated a fresh refit."""
    from spxv2.calibration_run import signature as portable
    return dict(portable(),sensitivity=digest(Path(__file__)))


def verify_fit(row,frame):
    starts=row['starts']
    enough=adequate(len(frame),frame.expiry.nunique(),'fit')
    if len(starts)!=3*enough or (row['status']=='insufficient')==enough or row['n']!=len(frame):
        raise ValueError('Incorrect eligibility or start count')
    box=BOX.copy()
    if row['variant']=='wide':
        box[3,1]=3.
    for i,start in enumerate(starts):
        events=start['events']
        if (i!=start['start'] or len(events)!=start['requests'] or
            sum(e['actual'] for e in events)!=start['actual'] or not 0<start['actual']<=100):
            raise ValueError('Call budget drift')
        np.testing.assert_allclose(start['initial'],(STARTS[i]-box[:,0])/np.diff(box).ravel(),rtol=0,atol=1e-12)
    usable=[s for s in starts if s['exit']!='numerical' and s['loss'] is not None]
    if not usable:
        if row['params'] is not None or row['status'] not in ('failed','insufficient'):
            raise ValueError('Unjustified acceptance')
        return {}
    win=min(usable,key=lambda x:(x['loss'],x['start']))
    if (row['params'],row['selected'],row['status'],row['loss'])!=(win['params'],win['start'],win['exit'],win['loss']):
        raise ValueError('Selection drift')
    if not np.all((np.asarray(row['params'])>=box[:,0]-1e-12)&(np.asarray(row['params'])<=box[:,1]+1e-12)):
        raise ValueError('Parameters outside box')
    return win


def errors(q,table):
    """Keep unpriced sides missing, including whole-panel pricing failures."""
    available=np.isfinite(table.rate)&np.isfinite(table.carry)
    n=int(table.compatible.sum())
    valid=adequate(n,table.loc[table.compatible,'expiry'].nunique(),'score')
    if (q['all_count'],q['supported'],q['compatible_count'],q['adequate'])!=(len(table),int(available.sum()),n,valid):
        raise ValueError('Changed score population')
    result=pd.Series(np.nan,index=table.index,dtype=float)
    if q['status']=='priced':
        p=np.asarray(q['predictions'])
        shown=table[available]
        if len(shown)!=q['priced'] or p.shape!=(len(shown),) or not np.isfinite(p).all():
            raise ValueError('Invalid prices')
        err=np.abs(p-shown.mid.to_numpy())
        hits=((shown.bid<=p)&(p<=shown.ask)).sum()
        np.testing.assert_allclose([err.sum(),err@err,hits],[q['absolute'],q['squared'],q['hits']],rtol=1e-10,atol=1e-8)
        result.loc[available]=err
    elif q['status'] not in ('no_parameters','no_inputs','pricing_failure') or 'predictions' in q:
        raise ValueError('Invalid scoring exit')
    return result


def paired(original,variant,a,b):
    """Use a verified subset of the same date, physical line and side in both panels."""
    keys=['line','side','fingerprint']
    if (not variant.index.is_unique or not original.index.is_unique or
        not variant[keys].equals(original.loc[variant.index,keys])):
        raise ValueError('Different score identity')
    shared=variant.compatible&original.compatible.loc[variant.index]
    values=pd.DataFrame(dict(base=a.loc[variant.index],changed=b))
    priced=values.notna().all(axis=1)
    main=shared&priced
    n=int(main.sum())
    terms=int(variant.loc[main,'expiry'].nunique())
    ok=adequate(n,terms,'score')
    out=dict(compatible=int(shared.sum()),common=n,terms=terms,supported=ok,wide_n=int(priced.sum()))
    for prefix,mask in [('main',main),('wide',priced)]:
        # A missing aggregate is distinct from an observed zero.
        for name in values:
            out[prefix+'_'+name]=float(values.loc[mask,name].sum()) if mask.any() else np.nan
    return out


def one(record,sha,base,original,variant,fit0,inp,base_error):
    row=dict(date=record['date'],engine=record['engine'],variant=record['variant'],receipt=sha,
             n_fit=len(inp),original_fit=len(fit0),n_score=len(variant),original_score=len(original),
             starts=len(record['starts']),calls=sum(s['actual'] for s in record['starts']),
             cpu=sum(s['cpu'] for s in record['starts'])+record['score'].get('cpu',0.))
    if (record['original_fit'],record['original_score'])!=(len(fit0),len(original)):
        raise ValueError('Incorrect original population')
    for name,rec,frame in [('base_',base,fit0),('alt_',record,inp)]:
        win=verify_fit(rec,frame)
        q=rec['score']
        if (rec['params'] is None)!=(q['status']=='no_parameters'):
            raise ValueError('Missing parameter inconsistency')
        row.update({name+k:w for k,w in dict(status=rec['status'],score=q['status'],priced=q.get('priced',0),
                   boundary=win.get('boundary'),weak=win.get('weak'),condition=win.get('condition'),
                   unstable=rec.get('unstable'),loss=rec.get('loss')).items()})
        row.update({name+k:w for k,w in zip(ORDER,rec['params'] or [np.nan]*5)})
    row.update(paired(original,variant,base_error,errors(record['score'],variant)))
    return row


def aggregate(m,rows,*,portable=False):
    """Rebuild all sufficient statistics from the two receipt streams for a single month."""
    data=populations(m)
    table=dates()
    expected=tasks(table.loc[table.month==m])
    proof=signature() if portable else ORIGINAL
    if set(rows)!=set(expected):
        raise ValueError('Incomplete or foreign C04 task set')
    output=[]
    with ZipFile(verified('receipts/'+m+'.zip')) as archive:
        base={}; cache={}
        for day,engine,v in expected:
            if (day,v) not in cache:
                cache[day,v]=panels(data,day,v)
            fit0,original,inp,variant=cache[day,v]
            if (day,engine) not in base:
                member=f'{engine}/{day}.json.gz'
                blob=archive.read(member)
                if sha256(blob).hexdigest()!=PROOF['days'][member]:
                    raise ValueError('Baseline corruption')
                b=json.loads(gzip.decompress(blob))
                if (b['date'],b['engine'],b['variant'],b['inputs'])!=(day,engine,'base',
                    {k:specification(m)[k] for k in ('fit','score')}):
                    raise ValueError('Wrong baseline')
                base[day,engine]=b,errors(b['score'],original)
            b,base_error=base[day,engine]
            raw=rows[day,engine,v]
            r=json.loads(gzip.decompress(raw))
            if (r['date'],r['engine'],r['variant'],r['proof'],r['inputs'])!=(day,engine,v,proof,specification(m)):
                raise ValueError('Changed input identity')
            output.append(one(r,sha256(raw).hexdigest(),b,original,variant,fit0,inp,base_error))
    return pd.DataFrame(output)
