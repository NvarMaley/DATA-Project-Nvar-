"""One-factor Heston refits on the unsealed calendar. OpenAI Codex assisted."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import duckdb
from .calibration import CONFIG, C, fit
from .calibration_run import (ROOT, BASE, ENGINES, digest, digest_key, signature, fit_reader,
                              score_reader, ScalarCompiler, save, load, evaluate, calendar)

MARKET = CONFIG['market']
EDGES = MARKET['maturity_edges_days']
VARIANTS = ('equal','wide','spread','otm','half','restricted','am','pm') + tuple(
    f'term{a}_{b}' for a,b in zip(EDGES,EDGES[1:]))
EXTRA = ('roles','am','pm')
FIELDS = ['d','expiry','line','side','k','spot','days','mid','bid','ask','rate','carry',
          'compatible','role','reporting_label','fingerprint','one_key','fwd']

def proof():
    return dict(signature(),sensitivity=digest(Path(__file__)))

def extra_files(month):
    return ['roles']+(['am','pm'] if month>='202207' else [])

@lru_cache(maxsize=1)
def populations(month):
    db = duckdb.connect(config={'threads':1})
    paths = dict(fit=fit_reader(month),score=score_reader(month))
    folder = paths['fit'].parent
    expected = json.loads((folder/'evidence.json').read_text())['files']
    for name in extra_files(month):
        p = folder/(name+'.parquet')
        if p.is_symlink() or digest(p)!=expected[p.name]:
            raise ValueError('Altered calibration input')
        paths[name]=p
    for name,p in paths.items():
        db.read_parquet(str(p)).create_view(name)
    frames = {}
    for role in ['fit','score']:
        df = db.sql(f"""select q.*,r.fingerprint from {role} q join roles r using(d,line,expiry,role)
                       order by q.d,q.line,q.side""").df()
        if len(df)!=db.sql(f'select count(*) from {role}').fetchone()[0] or df.duplicated(['d','line','side']).any():
            raise ValueError('Unexpected pair multiplicity')
        frames[role] = {str(d)[:10]:g[FIELDS].copy() for d,g in df.groupby('d')}
    for name in extra_files(month)[1:]:
        alt = db.sql('from '+name).df()
        frames[name]={str(d)[:10]:g for d,g in alt.groupby('d')}
    db.close()
    return frames,{k:digest(v) for k,v in paths.items()}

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

def compute(task):
    month,date,engine,variant = task
    if engine not in ENGINES or variant not in VARIANTS or not '201001'<=month<='202212' or date.replace('-','')[:6]!=month:
        raise ValueError('Outside C04 plan')
    version = proof()
    out = BASE/'sensitivity'/digest_key(version)/variant/engine/(date+'.json.gz')
    frames,inputs = populations(month)
    if out.exists():
        r = load(out)
        if (r['date'],r['engine'],r['variant'],r['proof'],r['inputs'])!=(date,engine,variant,version,inputs):
            raise ValueError('Receipt drift')
        return str(out)
    base = frames['fit'][date]
    curve = frames.get(variant,{}).get(date)
    selected = select(base,variant,curve)
    selected = selected[selected.compatible]
    compiler = ScalarCompiler()
    result = fit(selected,engine,compiler,variant)
    hold = frames['score'].get(date,base.iloc[:0])
    if set(base.fingerprint)&set(hold.fingerprint):
        raise ValueError('Cross-role contamination')
    score = select(hold,variant,curve) if variant in ('restricted','am','pm') else hold
    result.update(date=date,engine=engine,variant=variant,proof=version,inputs=inputs,
                  original_fit=len(base),n=len(selected),original_score=len(hold),
                  score=evaluate(score,result['params'],engine,compiler))
    save(out,result)
    return str(out)

def jobs(month):
    days = calendar(duckdb.connect(config={'threads':1}))
    dates = days[days.d.str.replace('-','').str[:6]==month]
    if dates.empty or month>='202301':
        raise ValueError('No authorised calendar')
    return [(month,r.d,e,v) for r in dates.itertuples() if r.fit_ready
            for v in VARIANTS if v not in ('am','pm') or month>='202207' for e in ENGINES]
