"""Notebook 10 marginal domain diagnostics. OpenAI Codex assisted."""
import numpy as np
import pandas as pd

from .synthetic_design import KEYS, BOX

COORDINATES = ('strike_to_spot', *KEYS[2:])
LIMITS = np.vstack(([.7,1.3],[7/365,1],[-.01,.08],[-.25,.15],BOX))


def assess_population(frame, parameters, role, engine):
    """Keep mutually exclusive coverage classes and marginal counts by coordinate."""
    if role not in ('fit','score') or engine not in ('scalar','guarded'):
        raise ValueError('Unsupported role or engine')
    dates = pd.to_datetime(frame['d'],errors='raise')
    if dates.isna().any() or not dates.dt.year.between(2010,2022).all():
        raise PermissionError('Development dates only')
    if not frame['role'].eq(role).all() or frame['compatible'].isna().any():
        raise ValueError('Population roles or compatibility missing')
    if frame.duplicated(['d','line','side']).any():
        raise ValueError('Duplicated economic side')
    if not parameters.index.is_unique or list(parameters.columns)!=list(KEYS[5:]):
        raise ValueError('One ordered five-parameter state per session required')
    years = dates.dt.year.to_numpy()
    state = parameters.reindex(dates.dt.strftime('%Y-%m-%d')).to_numpy(dtype=float)
    spot = frame.spot.to_numpy(dtype=float)
    ratio = np.divide(frame.k.to_numpy(dtype=float),spot,
                      out=np.full(len(spot),np.nan),where=np.isfinite(spot)&(spot>0))
    inputs = np.column_stack((ratio,frame.days.to_numpy(dtype=float)/365,
                              frame.rate,frame.carry,state)).astype(float)
    missing = ~np.isfinite(inputs)
    low = inputs < LIMITS[:,0]
    high = inputs > LIMITS[:,1]
    usable = frame.compatible.to_numpy(dtype=bool) & ~missing.any(axis=1)
    outside = (low|high).any(axis=1)
    output=[]
    for year in np.unique(years):
        subset=years==year
        complete=subset & usable
        totals=dict(year=int(year),role=role,engine=engine,sides=int(subset.sum()),
                    incompatible=int((subset & ~frame.compatible.to_numpy(dtype=bool)).sum()),
                    incomplete=int((subset & ~usable).sum()),assessed=int(complete.sum()),
                    extrapolated=int((complete & outside).sum()),
                    inside=int((complete & ~outside).sum()))
        for i,key in enumerate(COORDINATES):
            output.append(dict(**totals,coordinate=key,below=int((complete & low[:,i]).sum()),
                               above=int((complete & high[:,i]).sum()),
                               missing=int((subset & missing[:,i]).sum())))
    return pd.DataFrame(output)


def development_support():
    """Read only authenticated development partitions. Never use score premiums."""
    import duckdb
    from .calibration_run import BASE, ENGINES, calendar, signature, digest_key, load
    from .forward_readers import fit_reader, score_reader
    from .stage import digest
    db = duckdb.connect(config={'threads':1,'memory_limit':'700MB'})
    try:
        cal = calendar(db)
        proof = signature()
        location = BASE/digest_key(proof)
        pieces = []
        for month, days in cal.groupby(cal.d.str.replace('-','').str[:6]):
            files = {'fit':fit_reader(month),'score':score_reader(month)}
            fingerprints = {name:digest(path) for name,path in files.items()}
            params = {}
            for engine in ENGINES:
                states = {}
                for day in days.d:
                    record = load(location/engine/(day+'.json.gz'))
                    if (record['date'],record['engine'],record['variant'],record['proof'],
                        record['inputs']) != (day,engine,'base',proof,fingerprints):
                        raise ValueError('Calibration receipt drift')
                    if record['params'] is not None:
                        states[day] = record['params']
                params[engine] = pd.DataFrame.from_dict(states,orient='index',columns=KEYS[5:])
            for role, path in files.items():
                frame = db.read_parquet(str(path)).project(
                    'd,line,side,k::double as k,spot::double as spot,days,rate,carry,compatible,role').df()
                frame['d'] = frame.d.astype(str)
                counts = frame.groupby('d').size().reindex(days.d,fill_value=0)
                reference = days.retained_fit if role=='fit' else days.score_total
                if len(frame)!=reference.sum() or not np.array_equal(counts.to_numpy(),reference.to_numpy()):
                    raise ValueError('Session universe changed')
                if frame.empty:
                    continue
                for engine in ENGINES:
                    pieces.append(assess_population(frame,params[engine],role,engine))
        if signature()!=proof:
            raise RuntimeError('Changed calibration sources')
        keys = ['year','role','engine','coordinate']
        result = pd.concat(pieces).groupby(keys,as_index=False).sum()
        if len(result)!=13*2*2*len(COORDINATES):
            raise ValueError('Incomplete annual coordinate panel')
        return result
    finally:
        db.close()
