"""Calendar reconciliation and private evidence export. OpenAI Codex assisted."""
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
import json
import duckdb
import numpy as np
import pandas as pd
from .calibration_run import BASE,calendar,signature,digest_key,ENGINES,load,digest,read,score_reader
from .calibration import C,BOX,STARTS,adequate,weights


def objective_check():
    w = weights(np.array([.1,.5,2.]))
    np.testing.assert_allclose(w,[4/8.25,4/8.25,.25/8.25])
    assert abs(np.linalg.norm(np.sqrt(w)*[1,2,3])-np.sqrt(22.25/8.25))<1e-12
    normalized = (STARTS-BOX[:,0])/(BOX[:,1]-BOX[:,0])
    assert np.all((normalized>=0)&(normalized<=1))
    np.testing.assert_allclose(BOX[:,0]+normalized*(BOX[:,1]-BOX[:,0]),STARTS)
    for role,n,m in [('fit',50,5),('score',25,3)]:
        assert adequate(n,m,role) and not adequate(n-1,m,role) and not adequate(n,m-1,role)
    return normalized


def snapshot():
    proof = signature()
    folder = BASE/digest_key(proof)
    db = duckdb.connect(config={'threads':1})
    sessions = calendar(db)
    rows,starts,events,ident = [],[],[],[]
    for day in sessions.itertuples():
        for engine in ENGINES:
            path = folder/engine/(day.d+'.json.gz')
            line = dict(date=day.d,period=day.period,engine=engine,source=day.source_status,
                eligible=bool(day.fit_ready),fit_count=int(day.retained_fit),score_total=int(day.score_total),
                score_compatible=int(day.score_ok),evaluation_ready=bool(day.score_ready),
                status='pending' if day.fit_ready else 'missing' if day.source_status=='missing' else 'insufficient',
                completed=False,params=None)
            rows.append(line)
            if not path.exists():
                continue
            r = load(path)
            if (r['date'],r['engine'],r['proof'],r['n'],r['variant'])!=(day.d,engine,proof,day.retained_fit,'base'):
                raise ValueError('Invalid result identity')
            if len(r['starts'])!=3*int(day.fit_ready):
                raise ValueError('Lost restart')
            key = dict(date=day.d,engine=engine,variant='base')
            line.update(completed=True,status=r['status'],params=r['params'],loss=r.get('loss'),
                selected=r.get('selected'),score_status=r['score']['status'],receipt=digest(path))
            for start in r['starts']:
                calls = start.pop('events')
                if not (sum(x['actual'] for x in calls)==start['actual']<=100 and
                        len(calls)==start['requests'] and [x['request'] for x in calls]==list(range(1,len(calls)+1))):
                    raise ValueError('Unreconciled call ledger')
                events.extend(dict(**key,start=start['start'],**x) for x in calls)
                starts.append(dict(**key,**start))
                ident.append(dict(**key,start=start['start'],spectrum=start['spectrum'],
                    condition=start.get('condition'),weak=start.get('weak'),boundary=start.get('boundary'),
                    feller=start.get('feller'),span=r.get('span'),unstable=r.get('unstable'),
                    converged_only=r.get('converged_only')))
    fits = pd.DataFrame(rows)
    assert len(fits)==6544 and fits.eligible.sum()==6268
    assert len(fits[fits.period=='validation'])==1512
    assert len(fits.query("period=='validation' and source=='observed'"))==1486
    if not starts:
        raise RuntimeError('Run the development demonstration before exporting')
    with TemporaryDirectory(dir=BASE) as tmp:
        dest = Path(tmp)
        db.register('fits09',fits)
        db.execute("copy fits09 to ? (format parquet)",[str(dest/'fits.parquet')])
        for name,items in [('starts',starts),('calls',events),('identification',ident)]:
            pd.DataFrame(items).to_csv(dest/(name+'.csv'),index=False)
        checks = dict(calendar=len(sessions),statuses=len(rows),eligible=int(fits.eligible.sum()),
            receipts=int(fits.completed.sum()),attempts=len(starts),actual=sum(x['actual'] for x in events),
            requests=len(events),pending=int((fits.status=='pending').sum()),full=bool(fits.completed.all()))
        pd.DataFrame([checks]).to_csv(dest/'checks.csv',index=False)
        first = fits[fits.date==sessions.d.iloc[0]]
        assert len(first)==2 and first.completed.all()
        manifest = {p.name:digest(p) for p in dest.iterdir()}
        manifest['calibration_report.py']=digest(Path(__file__))
        receipt = dest/'manifest.json'
        receipt.write_text(json.dumps(manifest,sort_keys=True))
        target = BASE/'reports'/digest(receipt)
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            dest.rename(target)
    return fits,pd.DataFrame(starts),pd.DataFrame(events),checks,target
