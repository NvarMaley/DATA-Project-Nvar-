"""Resumable private session ledger for notebook 09. OpenAI Codex assisted."""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time
import duckdb
import numpy as np
from .stage import ROOT,digest
from .forward_readers import fit_reader,score_reader
from .heston_scalar import ScalarCompiler
from .calibration import fit,prices,contracts,adequate

BASE = ROOT/'runs/calibration'
ENGINES = ('scalar','guarded')
FILES = [ROOT/'config/acceptance.json',ROOT/'runs/forward/complete.json',
         ROOT/'runs/forward/daily.parquet',*[Path(__file__).with_name(n) for n in
         ('calibration.py','calibration_run.py','heston_cases.py','heston_scalar.py',
          'heston_batch.py','heston_callback.cpp')]]


def signature():
    return {p.name:digest(p) for p in FILES}


def calendar(db):
    days = db.read_parquet(str(ROOT/'runs/forward/daily.parquet')).filter(
        "source_status!='off_calendar'").order('d').df()
    days.d = days.d.astype(str)
    if len(days)!=3272 or not days.d.is_unique or days.d.max()>='2023-01-01':
        raise ValueError('Calendar changed')
    return days


def read(db,path):
    return db.read_parquet(str(path)).project("""d,expiry,line,side,k::double as k,
      spot::double as spot,days,mid,bid::double as bid,ask::double as ask,
      rate,carry,compatible,role,reporting_label""").order('d,line,side').df()


def save(path,row):
    path.parent.mkdir(exist_ok=True,parents=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(gzip.compress(json.dumps(row,allow_nan=False,default=lambda x:x.item()).encode(),mtime=0))
        temp = Path(stream.name)
    temp.replace(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def evaluate(frame,params,engine,compiler):
    mask = frame.compatible.to_numpy()
    available = np.isfinite(frame.rate.to_numpy()) & np.isfinite(frame.carry.to_numpy())
    out = dict(all_count=len(frame),compatible_count=int(mask.sum()),supported=int(available.sum()),
               adequate=adequate(int(mask.sum()),frame[mask].expiry.nunique(),'score'))
    if params is None or not available.any():
        return dict(out,status='no_parameters' if params is None else 'no_inputs')
    begin,clock = perf_counter(),process_time()
    try:
        values,falls = prices(contracts(frame[available]),params,engine,compiler)
        residual = values-frame.mid.to_numpy()[available]
        return dict(out,status='priced',fallback=falls,wall=perf_counter()-begin,cpu=process_time()-clock,
            priced=len(values),absolute=float(abs(residual).sum()),squared=float(residual@residual),
            hits=int(((values>=frame.bid.to_numpy()[available])&(values<=frame.ask.to_numpy()[available])).sum()),
            predictions=values.tolist())
    except (ArithmeticError,ValueError) as exc:
        return dict(out,status='pricing_failure',reason=str(exc)[:160],wall=perf_counter()-begin,cpu=process_time()-clock)


def run(engine,offset=0,stride=1,limit=None):
    if engine not in ENGINES or not 0<=offset<stride:
        raise ValueError('Invalid engine or partition')
    db = duckdb.connect(config={'threads':1})
    compiler = ScalarCompiler()
    proof = signature()
    folder = BASE/digest_key(proof)
    days = calendar(db)
    count = 0
    for month,block in days.groupby(days.d.str.replace('-','').str[:6]):
        todo = [row for row in block.itertuples() if row.Index%stride==offset and
                not (folder/engine/(row.d+'.json.gz')).exists()]
        if not todo:
            continue
        fit_path = fit_reader(month)
        inputs = read(db,fit_path)
        targets = None
        for row in todo:
            frame = inputs[inputs.d==row.d]
            if len(frame)!=row.retained_fit or not frame.compatible.all() or (
                adequate(len(frame),frame.expiry.nunique(),'fit')!=row.fit_ready):
                raise ValueError('Fit reconciliation '+row.d)
            result = fit(frame,engine,compiler)
            if row.source_status=='missing':
                result['status']='missing'
            if targets is None:
                score_path = score_reader(month)
                targets = read(db,score_path)
                provenance = {role:digest(path) for role,path in [('fit',fit_path),('score',score_path)]}
            score = targets[targets.d==row.d]
            if len(score)!=row.score_total or score.compatible.sum()!=row.score_ok:
                raise ValueError('Score reconciliation '+row.d)
            result.update(date=row.d,period=row.period,engine=engine,variant='base',n=len(frame),
                expiries=frame.expiry.nunique(),inputs=provenance,proof=proof,
                score=evaluate(score,result['params'],engine,compiler))
            save(folder/engine/(row.d+'.json.gz'),result)
            count+=1
            print(row.d,engine,result['status'],result.get('loss'),[s['actual'] for s in result['starts']],flush=True)
            if limit and count>=limit:
                return


def digest_key(proof):
    from hashlib import sha256
    return sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',choices=ENGINES)
    parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--limit',type=int)
    run(**vars(parser.parse_args()))
