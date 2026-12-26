"""G1-only comparison of the frozen network with both numerical fits. Codex assisted.

./python.sh scripts/score23.py --release FILE --sha256 RELEASE_SHA --panels DIR
    --fits DIR --out runs/score23 --workers 4 [--dates YYYY-MM-DD ...]
    [--transfer] [--merge-only]

FILE is the market input release, adjacent to its calendar.csv. DIR for panels
contains master tasks.json and YYYY-MM-DD/{fit,score}.parquet. DIR for fits
contains {scalar,guarded}/YYYY-MM-DD.json.gz. Restricted date batches only write
daily archives. A complete run, or --merge-only, verifies the calendar and
publishes matched tables. Optional transfer needs the immediately preceding
scheduled day's own fit, including a verified daily output from the previous batch.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time

import duckdb
import numpy as np
import pandas as pd

import reserved15 as baseline
from export15 import matrix as panel
from merge15 import METHODS, PANELS, SAMPLES, CFG, stats, contrast
from spxv2 import market15 as market
from spxv2.calibration import adequate, ORDER, BOX
from spxv2.reserved_inputs import release_record, calendar
from spxv2.stage import ROOT, digest


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def signature():
    names = ['scripts/'+s+'.py' for s in ('score23','export15','merge15','reserved15')]
    names += ['src/spxv2/'+s+'.py' for s in ('market15','mlp_fit','mlp_design','synthetic_design','reserved_inputs')]
    names += ['evidence/mlp/14.npz','evidence/calibration/fits.csv','evidence/market15/receipts.csv']
    return fingerprint({**baseline.signature(),**{name:digest(ROOT/name) for name in names}})


def inventory(args):
    # Authenticate before reading any real market file or creating an output.
    release = release_record(args.release,args.sha256)
    from release14 import MANIFEST, verify
    if release.get('freeze_sha256')!=digest(MANIFEST):
        raise PermissionError('Market release differs from frozen study')
    verify()
    if digest(market.MODEL)!=market.SHA:
        raise PermissionError('Frozen model changed')
    path = args.release.parent/'calendar.csv'
    if path.is_symlink() or digest(path)!=release['files']['calendar.csv']:
        raise PermissionError('Calendar differs from release')
    sessions = {d.isoformat():s for d,s in sorted(calendar(path).items())}
    manifest = args.panels/'tasks.json'
    record = baseline.assignment(manifest,digest(manifest))
    if record['release_sha256']!=args.sha256:
        raise PermissionError('Different release in master assignment')
    tasks = {(t['date'],t['engine']):t for t in record['tasks']}
    if set(tasks)!={(d,m) for d in sessions for m in METHODS[:2]}:
        raise ValueError('Incomplete scheduled population')
    days = {}
    for d,status in sessions.items():
        task = tasks[d,'scalar']
        if task['source_status']!=status or dict(task,engine='guarded')!=tasks[d,'guarded']:
            raise ValueError('Engine assignments disagree on '+d)
        days[d] = task
    return days


def check_fit(fit, expected):
    starts = fit['starts']
    if [r['start'] for r in starts]!=list(range(3*int(expected))):
        raise ValueError('Restart count or identity')
    for r in starts:
        if not (r['actual']==sum(e['actual'] for e in r['events'])<=100 and
                r['requests']==len(r['events'])):
            raise ValueError('Restart budget drift')
    valid = [s for s in starts if s['loss'] is not None and s['exit']!='numerical']
    if valid:
        best = min(valid,key=lambda s:(s['loss'],s['start']))
        if (best['start'],best['loss'],best['params'],best['exit'])!=(
                fit['selected'],fit['loss'],fit['params'],fit['status']):
            raise ValueError('Invalid selected start')
        x = np.asarray(fit['params'])
        if x.shape!=(5,) or not np.isfinite(x).all() or (x<BOX[:,0]-1e-12).any() or (x>BOX[:,1]+1e-12).any():
            raise ValueError('Fit outside bounds')
    elif fit['params'] is not None or fit['status'] not in (('failed',) if expected else ('missing','insufficient')):
        raise ValueError('Inconsistent fit failure')


def archive(path, task, engine, release):
    if path.is_symlink() or path.parent.is_symlink():
        raise PermissionError('Linked fit receipt')
    blob = path.read_bytes()
    obj = json.loads(gzip.decompress(blob))
    expected = dict(date=task['date'],period='test',variant='base',engine=engine,
                    inputs=task['inputs'],n=task['retained_fit'],source_status=task['source_status'],
                    release_sha256=release,proof=baseline.signature())
    if any(obj.get(k)!=v for k,v in expected.items()) or not baseline.is_hash(obj.get('assignment_sha256')):
        raise ValueError('Receipt does not match assignment')
    if (obj['status']=='missing')!=(task['source_status']=='missing'):
        raise ValueError('Missing session identity')
    return obj,sha256(blob).hexdigest()


def quotes(args, task):
    day = task['date']
    with duckdb.connect(config={'threads':1}) as db:
        fit,score = [baseline.read(db,args.panels,task,role) for role in baseline.ROLES]
    if np.intersect1d(fit.line,score.line).size:
        raise ValueError('Fit and score share a line')
    for frame in (fit,score):
        if not frame.line.between(0,2**53-1).all() or not (frame.line%1==0).all():
            raise ValueError('Unsafe quote ID')
    n = fit.expiry.nunique()
    records, hashes = {}, {}
    for engine in METHODS[:2]:
        path = args.fits/engine/(day+'.json.gz')
        obj, hashes[engine] = archive(path,task,engine,args.sha256)
        if obj['expiries']!=n:
            raise ValueError('Changed fit expiries')
        check_fit(obj,adequate(len(fit),n,'fit'))
        if (obj['params'] is None)!=(obj['score']['status']=='no_parameters'):
            raise ValueError('Predictions and parameter availability disagree')
        records[engine] = obj
    return fit,score,records,hashes


def align(result, x):
    """The numerical receipts store prices only for rows with carry and rates."""
    available = np.isfinite(x[:,5:7]).all(axis=1)
    ok = x[:,10]==1
    ready = adequate(int(ok.sum()),len(np.unique(x[ok,4])),'score')
    if (result['all_count'],result['supported'],result['compatible_count'],result['adequate'])!=(
            len(x),available.sum(),ok.sum(),ready):
        raise ValueError('Different score population')
    out = np.full(len(x),np.nan)
    if result['status']=='priced':
        p = np.asarray(result['predictions'])
        if p.shape!=(int(available.sum()),) or not p.size or not np.isfinite(p).all() or result['priced']!=len(p):
            raise ValueError('Invalid predictions')
        error = p-x[available,9]
        hits = ((p>=x[available,7]) & (p<=x[available,8])).sum()
        np.testing.assert_allclose([abs(error).sum(),error@error,hits],
                                   [result[k] for k in ('absolute','squared','hits')],rtol=1e-10,atol=1e-9)
        out[available] = p
    elif result['status'] not in ('no_inputs','no_parameters','pricing_failure') or 'predictions' in result:
        raise ValueError('Unknown pricing result')
    return out


def mlp(x, params):
    p = np.full(len(x),np.nan)
    report = dict(status='no_parameters',outside_support=0,violations=0)
    if params is None:
        return p,report
    available = np.isfinite(x[:,5:7]).all(axis=1)
    if not available.any():
        return p,dict(report,status='no_inputs')
    a = market.matrix(x[available],params)
    side = x[available,1]
    report['outside_support'] = int(market.support(a).any(axis=1).sum())
    values = market.model()[0](a,side)[0]
    if not np.isfinite(values).all():
        return p,dict(report,status='pricing_failure')
    stock = a[:,0]*np.exp(-a[:,4]*a[:,2])
    bond = a[:,1]*np.exp(-a[:,3]*a[:,2])
    lo,hi = np.maximum(side*(stock-bond),0.),np.where(side>0,stock,bond)
    bad = (values<lo-market.TOL_P)|(values>hi+market.TOL_P)
    p[available] = values
    return p,dict(report,status='priced',violations=int(bad.sum()))


def evaluate(fit, score, records, source):
    """Same 15 objective and pricing kernels. Only fit rows enter the optimizer."""
    start,cpu = perf_counter(), process_time()
    result = market.refit(fit)
    if source=='missing':
        result['status'] = 'missing'
    report = dict(fit=result,wall=perf_counter()-start,cpu=process_time()-cpu,scalar_fixed='no_parameters')
    check_fit(result,adequate(len(fit),len(np.unique(fit[:,4])),'fit'))
    own = np.full((3,len(score)),np.nan)
    fixed = np.full_like(own,np.nan)
    own[0],own[1] = [align(records[k]['score'],score) for k in METHODS[:2]]
    own[2],report['own'] = mlp(score,result['params'])
    fixed[1] = own[1]
    params = records['guarded']['params']
    if params is not None:
        available = np.isfinite(score[:,5:7]).all(axis=1)
        sample = score[available]
        fixed[0,available],report['scalar_fixed'] = market.scalar_at_guarded(market.matrix(sample,params),sample[:,1])
    fixed[2],report['fixed'] = mlp(score,params)
    return {'own':own,'fixed':fixed},report


def publish(path, arrays, report):
    if path.is_symlink() or path.parent.is_symlink():
        raise PermissionError('Linked result')
    payload = json.dumps(report,allow_nan=False,default=lambda n:n.item(),separators=(',',':'))
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        tmp = Path(stream.name)
        np.savez_compressed(stream,receipt=payload,**arrays)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def unpack(path, expected):
    if path.is_symlink() or path.parent.is_symlink():
        raise PermissionError('Linked output')
    with np.load(path,allow_pickle=False) as z:
        data = dict(z)
    report = json.loads(str(data.pop('receipt')))
    if any(report.get(k)!=v for k,v in expected.items()):
        raise ValueError('Stale or mixed output '+path.name)
    return data,report


def prior_params(args, prior, proof):
    if prior=='2022-12-30':
        heston = pd.read_csv(ROOT/'evidence/calibration/fits.csv',float_precision='round_trip')
        network = pd.read_csv(ROOT/'evidence/market15/receipts.csv',float_precision='round_trip')
        selected = heston[heston.date==prior].set_index('engine')
        params = {m:selected.loc[m,ORDER].astype(float).tolist() for m in METHODS[:2]}
        params['mlp'] = network.set_index('date').loc[prior,ORDER].astype(float).tolist()
        if not np.isfinite(list(params.values())).all():
            raise ValueError('Missing 2022 anchor')
        return params
    src = args.out/'daily'/(prior+'.npz')
    _,receipt = unpack(src,dict(date=prior,release_sha256=args.sha256,proof=proof,model_sha256=market.SHA))
    params = {'mlp':receipt['fit']['params']}
    for m in METHODS[:2]:
        path = args.fits/m/(prior+'.json.gz')
        if path.is_symlink() or path.parent.is_symlink() or digest(path)!=receipt['fit_hashes'][m]:
            raise ValueError('Changed previous session')
        params[m] = receipt['params'][m]
    return params


def single(args, task, prior, proof, merge):
    release_record(args.release,args.sha256)
    if signature()!=proof:
        raise PermissionError('Scoring code changed')
    day = task['date']
    fit,frame,records,hashes = quotes(args,task)
    x,y = panel(fit),panel(frame)
    ok = y[:,10]==1
    available = np.isfinite(y[:,5:7]).all(axis=1)
    ready = adequate(int(ok.sum()),len(np.unique(y[ok,4])),'score')
    source = task['source_status']
    expected = dict(date=day,source=source,release_sha256=args.sha256,proof=proof,
                    model_sha256=market.SHA,fit_hashes=hashes,input_sha256=fingerprint(task['inputs']),
                    params={m:records[m]['params'] for m in METHODS[:2]},score_ready=ready)
    keys = dict(date=day,source=source,line=y[:,0].astype(np.int64),side=y[:,1].astype(np.int8),
                mid=y[:,9],bid=y[:,7],ask=y[:,8],available=available,compatible=ok)
    target = args.out/'daily'/(day+'.npz')
    if not merge and not target.exists():
        panels,info = evaluate(x,y,records,source)
        publish(target,{**keys,**panels},{**expected,**info})
    out,info = unpack(target,expected)
    for key,value in keys.items():
        np.testing.assert_array_equal(out[key],value)
    for i,m in enumerate(METHODS[:2]):
        np.testing.assert_array_equal(out['own'][i],align(records[m]['score'],y))
    np.testing.assert_array_equal(out['fixed'][1],out['own'][1])
    result = info['fit']
    check_fit(result,adequate(len(x),len(np.unique(x[:,4])),'fit'))
    starts = result['starts']
    audit = dict(date=day,source=source,score_ready=ready,n_fit=len(fit),n_score=len(frame),
        available=int(available.sum()),compatible=int(ok.sum()),input_sha256=expected['input_sha256'],
        output_sha256=digest(target),scalar_status=records['scalar']['status'],
        guarded_status=records['guarded']['status'],mlp_status=result['status'],
        fixed_scalar_status=info['scalar_fixed'],mlp_starts=len(starts),
        mlp_calls=sum(t['actual'] for t in starts),mlp_selected=result.get('selected'),
        mlp_loss=result.get('loss'),mlp_unstable=result.get('unstable'),mlp_cpu=info['cpu'],mlp_wall=info['wall'])
    audit.update(zip(ORDER,result['params'] or [np.nan]*5))
    names = list(PANELS)
    if prior:
        params = prior_params(args,prior,proof)
        transfer = args.out/'transfer'/(day+'.npz')
        origin = dict(expected,prior=prior,prior_params=params)
        if not merge and not transfer.exists():
            pred = np.full_like(out['own'],np.nan)
            status = {}
            for i,m in enumerate(METHODS[:2]):
                code = baseline.compiler() if params[m] is not None and available.any() else None
                old = baseline.evaluate(frame,params[m],m,code)
                pred[i] = align(old,y)
                status[m] = old['status']
            pred[2],detail = mlp(y,params['mlp'])
            publish(transfer,{'transfer':pred},dict(origin,engines=status,transfer=detail))
        more,lag = unpack(transfer,origin)
        out['transfer'] = more['transfer']
        info['transfer'] = lag['transfer']
        names.append('transfer')
        audit.update(prior=prior,transfer_sha256=digest(transfer),
                     lag_scalar=lag['engines']['scalar'],lag_guarded=lag['engines']['guarded'])
    rows = []
    for name in names:
        pred = out[name]
        for p in pred:
            if np.isfinite(p).any() and not np.array_equal(np.isfinite(p),available):
                raise ValueError('Partially scored session')
        for key in ('status','outside_support','violations'):
            audit[name+'_'+key] = info[name][key]
        for sample,mask in [('compatible',ok & ready),('all',np.ones(len(ok),bool))]:
            metrics = stats(pred,y[:,9],y[:,7],y[:,8],mask)
            if metrics['matched']!=min(metrics[m+'_priced'] for m in METHODS):
                raise ValueError('Lost matched keys')
            rows.append(dict(date=day,panel=name,sample=sample,**metrics))
    return rows,audit


def summaries(scores):
    """Keep gaps on the calendar. January was exposed and is reported separately."""
    summary,tests = [],[]
    jan = scores.date.str[5:7]=='01'
    for window,section in [('full',scores),('january',scores[jan]),('feb_dec',scores[~jan])]:
        for (name,sample),df in section.groupby(['panel','sample']):
            df = df.sort_values('date').reset_index(drop=True)
            if df.date.duplicated().any():
                raise ValueError('Repeated session')
            matched = df[df.matched>0]
            n = matched.matched
            for m in METHODS:
                a,q,h = [matched[m+'_'+k] for k in ('abs','sq','hits')]
                summary.append(dict(window=window,panel=name,sample=sample,method=m,
                    scheduled=len(df),days=len(n),eligible=df.eligible.sum(),priced=df[m+'_priced'].sum(),
                    matched=n.sum(),mae=(a/n).mean(),rmse=np.sqrt((q/n).mean()),hit=(h/n).mean(),
                    quote_mae=a.sum()/n.sum() if len(n) else np.nan,
                    quote_rmse=np.sqrt(q.sum()/n.sum()) if len(n) else np.nan,
                    quote_hit=h.sum()/n.sum() if len(n) else np.nan))
            if len(n)>1:
                for length in CFG['bootstrap']['block_sessions']:
                    results = contrast(df,length,reps=CFG['bootstrap']['replicates'],seed=CFG['seeds']['bootstrap'])
                    tests.append(results.assign(window=window,panel=name,sample=sample,
                        descriptive=(window=='january' or len(n)<2*length)))
    return pd.DataFrame(summary), pd.concat(tests,ignore_index=True) if tests else pd.DataFrame()


def merge_tables(args, days, results, proof):
    rows,receipts = [],[]
    for records,detail in results:
        rows.extend(records)
        receipts.append(detail)
    scores,details = pd.DataFrame(rows),pd.DataFrame(receipts)
    if details.date.tolist()!=list(days) or len(scores)!=(6 if args.transfer else 4)*len(days):
        raise ValueError('Incomplete annual ledger')
    summary,tests = summaries(scores)
    if inventory(args)!=days or proof!=signature():
        raise ValueError('Inputs changed during aggregation')
    files = {}
    for name,table in [('sessions',scores),('receipts',details),('summary',summary),('contrasts',tests)]:
        target = args.out/(name+'.csv')
        with NamedTemporaryFile(mode='w',dir=args.out,delete=False) as stream:
            table.to_csv(stream,index=False)
            temp = Path(stream.name)
        temp.replace(target)
        files[target.name] = digest(target)
    receipt = dict(stage='score23',release_sha256=args.sha256,proof=proof,model_sha256=market.SHA,
                   scheduled=len(days),transfer=args.transfer,files=files,exposure='January previously seen')
    with NamedTemporaryFile(mode='w',dir=args.out,delete=False) as stream:
        json.dump(receipt,stream,indent=2,sort_keys=True)
        tmp = Path(stream.name)
    tmp.replace(args.out/'complete.json')
    print('Verified',len(details),'scheduled days and',len(scores),'panel summaries',flush=True)


def run(args):
    days = inventory(args)
    dates = sorted(args.dates or days)
    if args.workers<1 or len(set(dates))!=len(dates) or not set(dates)<=days.keys() or (args.merge_only and args.dates):
        raise ValueError('Use distinct scheduled dates, a positive worker count and full-calendar merges')
    if args.out.is_symlink() or args.out.resolve() in (args.fits.resolve(),args.panels.resolve()):
        raise PermissionError('Choose a separate output folder')
    proof = signature()
    prior = dict(zip(days,['2022-12-30',*list(days)[:-1]]))
    if not args.merge_only:
        for path in [args.out/'daily']+([args.out/'transfer'] if args.transfer else []):
            if path.is_symlink():
                raise PermissionError('Linked output')
            path.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(min(args.workers,len(dates)),mp_context=mp.get_context('spawn')) as pool:
        if not args.merge_only:
            for lagged in ([False,True] if args.transfer else [False]):
                jobs = [pool.submit(single,args,days[day],prior[day] if lagged else None,proof,False) for day in dates]
                for job in as_completed(jobs):
                    _,detail = job.result()
                    print(detail['date'],'transfer' if lagged else 'same_day',detail['mlp_status'],flush=True)
        if not args.dates:
            jobs = [pool.submit(single,args,days[d],prior[d] if args.transfer else None,proof,True) for d in dates]
            merge_tables(args,days,[j.result() for j in jobs],proof)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('release','panels','fits'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/score23')
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--dates',nargs='+')
    parser.add_argument('--transfer',action='store_true')
    parser.add_argument('--merge-only',action='store_true')
    run(parser.parse_args())
