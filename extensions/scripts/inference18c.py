"""Chapter 18c paired conditional inference. OpenAI Codex assisted.

Use --date for sharded bootstrap, --pack --date for lossless consolidation,
--merge for release with mandatory loss-ledger checks, --verify for compact
replay, and --verify --full for replay with the original dated loss files.
"""
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from itertools import combinations
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parents[1]
OUT = EXT/'evidence/18c'
GATE = EXT/'evidence/17b/gate.json'
PLAN = EXT/'plans/18c.md'
DRAWS = 10000
MIN_STREAM = 9000
FIXED = ('scalar','guarded','mlp','projection1','projection2','half','unhedged')
LEARNED = ('lstm_es','lstm_mse','ff_es','rl_es','rl_mse')
RULES = FIXED[:4]+LEARNED
METHODS = FIXED+tuple(m for m in LEARNED for _ in range(10))
SEEDS = (-1,)*7+tuple(range(10))*5
MAIN = np.r_[0:4,7:57]
PAIRS = [(j,i) for i,j in combinations(range(len(RULES)),2)]
METRICS = ('es95','es99','mean_loss','financed_fees','zero_bp','five_bp')
TABLES = ('coverage','seeds','dates','policies','contrasts','omissions')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))


def risk(rows, divisor=20):
    """Fractional empirical upper tail, including negative losses."""
    x = np.asarray(rows,float)
    require(x.ndim==2 and x.shape[1]>0 and np.isfinite(x).all(), 'Invalid ES panel')
    n = x.shape[1]
    k, rem = divmod(n,divisor)
    ranked = np.sort(x,axis=1)[:,::-1]
    return (ranked[:,:k].sum(1)+ranked[:,k]*(rem/divisor))/(n/divisor)


def counts_by_stream(sizes, index, start, stop):
    """Draw in matched order within each stream. Replicates have separate RNGs."""
    n = sum(sizes)
    raw = np.empty((stop-start,n),dtype=np.int64)
    for b,row in enumerate(raw,start):
        rng = np.random.default_rng(np.random.SeedSequence([581801,index,b]))
        offset = 0
        for length in sizes:
            row[offset:offset+length] = rng.integers(length,size=length)+offset
            offset += length
    raw += n*np.arange(len(raw))[:,None]
    return np.bincount(raw.ravel(),minlength=raw.size).reshape(len(raw),n).astype(np.int32)


def tail_by_count(x, order, counts):
    """Rerank exactly by applying fresh sampled counts to descending losses.

    Read only a prefix when it spans the required mass in every replicate.
    All units are twentieths of a path. Ties at the boundary have equal value.
    """
    n = len(order)
    top = order[:n//16+32]
    frequency = counts[:,top]
    if (frequency.sum(1)*20<n).any():
        top,frequency = order,counts[:,order]
    before = frequency.cumsum(1,dtype=np.int32)-frequency
    units = np.minimum(frequency*20,np.maximum(n-before*20,0))
    return (np.ascontiguousarray(units)*x[top]).sum(1)/n


def resample(x, sizes, index, first=0, stop=DRAWS, batch=32):
    require(x.ndim==2 and x.shape[1]==sum(sizes) and min(sizes)>0 and np.isfinite(x).all(),
            'Invalid resampling support')
    require(0<=first<stop<=DRAWS and batch>0,'Invalid replicate bounds')
    order = np.argsort(-x,axis=1,kind='stable')
    result = np.empty((stop-first,len(x)))
    for left in range(first,stop,batch):
        right = min(stop,left+batch)
        counts = counts_by_stream(sizes,index,left,right)
        for i,row in enumerate(x):
            result[left-first:right-first,i] = tail_by_count(row,order[i],counts)
    return result


def describe(loss,fees):
    """All non-bootstrap date statistics, keeping extra controls off the primary mask."""
    require(loss.shape==fees.shape and loss.shape[0]==57 and loss.ndim==2 and loss.shape[1]%3==0,
            'Unexpected ledger shape')
    valid = np.isfinite(loss)
    require(not np.isinf(loss).any() and not np.isinf(fees).any()
            and np.array_equal(valid,np.isfinite(fees)) and (fees[valid]>=0).all(),'Invalid loss or fees')
    keep = valid[MAIN].all(0)
    sizes = keep.reshape(3,-1).sum(axis=1)
    require(keep.any(),'Empty matched support')
    # Rows 4–6 are supplemental. Row-specific and common estimates stay separate.
    statistics = np.full((57,len(METRICS)),np.nan)
    available = np.full((57,4),np.nan)
    for i,row in enumerate(loss):
        mask = keep & valid[i]
        available[i,:2] = valid[i].sum(),mask.sum()
        if valid[i].any():
            available[i,2] = risk(row[None,valid[i]])[0]
        if mask.any():
            x,fee = row[None,mask],fees[i,mask]
            statistics[i] = (risk(x)[0],risk(x,100)[0],x.mean(),fee.mean(),
                             risk(x-fee)[0],risk(x+4*fee)[0])
            available[i,3] = risk(loss[3:4,mask])[0]
    return keep,dict(sizes=sizes,statistics=statistics,available=available)


def design(gate):
    dates = json.loads(gate.read_text())['dates']
    require(len(dates)==30 and len({d['date'] for d in dates})==30
            and [d['date'] for d in dates]==sorted(d['date'] for d in dates)
            and sorted((d['group'],d['stratum']) for d in dates)==[(g,k) for g in range(3) for k in range(10)]
            and all(d['size']>0 for d in dates),'Invalid date register')
    return dates


def identity(gate,index,sha):
    entry = design(gate)[index]
    return dict(index=index,date=entry['date'],group=entry['group'],size=entry['size'],
                stratum=entry['stratum'],gate=digest(gate),models=sha,
                plan=digest(PLAN),script=digest(Path(__file__)))


def inputs(root,index,sha,gate):
    import transfer18c as transfer
    path = root/f'date_{index:02d}.npz'
    before = digest(path)
    meta = transfer.verify(path,index,sha)
    expected = identity(gate,index,sha)
    require(METHODS==transfer.METHODS and SEEDS==transfer.SEEDS
            and expected['gate']==transfer.GATE and all(meta[k]==expected[k] for k in
            ('index','date','group','size','stratum')),'Transfer contract changed')
    with np.load(path,allow_pickle=False) as z:
        loss,fees = z['loss'],z['fees']
    require(before==digest(path),'Input changed during read')
    mask,summary = describe(loss,fees)
    return dict(**expected,source=before),summary,loss[MAIN][:,mask]


def store(path,meta,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as temp:
        tmp=Path(temp.name)
        np.savez_compressed(temp,meta=encode(meta),**arrays)
        temp.flush()
        os.fsync(temp.fileno())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path,expected):
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)=={'meta','sizes','statistics','available','draws'},'Bootstrap fields')
        info=json.loads(str(z['meta']))
        data={k:z[k] for k in z.files if k!='meta'}
    require(all(info[k]==v for k,v in expected.items()) and len(info['source'])==64,
            'Mismatched evidence')
    start,end=info['first'],info['stop']
    require(0<=start<end<=DRAWS and data['draws'].shape==(end-start,len(MAIN)),
            'Incomplete bootstrap block')
    sizes,stats,available = data['sizes'],data['statistics'],data['available']
    require(sizes.shape==(3,) and sizes.dtype.kind in 'iu' and (sizes>=0).all()
            and (sizes<=10000).all() and sizes.sum()>0 and stats.shape==(57,len(METRICS))
            and available.shape==(57,4) and (available[MAIN,1]==sizes.sum()).all()
            and (available[:,0]>=available[:,1]).all() and (available[:,0]<=30000).all()
            and np.isfinite(stats[MAIN]).all() and np.isfinite(available[MAIN]).all(),
            'Inconsistent date summaries')
    require(np.isfinite(data['draws']).all() if min(sizes)>=MIN_STREAM
            else np.isnan(data['draws']).all(),'Invalid bootstrap support')
    return info,data


def packed(root,index):
    return root/'bootstrap'/f'date_{index:02d}.npz'


def calculate(root,index,sha,gate,first,stop):
    require(0<=first<stop<=DRAWS,'Replicate range')
    path = packed(root,index)
    if (first,stop)!=(0,DRAWS):
        path=path.parent/f'{index:02d}'/f'{first:05d}-{stop:05d}.npz'
    require(not path.exists(),'Output already exists')
    info,data,rows = inputs(root,index,sha,gate)
    sizes=data['sizes']
    data['draws']=(resample(rows,sizes,index,first,stop) if min(sizes)>=MIN_STREAM
                   else np.full((stop-first,len(MAIN)),np.nan))
    store(path,dict(**info,first=first,stop=stop),data)
    return path


def assemble(files,expected):
    cursor=0
    for f in files:
        info,part=load(f,expected)
        require(info['first']==cursor,'Missing or overlapping replicates')
        if not cursor:
            record=info
            joined={k:v for k,v in part.items() if k!='draws'}
            joined['draws']=np.empty((DRAWS,len(MAIN)))
        else:
            require(info['source']==record['source'],'Mixed date inputs')
            for k in ('sizes','available','statistics'):
                np.testing.assert_array_equal(joined[k],part[k])
        joined['draws'][cursor:info['stop']]=part['draws']
        cursor=info['stop']
    require(cursor==DRAWS,'Incomplete date')
    return dict(record,stop=DRAWS),joined


def pack(root,index,sha,gate):
    dest=packed(root,index)
    files=sorted((dest.parent/f'{index:02d}').glob('*.npz'))
    info,arrays=assemble(files,identity(gate,index,sha))
    store(dest,info,arrays)
    return dest


def holm(p):
    """All planned contrasts stay in the family, even when inference is suppressed."""
    p=np.asarray(p,float)
    missing=np.isnan(p)
    x=np.where(missing,1.,p)
    require(((x>=0)&(x<=1)).all(),'Invalid probability')
    order=np.argsort(x,kind='stable')
    adjusted=np.empty_like(x)
    adjusted[order]=np.minimum(1.,np.maximum.accumulate(x[order]*np.arange(len(x),0,-1)))
    adjusted[missing]=np.nan
    return adjusted


def by_seed(a):
    """Expand fixed rules across seeds. Last input axis is 4 + 5 × 10."""
    require(a.shape[-1]==54,'Unexpected policy dimension')
    return np.concatenate([np.repeat(a[...,:4,None],10,axis=-1),
                           a[...,4:].reshape(*a.shape[:-1],5,10)],axis=-2)


def combine(point,draws,labels):
    """Cross seed and path draws once. Use the same seed count vector on every date."""
    n,reps=draws.shape[:2]
    require(n==30 and draws.shape==(30,reps,54) and point.shape==(30,54),'Invalid date bootstrap')
    counts=np.eye(10)[np.random.default_rng(581802).integers(10,size=(reps,10))].sum(1)/10
    seed,paths,joint,stress=[np.empty((30,reps,9)) for _ in range(4)]
    for d in range(n):
        matrix=by_seed(draws[d])
        paths[d]=matrix.mean(2)
        seed[d]=np.einsum('is,bs->bi',by_seed(point[d]),counts)
        joint[d]=np.einsum('bis,bs->bi',matrix,counts)
        paths[d,:,:4]=draws[d,:,:4]
        seed[d,:,:4]=point[d,:4]
        joint[d,:,:4]=draws[d,:,:4]
    # Resample dates only for the heterogeneity diagnostic, within each VIX group.
    pick=np.random.default_rng(581803).integers(10,size=(reps,3,10))
    for g in range(3):
        subset=np.flatnonzero(labels==g)
        require(len(subset)==10,'Incomplete regime')
        stress[subset]=joint[subset[pick[:,g,:]].T,np.arange(reps)]
    return dict(paths=paths,seeds=seed,joint=joint,stress=stress)


def bounds(distribution):
    return np.quantile(distribution,[.025,.975])


def compare(dates,point,draws,eligible):
    """Point, cost and uncertainty tables. The gap is always first minus reference."""
    require(len(dates)==30 and point.shape==(30,54,len(METRICS)) and np.isfinite(point).all(),
            'Incomplete primary observations')
    labels=np.array([d['group'] for d in dates])
    years=np.array([int(d['date'][:4]) for d in dates])
    sizes=np.array([d['size'] for d in dates])
    reps=draws.shape[1]
    samples=combine(point[:,:,0],draws,labels)
    seeds=by_seed(point[:,:,0])
    values=by_seed(point.transpose(0,2,1)).mean(-1).transpose(0,2,1)
    values[:,:4]=point[:,:4]
    differences,policies,contrasts,omissions=[],[],[],[]
    for d,entry in enumerate(dates):
        for i,j in PAIRS:
            difference=values[d,i]-values[d,j]
            differences.append(dict(index=d,date=entry['date'],group=labels[d],first=RULES[i],
                                    reference=RULES[j],**dict(zip(METRICS,difference))))
    for g in (0,1,2,'all'):
        keep=np.ones(30,bool) if g=='all' else labels==g
        infer=bool(eligible[keep].all())
        totals=values[keep].mean(0)
        for i,name in enumerate(RULES):
            policies.append(dict(group=g,policy=name,dates=keep.sum(),**dict(zip(METRICS,totals[i]))))
        for i,j in PAIRS:
            key=dict(group=g,first=RULES[i],reference=RULES[j])
            gaps=values[keep,i,0]-values[keep,j,0]
            paired_seeds=(seeds[keep,i]-seeds[keep,j]).mean(0)
            estimate=gaps.mean()
            np.testing.assert_allclose(paired_seeds.mean(),estimate,atol=1e-8,rtol=1e-10)
            row=dict(**key,dates=keep.sum(),infer=infer,gap=estimate,median=np.median(gaps),
                     minimum=gaps.min(),maximum=gaps.max(),date_sd=gaps.std(ddof=1),
                     negative=(gaps<0).sum(),positive=(gaps>0).sum(),ties=(gaps==0).sum(),
                     stratum_weighted=np.average(gaps,weights=sizes[keep]),
                     seed_min=paired_seeds.min(),seed_max=paired_seeds.max(),
                     seed_sd=paired_seeds.std(ddof=1),original=paired_seeds[:3].mean(),
                     added=paired_seeds[3:].mean(),p=np.nan)
            for kind in samples:
                low=high=np.nan
                if infer:
                    z=(samples[kind][keep,:,i]-samples[kind][keep,:,j]).mean(0)
                    low,high=bounds(z)
                    if kind=='joint':
                        row['p']=(1+np.count_nonzero(np.abs(z-estimate)>=abs(estimate)))/(1+reps)
                row[kind+'_low'],row[kind+'_high']=low,high
            contrasts.append(row)
            for year in np.unique(years[keep]):
                remaining=years[keep]!=year
                omissions.append(dict(**key,omitted_year=year,dates=remaining.sum(),
                                      gap=gaps[remaining].mean() if remaining.any() else np.nan))
    results=pd.DataFrame(contrasts)
    require(len(results)==144,'Wrong testing family')
    results['holm']=holm(results.p)
    return dict(dates=pd.DataFrame(differences),policies=pd.DataFrame(policies),
                contrasts=results,omissions=pd.DataFrame(omissions))


def aggregate(root,gate,sha,full=False):
    """Replay the full aggregate from compact draws, never from partial panels."""
    dates=design(gate)
    files=[packed(root,d) for d in range(30)]
    require(sorted((root/'bootstrap').glob('date_*.npz'))==files,'Expected 30 packed dates')
    point=np.empty((30,54,len(METRICS)))
    draws=np.empty((30,DRAWS,54))
    eligible=np.zeros(30,bool)
    coverage,seed_rows,proof=[],[],{}
    for d,path in enumerate(files):
        expected=identity(gate,d,sha)
        signature=digest(path)
        info,data=load(path,expected)
        require(info['first']==0 and info['stop']==DRAWS and signature==digest(path),
                'Incomplete or changed date')
        if full:
            reference,check,_=inputs(root,d,sha,gate)
            require(reference['source']==info['source'],'Different transfer input')
            for k in check:
                np.testing.assert_allclose(data[k],check[k],atol=1e-8,rtol=1e-11,equal_nan=True)
        proof[path.name]=dict(bootstrap=signature,ledger=info['source'])
        sizes=data['sizes']
        eligible[d]=min(sizes)>=MIN_STREAM
        point[d]=data['statistics'][MAIN]
        draws[d]=data['draws']
        entry=dates[d]
        key=dict(index=d,date=entry['date'],group=entry['group'],stratum=entry['stratum'],
                 size=entry['size'])
        coverage.append(dict(**key,scheduled=30000,matched=sizes.sum(),infer=eligible[d],
                             n0=sizes[0],n1=sizes[1],n2=sizes[2]))
        for i,(method,seed) in enumerate(zip(METHODS,SEEDS,strict=True)):
            valid,n,es,projection=data['available'][i]
            seed_rows.append(dict(**key,method=method,seed=seed,primary=i in MAIN,
                                  available=int(valid),matched=int(n),available_es95=es,
                                  same_mask_projection1=projection,**dict(zip(METRICS,data['statistics'][i]))))
    require(len({v['ledger'] for v in proof.values()})==30,'Repeated transfer archive')
    tables=compare(dates,point,draws,eligible)
    tables.update(coverage=pd.DataFrame(coverage),seeds=pd.DataFrame(seed_rows))
    receipt=dict(stage='18c',models=sha,plan=digest(PLAN),script=digest(Path(__file__)),
                 gate=digest(gate),inputs=proof,reps=DRAWS,family=144)
    return tables,receipt


def merge(root=OUT,gate=GATE,sha=None,*,verify=False,full=False):
    if sha is None:
        sha=digest(root/'weights/final.npz')
    dest=root/'result'
    if not verify:
        require(not dest.exists(),'Release already exists')
    tables,receipt=aggregate(root,gate,sha,full or not verify)
    if verify:
        receipt['files']={name+'.csv':digest(dest/(name+'.csv')) for name in TABLES}
        require(json.loads((dest/'complete.json').read_text())==receipt,'Release receipt changed')
        for k in TABLES:
            stored=pd.read_csv(dest/(k+'.csv'),float_precision='round_trip')
            actual=tables[k].copy()
            if 'group' in actual and 'all' in actual['group'].values.tolist():
                actual['group']=actual['group'].astype(str)
            pd.testing.assert_frame_equal(stored,actual,rtol=1e-10,atol=1e-8,check_dtype=False)
    else:
        with TemporaryDirectory(dir=root) as tmp:
            stage=Path(tmp)/'result'
            stage.mkdir()
            for k in TABLES:
                tables[k].to_csv(stage/(k+'.csv'),index=False)
            receipt['files']={name+'.csv':digest(stage/(name+'.csv')) for name in TABLES}
            (stage/'complete.json').write_text(encode(receipt)+'\n')
            os.rename(stage,dest)
    return tables


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=OUT)
    cli.add_argument('--gate',type=Path,default=GATE)
    cli.add_argument('--sha',help='Frozen weights SHA-256, default reads ROOT/weights/final.npz')
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--date',type=int,choices=range(30))
    mode.add_argument('--merge',action='store_true')
    mode.add_argument('--verify',action='store_true')
    cli.add_argument('--full',action='store_true',help='Recheck loss files on replay (automatic at merge)')
    cli.add_argument('--pack',action='store_true')
    cli.add_argument('--first',type=int,default=0)
    cli.add_argument('--stop',type=int,default=DRAWS)
    args=cli.parse_args()
    root=args.root
    sha=args.sha or digest(root/'weights/final.npz')
    require(len(sha)==64 and all(c in '0123456789abcdef' for c in sha),'Expected a SHA-256')
    if (root/'weights/final.npz').exists():
        require(digest(root/'weights/final.npz')==sha,'Weight fingerprint mismatch')
    if args.date is not None:
        require(not args.full,'Use --full with --merge or --verify')
        if args.pack:
            require((args.first,args.stop)==(0,DRAWS),'Pack requires all draws')
            path=pack(root,args.date,sha,args.gate)
        else:
            path=calculate(root,args.date,sha,args.gate,args.first,args.stop)
        print(path.name,digest(path),flush=True)
    else:
        require(not args.pack and (args.first,args.stop)==(0,DRAWS),'Date mode options')
        merge(root,args.gate,sha,verify=args.verify,full=args.full)
        print('Verified' if args.verify else 'Released','30 dates and 144 comparisons',flush=True)


if __name__=='__main__':
    main()
