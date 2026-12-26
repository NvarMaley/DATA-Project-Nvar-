"""Stream standard SPY identifiers by month. OpenAI Codex assisted."""
import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from dateutil.easter import easter
import duckdb
import numpy as np
import pandas as pd
from fd19 import checks,solve
from spy19 import ROOT,phase,YEARS

AUDIT=ROOT/'extensions/evidence/19/audit'
CLOCK=ROOT/'extensions/inputs/19/sessions.csv'
HERE=Path(__file__).resolve().parent
MONTHS=[f'{y}-{m:02d}' for y in YEARS if y!=2023 for m in range(1,13)]


def digest(file):
    with Path(file).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def proof():
    return {p.name:digest(p) for p in [Path(__file__),HERE/'exercise19.cpp',HERE/'fd19.py',
            HERE/'spy19.py',CLOCK,AUDIT/'receipt.json',ROOT/'extensions/plans/19.md']}


@lru_cache(None)
def clock():
    meta=json.loads((AUDIT/'receipt.json').read_text())
    for name,sha in meta['files'].items():
        if digest(AUDIT/name)!=sha:
            raise ValueError('Changed clock')
    d=pd.read_csv(AUDIT/'clock.csv')
    cal=pd.read_csv(CLOCK).date
    if list(cal[cal.between('2008-01-01','2025-12-12')])!=list(d.date) or d.date.iloc[-1]!='2025-12-12':
        raise ValueError('Clock mismatch')
    if list(d.next)!=list(cal[cal.between('2008-01-03','2025-12-15')]):
        raise ValueError('Next-close mismatch')
    if (d.groupby([d.year,(pd.to_datetime(d.date).dt.month-1)//3]).cash.sum()>1).any():
        raise ValueError('Multiple distributions require review')
    return d.set_index('date')


def previous(t):
    t-=dt.timedelta(days=1)
    while (t.weekday()>4 or t==easter(t.year)-dt.timedelta(days=2)
           or (t.year>=2022 and t.month==6 and (t.day==19 or (t.day==18 and t.weekday()==4)
                                                or (t.day==20 and t.weekday()==0)))):
        t-=dt.timedelta(days=1)
    return t


@lru_cache(None)
def exdates(year):
    result=[]
    for q in range(1,5):
        first=dt.date(year,q*3,15)
        friday=first+dt.timedelta(days=(4-first.weekday())%7)
        result.append((previous(friday+dt.timedelta(days=1)),q))
    return result


@lru_cache(None)
def dates(day,expiry):
    # Published expirations include historical Saturdays. The last eligible
    # trading close is used, with the regular Good Friday and Juneteenth rules.
    d=dt.date.fromisoformat(day)
    end=previous(dt.date.fromisoformat(expiry)+dt.timedelta(days=1))
    events=[]
    for year in range(d.year,end.year+1):
        for ex,q in exdates(year):
            if d<ex<=end:
                events.append(((previous(ex)-d).days,q))
    return end,(end-d).days,events


def stream(raw,month,con):
    if month not in MONTHS:
        raise ValueError('Invalid period')
    yr=int(month[:4])
    f=raw/f'options_{yr}.parquet'
    meta=json.loads((AUDIT/'receipt.json').read_text())
    if digest(f)!=meta['sources'][str(yr)]:
        raise ValueError('Raw hash')
    d=clock()
    frame=con.execute("""SELECT date,expiration,contract_id,strike,type,
        (bid>0 AND ask>=bid AND strike>0 AND expiration>=date AND type IN ('call','put')) IS TRUE AS basic
        FROM read_parquet(?) WHERE left(date,7)=? ORDER BY date,expiration,type,strike,contract_id""",
        [str(f),month]).df()
    audit=pd.read_csv(AUDIT/'dates.csv')
    sub=audit[audit.date.str.startswith(month)]
    if len(frame)!=sub.n.sum() or frame.basic.sum()!=sub.basic.sum() or sub.irregular.sum():
        raise ValueError('Contract reconciliation')
    counts=dict(total=len(frame),quote=int((~frame.basic).sum()),no_spot=0,expired=0,cross_split=0,unresolved_expiration=0)
    frame=frame[frame.basic]
    counts['no_spot']=int((~frame.date.isin(d.index)).sum())
    frame=frame[frame.date.isin(d.index)]
    blocks=[]
    ix=[]
    for day,t in frame.groupby('date',sort=False):
        row=d.loc[day]
        delay=(dt.date.fromisoformat(row.next)-dt.date.fromisoformat(day)).days
        for exp,g in t.groupby('expiration',sort=False):
            end,days,events=dates(day,exp)
            if end.isoformat()<='2025-12-12' and end.isoformat() not in d.index:
                counts['unresolved_expiration']+=len(g)
                continue
            if days<delay:
                counts['expired']+=len(g)
                continue
            if end.year>{'fit':2019,'validation':2022,'evaluation':9999}[phase(yr)]:
                counts['cross_split']+=len(g)
                continue
            x=np.zeros((len(g),8+2*len(events)))
            x[:,0]=row.close
            x[:,1]=g.strike
            x[:,2:4]=[row.vol,row.r]
            x[:,4]=np.where(g.type=='call',1,-1)
            x[:,5:8]=[days,delay,len(events)]
            for j,(lag,q) in enumerate(events):
                x[:,8+2*j:10+2*j]=[lag,row[f'q{q}']]
            blocks.append(x)
            ix.append(g.index.to_numpy())
    if not blocks:
        raise ValueError('No eligible contracts')
    states=np.zeros((sum(map(len,blocks)),max(10,max(b.shape[1] for b in blocks))))
    pos=0
    for b in blocks:
        states[pos:pos+len(b),:b.shape[1]]=b
        pos+=len(b)
    panel=frame.loc[np.concatenate(ix),['date','contract_id','expiration']].copy()
    counts['accepted']=len(panel)
    if sum(counts.values())!=2*counts['total'] or panel.duplicated(['date','contract_id']).any():
        raise ValueError('Coverage mismatch')
    if panel.date.str.startswith('2023').any() or not np.isfinite(states).all():
        raise ValueError('Invalid training population')
    return counts,panel,states


def compute(raw,month,out):
    started=time.perf_counter()
    files=proof()
    status=checks()
    con=duckdb.connect(config={'threads':1,'memory_limit':'450MB'})
    counts,panel,x=stream(raw,month,con)
    def evaluate(states):
        try:
            return solve(states)
        except ValueError:
            if len(states)==1:
                return np.full((1,4),np.nan)
            left,right=np.array_split(states,2)
            return np.vstack([evaluate(left),evaluate(right)])
    c=evaluate(x)
    if not np.isfinite(c).any():
        raise ValueError('All solver states failed')
    now=np.maximum(0,(x[:,0]-x[:,1])*x[:,4])
    event=x[:,7]>0
    margin=now-c[:,2]
    tol=np.maximum(.01,np.abs(c[:,2]-c[:,1]))
    failed=(~np.isfinite(c).all(1))|(c[:,2]+1.e-6<c[:,3])|(c[:,2]<-1.e-6)|((x[:,4]==1)&~event&(x[:,3]>=0)&(margin>tol))
    panel['side']=x[:,4].astype('int8')
    panel['k']=x[:,1]
    panel['spot']=x[:,0]
    panel['days']=x[:,5].astype(int)
    panel['vol']=x[:,2]
    panel['rate']=x[:,3]
    panel['delay']=x[:,6].astype(int)
    panel['events']=x[:,7].astype(int)
    panel['lag']=np.where(event,x[:,8],-1)
    panel['cash']=x[:,9]
    width=np.maximum.reduce([np.full(len(x),.25),6*x[:,2]*np.sqrt(x[:,5]/365),np.abs(np.log(x[:,1]/x[:,0]))+.15])
    panel['lower_boundary_used']=event
    panel['zero_hit']=event & (x[:,9::2].max(axis=1)>=x[:,0]*np.exp(-50/49*width))
    panel['vintage_verified']=False
    for i,n in enumerate(['c100','c200','c400','european']):
        panel[n]=c[:,i]
    panel['margin']=margin
    panel['tolerance']=tol
    panel['decision']=np.select([failed,margin>tol,margin< -tol],[-2,1,0],default=-1).astype('int8')
    panel['censored']=panel.expiration>'2025-12-12'
    con.register('results',panel)
    out.mkdir(exist_ok=True,parents=True)
    stage=Path(tempfile.mkdtemp(dir=out))
    target=stage/'labels.parquet'
    con.execute('COPY results TO ? (FORMAT PARQUET,COMPRESSION ZSTD)',[str(target)])
    con.close()
    if proof()!=files:
        raise ValueError('Source changed during evaluation')
    meta=dict(month=month,proof=files,counts=counts,solver_checks=status,seconds=time.perf_counter()-started,
        sha=digest(target),labels={str(k):int(v) for k,v in panel.decision.value_counts().items()})
    with (stage/'receipt.json').open('x') as f:
        json.dump(meta,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    with target.open('rb') as f:
        os.fsync(f.fileno())
    os.rename(stage,out/month)
    print(month,counts,meta['labels'],meta['seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--month',nargs='+',choices=MONTHS,required=True)
    args=p.parse_args()
    for m in args.month:
        if (args.out/m).exists():
            raise FileExistsError(m)
        compute(args.raw,m,args.out)
