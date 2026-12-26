"""Conditional IV audit of accessible quote sides. OpenAI Codex assisted."""
from pathlib import Path
import csv
import json
import os
import sys
import math
from collections import Counter
import duckdb
import numpy as np
import scipy
from scipy.special import ndtr
from .stage import ROOT,digest
from .black_scholes import Engine, OUTCOMES

BASE=ROOT/'runs/iv'
EVIDENCE=ROOT/'runs/forward'
MONTHS=tuple(f'{y}{m:02d}' for y in range(2010,2023) for m in range(1,13))


def closed():
    if BASE.is_symlink() or BASE.parent.is_symlink() or (BASE/'months').is_symlink():
        raise PermissionError('Linked inventory')


def private_path(path):
    if not path.resolve().is_relative_to((ROOT/'runs').resolve()) or any(x.is_symlink() for x in (path,*path.parents) if x!=ROOT and x.is_relative_to(ROOT)):
        raise PermissionError('Unexpected partition')
    return path


def independent(x,y):
    """Full selected population check using direct calls and puts, without the parity branch."""
    good=y[:,0]==0
    s,f,k,df,t,phi,p,sigma=x[good].T
    vol=y[good,1]
    a=np.log(f/k)/(vol*np.sqrt(t))+0.5*vol*np.sqrt(t)
    b=a-vol*np.sqrt(t)
    price=df*phi*(f*ndtr(phi*a)-k*ndtr(phi*b))
    delta=df*f/s*phi*ndtr(phi*a)
    vega=df*f*np.sqrt(t/(2*np.pi))*np.exp(-a*a/2)
    errors=np.abs(price-p)
    if not (np.isfinite(y[good,1:]).all() and (errors<=1e-7).all() and
            (np.abs(delta-y[good,3])<=2e-12).all() and (np.abs(vega-y[good,4])<=1e-8).all()
            and np.isfinite(price).all() and np.all((vol>=1e-8)&(vol<=8))):
        raise ValueError('Independent normal-CDF control failed')
    out=np.full(len(x),np.nan)
    out[good]=errors
    return out


def load_quotes(db,month):
    closed()
    if month not in MONTHS:
        raise PermissionError('Unapproved input month')
    folder=EVIDENCE/'partitions'/month
    marker=private_path(folder/'evidence.json')
    expected=json.loads(private_path(EVIDENCE/'complete.json').read_text())['outputs']
    if digest(marker)!=expected[month]:
        raise ValueError('Forward manifest drift')
    proof=json.loads(marker.read_text())['files']
    previous=ROOT/'runs/quotes/monthly'/month
    ledger=private_path(previous/'ledger.parquet')
    if digest(ledger)!=json.loads(private_path(previous/'receipt.json').read_text())['hashes'][1]:
        raise ValueError('Quote partition drift')
    db.read_parquet(str(ledger)).create_view('sides05',replace=True)
    for key in ('roles','forwards','populations','fit','score'):
        path=private_path(folder/(key+'.parquet'))
        if digest(path)!=proof[path.name]:
            raise ValueError('Forward data drift')
        db.read_parquet(str(path)).create_view('from03_'+key,replace=True)
    db.execute("""create or replace temp table spine05 as
      select q.d,q.expiry,q.line,q.side,q.k,q.spot,q.days,q.mid,q.first_reason,
        p.role, p.reporting_label, r.discount, r.observation, f.fwd,f.carry,
        coalesce(f.unusual,false) as unusual,t.stale as stale
        from sides05 q join from03_roles p on q.d=p.d and q.line=p.line
           and q.expiry is not distinct from p.expiry and p.tick is not distinct from (1000*q.k)::bigint
        left join rates05 r on q.d=r.session and q.expiry=r.expiry and q.days=r.days
        left join from03_forwards f on q.d=f.d and q.expiry=f.expiry
        left join clocks05 t on q.d=t.d""")
    count=db.execute("""select count(*) from spine05 where d is null or strftime(d,'%Y%m')<>? or
      side is null or side not in ('C','P') or role is null or role not in ('fit','score') or first_reason is null or
      (first_reason='eligible' and (days<=0 or spot<=0 or k<=0 or mid is null or not isfinite(mid)
       or (discount is not null and (stale is null or observation is null or observation>=d)) or fwd is not null and (not isfinite(fwd) or fwd<=0 or not isfinite(carry))))""",[month]).fetchone()[0]
    if count or db.execute("""select count(*) from (select d,line from spine05 group by d,line
              having count(*)<>2 or count(distinct side)<>2 or count(distinct role)<>1)""").fetchone()[0]:
        raise ValueError('Unbalanced input')
    if db.execute("""select count(*) from (select d,line,side from sides05 except all
               select d,line,side from spine05)""").fetchone()[0]:
        raise ValueError('Physical side drift')


def evaluate_month(db,engine,month,folder):
    load_quotes(db,month)
    db.execute("""create or replace temp table chosen05 as select row_number() over(order by line,side) as pos,
              d,line,side,spot,fwd,k,discount,days,mid,role from spine05 where first_reason='eligible'""")
    vals=db.execute("""select spot,fwd,k,discount,days/365.0 as t,if(side='C',1.,-1.) as sign05,
             mid,cast('nan' as double) as missing05 from chosen05 order by pos""").fetchnumpy()
    x=np.column_stack([np.ma.filled(col.astype(float),np.nan) for col in vals.values()])
    y=engine.evaluate(x)
    check=independent(x,y)
    matrix={field:y[:,i].copy() for i,field in enumerate(
            ('code05','iv05','paid05','delta05','vega05','steps05','cap05'))}
    matrix['error05']=check
    matrix['pos']=np.arange(1,len(x)+1,dtype='int64')
    db.register('solved05',matrix)
    db.register('states05',dict(code05=np.arange(len(OUTCOMES),dtype=float),status05=np.array(OUTCOMES,dtype='object')))
    db.execute("""create or replace temp table final05 as with metrics as (
       select s.d,s.expiry,s.line,s.side,s.role,s.first_reason,s.reporting_label,s.unusual,
       s.stale,s.days,s.k/s.fwd as ratio,
       case when s.first_reason<>'eligible' then 'rejected_02'
         when s.discount is null then 'no_curve'
         when s.fwd is null or not isfinite(s.carry) then 'no_forward'
         when s.stale then 'stale_curve'
         else status05 end as status,
       case when s.first_reason='eligible' and s.fwd is not null and s.discount is not null
            and isfinite(s.carry) then case
            when s.mid<s.discount*greatest(if(s.side='C',s.fwd-s.k,s.k-s.fwd),0.) then 'below'
            when s.mid>s.discount*if(s.side='C',s.fwd,s.k) then 'above'
            when s.mid=s.discount*greatest(if(s.side='C',s.fwd-s.k,s.k-s.fwd),0.)
                or s.mid=s.discount*if(s.side='C',s.fwd,s.k) then 'boundary' else 'interior' end
         when s.first_reason<>'eligible' then 'screened_out'
         when s.discount is null then 'no_curve' else 'no_forward' end as prior,
       iv05,paid05,delta05,vega05,steps05,cap05,error05
       from spine05 s left join chosen05 c using(d,line,side)
       left join solved05 z using(pos) left join states05 using(code05))
       select * exclude(iv05,paid05,delta05,vega05,steps05,cap05,error05),
          if(status='success',iv05,null) as iv, if(status='success',paid05,null) as repriced,
          if(status='success',delta05,null) as delta,if(status='success',vega05,null) as vega,
          steps05::integer as steps,cap05 as cap,if(status='success',error05,null) as abs_error
          from metrics order by line,side""")
    if db.execute("""select count(*) from final05 where status is null or
        (status='success')<>(iv is not null) or (status='success' and
          (abs_error is null or abs_error>1e-7 or prior<>'interior' or iv<=0 or not isfinite(delta)))
        or (status in ('below','above','boundary') and status<>prior)""").fetchone()[0]:
        raise ValueError('Invalid IV outcome')
    for role,test in [('score',"role='score' and first_reason='eligible'"),
                      ('fit',"role='fit' and prior in ('interior','boundary')")]:
        diff=db.execute(f"""with a as (select d,expiry,line,side,prior from final05 where {test}),
           b as (select d,expiry,line,side,verdict from from03_{role})
           select count(*) from ((from a except all from b) union all (from b except all from a))""").fetchone()[0]
        if diff:
            raise ValueError('Role or economic verdict changed')
    mismatch=db.execute("""with tally as (
        select d,expiry,side,count(*) as raw,count(*) filter(where first_reason<>'eligible') as dropped,
          count(*) filter(where role='fit' and first_reason='eligible') as fit_before,
          count(*) filter(where role='fit' and prior in ('interior','boundary')) as fit,
          count(*) filter(where role='score' and first_reason='eligible') as all_score,
          count(*) filter(where role='score' and prior in ('interior','boundary')) as compatible_score
          from final05 group by all)
          ,expected as (select d,expiry,side,raw,screened_out,fit_before,fit,all_score,compatible_score from from03_populations)
          select count(*) from ((from tally except all from expected) union all
                 (from expected except all from tally))""").fetchone()[0]
    if mismatch or db.execute('select count(*) from final05').fetchone()!=db.execute('select count(*) from sides05').fetchone():
        raise ValueError('Surface balance failure')
    scratch=folder/'observations.partial'
    db.execute('copy final05 to ? (format parquet,compression zstd)',[str(scratch)])
    if db.execute('select count(*) from (from final05 except all from read_parquet(?))',[str(scratch)]).fetchone()[0] or db.execute(
        'select count(*) from read_parquet(?)',[str(scratch)]).fetchone()!=db.execute('select count(*) from final05').fetchone():
        raise ValueError('Reload imbalance')
    dest=folder/'observations.parquet'
    scratch.replace(dest)
    db.unregister('solved05')
    db.unregister('states05')
    return digest(dest)


def compute(rebuild=False):
    closed()
    BASE.mkdir(mode=0o700,parents=True,exist_ok=True)
    prior=json.loads(private_path(EVIDENCE/'complete.json').read_text())
    if set(prior['outputs'])!=set(MONTHS):
        raise PermissionError('Unexpected cohort')
    engine=Engine()
    db=duckdb.connect()
    db.execute("set threads=1")
    db.execute("set memory_limit='1400MB'")
    db.execute('set temp_directory=?',[str(private_path(BASE/'scratch'))])
    discount=private_path(ROOT/'runs/quotes/discounts.csv')
    clocks=private_path(ROOT/'runs/quotes/curve_inputs.parquet')
    db.execute("""create temp table rates05 as select session,expiry,days,discount,observation
           from read_csv_auto(?) where session<date '2023-01-01'""",[str(discount)])
    db.execute("""create temp table clocks05 as select d,stale from read_parquet(?) where d<date '2023-01-01'""",[str(clocks)])
    if db.execute('select count(*) from rates05 where observation>=session or discount<=0 or not isfinite(discount)').fetchone()[0]:
        raise ValueError('Bad chronology')
    stamp=[digest(Path(__file__)),engine.key,digest(discount),digest(clocks),
           digest(EVIDENCE/'complete.json'),digest(Path(__file__).with_name('black_scholes.py')),
           duckdb.__version__,np.__version__,scipy.__version__,engine.version]
    hashes={}
    for month in MONTHS:
        folder=BASE/'months'/month
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        output=private_path(folder/'observations.parquet')
        proof=private_path(folder/'evidence.json')
        if (folder/'observations.partial').is_symlink():
            raise PermissionError('Unexpected link')
        if rebuild or not proof.exists():
            hashes[month]=evaluate_month(db,engine,month,folder)
            meta={'month':month,'key':stamp,'output':hashes[month]}
            tmp=proof.with_suffix('.pending')
            if tmp.is_symlink():
                raise PermissionError('Unexpected marker')
            tmp.write_text(json.dumps(meta,sort_keys=True))
            tmp.replace(proof)
            print(month,flush=True)
        else:
            meta=json.loads(proof.read_text())
            if meta['month']!=month or meta['key']!=stamp or digest(output)!=meta['output']:
                raise ValueError('IV cache drift. Investigate then rebuild')
            hashes[month]=meta['output']
    db.close()
    return hashes
