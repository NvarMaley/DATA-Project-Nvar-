"""Conservation, smile diagnostics and independent source controls. OpenAI Codex assisted."""
import csv
import datetime as dt
import json
import math
from pathlib import Path
from collections import Counter
from importlib.metadata import version
import duckdb
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from .stage import ROOT,digest
from .census import allow
from .market_iv import compute,BASE,MONTHS,private_path,closed,OUTCOMES,EVIDENCE
from .black_scholes import Engine
from .bs_validation import verify_analytical

SESSION='2019-01-02'
MATURITIES=(30,86,177)


def load_evidence(hashes):
    closed()
    if set(hashes)!=set(MONTHS):
        raise ValueError('Coverage drift')
    db=duckdb.connect()
    db.execute('set threads=2')
    db.execute("set memory_limit='1450MB'")
    db.execute("set temp_directory=?",[str(private_path(BASE/'diagnostic_temp'))])
    names=[]
    for m in MONTHS:
        path=private_path(BASE/'months'/m/'observations.parquet')
        if digest(path)!=hashes[m]:
            raise ValueError('Partition mismatch')
        names.append(str(path))
    db.read_parquet(names).create_view('ledger05')
    return db


def reconcile(db):
    """Include scheduled failures and anomalous dates in the daily spine."""
    db.execute("""create temp table counts05 as select d,role,side,first_reason,prior,status,
           count(*) as n,max(abs_error) as worst from ledger05 group by all""")
    db.read_parquet(str(private_path(EVIDENCE/'daily.parquet'))).create_view('sessions05')
    db.execute("""create temp table daily05 as with tallied as (
       select d,sum(n) as physical,sum(n) filter(where first_reason='eligible') as selected,
       sum(n) filter(where status='success') as solved,
       sum(n) filter(where role='score' and first_reason='eligible') as score,
       sum(n) filter(where role='fit' and first_reason='eligible') as calibration,
       sum(n) filter(where role='score' and prior in ('interior','boundary')) as score_ok05,
       sum(n) filter(where role='fit' and prior in ('interior','boundary')) as fit_ok05
       from counts05 group by d)
       select y.d,y.period,y.source_status,y.raw_sides,y.fit_before,y.score_total,y.retained_fit,y.score_ok,
       coalesce(physical,0) as physical,coalesce(selected,0) as selected,coalesce(solved,0) as solved,
       coalesce(score,0) as score,coalesce(calibration,0) as calibration,
       coalesce(score_ok05,0) as score_ok05,coalesce(fit_ok05,0) as fit_ok05
       from sessions05 y full join tallied using(d)""")
    if db.sql("""select count(*) from daily05 where d is null or d>=date '2023-01-01' or raw_sides<>physical
       or selected<>score+calibration or solved>selected or selected>physical or score<>score_total
       or calibration<>fit_before or score_ok05<>score_ok or fit_ok05<>retained_fit
       or (source_status='missing' and physical<>0)""").fetchone()[0]:
        raise ArithmeticError('Stage 03 session imbalance')
    summary=db.sql("""select count(*),count(*) filter(where source_status='missing'),
        sum(physical),sum(selected),sum(calibration),sum(score),sum(fit_ok05),sum(score_ok05),
        sum(solved),sum(selected-solved) from daily05""").fetchone()
    if list(summary[:8])!=[3284,34,27094788,16503010,11554579,4948431,10850091,4634468]:
        raise ArithmeticError('Population change')
    outcomes=db.sql("""select role,status,sum(n),max(worst) from counts05
                      group by all order by all""").fetchall()
    if sum(r[2] for r in outcomes if r[1]=='success')!=summary[8] or summary[8]+summary[9]!=summary[3]:
        raise ArithmeticError('Status mismatch')
    for table,filename in [('counts05','sessions.csv'),('daily05','calendar.csv')]:
        db.execute('copy (select * from '+table+' order by all) to ? (header,delimiter ?,format csv)',
                   [str(BASE/filename),','])
    return list(summary),[list(r) for r in outcomes]


def diagnostic(db):
    """No quote is replaced. These are midpoint and spread-aware static controls only."""
    db.execute("""create or replace temp table vertical05 as with sides as (
        select p.d,p.expiry,p.reporting_label,p.side,p.line,p.days,q.k::double as k,q.bid::double as bid,q.ask::double as ask,q.mid::double as mid,r.discount,
        p.ratio,p.role,p.iv,p.status,p.unusual from one05 p
        join staged05 q on p.d=q.d and p.side=q.side and p.line=q.line and p.expiry=q.expiry
        left join rates05 r on r.session=p.d and r.expiry=p.expiry and r.days=p.days
        where p.first_reason='eligible'),
        neighbours as (select *, lag(k) over w as k0,lead(k) over w as k2,lag(mid) over w as m0,
          lead(mid) over w as m2, lag(ask) over w as a0,lead(ask) over w as a2,lag(bid) over w as b0
          from sides window w as (partition by d,expiry,reporting_label,side order by k,line))
        select *,case when side='C' then mid>m0+1e-9 else mid<m0-1e-9 end as vertical,
                 case when side='C' then bid>a0+1e-9 else ask<b0-1e-9 end as definite_vertical,
                 case when discount is null then null when side='C' then m0-mid>discount*(k-k0)+1e-9
                      else mid-m0>discount*(k-k0)+1e-9 end as slope_limit,
                 case when discount is null then null when side='C' then b0-ask>discount*(k-k0)+1e-9
                      else bid-a0>discount*(k-k0)+1e-9 end as definite_slope,
                 mid>m0+(m2-m0)*(k-k0)/(k2-k0)+1e-9 as concave,
                 bid>a0+(a2-a0)*(k-k0)/(k2-k0)+1e-9 as definite_concave
          from neighbours""")
    if db.sql('select count(*) from vertical05 where k0>=k or k2<=k').fetchone()[0]:
        raise ValueError('Duplicate strike in a comparison')
    return db.sql("""select count(*),count(vertical),sum(vertical),sum(definite_vertical),
             count(slope_limit),sum(slope_limit),sum(definite_slope),
             count(concave),sum(concave),sum(definite_concave)
             from vertical05""").fetchone()


def check_member(db):
    """Deterministic three-expiry audit. Re-read the authorised text, no vendor IV in pricing."""
    closed()
    month='201901'
    allow([month],private_path(BASE/'source_reads.jsonl'))
    folder=ROOT/'runs/quotes'
    receipt=json.loads(private_path(folder/'monthly'/month/'receipt.json').read_text())
    meta=receipt['meta']
    member=private_path(folder/'input'/(month+'.txt'))
    if digest(member)!=meta['sha256']:
        raise ValueError('Raw codebook differs')
    requested=db.execute("""select v.line,v.side,v.days,v.iv,v.expiry,v.delta,v.vega,v.status,
        q.spot,q.k,q.bid,q.ask,q.mid,y.fwd,r.discount,v.role,v.ratio
        from ledger05 v join read_parquet(?) q using(d,line,expiry,side)
        left join read_parquet(?) y using(d,expiry)
        left join rates05 r on r.session=v.d and r.expiry=v.expiry and r.days=v.days
        where v.d=? and v.days in (30,86,177) and v.first_reason='eligible'
        order by line,side""",[str(folder/'monthly'/month/'ledger.parquet'),
                              str(EVIDENCE/'partitions'/month/'forwards.parquet'),SESSION]).fetchall()
    wanted={q[0] for q in requested}
    originals={}
    from decimal import Decimal
    with member.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.reader(stream,strict=True)
        fields=[name.strip().strip('[]').lower() for name in next(reader)]
        for number,line in enumerate(reader,2):
            if number in wanted:
                originals[number]=dict(zip(fields,[s.strip() for s in line],strict=True))
    if set(originals)!=wanted:
        raise ValueError('Source row missing')
    totals={t:Counter() for t in MATURITIES}
    peaks={t:dict(mid=0.,vol=0.,delta=0.,price=0.) for t in MATURITIES}
    records=[]
    for line,side,days,iv,expiry,delta,vega,status,spot,k,b,a,mid,fwd,df,role,ratio in requested:
        totals[days]['checked']+=1
        raw=originals[line]
        tag=side.lower()
        bid,ask=Decimal(raw[tag+'_bid']),Decimal(raw[tag+'_ask'])
        midpoint=float((bid+ask)/2)
        differences=(abs(float(raw['strike'])-float(k)),abs(float(raw['underlying_last'])-float(spot)),
                     abs(float(bid)-float(b)),abs(float(ask)-float(a)),abs(midpoint-float(mid)))
        if raw['quote_date']!=SESSION or raw['expire_date']!=expiry.isoformat() or not all(x<=1e-10 for x in differences):
            raise ValueError('Raw quote mismatch')
        peaks[days]['mid']=max(peaks[days]['mid'],abs(midpoint-float(mid)))
        if status!='success':
            continue
        totals[days]['solved']+=1
        totals[days][side]+=1
        t=days/365
        phi=1 if side=='C' else -1
        def direct(vol):
            h=(math.log(fwd/float(k))+.5*vol*vol*t)/(vol*math.sqrt(t))
            return df*phi*(fwd*ndtr(phi*h)-float(k)*ndtr(phi*(h-vol*math.sqrt(t))))
        alt=brentq(lambda v:direct(v)-midpoint,1e-8,8,xtol=1e-13,rtol=1e-14)
        bumped=1e-6
        def price_shifted(eps):
            f=fwd*(1+eps)
            h=math.log(f/float(k))/(iv*math.sqrt(t))+.5*iv*math.sqrt(t)
            return df*phi*(f*ndtr(phi*h)-float(k)*ndtr(phi*(h-iv*math.sqrt(t))))
        diff=abs((price_shifted(bumped)-price_shifted(-bumped))/(2*float(spot)*bumped)-delta)
        peaks[days]['delta']=max(peaks[days]['delta'],diff)
        peaks[days]['price']=max(peaks[days]['price'],abs(direct(iv)-midpoint))
        peaks[days]['vol']=max(peaks[days]['vol'],abs(alt-iv))
        if peaks[days]['price']>1e-7 or diff>2e-7 or abs(alt-iv)>1e-7:
            raise ArithmeticError('Independent source check')
        try:
            vendor=float(raw[tag+'_iv'])
        except ValueError:
            vendor=None
        if vendor is not None and math.isfinite(vendor):
            totals[days]['vendor_numeric']+=1
        records.append([month,line,side,days,role,iv,alt,raw[tag+'_iv'],midpoint,direct(iv),vega,delta])
    if not all(totals[t]['C'] and totals[t]['P'] for t in MATURITIES):
        raise ValueError('Incomplete strikes')
    with (BASE/'crosscheck.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['month','line','side','days','role','root','alternative','vendor_field','mid','price','vega','delta'])
        w.writerows(records)
    return [[t,dict(totals[t]),peaks[t]] for t in MATURITIES]


def panels(db):
    """Build aggregate demonstration bins separately from the learning pipeline."""
    db.execute('''create or replace temp table rates05 as select * from read_csv_auto(?)
                  where session<date '2023-01-01' ''',[str(private_path(ROOT/'runs/quotes/discounts.csv'))])
    db.execute("""create or replace temp table observed05 as select d,expiry,days,role,side,line,iv,
            status,ratio,unusual from ledger05 where d=cast(? as date) and days in (30,86,177)
            and first_reason='eligible'""",[SESSION])
    db.execute("""create or replace temp table plot05 as
      select v.*,q.k as strike from observed05 v join read_parquet(?) q using(d,expiry,line,side)""",
      [str(private_path(ROOT/'runs/quotes/monthly/201901/ledger.parquet'))])
    if db.sql('select count(*) from plot05').fetchone()!=db.sql('select count(*) from observed05').fetchone():
        raise ValueError('Sample keys changed')
    rows=db.sql("""select days,side,count(*),count(iv),count(*) filter(where status<>'success'),
              count(*) filter(where role='score'),count(*) filter(where role='score' and iv is not null)
              from plot05 group by all order by 1,2""").fetchall()
    if len(rows)!=6:
        raise ValueError('Development curve sample')
    cells=db.sql("""with bins as (select * from (values (30),(86),(177)) t(days)
            cross join (values ('C'),('P')) u(side) cross join range(12) g(bucket)),
         indexed as (select *,case when ratio>=0.70 and ratio<=1.30
                    then least(11,floor((ratio-0.70+1e-12)/0.05)::int) end as bucket from plot05)
         select b.days,b.side,b.bucket,count(i.line),count(i.iv),
          median(i.strike::double) filter(where iv is not null),median(i.iv),median(i.ratio) filter(where iv is not null)
          from bins b left join indexed i using(days,side,bucket) group by all order by all""").fetchall()
    db.execute("""copy (select * from plot05 order by days,strike,side) to ? (format parquet,compression zstd)""",
               [str(BASE/'smile_sides.parquet')])
    return rows,cells


def chart(cells):
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(2,3,figsize=(14.6,8.1),layout='constrained',sharey=True)
    fig.set_facecolor('#FAFAF7')
    for col,term in enumerate(MATURITIES):
        data=[c for c in cells if c[0]==term]
        for j,color,side,label in [(0,'#136b76','C','Calls'),(1,'#bc4e29','P','Puts')]:
            sample=[x for x in data if x[1]==side]
            for row in (0,1):
                ax=axes[row,col]
                ax.set_facecolor('#FAFAF7')
                ax.spines[['right','top','left']].set_visible(False)
                ax.spines['bottom'].set_color('#BAC2C5')
                ax.grid(axis='y',color='#e1e5e6',lw=.7)
                ax.tick_params(axis='both',labelsize=9,length=0,pad=5)
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                if row==0:
                    ax.set_title(str(term)+' days     '+str(sum(c[4] for c in data))+' solved sides',
                                 fontsize=12,color='#142D40',loc='left',pad=13)
                    ax.set_xlabel('Strike in index points')
                else:
                    ax.set_xlim(.69,1.31)
                    ax.axvline(1,color='#a0aab2',ls=':',lw=.8)
                    ax.set_xlabel('Strike / implied forward')
                if col==0:
                    ax.set_ylabel('Annualised implied volatility')
                xaxis=[r[5 if row==0 else 7] if r[4]>=5 else np.nan for r in sample]
                yaxis=[r[6] if r[4]>=5 else np.nan for r in sample]
                ax.plot(xaxis,yaxis,color=color,marker='o' if j==0 else 's',
                        ms=5,lw=1.6,label=label)
                if row==1:
                    for bucket,item in enumerate(sample):
                        ax.text(.725+.05*bucket,.025+.052*j,str(item[4]) if item[4] else '×',
                                color=color,fontsize=8,ha='center',transform=ax.get_xaxis_transform())
                if row==0 and col==0:
                    ax.legend(frameon=False,fontsize=9)
    peaks=[x[6] for x in cells if x[4]>=5]
    axes[0,0].set_ylim(0,max(peaks)*1.14)
    fig.suptitle('SPX implied volatility   •   2 January 2019',x=0.04,ha='left',fontsize=19,
                 fontweight='bold',color='#142D40')
    fig.supxlabel('Median of successful midpoint inversions per 0.05 K/F bin. Counts by side. Bins under five are hidden. × = no solved quote. Gaps stay open.',
                  fontsize=10,color='#364d5a')
    output=ROOT/'docs/figures/05_iv.png'
    output.parent.mkdir(exist_ok=True,parents=True)
    if output.is_symlink() or output.parent.is_symlink():
        raise ValueError('Reject redirected exhibit')
    fig.savefig(output,dpi=145,facecolor=fig.get_facecolor(),metadata={'Software':'SPX preparation notebook 05'})
    plt.close(fig)
    return digest(output)


def shape_report(db):
    """Eligible aggregates in separate monthly slices. No filter or correction is applied."""
    db.execute("create or replace temp table rates05 as select * from read_csv_auto(?) where session<date '2023-01-01'",
               [str(private_path(ROOT/'runs/quotes/discounts.csv'))])
    db.execute("""create or replace temp table controls05 as select strftime(d,'%Y%m') as month_key,
                count(*) as population,count(*) filter(where status='success') as usable,
                count(*) filter(where status='success' and vega<.01) as shallow_slope,
                count(*) filter(where status='success' and cap>1) as expanded,
                max(steps) as largest_steps,max(abs_error) as max_reprice,
                count(*) filter(where status='success' and unusual) as flagged_carry
                from ledger05 group by all""")
    if db.sql('select count(*) from controls05').fetchone()[0]!=156:
        raise ArithmeticError('Month coverage')
    rows_05=[]
    for month in MONTHS:
        ledger=private_path(ROOT/'runs/quotes/monthly'/month/'ledger.parquet')
        db.read_parquet(str(ledger)).create_view('staged05',replace=True)
        db.read_parquet(str(BASE/'months'/month/'observations.parquet')).create_view('one05',replace=True)
        rows_05.append([month,*diagnostic(db)])
    with (BASE/'static.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['month','sides','neighbours','monotone','monotone_spread',
                    'discount_support','slope','slope_spread','triples','convexity','convexity_spread'])
        w.writerows(rows_05)
    signals=[sum(r[j] for r in rows_05) for j in range(1,11)]
    if signals[0]!=16503010 or any(signals[i+1]>signals[i] or signals[i+2]>signals[i+1] for i in [1,4,7]):
        raise ArithmeticError('Incomplete shape book')
    misc=db.sql("""select sum(shallow_slope),sum(expanded),max(largest_steps),max(max_reprice),sum(flagged_carry)
                    from controls05""").fetchone()
    return signals,list(misc)


def audit_iv(rebuild=False):
    closed()
    for name in ('sessions.csv','calendar.csv','static.csv','monthly.csv','crosscheck.csv',
                 'expiry_status.csv','denominators.csv','checks.csv','summary.json','receipt.json',
                 'smile_sides.parquet','diagnostic_temp','source_reads.jsonl'):
        private_path(BASE/name)
    hashes=compute(rebuild)
    db=load_evidence(hashes)
    try:
        summary,states=reconcile(db)
        counts,bins=panels(db)
        source=check_member(db)
        constraints,misc=shape_report(db)
        figure=chart(bins)
        if sum(x[1]['checked'] for x in source)!=sum(x[2] for x in counts) or sum(x[1]['solved'] for x in source)!=sum(x[3] for x in counts):
            raise ValueError('Independent counts')
        db.execute("""copy (select period,role,side,prior,status,sum(n) n,max(worst) worst
           from counts05 join sessions05 using(d) group by all order by all)
           to ? (header,format csv)""",[str(BASE/'denominators.csv')])
        db.execute("""copy (from controls05 order by month_key) to ? (header,format csv)""",[str(BASE/'monthly.csv')])
        db.execute("""copy (select d,expiry,side,role,status,count(*) as n,max(abs_error) as worst from ledger05
           where first_reason='eligible' group by all order by all)
           to ? (header,format csv)""",[str(BASE/'expiry_status.csv')])
    finally:
        db.close()
    controls=verify_analytical()
    # Do not release single-quote bins or medians computed from fewer than five observations.
    bins=[list(x[:5])+([None]*3 if x[4]<5 else list(x[5:])) for x in bins]
    report=dict(total=summary,counts=states,shapes=constraints,quality=misc,evidence=source,populations=counts,
                bins=bins,image=figure,analytical=controls,months=len(hashes),test_open=False,pricing_ranking=False)
    validate_release(summary,states,misc)
    with (BASE/'checks.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['task','check','evidence'])
        for task,fields in [('B01',['analytical']),('B02',['total','counts','quality','shapes']),
                            ('B03',['evidence','populations','image'])]:
            for field in fields:
                w.writerow([task,field,json.dumps(report[field])])
    (BASE/'summary.json').write_text(json.dumps(report,indent=2))
    (BASE/'receipt.json').write_text(json.dumps(dict(monthly=hashes,upstream=digest(EVIDENCE/'complete.json'),
        sources={file.name:digest(file) for file in [Path(__file__),Path(__file__).with_name('bs_validation.py')]},
        matplotlib=version('matplotlib'),checks=digest(BASE/'checks.csv'),aggregate=digest(BASE/'summary.json')),sort_keys=True,indent=2))
    return report


def validate_release(summary,states,misc):
    if summary[8]!=summary[6]+summary[7] or misc[3] is None or not math.isfinite(misc[3]) or misc[3]>1e-7:
        raise ValueError('Check coverage and independent repricing before using the stage')
    allowed={'success','rejected_02','below','above','boundary','no_forward','no_curve',
             'unbracketed','flat_vega','stale_curve'}
    for role,state,n,worst in states:
        if role not in ('fit','score') or (n and state not in allowed):
            raise ValueError('Unexpected failure, inspect before reuse')
        if state=='success' and (worst is None or not math.isfinite(worst) or worst>1e-7):
            raise ValueError('Failure of the price check')
