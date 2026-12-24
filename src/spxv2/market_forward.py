"""Private pair roles and fit-only carry. OpenAI Codex assisted."""
from .stage import ROOT,digest
from .quotes import assign_pair
from .census import allow
from .market_audit import sessions_file
from .splits import split_for
from pathlib import Path
from datetime import date
from collections import Counter
import duckdb
import json
import csv
import os


def temporal_guard(today, label_end, normalised_through, periods):
    """Actual realised targets must bring their own last information date."""
    phase=split_for(today,periods)
    if phase=='test' or label_end<today or split_for(label_end,periods)!=phase:
        raise PermissionError('Label crosses restricted interval')
    if normalised_through is not None and (normalised_through>today or
            split_for(normalised_through,periods)!='development'):
        raise PermissionError('Normalisation outside development history')
    return phase


def query(db,sql):
    return db.execute(sql).fetchone()[0]


def register(db,m,ledger,base,market):
    """Construct pre-filter roles on the primary tape and freeze both legs."""
    allow([m],base/'reads.jsonl')
    marker=ledger.parent/'receipt.json'
    state=json.loads(marker.read_text())
    if ledger.is_symlink() or ledger.parent.is_symlink() or ledger.parent.parent.is_symlink() or digest(ledger)!=state['hashes'][1]:
        raise ValueError('Changed quote population')
    db.execute("create or replace temp table inputs as select * from read_parquet(?)",[str(ledger)])
    if query(db,"select count(*) from inputs where d is null or strftime(d,'%Y%m')<>'"+m+"' or side not in ('C','P')"):
        raise ValueError('Invalid population')
    if query(db,"select count(*) from (select line from inputs group by line having count(*)<>2 or count(distinct side)<>2 or count(distinct (d,expiry,k,local_stamp))<>1)"):
        raise ValueError('Split physical identity')
    if m>='202207':
        if digest(ledger)!=json.loads((ROOT/'runs/settlement/audit.json').read_text())['ledger_hashes'][m]:
            raise ValueError('Foreign settlement masks')
        mask=ROOT/'runs/settlement/assignment_masks.parquet'
        matched=mask.with_name('matched.parquet')
        if mask.is_symlink() or matched.is_symlink() or mask.parent.is_symlink():
            raise PermissionError('Mask links')
        db.execute('''create or replace temp table known as
            select d,line,expiry,tick,case when count(*)=2 and count(distinct side)=2 and
                count(distinct settlement)=1 and count(distinct root)=1 then min(settlement) end as convention
            from read_parquet(?) where strftime(d,'%Y%m')=? group by all''',[str(matched),m])
        db.execute("""create or replace temp table tags as
          select d,line,side,expiry,tick,unique_key,single_series,conservative,regular_clock,scenario
          from read_parquet(?) where strftime(d,'%Y%m')=?""",
          [str(ROOT/'runs/settlement/assignment_masks.parquet'),m])
    else:
        db.execute("create or replace temp table known(d date,line bigint,expiry date,tick bigint,convention varchar)")
        db.execute("""create or replace temp table tags(d date,line bigint,side varchar,expiry date,tick bigint,
                    unique_key boolean,single_series boolean,conservative boolean,regular_clock boolean,scenario varchar)""")
    db.execute("""create or replace temp table ids as
        with primary_rows as (
        select line,d,expiry,cast(1000*k as bigint) as tick,local_stamp,
        bool_or(collision) as blocked from inputs group by all),
        encoded as (select p.*,coalesce(convention,'unknown') as reporting_label,
               cast(json_array('SPX',p.expiry,p.tick,100,'European',coalesce(convention,'unknown'),
               case convention when 'AM' then 'SPX' when 'PM' then 'SPXW' else 'unresolved_series' end) as varchar) as contract_key
               from primary_rows p left join known using(d,line,expiry,tick)),
        observation as (select *,cast(json_array(d,local_stamp,contract_key) as varchar) as pair_key
                        from encoded)
        select *,sha256(?||':'||pair_key) as fingerprint from observation""",
        [str(market['contract_split_seed'])])
    db.execute("""alter table ids add column role varchar""")
    db.execute("""update ids set role=case when ('0x'||left(fingerprint,16))::ubigint < ?::ubigint
                  then 'fit' else 'score' end""",[int(market['fit_fraction']*(2**64))])
    # Rebuild JSON observation keys and the complete digest independently in descending order.
    db.execute('''create or replace temp table reversed_keys as
        with regenerated as (select line,cast(json_array(d,local_stamp,contract_key) as varchar) as identity03
            from ids order by line desc)
        select line,identity03,sha256(?||':'||identity03) as h03,
            if(('0x'||left(h03,16))::ubigint < ?::ubigint,'fit','score') as allocation
            from regenerated''',[str(market['contract_split_seed']),int(market['fit_fraction']*2**64)])
    if query(db,'select count(*) from (select line,pair_key,fingerprint,role from ids except all select * from reversed_keys)'):
        raise ValueError('Permutation changed the register')
    for key,role in db.execute('select pair_key,role from ids where line%373=2').fetchall():
        if assign_pair(key,market)!=role:
            raise ValueError('Reference hash disagreement')
    if query(db,"select count(*) from (select pair_key from ids group by 1 having count(distinct role)>1 or (count(*)>1 and not bool_and(blocked)))"):
        raise ValueError('Cross-role or unquarantined duplicate')
    db.execute("""create or replace temp table panel as
        select i.d,i.expiry,i.line,i.side,i.local_stamp,i.k,i.spot,i.days,i.maturity_years,
        i.bid,i.ask,i.mid,i.first_reason,t.role,t.tick,t.reporting_label,
        coalesce(unique_key,false) as one_key,coalesce(single_series,false) as single_flag,
        coalesce(conservative,false) as strict_flag,coalesce(regular_clock,false) as clock_flag,
        scenario from inputs i join ids t using(d,line) left join tags s
        on i.d=s.d and i.line=s.line and i.side=s.side and i.expiry=s.expiry and t.tick=s.tick""")
    if query(db,'select count(*) from panel')!=query(db,'select count(*) from inputs'):
        raise ValueError('Join expanded')
    if m>='202207' and query(db,"select count(*) from panel where scenario is not null and reporting_label<>'unknown' and scenario<>reporting_label"):
        raise ValueError('Call/put settlement conflict')
    if m>='202207' and (query(db,"select count(*) from panel where first_reason='eligible'")!=query(db,'select count(*) from tags')
        or query(db,"select count(*) from (select d,line,side from panel where first_reason='eligible' except all select d,line,side from tags)")):
        raise ValueError('Settlement mask mismatch')
    return state['meta']


def estimate(db,name,mask,market):
    """The query reads only one physical fit table. All score data are excluded upstream."""
    low,high=market['carry_diagnostic_range_decimal']
    db.execute(f"""create or replace temp table {name} as
      with candidates as (
        select d,expiry,k,spot,local_stamp,days,rate_decimal,discount,
          k+(max(mid) filter(where side='C')-max(mid) filter(where side='P'))/discount as implied,
          min(line) as line from fit_only join rates using(d,expiry,days)
          where {mask} and 100*abs(k-spot)<=3*spot
          group by d,expiry,k,spot,local_stamp,days,rate_decimal,discount having count(*)=2 and count(distinct side)=2 and count(distinct line)=1),
      choices as (select *,row_number() over(partition by d,expiry order by abs(k-spot),k,line) as priority
                  from candidates),
      pooled as (select d,expiry,days,rate_decimal,discount,count(*) as candidates,
           count(*) filter(where priority<=?) as used,
           list(line order by priority) filter(where priority<=?) as chosen,
           median(implied) filter(where priority<=?) as parity,
           max(implied) filter(where priority<=?)-min(implied) filter(where priority<=?) as span,
           min(spot) as underlying, count(distinct (spot,local_stamp)) as clocks
           from choices group by all),
      supported as (select *,case when used>=? and clocks=1 and parity>0 and isfinite(parity)
             then parity end as fwd from pooled)
      select *,rate_decimal-ln(fwd/underlying)*365/days as carry,
             coalesce(carry not between ? and ?,false) as unusual from supported""",
      [market['carry_max_pairs']]*5+[market['carry_min_pairs'],low,high])


def price_table(db,table,source,forwards,floor):
    db.execute(f"""create or replace temp table {table} as
        with limits as (select q.*,r.rate_decimal as rate,r.discount as df,p.fwd,p.carry,p.unusual,
            r.discount*greatest(if(q.side='C',p.fwd-q.k,q.k-p.fwd),0.0) as lb,
            r.discount*if(q.side='C',p.fwd,q.k) as ub
          from {source} q left join rates r using(d,expiry,days) left join {forwards} p using(d,expiry)),
        verdict as (select *,case when rate is null then 'no_curve'
            when fwd is null or not isfinite(carry) then 'no_forward'
            when mid<lb then 'below' when mid>ub then 'above'
            when mid=lb or mid=ub then 'boundary' else 'interior' end as verdict
            from limits)
        select *,verdict in ('interior','boundary') as compatible,
            case when role='fit' and compatible then 1.0/greatest(ask-bid,?)^2 end as w
            from verdict""",[floor])


def solve(db,market,calibration):
    db.execute("""create or replace temp table fit_only as select * from panel
                  where first_reason='eligible' and role='fit'""")
    estimate(db,'forwards','true',market)
    price_table(db,'fitted','fit_only','forwards',calibration['spread_floor_index_points'])
    db.execute("""create or replace temp table weighted as select *,
          w/sum(w) over(partition by d order by expiry,k,side,line rows between unbounded preceding and unbounded following) as weight
          from fitted where compatible""")
    db.execute("""create or replace temp table supported_days as select d,count(*) as fits,
         count(distinct expiry) as terms, fits>=? and terms>=? as can_fit
         from weighted group by d""",[calibration['min_fit_quotes'],calibration['min_fit_expiries']])


def write(db,select,path):
    if path.is_symlink():
        raise PermissionError('Output link')
    temp=path.with_suffix('.partial')
    if temp.is_symlink():
        raise PermissionError('Scratch link')
    db.execute("copy ("+select+") to ? (format parquet, compression zstd)",[str(temp)])
    if query(db,"select count(*) from ("+select+")")!=db.execute(
            'select count(*) from read_parquet(?)',[str(temp)]).fetchone()[0]:
        raise ValueError('Write imbalance')
    temp.replace(path)


def disturbed(db,market,calibration):
    """Reverse the source rows. Destroy every score market before rebuilding fit objects."""
    tables=['forwards','weighted','supported_days']
    for t in tables:
        db.execute('create or replace temp table prior_'+t+' as from '+t)
    db.execute('alter table panel rename to frozen')
    db.execute("""create temp table panel as select * replace (
         if(role='score',-12000,bid) as bid,if(role='score',17000,ask) as ask,
         if(role='score',1234567,mid) as mid,if(role='score','corrupted',first_reason) as first_reason)
         from frozen order by line desc,side desc""")
    changed=query(db,"select count(*) from panel where role='score' and first_reason='corrupted'")
    if changed!=query(db,"select count(*) from frozen where role='score'"):
        raise ValueError('Perturbation incomplete')
    solve(db,market,calibration)
    if query(db,"select count(*) from (select distinct line,role from panel except all select line,role from ids)"):
        raise ValueError('Reversed role instability')
    # Role assignment is stateless. Compare all fit objects, not just sums.
    for t in tables:
        for a,b in [(t,'prior_'+t),('prior_'+t,t)]:
            if query(db,'select count(*) from (from '+a+' except all from '+b+')'):
                raise ValueError('Unstable fit: '+t)
    db.execute('drop table panel')
    db.execute('alter table frozen rename to panel')
    return changed


def register_month(db,m,out,market,cal):
    state=register(db,m,ROOT/'runs/quotes/monthly'/m/'ledger.parquet',out.parent,market)
    folder=out/m
    folder.mkdir(mode=0o700,exist_ok=True)
    if folder.is_symlink():
        raise ValueError('Untrusted partition')
    write(db,"select * from ids order by line",folder/'roles.parquet')
    db.execute('create or replace temp table dates03 as select distinct d,expiry from panel')
    if query(db,"select count(*) from (select d from panel where first_reason='eligible' group by d having count(distinct (spot,local_stamp))>1)"):
        raise ValueError('Asynchronous underlying snapshots')
    solve(db,market,cal)
    perturbed=disturbed(db,market,cal)
    if query(db,"select count(*) from (select d from weighted group by d having abs(sum(weight)-1)>1e-10 or min(weight)<=0)"):
        raise ValueError('Weight defect')
    write(db,"select * from weighted order by d,expiry,k,side",folder/'fit.parquet')
    write(db,"select * from forwards order by d,expiry",folder/'forwards.parquet')
    db.execute("""create or replace temp table hold as select * from panel where first_reason='eligible' and role='score'""")
    price_table(db,'scored','hold','forwards',cal['spread_floor_index_points'])
    write(db,'select * exclude(w) from scored order by d,expiry,k,side',folder/'score.parquet')
    db.execute("""create or replace temp table population as
      with unioned as (select d,expiry,side,line,role,verdict,compatible from fitted union all
                       select d,expiry,side,line,role,verdict,compatible from scored),
      reasons as (select p.d,p.expiry,p.side,p.role,p.line,p.first_reason,
       coalesce(u.verdict,'rejected_02') as stage03,coalesce(u.compatible,false) as valid,
       coalesce(can_fit,false) as supported_day
       from panel p left join unioned u using(d,expiry,side,line,role)
       left join supported_days using(d))
      select d,expiry,side,count(*) as raw,
          count(*) filter(where first_reason<>'eligible') as screened_out,
          count(*) filter(where role='fit' and first_reason='eligible') as fit_before,
          count(*) filter(where role='fit' and valid) as fit,
          count(*) filter(where role='score' and first_reason='eligible') as all_score,
          count(*) filter(where role='score' and valid) as compatible_score,
          count(*) filter(where stage03 in ('no_curve','no_forward')) as unavailable,
          count(*) filter(where stage03 in ('below','above')) as outside_bounds,
          count(*) filter(where stage03='boundary') as boundary_count,
          count(*) filter(where stage03='no_forward') as no_parity,
          count(*) filter(where stage03='no_curve') as no_curve,
          bool_or(supported_day) as fit_day
      from reasons group by all""")
    if query(db,"""select count(*) from population where fit_before+all_score+screened_out<>raw or
        fit+compatible_score+unavailable+outside_bounds<>raw-screened_out or compatible_score>all_score
        or fit>fit_before or no_curve+no_parity<>unavailable"""):
        raise ValueError('Population imbalance')
    if query(db,'select sum(raw) from population')!=query(db,'select count(*) from inputs'):
        raise ValueError('Lost primary record')
    write(db,'select * from population order by d,expiry,side',folder/'populations.parquet')
    diagnostics=[]
    if m>='202207':
        for name,condition in [('am',"one_key and reporting_label='AM'"),
                               ('pm',"one_key and reporting_label='PM'"),
                               ('single',"single_flag and reporting_label<>'unknown'"),
                               ('strict',"strict_flag and reporting_label='PM'"),
                               ('regular','clock_flag')]:
            if name!='regular' and query(db,"select count(*) from (select d,expiry from panel where first_reason='eligible' and "+condition+" group by all having count(distinct reporting_label)>1 or bool_or(reporting_label='unknown'))"):
                raise ValueError('Mixed labelled settlement')
            estimate(db,'alternative',condition,market)
            price_table(db,'restricted','(select * from panel where '+condition+')','alternative',cal['spread_floor_index_points'])
            a=db.execute("""select count(*),count(*) filter(where role='fit' and compatible),
               count(*) filter(where role='score'),count(*) filter(where role='score' and compatible)
               from restricted""").fetchone()
            b=db.execute("""select count(*),count(t.fwd),count(*) filter(where t.fwd is distinct from f.fwd),
              count(*) filter(where t.fwd is not null and f.fwd is not null and abs(t.fwd-f.fwd)>1e-10),
              avg(abs(t.fwd-f.fwd)),max(abs(t.fwd-f.fwd)) from forwards f left join alternative t using(d,expiry)
              where f.fwd is not null""").fetchone()
            diagnostics.append([m,name,*a,*b])
            write(db,'select * from alternative order by d,expiry',folder/(name+'.parquet'))
    pair_counts=db.execute("select count(*),count(*) filter(where role='fit'),count(distinct pair_key),count(*) filter(where blocked) from ids").fetchone()
    trace=dict(meta=state,month=m,perturbed=perturbed,counts=pair_counts,sensitivity=diagnostics,
               files={f.name:digest(f) for f in folder.glob('*.parquet')})
    (folder/'evidence.json').write_text(json.dumps(trace,sort_keys=True))
    return trace


def run_forward():
    scope=json.loads((ROOT/'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('No sealed inputs')
    proposal=json.loads((ROOT/'config/acceptance.json').read_text())
    market,cal=proposal['market'],proposal['calibration']
    if market['carry_near_atm_relative_distance']!=0.03 or market['day_count']!=365 or not 0<market['fit_fraction']<1:
        raise ValueError('Review the new settings')
    base=ROOT/'runs/forward'
    base.mkdir(exist_ok=True,mode=0o700)
    out=base/'partitions'
    if base.is_symlink() or out.is_symlink():
        raise PermissionError('Linked storage')
    out.mkdir(mode=0o700,exist_ok=True)
    (base/'complete.json').unlink(missing_ok=True)
    db=duckdb.connect()
    db.execute('set threads=1')
    db.execute("set memory_limit='1700MB'")
    db.execute("set timeZone='UTC'")
    db.execute('set temp_directory=?',[str(base/'temp')])
    db.execute("""create table rates as select session as d,* exclude(session) from read_csv_auto(?)
                where session<date '2023-01-01'""",[str(ROOT/'runs/quotes/discounts.csv')])
    if query(db,'select count(*) from rates where observation>=d or discount<=0 or not isfinite(discount) or not isfinite(rate_decimal) or expiry-d<>days'):
        raise ValueError('Rate chronology')
    if query(db,'select count(*) from (select d,expiry from rates group by all having count(*)<>1)'):
        raise ValueError('Conflicting observations')
    original=forward_inputs()
    results={}
    for name in ['assignment_masks.parquet','matched.parquet','audit.json']:
        path=ROOT/'runs/settlement'/name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing authorised mask')
    check=json.loads((ROOT/'runs/settlement/audit.json').read_text())
    if check['session_hash']!=digest(sessions_file()) or check['module_hash']!=digest(Path(__file__).with_name('overlap.py')):
        raise ValueError('Version drift')
    db.execute('''create temp table tagged as select * from read_parquet(?)''',[str(ROOT/'runs/settlement/assignment_masks.parquet')])
    if list(db.execute('''select count(*),count(*) filter(where unique_key),count(*) filter(where single_series),count(*) filter(where conservative),
       count(*) filter(where scenario is null),count(*) filter(where discordant),count(*) filter(where not regular_clock),
       count(*) filter(where unique_key and settlement='AM'),count(*) filter(where unique_key and settlement='PM') from tagged''').fetchone())!=check['masks']:
        raise ValueError('Stale settlement receipt')
    db.execute('drop table tagged')
    for y in range(2010,2023):
        for number in range(1,13):
            m=f'{y}{number:02d}'
            results[m]=register_month(db,m,out,market,cal)
            print(m,results[m]['counts'][0],flush=True)
    db.close()
    stamp = forward_inputs()
    if original!=stamp:
        raise ValueError('Input mutation during execution')
    stamp['outputs']={m:digest(out/m/'evidence.json') for m in results}
    tmp = base/'complete.tmp'
    tmp.write_text(json.dumps(stamp,sort_keys=True))
    tmp.replace(base/'complete.json')
    return results


def forward_inputs():
    import duckdb
    snapshot=[ROOT/'config'/f for f in ('scope.json','comparisons.json','acceptance.json')]
    snapshot.extend([sessions_file(), ROOT/'runs/quotes/discounts.csv',Path(__file__),
                     Path(__file__).with_name('quotes.py'),Path(__file__).with_name('splits.py'),
                     ROOT/'runs/settlement/audit.json',ROOT/'runs/settlement/matched.parquet',
                     ROOT/'runs/settlement/assignment_masks.parquet'])
    for year in range(2010,2023):
        for month in range(1,13):
            current=ROOT/'runs/quotes/monthly'/f'{year}{month:02d}'
            snapshot.extend([current/'receipt.json',current/'ledger.parquet'])
    if any(path.is_symlink() or not path.is_file() for path in snapshot):
        raise ValueError('Restricted input drift')
    return dict(dependencies={str(path.relative_to(ROOT)):digest(path) for path in snapshot},
                engine=duckdb.__version__)
