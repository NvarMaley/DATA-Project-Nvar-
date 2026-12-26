"""Holdout input adapter. Never called by development replay. Codex assisted.

The release JSON requires stage="G1", approved=true, year=2023, config_sha256
for config/acceptance.json, source_sha256 from source_hashes() and files mapping
calendar.csv, gsw.csv and YYYYMM.txt to SHA-256. Supply the release fingerprint
from the separate freeze record. It is an integrity check, not an approval system.
The quote calendar has day and status (observed or missing) columns. The GSW
table needs December 2022 coverage for the first strictly prior observation.
"""
from datetime import date
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import math
import re
import duckdb
from .stage import ROOT,digest
from .market_clean import FIELDS,FLAGS
from .carry_curve import curve_at

MONTHS=tuple(f'2023{i:02d}' for i in range(1,13))
FILES={'calendar.csv','gsw.csv',*(m+'.txt' for m in MONTHS)}
CONFIG=ROOT/'config/acceptance.json'
DEST=ROOT/'runs/reserved'


def source_hashes():
    paths=['scripts/prepare_reserved.py',*['src/spxv2/'+name+'.py' for name in (
        'reserved_inputs','market_clean','market_forward','carry_curve','stage','quote_source','quotes','splits','overlap')]]
    return {name:digest(ROOT/name) for name in paths}


def release_record(path,expected):
    """Check the gate before opening any market input or creating output."""
    path=Path(path)
    if not re.fullmatch('[0-9a-f]{64}',expected) or path.is_symlink():
        raise PermissionError('Invalid release fingerprint or path')
    data=path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise PermissionError('Release record differs from external fingerprint')
    record=json.loads(data)
    if record.get('stage')!='G1' or record.get('approved') is not True or record.get('year')!=2023:
        raise PermissionError('An explicit frozen G1 release is required')
    files=record.get('files')
    if not isinstance(files,dict) or set(files)!=FILES or not all(
            isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) for x in files.values()):
        raise ValueError('Missing, extra or invalid source digest')
    if record.get('config_sha256')!=digest(CONFIG) or record.get('source_sha256')!=source_hashes():
        raise PermissionError('Code or acceptance settings differ from release')
    return record


def calendar(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    sessions={}
    for row in rows:
        day=date.fromisoformat(row['day'])
        if day.year!=2023 or day.isoformat()!=row['day'] or day in sessions:
            raise ValueError('Calendar collision or wrong year')
        if row['status'] not in ('observed','missing'):
            raise ValueError('Expected only scheduled sessions')
        sessions[day]=row['status']
    if len(sessions)!=250 or list(sessions.values()).count('missing')!=1:
        raise ValueError('Unexpected scheduled coverage')
    return sessions


def history(path):
    """Use the same GSW Svensson zero-rate convention and one-year check as 02."""
    result={}
    cols=['BETA0','BETA1','BETA2','BETA3','TAU1','TAU2']
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            day=date.fromisoformat(row['Date'])
            if day<date(2022,12,1) or day>date(2023,12,31):
                continue
            if any(row[k] in ('NA','') for k in cols+['SVENY01']):
                continue
            params=tuple(float(row[k]) for k in cols)
            rate,disc=curve_at(params,1.)
            error=abs(rate-float(row['SVENY01'])/100)
            if day in result or not math.isfinite(error) or error>6e-7 or abs(math.log(disc)+rate)>1e-12:
                raise ValueError('Duplicate or inconsistent GSW curve')
            result[day]=params
    return result


def rate_rows(db,curves):
    tenors=db.execute("""select d,expiry,days,count(*) from inputs
        where first_reason='eligible' group by all order by all""").fetchall()
    rows=[]
    for day,expiry,days,n in tenors:
        obs=max((o for o in curves if o<day),default=None)
        if obs is None or (expiry-day).days!=days or days<=0:
            raise ValueError('Missing prior rate or inconsistent clock')
        rate,discount=curve_at(curves[obs],days/365)
        if not math.isfinite(discount) or discount<=0 or abs(-math.log(discount)*365/days-rate)>1e-12:
            raise ValueError('Invalid discount')
        rows.append((day,expiry,days,obs,n,rate,discount,days<365))
    db.execute("""create or replace temp table rates(d date,expiry date,days integer,
        observation date,sides bigint,rate_decimal double,discount double,below_one_year boolean)""")
    if rows:
        db.executemany('insert into rates values (?,?,?,?,?,?,?,?)',rows)
    return rows


def clean(db,path,market,*,release=None):
    """Identical 02 input parser and ordered flags. No use of vendor IVs."""
    month=path.stem
    if month in MONTHS:
        if release is None:
            raise PermissionError('No frozen G1 input receipt')
        marker,expected=release
        record=release_record(marker,expected)
        if (path.is_symlink() or path.parent.resolve()!=Path(marker).parent.resolve()
                or path.name!=month+'.txt' or digest(path)!=record['files'][path.name]):
            raise ValueError('Quote file differs from frozen record')
    elif not re.fullmatch('2022(?:0[1-9]|1[0-2])',month):
        raise PermissionError('Only 2022 fixtures or released 2023 inputs')
    with path.open(encoding='utf-8-sig') as source:
        if [x.strip().strip('[]') for x in source.readline().split(',')]!=FIELDS:
            raise ValueError('Unrecognised monthly header')
    db.execute("CREATE OR REPLACE TEMP TABLE raw AS SELECT row_number() over () + 1 AS line, * FROM read_csv(?, header=true, all_varchar=true, parallel=false, strict_mode=true, normalize_names=true, nullstr='__NO_NULL__')", [str(path)])
    if [x[0].upper() for x in db.execute('describe raw').fetchall()[1:]] != FIELDS:
        raise ValueError('Column drift')
    db.execute("""create or replace temp table pairs as
        with typed as (select line, try_cast(trim(quote_date) as date) as d,
        try_cast(trim(expire_date) as date) as expiry,
        case when regexp_full_match(trim(strike),'[0-9]+([.][0-9]{1,3}0*)?') then try_cast(trim(strike) as decimal(18,6)) end as k,
        case when regexp_full_match(trim(underlying_last),'[-+]?[0-9]+([.][0-9]{1,6}0*)?') then try_cast(trim(underlying_last) as decimal(18,6)) end as spot,
        try_cast(trim(quote_readtime) as timestamp) as local_stamp,
        try_cast(trim(quote_unixtime) as bigint) as epoch,
        try_cast(trim(dte) as double) as supplied_days,
        c_bid,c_ask,c_volume,p_bid,p_ask,p_volume from raw)
        select *, expiry-d as days,
        count(*) over(partition by d, expiry, k)>1 as collision
        from typed""")
    if db.execute("select count(*) from pairs where d is null or strftime(d,'%Y%m')<>?",[month]).fetchone()[0]:
        raise PermissionError('Unexpected partition')
    sql = """create or replace temp table ledger as
    with sides as (select line,d,expiry,k,spot,days,local_stamp,epoch,supplied_days,collision,
      side,case when regexp_full_match(trim(b),'[-+]?[0-9]+([.][0-9]{1,6}0*)?') then try_cast(trim(b) as decimal(18,6)) end as bid,case when regexp_full_match(trim(a),'[-+]?[0-9]+([.][0-9]{1,6}0*)?') then try_cast(trim(a) as decimal(18,6)) end as ask,
      try_cast(trim(v) as double) as volume
      from pairs cross join lateral (values ('C',c_bid,c_ask,c_volume),('P',p_bid,p_ask,p_volume)) q(side,b,a,v)),
    metrics as (select sides.*, days/365.0 as maturity_years,
      case when ask>=bid and bid>=0 and ask>0 then (ask+bid)/2 end as mid,
      case when ask>=bid and bid>=0 and ask>0 then 2*(ask-bid)/(ask+bid) end as rel,
      case when spot>0 and k>0 then k/spot end as ks,
      coalesce(not isfinite(volume) or volume<0 or volume<>floor(volume),true) as volume_issue,
      coalesce(abs(supplied_days-days)>0.00001,true) as dte_issue,
      expiry is null or expiry<=d or k is null or k<=0 or k<>round(k,3) as invalid_contract,
      local_stamp is null or cast(local_stamp as date)<>d or cast(local_stamp as time) not between time '09:30' and time '16:15'
        or epoch is null or epoch<>epoch(local_stamp at time zone 'America/New_York') as invalid_time,
      spot is null or spot<=0 as invalid_spot, bid is null or ask is null as missing_quote,
      coalesce(bid<0 or ask<=0 or ask<bid,false) as invalid_market,
      sessions.day is null as off_calendar, collision as ambiguous_pair, coalesce(bid=0,false) as zero_bid,
      coalesce(days not between ? and ?,false) as maturity,
      coalesce(spot>0 and k>0 and (10*k<7*spot or 10*k>13*spot),false) as moneyness,
      coalesce(ask>=bid and bid>=0 and ask>0 and 20*(ask-bid)>3*(ask+bid),false) as spread
      from sides left join sessions on sessions.day=d)
    select *, """ + 'case ' + ' '.join("when "+f+" then '"+f+"'" for f in FLAGS) + """ else 'eligible' end as first_reason,
    """ + '+'.join('cast('+f+' as int)' for f in FLAGS) + ' as nflags from metrics'
    db.execute(sql,market['maturity_days'])

    db.execute('create or replace temp table inputs as from ledger')
    count=db.execute('select count(*) from raw').fetchone()[0]
    if not count or db.execute('select count(*) from inputs').fetchone()[0]!=2*count:
        raise ValueError('Lost physical quote sides')
    return count


def query(db,sql):
    return db.execute(sql).fetchone()[0]


def assign_pair(key,market):
    token=f"{market['contract_split_seed']}:{key}".encode()
    return 'fit' if int.from_bytes(sha256(token).digest()[:8],'big')<market['fit_fraction']*2**64 else 'score'


def register_unknown(db,market):
    """The labelled settlement overlap ends in 2022. Keep the unknown category."""
    if query(db,"select count(*) from (select line from inputs group by line having count(*)<>2 or count(distinct side)<>2 or count(distinct (d,expiry,k,local_stamp))<>1)"):
        raise ValueError('Split physical identity')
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



def forward_tables(db,folder,market,cal):
    from .market_forward import write,solve,disturbed,price_table
    register_unknown(db,market)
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

    write(db,'select * from rates order by d,expiry',folder/'rates.parquet')
    return perturbed


def daily_table(db,folder,scheduled,counts,cal):
    """Retain missing scheduled dates and distinguish off-calendar physical rows."""
    from .market_forward import write
    all_dates=sorted(set(scheduled)|set(counts))
    for day,status in scheduled.items():
        if (status=='observed')!=(counts.get(day,0)>0):
            raise ValueError('Unexpected coverage for '+day.isoformat())
    db.execute('create temp table calendar(d date primary key,period varchar,source_status varchar,total bigint)')
    db.executemany('insert into calendar values (?,?,?,?)',[
        (day,'test',scheduled.get(day,'off_calendar'),2*counts.get(day,0)) for day in all_dates])
    paths=sorted((folder/'partitions').glob('*/populations.parquet'))
    db.read_parquet([str(p) for p in paths]).create_view('populations')
    db.execute("""create temp table daily as with grouped as (
         select d,sum(raw) as raw_sides,sum(screened_out) as dropped,sum(fit_before) as fit_before,
          sum(fit) as retained_fit,sum(all_score) as score_total,sum(compatible_score) as score_ok,
          sum(unavailable) as unavailable,sum(outside_bounds) as bounds,
          count(distinct expiry) filter(where fit>0) as fit_terms,
          count(distinct expiry) filter(where compatible_score>0) as score_terms,
          bool_or(fit_day) as fit_ready from populations group by d)
        select calendar.*,coalesce(raw_sides,0) as raw_sides,coalesce(dropped,0) as dropped,
          coalesce(fit_before,0) as fit_before,coalesce(retained_fit,0) as retained_fit,
          coalesce(score_total,0) as score_total,coalesce(score_ok,0) as score_ok,
          coalesce(unavailable,0) as unavailable,coalesce(bounds,0) as bounds,
          coalesce(fit_terms,0) as fit_terms,coalesce(score_terms,0) as score_terms,
          coalesce(fit_ready,false) as fit_ready,coalesce(score_ok>=? and score_terms>=?,false) as score_ready,
          case when source_status<>'observed' then source_status when not coalesce(fit_ready,false) then 'fit_shortage'
               when not coalesce(score_ready,false) then 'score_shortage' else 'covered' end as reason
          from calendar left join grouped using(d)""",[cal['min_score_quotes'],cal['min_score_expiries']])
    if db.execute("""select count(*) from daily where raw_sides<>total or
        fit_ready<>(retained_fit>=? and fit_terms>=?) or score_ok>score_total or
        (source_status<>'observed' and retained_fit+score_total>0)
        or raw_sides<>dropped+fit_before+score_total
        or fit_before+score_total<>retained_fit+score_ok+unavailable+bounds""",
        [cal['min_fit_quotes'],cal['min_fit_expiries']]).fetchone()[0]:
        raise ValueError('Unbalanced daily population')
    write(db,'select * from daily order by d',folder/'daily.parquet')


def make_inputs(db,folder,source,scheduled,curves,params,months,*,release=None):
    """Process preverified sources. The release wrapper fixes every production month."""
    from .market_forward import write
    if release is None and not all(re.fullmatch('2022(?:0[1-9]|1[0-2])',m) for m in months):
        raise PermissionError('Only 2022 fixtures or released 2023 inputs')
    if release is not None and tuple(months)!=MONTHS:
        raise ValueError('Release requires all twelve months')
    market,cal=params['market'],params['calibration']
    if (market['maturity_days'],market['strike_to_spot'],market['max_relative_spread'],
            market['carry_near_atm_relative_distance'],market['day_count'])!=([7,365],[.7,1.3],.3,.03,365):
        raise ValueError('Unsupported screen configuration')
    db.execute("set timezone='UTC'")
    db.execute('create table sessions(day date primary key)')
    db.executemany('insert into sessions values (?)',[(d,) for d,v in scheduled.items() if v=='observed'])
    counts={}
    trace={}
    for month in months:
        part=folder/'partitions'/month
        part.mkdir(parents=True)
        pairs=clean(db,source/(month+'.txt'),market,release=release)
        tally=dict(db.execute('select d,count(*) from pairs group by d').fetchall())
        if set(tally)&set(counts) or sum(tally.values())!=pairs:
            raise ValueError('Overlapping or missing quote dates')
        counts.update(tally)
        rates=rate_rows(db,curves)
        flags=dict(db.execute('select first_reason,count(*) from inputs group by first_reason').fetchall())
        if sum(r[4] for r in rates)!=flags.get('eligible',0):
            raise ValueError('Missing eligible discounts')
        write(db,'select * from inputs order by line,side',part/'ledger.parquet')
        changed=forward_tables(db,part,market,cal)
        trace[month]=dict(pairs=pairs,first=flags,perturbed_score_sides=changed,
                          rates=len(rates),settlement='unknown')
        print(month,'verified',flush=True)
    daily_table(db,folder,scheduled,counts,cal)
    return trace


def prepare(release,expected):
    """Never overwrite an existing run. Verify a frozen input bundle before publication."""
    release=Path(release)
    record=release_record(release,expected)
    source=release.parent.resolve()
    settings=CONFIG.read_bytes()
    if sha256(settings).hexdigest()!=record['config_sha256']:
        raise ValueError('Acceptance settings changed')
    params=json.loads(settings)
    if DEST.is_symlink() or DEST.exists() or DEST.parent.is_symlink():
        raise FileExistsError('Reserved output already exists or is linked')
    def verify_files():
        for name,key in record['files'].items():
            path=source/name
            if path.is_symlink() or not path.is_file() or digest(path)!=key:
                raise ValueError('Frozen input differs from receipt for '+name)
    verify_files()
    schedule=calendar(source/'calendar.csv')
    with (ROOT/'evidence/01/calendar.csv').open() as stream:
        reference={date.fromisoformat(r['day']):r['status'] for r in csv.DictReader(stream)
                   if r['day'].startswith('2023-') and r['status']!='off_calendar'}
    if schedule!=reference:
        raise ValueError('Schedule disagrees with the original calendar')
    curves=history(source/'gsw.csv')
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        temp=Path(tmp)
        result=temp/'verified'
        result.mkdir(mode=0o700)
        with duckdb.connect(config={'threads':1,'memory_limit':'1700MB'}) as db:
            db.execute('set temp_directory=?',[str(temp/'spill')])
            trace=make_inputs(db,result,source,schedule,curves,params,MONTHS,release=(release,expected))
        verify_files()
        if record!=release_record(release,expected):
            raise ValueError('Changed G1 release during build')
        files={str(p.relative_to(result)):digest(p) for p in sorted(result.rglob('*.parquet'))}
        receipt=dict(stage='reserved_inputs',release_sha256=expected,files=files,
                     months=trace,duckdb=duckdb.__version__,exposure='January previously seen',
                     curve_policy='strictly earlier observation, retrospective release timing')
        (result/'complete.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
        if DEST.exists() or DEST.is_symlink():
            raise FileExistsError('Concurrent output')
        result.rename(DEST)
    return DEST
