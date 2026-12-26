"""Metadata-only settlement diagnosis on licensed H2 2022 data. OpenAI Codex assisted."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import duckdb
from .stage import ROOT, digest
from datetime import datetime, timezone

ARCHIVE = 'ADA_data_figees_2026-12-07.zip'
REFERENCE = '2d8440d6f1dc6b6110a2dec411f2575b28d247a7ade01ed2439a0bd6b9a0d81e'


def sessions_file():
    return ROOT/'evidence/01/calendar.csv'


def source_file():
    root = Path(os.environ.get('SPX_ARCHIVES', ROOT/'data'))
    return root/ARCHIVE


MEMBER = '8517b069f4d41e44f950dc79a3cdab694359b0fae91664190011e39dd8e48b76'


def restore_member(file):
    """Use the original archive if present, otherwise assemble its verified H2 member."""
    source = source_file()
    if source.is_file():
        if source.is_symlink() or digest(source) != REFERENCE:
            raise ValueError('Reference archive changed')
        with ZipFile(source) as pack:
            names = [n for n in pack.namelist() if n.endswith('/options_sample_2022H2.zip')]
            if len(names) != 1:
                raise ValueError('Expected one options sample')
            file.write_bytes(pack.read(names[0]))
    else:
        folder = ROOT/'evidence/04/source'
        manifest = json.loads((folder/'manifest.json').read_text())
        if manifest['sha256'] != MEMBER or len(manifest['parts']) != 7:
            raise ValueError('Wrong archive manifest')
        with file.open('xb') as stream:
            for i, item in enumerate(manifest['parts']):
                path = folder/f'options_sample_2022H2.zip.{i:02d}'
                if (item['file'] != path.name or path.is_symlink()
                        or path.stat().st_size != item['size'] or digest(path) != item['sha256']):
                    raise ValueError('Changed settlement source part')
                stream.write(path.read_bytes())
    if digest(file) != MEMBER:
        raise ValueError('Incorrect H2 settlement archive')


def load_labels(db, base, sessions):
    db.execute("""create temp table labels(d date, expiry date, tick bigint, side varchar,
        root varchar, settlement varchar, stamp varchar, style varchar, last_day date,
        spot_b double, bid_b double, ask_b double, contract varchar, member_line bigint)""")
    reference_total=0
    with TemporaryDirectory(dir=base) as tmp:
        file = Path(tmp)/'reference.zip'
        restore_member(file)
        with ZipFile(file) as bundle:
            members = [n for n in bundle.namelist() if n.endswith('.csv')]
            if sorted(members)!=sorted('day_by_date/'+s+'_options.csv' for s in sessions):
                raise ValueError('Reference schedule mismatch')
            header=None
            for member in sorted(members):
                stage=Path(tmp)/'reference.csv'
                stage.write_bytes(bundle.read(member))
                with stage.open() as f:
                    fields=next(csv.reader(f))
                if header is None:
                    header=fields
                if len(fields)!=34 or fields!=header or len(set(fields))!=34:
                    raise ValueError('Column drift')
                db.execute("""insert into labels select cast(quote_date as date),cast(expiration as date),
                    case when regexp_full_match(strike,'[0-9]+([.][0-9]{1,3}0*)?')
                         then cast(strike as decimal(18,3))*1000 end,
                    case type when 'call' then 'C' when 'put' then 'P' end,
                    underlying,settlement_time,nullif(trim(quote_time),''),style,last_trade_date,
                    try_cast(underlying_close as double),try_cast(bid as double),try_cast(ask as double),
                    contract,row_number() over ()+1
                    from read_csv(?,header=true, all_varchar=true, parallel=false,strict_mode=true)
                    where underlying in ('SPX','SPXW') and quote_date=?""",[str(stage),member[12:22]])
                size,wrong=db.execute("select count(*),count(*) filter(where quote_date is distinct from ?) from read_csv(?,header=true,all_varchar=true)",[member[12:22],str(stage)]).fetchone()
                reference_total+=size
                if wrong:
                    raise ValueError('Member date mismatch')
        if reference_total!=4294301:
            raise ValueError('Unexpected all-root population')
        return digest(file)


def overlap():
    base=ROOT/'runs/settlement'
    base.mkdir(mode=0o700,parents=True,exist_ok=True)
    if base.is_symlink():
        raise PermissionError('Foreign root')
    with sessions_file().open() as f:
        sessions={r['day'] for r in csv.DictReader(f) if '2022-07-01'<=r['day']<='2022-12-31' and r['status']!='off_calendar'}
    if len(sessions)!=127:
        raise ValueError('Schedule drift')
    db=duckdb.connect()
    db.execute("set threads=1")
    db.execute("set memory_limit='1350MB'")
    db.execute("set timezone='UTC'")
    db.execute("set temp_directory=?",[str(base/'spill')])
    ref=load_labels(db,base,sessions)
    paths=[]
    hashes={}
    for month in range(7,13):
        m=f'2022{month:02d}'
        with (base/'access.jsonl').open('a') as log:
            log.write(json.dumps(dict(month=m, utc=datetime.now(timezone.utc).isoformat()))+'\n')
        dest=ROOT/'runs/quotes/monthly'/m
        path=dest/'ledger.parquet'
        if path.is_symlink() or dest.is_symlink() or dest.parent.is_symlink() or digest(path)!=json.loads(
                (dest/'receipt.json').read_text())['hashes'][1]:
            raise ValueError('Ledger changed')
        hashes[m]=digest(path)
        paths.append(str(path))
    db.execute("""create temp table a as select d,expiry,cast(1000*k as bigint) as tick,side,
        local_stamp,spot,bid,ask,line,first_reason='eligible' as eligible,
        case when isodow(expiry)=5 and day(expiry) between 15 and 21 then 'AM' else 'PM' end as proxy
        from read_parquet(?)""",[paths])
    if db.execute("select count(*) from a where d is null or d not between date '2022-07-01' and date '2022-12-31'").fetchone()[0]:
        raise ValueError('Unexpected quote date in settlement window')
    db.execute('create table proof as select ? as provenance',[json.dumps(hashes)])
    print('A dates, sides',db.execute("select count(distinct d),count(*) from a").fetchone(),flush=True)
    print('B labels',db.execute("select root,settlement,count(*),count(stamp),count(tick) from labels group by all").fetchall(),flush=True)
    return db,base,sessions,ref


def crosswalk(db, base, sessions):
    """One row per coarse key before comparing labels. Fail closed on drift."""
    def scalar(sql):
        return db.execute(sql).fetchone()[0]

    def table(sql):
        return [list(row) for row in db.execute(sql).fetchall()]

    supplied={r[0].isoformat() for r in db.execute('select distinct d from a').fetchall()}
    if {r[0].isoformat() for r in db.execute('select distinct d from labels').fetchall()}!=sessions:
        raise ValueError('Reference schedule drift')
    db.execute('create temp table schedule(day date primary key)')
    db.executemany('insert into schedule values (?)',[(d,) for d in sorted(sessions)])
    extra=scalar('select count(*) from a where d not in (select day from schedule)')
    db.execute('create temp table released as select * from a where d in (select day from schedule)')
    for name in ('a','labels'):
        if scalar('select count(*) from '+name+" where tick is null or tick<=0 or side is null or expiry is null or d is null"):
            raise ValueError('Invalid identity')
    report = dict(sessions=len(sessions), shared=len(sessions & supplied), gaps=sorted(sessions-supplied), extras=sorted(supplied-sessions), off_calendar=extra, roots=table("""select root,settlement,style,count(*),
             count(stamp), count(*) filter(where last_day<expiry),
             count(*) filter(where isodow(expiry)>5) from labels group by all order by all"""),
             clock=table("select cast(local_stamp as time)::varchar,count(*) from a group by 1 order by 1"),
             meta_times=scalar('select count(stamp) from labels'))
    if report['meta_times']:
        raise ValueError('Revisit the separate exact-time channel')
    if scalar("select count(*) from labels where settlement is null or settlement not in ('AM','PM') or style is distinct from 'E'"):
        raise ValueError('Review unexpected reference')
    report['exceptions']=table("""select case when isodow(expiry)>5 then 'weekend'
             when expiry in (date '2022-07-04',date '2022-09-05',date '2022-11-24',date '2022-12-26') then 'holiday'
             when expiry in (date '2022-09-30',date '2022-12-30') then 'quarter_end'
             when expiry=date '2022-11-25' then 'after_thanksgiving'
             when isodow(expiry)=5 and day(expiry) between 15 and 21 then 'third_friday'
             else 'other' end as kind, root,settlement,count(*)
             from labels group by all order by all""")
    db.execute("""create temp table keys04 as
      with l as (select d,expiry,tick,side,count(*) as na from released where expiry>d group by all),
           r as (select d,expiry,tick,side,count(*) as nb,count(distinct settlement) as kinds
                 from labels where expiry>d group by all)
      select d,expiry,tick,side,coalesce(na,0) as n_a,coalesce(nb,0) as n_b,coalesce(kinds,0) as labels_count,
        case when na is null then 'B_only' when nb is null then 'A_only'
             when na=1 and nb=1 then 'unique' else 'collision' end as result
        from l full join r using(d,expiry,tick,side)""")
    report['cardinality']=table("""select n_a,n_b,count(*),sum(n_a),sum(n_b),sum(n_a*n_b)
                                 from keys04 group by all order by all""")
    report['status']=table("select result,count(*),sum(n_a),sum(n_b) from keys04 group by all order by all")
    for name,field in [('a','n_a'),('labels','n_b')]:
        raw=scalar('select count(*) from '+name)
        quarantine=scalar('select count(*) from '+name+' where expiry<=d')
        quarantine=scalar('select count(*) from released where expiry<=d')+extra if name=='a' else quarantine
        if scalar('select sum('+field+') from keys04')+quarantine!=raw:
            raise ValueError('Population drift')
        report[name]=[raw,quarantine,raw-quarantine]
    db.execute("""create temp table matched as select d,expiry,tick,side,proxy,root,settlement,
      eligible,local_stamp,stamp,spot-spot_b as spot_error,bid-bid_b as bid_error,ask-ask_b as ask_error,
      line,member_line from keys04 join released using(d,expiry,tick,side)
      join labels using(d,expiry,tick,side) where result='unique'""")
    report['matrix']=table('select proxy,settlement,count(*) from matched group by all order by all')
    terms={(a,b):n for a,b,n in report['matrix']}
    report['matrix']=[[a,b,terms.get((a,b),0)] for a in ('AM','PM') for b in ('AM','PM')]
    report['unknown']=table('select settlement,count(*) from matched group by all order by all')
    report['discrepancies']=table("""select count(*),count(*) filter(where proxy<>settlement),
      count(*) filter(where root='SPX' and settlement<>'AM' or root='SPXW' and settlement<>'PM'),
      count(*) filter(where isfinite(spot_error) and abs(spot_error)>0.005),count(*) filter(where isfinite(spot_error)),
      count(*) filter(where isfinite(bid_error) and isfinite(ask_error) and (abs(bid_error)>0.005 or abs(ask_error)>0.005)),
      count(*) filter(where isfinite(bid_error) and isfinite(ask_error)),
      count(*) filter(where stamp is not null) from matched""")[0]
    if report['discrepancies'][0]!=scalar("select count(*) from keys04 where result='unique'"):
        raise ValueError('Crosswalk inflation')
    for name in ('matched','keys04'):
        db.execute("copy (select * from "+name+" order by d,expiry,tick,side) to ? (format parquet, compression zstd)",[str(base/(name+'.parquet'))])
    return report


def sensitivity(db,base,report):
    """Vary only the clock on a common set of pre-screened physical sides."""
    if db.execute("""select count(*) from labels where contract is distinct from
        root||strftime(expiry,'%y%m%d')||side||lpad(tick::varchar,8,'0')
        or last_day>expiry""").fetchone()[0]:
        raise ValueError('Series encoding or last trading date drift')
    report['trade_date_missing']=db.execute('select count(*) from labels where last_day is null').fetchone()[0]
    report['same_day']=[db.execute('select count(*) from '+name+' where expiry=d').fetchone()[0]
                        for name in ('released','labels')]
    report['mixed_keys']=db.execute("select count(*) from keys04 where n_a>0 and labels_count>1").fetchone()[0]
    report['expiry_clock']=[]
    if db.execute("select count(*) from information_schema.tables where table_name='proof'").fetchone()[0]:
      for m in range(7,13):
        path=ROOT/'runs/quotes/monthly'/f'2022{m:02d}'/'raw.parquet'
        if path.is_symlink() or digest(path)!=json.loads((path.parent/'receipt.json').read_text())['hashes'][0]:
            raise ValueError('Raw input changed')
        fields=db.execute('''select strftime(to_timestamp(try_cast(expire_unix as bigint))
             at time zone 'America/New_York','%H:%M:%S') t, count(*),
             count(*) filter(where cast(to_timestamp(try_cast(expire_unix as bigint))
             at time zone 'America/New_York' as date) is distinct from try_cast(trim(expire_date) as date))
             from read_parquet(?) group by 1 order by 1''',[str(path)]).fetchall()
        report['expiry_clock'].extend([[m,*row] for row in fields])
    report['special_clock']=db.execute("""select count(*),count(*) filter(where eligible)
        from released where d=date '2022-11-25'""").fetchone()
    report['root_exceptions']=list(db.execute('''select
        count(*) filter(where isodow(expiry)>5),
        count(*) filter(where expiry in (date '2022-07-04',date '2022-09-05',date '2022-11-24',date '2022-12-26')),
        count(*) filter(where root='SPXW' and settlement='PM' and isodow(expiry)=5 and day(expiry) between 15 and 21),
        count(*) filter(where expiry=d and settlement='AM'),
        count(*) filter(where root='SPX' and settlement='PM' or root='SPXW' and settlement='AM')
        from labels''').fetchone())
    report['primary_exceptions']=list(db.execute('''select count(*) filter(where isodow(expiry)>5),
        count(*) filter(where expiry in (date '2022-07-04',date '2022-09-05',date '2022-11-24',date '2022-12-26')),
        count(*) filter(where expiry<d) from a''').fetchone())
    db.execute("""create temp table candidates as
        with expiry_flags as (select d,expiry,count(distinct settlement)>1 as mixed
              from labels group by all)
        select d,expiry,tick,side,a.line,spot,result,labels_count,mixed,a.proxy,settlement,
               n_a,n_b,ln((tick/1000.0)/spot) as logks,expiry-d as days,
               case when result='unique' then settlement when labels_count=1 then single_label end as scenario
        from released a join keys04 using(d,expiry,tick,side)
        left join matched using(d,expiry,tick,side)
        left join expiry_flags using(d,expiry)
        left join (select d,expiry,tick,side,min(settlement) as single_label from labels
                   where expiry>d group by all) using(d,expiry,tick,side)
        where a.eligible""")
    if db.execute("""select count(*) from candidates where n_a<>1 or days<=0 or spot<=0 or
                     not isfinite(logks) or d not between date '2022-07-01' and date '2022-12-31'""").fetchone()[0]:
        raise ValueError('Not a fixed-key population')
    db.execute("""create temp table masks as
        select *, result='unique' as unique_key,
               result='unique' and not coalesce(mixed,true) as single_series,
               result='unique' and settlement='PM' and proxy='PM' and not coalesce(mixed,true) as conservative,
               result='unique' and settlement<>proxy as discordant,
               d<>date '2022-11-25' as regular_clock,
               abs(logks-0.04*days/365) as date_score,
               abs(logks-0.04*(days-if(coalesce(scenario,'AM')='AM',6.5/24,0))/365) as early_score,
               abs(logks-0.04*(days-if(coalesce(scenario,'PM')='AM',6.5/24,0))/365) as late_score
        from candidates""")
    db.execute("""create temp table ranks as
        select *,row_number() over w1 as r_date,row_number() over w2 as r_am,
        row_number() over w3 as r_pm from masks
        window w1 as (partition by d,expiry,side order by date_score,tick),
               w2 as (partition by d,expiry,side order by early_score,tick),
               w3 as (partition by d,expiry,side order by late_score,tick)""")
    report['masks']=list(db.execute("""select count(*),count(*) filter(where unique_key),
        count(*) filter(where single_series),count(*) filter(where conservative),
        count(*) filter(where scenario is null),count(*) filter(where discordant),
        count(*) filter(where not regular_clock),count(*) filter(where unique_key and settlement='AM'),
        count(*) filter(where unique_key and settlement='PM') from ranks""").fetchone())
    report['monthly_mask']=[list(x) for x in db.execute('''select strftime(d,'%Y%m'),count(*),
        count(*) filter(where unique_key),count(*) filter(where single_series),
        count(*) filter(where conservative),count(*) filter(where scenario is null)
        from ranks group by 1 order by 1''').fetchall()]
    report['exclusion_ranks']=[]
    for name in ('unique_key','single_series','conservative','regular_clock'):
        values=db.execute('''with restricted as (
            select *,row_number() over(partition by d,expiry,side order by date_score,tick) as after_rank
            from ranks where '''+name+''')
            select count(*),count(*) filter(where r_date<>after_rank),
                count(*) filter(where after_rank=1),count(*) filter(where after_rank=1 and r_date<>1)
            from restricted''').fetchone()
        report['exclusion_ranks'].append([name,*values])
    report['unique_clock']=list(db.execute('''with sensitivity as (
        select row_number() over(partition by d,expiry,side order by date_score,tick) pm,
            row_number() over(partition by d,expiry,side order by abs(logks-0.04*(days-6.5/24)/365),tick) am
        from ranks where unique_key)
        select count(*),count(*) filter(where am<>pm),count(*) filter(where am=1 and pm<>1) from sensitivity''').fetchone())
    report['ranking']=[list(x) for x in db.execute("""select coalesce(scenario,'unresolved'),
        count(*), count(*) filter(where r_date<>r_am),count(*) filter(where r_date<>r_pm),
        count(*) filter(where r_am<>r_pm),max(abs(r_am-r_pm)) from ranks group by all order by all""").fetchall()]
    report['top']=list(db.execute("""select count(*) filter(where r_date=1),
       count(*) filter(where r_am=1 and r_pm<>1),count(*) filter(where r_date=1 and r_am<>1),
       count(*) filter(where r_date=1 and r_pm<>1) from ranks""").fetchone())
    report['eligibility_check']=list(db.execute('''select count(*) filter(where result='collision'),
                 count(*) filter(where result='A_only'),count(*) filter(where n_a=1 and n_b=2 and labels_count=2)
                 from ranks''').fetchone())
    report['rank_stability']=list(db.execute("""select count(*),sum(abs(r_am-r_pm)),
        count(*) filter(where r_am<>r_pm and regular_clock) from ranks""").fetchone())
    report['mask_counts']=list(db.execute("""select count(*) filter(where eligible) from a""").fetchone())
    n,one,single,strict,unknown,conflict,early,am,pm=report['masks']
    if not (n==report['mask_counts'][0]==sum(row[1] for row in report['ranking']) and
            0<=strict<=single<=one==am+pm<=n and unknown<=n-one):
        raise ValueError('Selection drift')
    if sum(row[1] for row in report['monthly_mask'])!=n:
        raise ValueError('Monthly mask drift')
    if db.execute('select count(*) from (select d,line,side,count(*) from ranks group by all having count(*)!=1)').fetchone()[0]:
        raise ValueError('Repeated physical keys')
    db.execute("copy (select * from ranks order by d,expiry,tick,side) to ? (format parquet, compression zstd)",
               [str(base/'assignment_masks.parquet')])
    db.execute("copy (select * from keys04 where result<>'unique') to ? (format parquet)",
               [str(base/'quarantine.parquet')])
    return report


def run_overlap():
    db,base,sessions,ref=overlap()
    try:
        report=sensitivity(db,base,crosswalk(db,base,sessions))
        if len(report['monthly_mask'])!=6 or sum(r[1] for r in report['unknown'])!=report['discrepancies'][0]:
            raise ValueError('Incomplete validation evidence')
        report['reference_hash']=ref
        report['strict_pairs']=report['discrepancies'][-1]
        report['licensed_context_rows']=4294301-report['labels'][0]
        report['ledger_hashes']=json.loads(db.execute('select provenance from proof').fetchone()[0])
        report['session_hash']=digest(sessions_file())
        report['module_hash']=digest(Path(__file__))
        report['source_hash']=digest(source_file()) if source_file().is_file() else ref
        report['scope']='2022H2 reference metadata only'
        (base/'audit.json').write_text(json.dumps(report,indent=2))
        with (base/'checks.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['task','metric','value'])
            for task,keys in [('D13',['expiry_clock','root_exceptions','primary_exceptions','sessions','shared','gaps','extras','clock','roots','exceptions','same_day','special_clock']),
                              ('D14',['status','a','labels','cardinality','matrix','unknown','discrepancies','strict_pairs']),
                              ('D15',['monthly_mask','eligibility_check','masks','ranking','top','rank_stability','exclusion_ranks','unique_clock'])]:
                for key in keys:
                    writer.writerow([task,key,json.dumps(report[key])])
        return report
    finally:
        db.close()
