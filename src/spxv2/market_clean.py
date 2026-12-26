"""Restricted monthly SPX cleaning. OpenAI Codex assisted."""
from pathlib import Path
from datetime import date
from collections import Counter
import csv
import json
import math
from shutil import copyfile
import duckdb
from .stage import ROOT, digest
from .quote_source import extract, allow, verify_sources, verified, RECEIPT, MONTHS
from .carry_curve import curve_at

FIELDS = ('QUOTE_UNIXTIME QUOTE_READTIME QUOTE_DATE QUOTE_TIME_HOURS UNDERLYING_LAST '
          'EXPIRE_DATE EXPIRE_UNIX DTE C_DELTA C_GAMMA C_VEGA C_THETA C_RHO C_IV '
          'C_VOLUME C_LAST C_SIZE C_BID C_ASK STRIKE P_BID P_ASK P_SIZE P_LAST '
          'P_DELTA P_GAMMA P_VEGA P_THETA P_RHO P_IV P_VOLUME STRIKE_DISTANCE STRIKE_DISTANCE_PCT').split()
FLAGS = ['invalid_contract','invalid_time','invalid_spot','missing_quote','invalid_market',
         'off_calendar','ambiguous_pair','zero_bid','maturity','moneyness','spread']


def curves(days):
    src = verified('gsw.csv')
    rows = csv.DictReader(src.read_text().splitlines())
    valid = {}
    errors = []
    for row in rows:
        day = row['Date']
        if not '2009-12-01' <= day < '2023-01-01':
            continue
        cols = 'BETA0 BETA1 BETA2 BETA3 TAU1 TAU2'.split()
        if any(row[k] in ('NA','') for k in cols + ['SVENY01']):
            continue
        params = tuple(float(row[k]) for k in cols)
        if day in valid:
            raise ValueError('Duplicate curve')
        rate, disc = curve_at(params, 1)
        error = abs(rate - float(row['SVENY01'])/100)
        if not math.isfinite(error) or error > 6e-7 or abs(math.log(disc)+rate)>1e-12:
            raise ValueError('One-year knot discrepancy')
        valid[day] = params
        errors.append(error)
    selected = []
    for day in sorted(days):
        obs = max(d for d in valid if d < day)
        selected.append((day, obs, *valid[obs]))
    return selected, len(errors), max(errors), digest(src)


def monthly(db, path, meta, expected, out, market):
    month = path.stem
    allow([month], out.parent / 'reads.jsonl')
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file() or digest(path) != meta['sha256']:
        raise ValueError('Changed monthly source')
    if [x.strip().strip('[]') for x in meta['header'].split(',')] != FIELDS:
        raise ValueError('Unrecognised header')
    db.execute("CREATE OR REPLACE TEMP TABLE raw AS SELECT row_number() over () + 1 AS line, * FROM read_csv(?, header=true, all_varchar=true, parallel=false, strict_mode=true, normalize_names=true, nullstr='__NO_NULL__')", [str(path)])
    if db.execute('select count(*) from raw').fetchone()[0] != expected:
        raise ValueError('01 census mismatch')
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
    dest = out / month
    dest.mkdir(exist_ok=True)
    for table in ['raw','ledger']:
        file = dest / (table+'.parquet')
        tmp = file.with_suffix('.partial')
        db.execute("copy "+table+" to ? (format parquet, compression zstd)",[str(tmp)])
        if db.execute("select count(*) from (select * from "+table+" except all select * from read_parquet(?))",[str(tmp)]).fetchone()[0]:
            raise ValueError('Parquet changed')
        if db.execute('select count(*) from read_parquet(?)',[str(tmp)]).fetchone()!=db.execute('select count(*) from '+table).fetchone():
            raise ValueError('Row loss')
        tmp.replace(file)
    first = dict(db.execute('select first_reason,count(*) from ledger group by 1').fetchall())
    if sum(first.values())!=2*expected:
        raise ValueError('Side balance')
    stats = db.execute('select '+','.join('count(*) filter(where '+f+'),count(*) filter(where '+f+' and nflags=1)' for f in FLAGS)
                       +',count(*) filter(where volume_issue),count(*) filter(where dte_issue),count(*) filter(where first_reason=\'eligible\' and rel<=0.20) from ledger').fetchone()
    return dict(first=first, overlap=dict(zip(FLAGS,stats[::2][:len(FLAGS)])),
                alone=dict(zip(FLAGS,stats[1::2][:len(FLAGS)])),volume=stats[-3],dte=stats[-2],tight=stats[-1])


def current_sessions():
    """Reconcile historical pretest counts to the stage 01 schedule."""
    path = verified('sessions.csv')
    with (ROOT/'evidence/01/calendar.csv').open() as stream:
        calendar = [(r['day'],r['period'],r['status']) for r in csv.DictReader(stream)
                    if r['day']<'2023-01-01']
    with path.open() as stream:
        actual = [(r['day'],r['period'],r['status']) for r in csv.DictReader(stream)]
    if calendar!=actual or len(actual)!=3284 or len({x[0] for x in actual})!=3284:
        raise ValueError('Stage 01 calendar disagreement')
    return path


def run_quotes(rebuild=False):
    base = ROOT/'runs/quotes'
    out,inputs = base/'monthly',base/'input'
    for directory in (base,out,inputs):
        if directory.is_symlink():
            raise PermissionError('Linked output')
        directory.mkdir(parents=True,exist_ok=True)
    rows,records = verify_sources()
    market = json.loads((ROOT/'config/acceptance.json').read_text())['market']
    if (market['maturity_days'],market['strike_to_spot'],market['max_relative_spread']) != ([7,365],[0.7,1.3],0.3):
        raise ValueError('Changed screening rules')
    calendar = current_sessions()
    expected,days = Counter(),set()
    with calendar.open() as stream:
        for r in csv.DictReader(stream):
            expected[r['day'][:7].replace('-','')] += int(float(r['pairs']))
            if r['status']=='observed':
                days.add(r['day'])
    if set(expected)!=MONTHS or sum(expected.values())!=13547394:
        raise ValueError('Monthly census drift')
    result,keys,todo = {},{},[]
    retain_text = {'201001','201901'}
    for m in sorted(MONTHS):
        dest = out/m
        marker = dest/'receipt.json'
        meta = records[m]['meta']
        keys[m] = [digest(Path(__file__)),digest(Path(__file__).with_name('quote_source.py')),
                   digest(calendar),RECEIPT,digest(verified('months.json')),meta['sha256'],duckdb.__version__]
        if any(p.is_symlink() for p in (dest,marker,dest/'raw.parquet',dest/'ledger.parquet',inputs/(m+'.txt'))):
            raise PermissionError('Linked output file')
        if marker.exists() and not rebuild:
            state = json.loads(marker.read_text())
            if state['key']==keys[m] and state['meta']==meta and state['summary']==records[m]['summary']:
                if [digest(dest/(t+'.parquet')) for t in ('raw','ledger')]!=state['hashes']:
                    raise ValueError('Cache changed. Rebuild explicitly.')
                if m not in retain_text or ((inputs/(m+'.txt')).exists() and digest(inputs/(m+'.txt'))==meta['sha256']):
                    result[m] = state['summary']
                    continue
        todo.append(m)
    if todo:
        with duckdb.connect(config={'threads':1}) as db:
            db.execute("set memory_limit='1500MB'")
            db.execute("set timezone='UTC'")
            db.execute('create table sessions(day date primary key)')
            db.executemany('insert into sessions values (?)',[(d,) for d in sorted(days)])
            for m,path in extract(rows,records,todo,base):
                meta = records[m]['meta']
                dest = out/m
                result[m] = monthly(db,path,meta,expected[m],out,market)
                if result[m]!=records[m]['summary']:
                    raise ValueError('Screening differs from saved results '+m)
                if m in retain_text:
                    copyfile(path,inputs/(m+'.txt'))
                data = dict(meta=meta,key=keys[m],summary=result[m],
                            hashes=[digest(dest/(t+'.parquet')) for t in ('raw','ledger')])
                scratch = dest/'receipt.tmp'
                scratch.write_text(json.dumps(data,sort_keys=True))
                scratch.replace(dest/'receipt.json')
                if m.endswith('12') or len(result)==len(MONTHS):
                    print(m,len(result),'of',len(MONTHS),'monthly partitions complete',flush=True)
    if set(result)!=MONTHS:
        raise ValueError('Incomplete monthly results')
    return result
