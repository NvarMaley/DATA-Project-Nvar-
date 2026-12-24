"""Restricted monthly SPX cleaning. OpenAI Codex assisted."""
from pathlib import Path
from datetime import date
from collections import Counter
import csv
import json
import math
from zipfile import ZipFile
import os
import duckdb
from .stage import ROOT, digest
from .quote_source import extract, allow
from .carry_curve import curve_at

FIELDS = ('QUOTE_UNIXTIME QUOTE_READTIME QUOTE_DATE QUOTE_TIME_HOURS UNDERLYING_LAST '
          'EXPIRE_DATE EXPIRE_UNIX DTE C_DELTA C_GAMMA C_VEGA C_THETA C_RHO C_IV '
          'C_VOLUME C_LAST C_SIZE C_BID C_ASK STRIKE P_BID P_ASK P_SIZE P_LAST '
          'P_DELTA P_GAMMA P_VEGA P_THETA P_RHO P_IV P_VOLUME STRIKE_DISTANCE STRIKE_DISTANCE_PCT').split()
FLAGS = ['invalid_contract','invalid_time','invalid_spot','missing_quote','invalid_market',
         'off_calendar','ambiguous_pair','zero_bid','maturity','moneyness','spread']


def curves(days):
    root = Path(os.environ.get('SPX_ARCHIVES', Path.home() / 'Desktop/DATA'))
    src = root / json.loads((ROOT/'config/scope.json').read_text())['sources'][3]
    with ZipFile(src) as pack:
        names = [x for x in pack.namelist() if x.endswith('/gsw_nominal_yield_curve.csv')]
        if len(names) != 1:
            raise ValueError('Nonunique GSW source')
        lines = pack.read(names[0]).decode('utf-8-sig').splitlines()
    rows = csv.DictReader(lines[next(i for i,s in enumerate(lines) if s.startswith('Date,')):])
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


def run_quotes(folder, receipt, rebuild=False):
    base = ROOT / 'runs/quotes'
    inputs = base / 'input'
    base.mkdir(parents=True,exist_ok=True,mode=0o700)
    scope = json.loads((ROOT/'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Reserved access')
    if base.is_symlink() or inputs.is_symlink() or (base/'monthly').is_symlink():
        raise PermissionError('Rejected staging link')
    if rebuild or not (inputs/'inputs.json').exists():
        extract(folder,receipt,inputs)
    records = json.loads((inputs/'inputs.json').read_text())
    from .calendar import unique_mapping
    from hashlib import sha256
    payload = (folder / ('catalogue-' + receipt + '.json')).read_bytes()
    if sha256(payload).hexdigest() != receipt:
        raise ValueError('Catalogue changed')
    catalogue = json.loads(payload, object_pairs_hook=unique_mapping)
    for m, meta in records.items():
        parent = catalogue[meta['archive']]
        if m not in parent['months'] or parent['source']!=meta['source'] or meta['member']!='spx_eod_'+m+'.txt':
            raise ValueError('Lineage conflict')
    market = json.loads((ROOT/'config/acceptance.json').read_text())['market']
    if (market['maturity_days'],market['strike_to_spot'],market['max_relative_spread']) != ([7,365],[0.7,1.3],0.3):
        raise ValueError('Review revised proposal')
    ledger = current_sessions(folder, receipt).parent
    sessions = list(csv.DictReader((ledger/'sessions.csv').open()))
    expected = Counter()
    days = set()
    for r in sessions:
        if r['day'] < '2023-01-01':
            expected[r['day'][:7].replace('-','')] += int(r['pairs'])
            if r['status']=='observed':
                days.add(r['day'])
    if set(records)!=set(expected) or len(records)!=156 or sum(expected.values())!=13547394:
        raise ValueError('Month census drift')
    out = base / 'monthly'
    out.mkdir(exist_ok=True)
    db = duckdb.connect()
    db.execute("set threads=1")
    db.execute("set memory_limit='1500MB'")
    db.execute("set timezone='UTC'")
    db.execute("create table sessions(day date primary key)")
    db.executemany('insert into sessions values (?)',[(d,) for d in sorted(days)])
    result = {}
    for m,meta in sorted(records.items()):
        dest = out / m
        if not m.isdigit() or len(m)!=6 or m[:4]>='2023':
            raise PermissionError('Reserved cache')
        if dest.is_symlink() or (inputs/(m+'.txt')).is_symlink() or digest(inputs/(m+'.txt')) != meta['sha256']:
            raise ValueError('Staging drift')
        marker = dest / 'receipt.json'
        key = [digest(Path(__file__)),digest(Path(__file__).with_name('quote_source.py')),
               digest(ledger/'sessions.csv'),receipt,digest(inputs/'inputs.json'),meta['sha256'],duckdb.__version__]
        if marker.is_symlink() or any((dest/(t+'.parquet')).is_symlink() for t in ('raw','ledger')):
            raise PermissionError('Cache link')
        if marker.exists() and not rebuild and json.loads(marker.read_text())["key"]==key:
            state = json.loads(marker.read_text())
            if state['key']!=key or [digest(dest/(t+'.parquet')) for t in ('raw','ledger')]!=state['hashes']:
                raise ValueError('Cache drift. Rebuild explicitly')
            result[m] = state['summary']
        else:
            result[m] = monthly(db, inputs/(m+'.txt'), meta, expected[m], out, market)
            data = dict(meta=meta,key=key,summary=result[m],hashes=[digest(dest/(t+'.parquet')) for t in ('raw','ledger')])
            scratch=marker.with_suffix('.tmp')
            scratch.write_text(json.dumps(data,sort_keys=True))
            scratch.replace(marker)
            print(m, sum(result[m]['first'].values()),flush=True)
    db.close()
    return result


def current_sessions(folder, receipt):
    from hashlib import sha256
    key = sha256((folder.name + receipt + digest(Path(__file__).with_name('census.py'))
                  + digest(ROOT / 'config/scope.json') + digest(ROOT / 'config/comparisons.json')).encode()).hexdigest()
    return ROOT / 'runs' / key / 'preparation' / '01_calendar' / 'sessions.csv'
