"""Reconciled restricted population and retrospective discount evidence. OpenAI Codex assisted."""
from collections import Counter
from pathlib import Path
from datetime import date
import math
import csv
import os
import json
from .market_clean import ROOT, digest, FLAGS, curves, curve_at, run_quotes, duckdb
from .calendar import calendar_audit, contract
from .catalogue import verify_catalogue
from .session_counts import run_ledger


def audit_quotes(rebuild=False):
    inventory = calendar_audit()
    contract(inventory)
    folder = ROOT/'runs/inventory/01_calendar'/inventory['evidence_sha256']
    receipt = verify_catalogue(folder)['receipt']
    run_ledger(folder, receipt)
    records = run_quotes(folder,receipt,rebuild)
    base = ROOT/'runs/quotes'
    db = duckdb.connect()
    db.execute("set threads=2")
    db.execute("set memory_limit='1300MB'")
    from .market_clean import current_sessions
    sessions = current_sessions(folder, receipt)
    with sessions.open() as source:
        schedule = [r['day'] for r in csv.DictReader(source)
                    if r['day']<'2023' and r['status']!='off_calendar']
    sessions = sorted(schedule)
    params,n,error,source_hash=curves(sessions)
    db.execute('create table parameters(d date primary key, obs date, b0 double, b1 double, b2 double, b3 double, t1 double,t2 double)')
    db.executemany('insert into parameters values (?,?,?,?,?,?,?,?)',params)
    db.execute("""create table history as
      select *, (select count(*) from parameters t where t.d>p.obs and t.d<p.d) as skipped,
        (select arg_max(close,quote_date) from read_parquet('data/market/vix_cboe.parquet')
         where quote_date<p.d and quote_date<date '2023-01-01' and isfinite(close)) as lag_vix
        from parameters p""".replace('data/market/vix_cboe.parquet', str(ROOT/'data/market/vix_cboe.parquet').replace("'","''")))
    db.execute("""create table dates as select *, cast(null as timestamp) as release_time,
        true as retrospective, skipped>=5 as stale,
        case when lag_vix is null then 'unknown' when lag_vix<20 then 'below20'
             when lag_vix<30 then '20to30' else '30plus' end as regime from history""")
    db.execute("copy dates to ? (format parquet, compression zstd)",[str(base/'curve_inputs.parquet')])
    first,overlap,alone = Counter(),Counter(),Counter()
    for item in records.values():
        first.update(item['first'])
        overlap.update(item['overlap'])
        alone.update(item['alone'])
    raw=sum(first.values())
    if raw != 2*13547394:
        raise ValueError('Different side total')
    water = []
    remaining = raw
    for flag in FLAGS:
        lost = first[flag]
        water.append([flag,lost,round(lost/max(1,remaining),7),round(lost/raw,7),
                      overlap[flag],first['eligible']+alone[flag]])
        remaining -= lost
    if remaining!=first['eligible']:
        raise ValueError('Waterfall mismatch')

    totals = Counter()
    daily = Counter()
    discounts = []

    with (base/'breakdown.csv').open('w',newline='') as handle:
        w = csv.writer(handle)
        w.writerow(['month','session','expiry','ks_bin','side','prior_vix','first_reason','rows'])
        for month, state in sorted(records.items()):
            path = base / 'monthly' / month / 'ledger.parquet'
            if path.is_symlink() or path.parent.is_symlink() or month >= '202301':
                raise PermissionError('Unexpected ledger')
            db.execute("create or replace temp view q as select * from read_parquet('" +
                       str(path).replace("'","''") + "')")
            groups = db.execute("""select q.d, expiry,
                case when ks is null then 'unknown' when ks<0.7 then 'low' when ks<0.9 then '70-90'
                     when ks<0.97 then '90-97' when ks<1.03 then '97-103' when ks<1.1 then '103-110'
                     when ks<=1.3 then '110-130' else 'high' end,
                side,coalesce(regime,'unscheduled'),first_reason,count(*)
                from q left join dates using(d) group by all order by all""").fetchall()
            if sum(g[-1] for g in groups)!=sum(state['first'].values()):
                raise ValueError('Group loss')
            for row in groups:
                w.writerow((month,*row))
                daily[row[0].isoformat()] += row[-1]
            stats=db.execute("""select count(*) filter(where first_reason='eligible'),
                 count(*) filter(where first_reason='eligible' and days>=14),
                 count(*) filter(where first_reason='eligible' and days<=180),
                 count(*) filter(where first_reason='eligible' and 10*k between 8*spot and 12*spot),
                 count(*) filter(where first_reason='eligible' and 10*(ask-bid)<=ask+bid),
                 count(*) filter(where ask=bid and bid>0),count(*) filter(where ask<bid),
                 count(*) filter(where volume=0),count(*) filter(where mid is null),
                 count(*) filter(where first_reason='eligible' and stale),
                 count(*) filter(where first_reason='eligible' and not stale),
                 count(*) filter(where first_reason='eligible' and (mid is null or ks is null or rel is null)),
                 count(*) filter(where first_reason='eligible' and days<365)
                 from q left join dates using(d)""").fetchone()
            totals.update(dict(zip(['primary','min14','max180','band80_120','spread20','locked','crossed',
                                    'zero_volume','no_mid','stale','fresh','invalid_retained','short_end'],stats)))
            for day,expiry,days,obs,nrows in db.execute("""select d,expiry,days,obs,count(*)
                from q left join dates using(d) where first_reason='eligible' group by all order by all""").fetchall():
                if obs is None or not obs<day:
                    raise ValueError('Missing retrospective rate')
                discounts.append((day,expiry,days,obs,nrows))
    with sessions_file().open() as stream:
        target={r['day']:2*int(r['pairs']) for r in csv.DictReader(stream) if r['day']<'2023' and int(r['pairs'])}
    if dict(daily)!=target or totals['primary']!=remaining or totals['invalid_retained'] or totals['stale']+totals['fresh']!=remaining:
        raise ValueError('Side or calendar imbalance')
    lookup = {r[0]:r[2:] for r in params}
    with (base/'discounts.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['session','expiry','days','observation','sides','rate_decimal','discount','below_one_year'])
        for day,expiry,days,obs,nrows in discounts:
            rate,discount=curve_at(lookup[day.isoformat()],days/365)
            if not math.isfinite(discount) or discount<=0 or abs(-math.log(discount)/(days/365)-rate)>1e-12:
                raise ValueError('Discount round trip')
            writer.writerow([day,expiry,days,obs,nrows,rate,discount,days<365])
    if sum(r[-1] for r in discounts)!=remaining:
        raise ValueError('Missing carry keys')
    db.close()
    result=dict(raw=raw,retained=remaining,waterfall=water,screens=dict(totals),curve_rows=n,
                max_error=error,curve_hash=source_hash,curve_keys=len(discounts),
                volume_issue=sum(r['volume'] for r in records.values()),
                dte_issue=sum(r['dte'] for r in records.values()))
    (base/'summary.json').write_text(json.dumps(result,indent=2))
    return result


def sessions_file():
    from .market_clean import current_sessions
    snapshot = calendar_audit()
    contract(snapshot)
    folder = ROOT/'runs/inventory/01_calendar'/snapshot['evidence_sha256']
    return current_sessions(folder,verify_catalogue(folder)['receipt'])


def audit_examples():
    """Recompute both sides from raw string fields on a deterministic monthly sample."""
    from decimal import Decimal
    from datetime import date
    db = duckdb.connect()
    db.execute("set threads=1")
    counts = Counter()
    for year in range(2010,2023):
        for index in range(1,13):
            month = f'{year}{index:02d}'
            folder = ROOT / 'runs/quotes/monthly' / month
            if folder.is_symlink():
                raise PermissionError('Foreign ledger')
            sql = """with sample as (select * from read_parquet(?) where line%997=2)
                select quote_date,expire_date,strike,underlying_last,
                       case when side='C' then c_bid else p_bid end,
                       case when side='C' then c_ask else p_ask end,
                       mid,rel,ks,days,maturity_years,first_reason,side
                from read_parquet(?) join sample using(line)"""
            rows=db.execute(sql,[str(folder/'raw.parquet'),str(folder/'ledger.parquet')]).fetchall()
            for day,expiry,k,spot,b,a,mid,rel,ks,days,years,reason,side in rows:
                counts['sample']+=1
                if days is not None:
                    delta=(date.fromisoformat(expiry.strip())-date.fromisoformat(day.strip())).days
                    if days!=delta or years!=delta/365:
                        raise ValueError('Day count')
                if ks is not None:
                    if not math.isclose(float(Decimal(k.strip())/Decimal(spot.strip())),ks,abs_tol=1e-13,rel_tol=0):
                        raise ValueError('Strike ratio')
                if mid is None:
                    counts['undefined']+=1
                    if rel is not None or reason=='eligible':
                        raise ValueError('Unsupported midpoint')
                    continue
                ask,bid = Decimal(a.strip()),Decimal(b.strip())
                reference = (ask+bid)/2
                if not math.isclose(float(reference),mid,abs_tol=1e-12,rel_tol=0) or not math.isclose(
                        float((ask-bid)/reference),rel,abs_tol=1e-13,rel_tol=0):
                    raise ValueError('Market arithmetic disagreement')
                counts[side]+=1
    db.close()
    if counts['C']+counts['P']+counts['undefined']!=counts['sample']:
        raise ValueError('Diagnostic sample leak')
    return dict(counts)


def rebuild_one(month='201001'):
    """Rebuild a single partition in an empty scratch area and compare both bags."""
    from .market_clean import monthly
    from .census import allow
    from tempfile import TemporaryDirectory
    base=ROOT/'runs/quotes'
    allow([month],base/'replay.jsonl')
    if json.loads((ROOT/'config/scope.json').read_text())['market_test_open'] is not False or json.loads(
            (ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Restricted kernel')
    db=duckdb.connect()
    db.execute("set threads=1")
    db.execute("set timezone='UTC'")
    db.execute("set memory_limit='1300MB'")
    with sessions_file().open() as stream:
        selected = [r for r in csv.DictReader(stream) if r['day'].replace('-','')[:6]==month]
    db.execute("create table sessions(day date primary key)")
    db.executemany("insert into sessions values (?)",[(r['day'],) for r in selected if r['status']=='observed'])
    original = base/'monthly'/month
    saved=json.loads((original/'receipt.json').read_text())
    settings=json.loads((ROOT/'config/acceptance.json').read_text())['market']
    with TemporaryDirectory(dir=base) as tmp:
        output=Path(tmp)
        summary=monthly(db,base/'input'/(month+'.txt'),saved['meta'],
                        sum(int(r['pairs']) for r in selected),output,settings)
        if summary!=saved['summary']:
            raise ValueError('Attrition drift')
        for name in ['raw.parquet','ledger.parquet']:
            old,new = original/name,output/month/name
            if db.execute('describe select * from read_parquet(?)',[str(old)]).fetchall()!=db.execute(
                    'describe select * from read_parquet(?)',[str(new)]).fetchall():
                raise ValueError('Schema mismatch')
            for a,b in [(old,new),(new,old)]:
                if db.execute('select count(*) from (select * from read_parquet(?) except all select * from read_parquet(?))',
                              [str(a),str(b)]).fetchone()[0]:
                    raise ValueError('Different partition')
    db.close()
    return sum(summary['first'].values())


def carry_diagnostics():
    """Discount sensitivity to a flat one-year rate with the same observation date."""
    db=duckdb.connect()
    base = ROOT/'runs/quotes'
    count=0
    worst=0.0
    rows=db.execute('select d,obs,b0,b1,b2,b3,t1,t2 from read_parquet(?)',
                    [str(base/'curve_inputs.parquet')]).fetchall()
    rates={r[0].isoformat():curve_at(r[2:],1)[0] for r in rows}
    with (base/'discounts.csv').open() as file:
        for row in csv.DictReader(file):
            if int(row['days']) < 365:
                alt=math.exp(-rates[row['session']]*int(row['days'])/365)
                worst=max(worst,abs(alt-float(row['discount'])))
                count+=1
    db.close()
    return count,worst
