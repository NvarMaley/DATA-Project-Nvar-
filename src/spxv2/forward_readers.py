"""Validating fit and score artefacts at the reader boundary. OpenAI Codex assisted."""
from datetime import date
from .stage import ROOT,digest
from .splits import split_for
from .forward_checks import check_transform
import json
import duckdb


def read_population(month,role):
    scope=json.loads((ROOT/'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Preparation adapter only')
    if type(month)!=str or len(month)!=6 or not month.isascii() or not month.isdigit() or not '201001'<=month<='202212' or not 1<=int(month[4:])<=12 or role not in ('fit','score'):
        raise PermissionError('Invalid reader route')
    folder=ROOT/'runs/forward/partitions'/month
    path=folder/(role+'.parquet')
    audit=folder/'evidence.json'
    if any(f.is_symlink() for f in [audit,path,folder,folder.parent,folder.parent.parent]):
        raise PermissionError('Linked evidence')
    complete=json.loads((folder.parent.parent/'complete.json').read_text())
    if digest(audit)!=complete['outputs'][month] or digest(path)!=json.loads(audit.read_text())['files'][path.name]:
        raise ValueError('Unverified side table')
    return path


def fit_reader(month):
    return read_population(month,'fit')


def score_reader(month):
    return read_population(month,'score')


def cross_check():
    base=ROOT/'runs/forward'
    periods=json.loads((ROOT/'config/scope.json').read_text())['periods']
    floor=json.loads((ROOT/'config/acceptance.json').read_text())['calibration']['spread_floor_index_points']
    db=duckdb.connect()
    db.execute("set threads=1")
    db.execute("set memory_limit='1300MB'")
    db.execute("set temp_directory=?",[str(base/'spill_checks')])
    db.execute('create table calendar_totals as select d,retained_fit,score_total,score_ok from read_parquet(?)',
               [str(base/'daily.parquet')])
    counter=0
    observations=0
    for y in range(2010,2023):
        for m in range(1,13):
            month=f'{y}{m:02d}'
            for role,reader in [('fit',fit_reader),('score',score_reader)]:
                path=reader(month)
                db.read_parquet(str(path)).create_view('restricted',replace=True)
                if db.execute("""select count(*) from restricted where role is distinct from ? or d is null or
                        strftime(d,'%Y%m')<>? or first_reason is distinct from 'eligible' or side not in ('C','P')""",
                        [role,month]).fetchone()[0]:
                    raise ValueError('Wrong role export')
                if role=='fit':
                    if db.execute("""with weights as (select *,1/greatest(ask-bid,?)^2 as ref from restricted)
                        select count(*) from (select d,abs(sum(weight)-1) as error,
                        max(abs(weight/ref - 1.0/denom)) as deviation,count(*) filter(where
                        not compatible or weight is null or weight<=0) as invalid
                        from (select *,sum(ref) over(partition by d) as denom from weights)
                        group by d having error>1e-10 or deviation>1e-10 or invalid>0)""",[floor]).fetchone()[0]:
                        raise ValueError('Unnormalised side')
                    day_rows=db.execute("select distinct d from restricted order by d").fetchall()
                    for day, in day_rows:
                        if split_for(day,periods)=='development':
                            check_transform(day,[(day,'fit',day)],periods)
                    counter+=len(day_rows)
                elif set(db.sql("from restricted limit 0").columns)&{'w','weight'}:
                    raise ValueError('Scoring weights')
            if db.execute('''select count(*) from (select d,line,side from restricted
                 group by all having count(*)>1)''').fetchone()[0]:
                raise ValueError('Repeated side identifier')
            # Prices from the holdout side are not available to the calibration adapter.
            db.execute("create or replace temp table train03 as select d,line,side from read_parquet(?)",[str(fit_reader(month))])
            if db.execute("select count(*) from train03 join restricted using(d,line,side)").fetchone()[0]:
                raise ValueError('Physical overlap')
            count=db.execute("""with a as (select d,count(*) as n_fit from train03 group by 1),
                       b as (select d,count(*) as n_score,count(*) filter(where compatible) n_ok from restricted group by 1)
                  select count(*) from calendar_totals left join a using(d) left join b using(d)
                  where strftime(d,'%Y%m')=? and (coalesce(n_fit,0)<>retained_fit or
                      coalesce(n_score,0)<>score_total or coalesce(n_ok,0)<>score_ok)""",[month]).fetchone()[0]
            if count:
                raise ValueError('Reader balance')
            observations+=db.execute("select count(*) from restricted").fetchone()[0]
    db.execute('''create table dates11 as select d,period,source_status,lead(d) over(order by d) as next_d,
                lead(source_status) over(order by d) as next_status,lead(period) over(order by d) as next_period
                from read_parquet(?) where source_status<>'off_calendar' ''',[str(base/'daily.parquet')])
    pair_windows=db.execute('''select count(*) filter(where period=next_period and source_status='observed' and next_status='observed'),
        count(*) filter(where period=next_period and (source_status<>'observed' or next_status<>'observed')),
        count(*) filter(where period<>next_period),count(*) filter(where next_d is null)
        from dates11''').fetchone()
    if sum(pair_windows)!=3272:
        raise ValueError('Window drift')
    check_transform(date(2020,1,2),[(date(2019,12,31),'fit',date(2019,12,31))],periods)
    for invalid in [fit_reader,score_reader]:
        for m in ('202301','202212/../202301','201013','20231','2023-01'):
            try:
                invalid(m)
            except PermissionError:
                continue
            raise ValueError('Negative route failed')
    db.close()
    return dict(windows=list(pair_windows),months=156,fit_dates=counter,all_score=observations,physical_overlap=0)
