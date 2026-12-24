"""Forward diagnostics and chronological isolation. OpenAI Codex assisted."""
import json
from pathlib import Path
import csv
from datetime import date
import duckdb
from .stage import ROOT, digest
from .market_audit import sessions_file
from .market_forward import temporal_guard, run_forward
from .splits import split_for, boundary_rehearsal


def check_transform(asof, inputs, periods):
    if not inputs or split_for(asof,periods)=='test':
        raise PermissionError('Unobserved or sealed transform')
    for day,role,last_day in inputs:
        if role!='fit' or day>asof or last_day>asof or last_day<day or split_for(day,periods)!='development' or split_for(last_day,periods)!='development':
            raise PermissionError('Transform includes unavailable rows')


def chronology(history,periods):
    boundary_rehearsal(periods)
    days=sorted(set(history))
    if len(days)!=len(history):
        raise ValueError('Repeated session')
    if any(split_for(d,periods)=='test' for d in days):
        raise PermissionError('Evaluation read')
    windows=0
    withheld=0
    for x,y in zip(days,days[1:]):
        if split_for(x,periods)!=split_for(y,periods):
            withheld+=1
            continue
        temporal_guard(x,y,None,periods)
        windows+=1
    if max(x for x in days if split_for(x,periods)=='development')>=min(x for x in days if split_for(x,periods)=='validation'):
        raise ValueError('Nonchronological sessions')
    contaminated=[(date(2019,12,31),date(2020,1,2),None),
                  (date(2022,12,30),date(2023,1,3),None),
                  (date(2021,1,4),date(2021,1,4),date(2020,2,3)),
                  (date(2019,1,3),date(2019,1,3),date(2019,1,4))]
    for case in contaminated:
        try:
            temporal_guard(*case,periods)
        except PermissionError:
            continue
        raise ValueError('Boundary failure')
    return windows,withheld


def audit_forward(rebuild=False):
    base=ROOT/'runs/forward'
    partitions=base/'partitions'
    scope=json.loads((ROOT/'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT/'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Unauthorised phase')
    params=json.loads((ROOT/'config/acceptance.json').read_text())
    periods=scope['periods']
    with sessions_file().open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['day']<'2023']
    dates=[date.fromisoformat(r['day']) for r in rows if r['status']!='off_calendar']
    windows,withheld=chronology(dates,periods)
    if rebuild or not (base/'complete.json').exists():
        run_forward()
    from .market_forward import forward_inputs
    completion=json.loads((base/'complete.json').read_text())
    evidence=completion.pop('outputs')
    if completion != forward_inputs():
        raise ValueError('Source drift. Rebuild notebook 03')
    months=[f'{y}{m:02d}' for y in range(2010,2023) for m in range(1,13)]
    files={t:[] for t in ('fit','score','roles','populations','forwards')}
    sensitivity=[]
    role_counts=[0,0,0,0]
    shocks=0
    for m in months:
        part=partitions/m
        if part.is_symlink() or partitions.is_symlink():
            raise PermissionError('External partition')
        row=json.loads((part/'evidence.json').read_text())
        if row['month']!=m or digest(part/'evidence.json')!=evidence[m]:
            raise ValueError('Month drift')
        for t in files:
            f=part/(t+'.parquet')
            if f.is_symlink() or digest(f)!=row['files'][f.name]:
                raise ValueError('Receipt changed')
            files[t].append(str(f))
        role_counts=[x+y for x,y in zip(role_counts,row['counts'])]
        shocks+=row['perturbed']
        sensitivity.extend(row['sensitivity'])
    db=duckdb.connect()
    db.execute('set threads=2')
    db.execute("set memory_limit='1800MB'")
    db.execute('set temp_directory=?',[str(base/'spill')])
    for name,paths in files.items():
        db.read_parquet(paths).create_view(name)
    def rows_of(q):
        return [list(x) for x in db.execute(q).fetchall()]
    def one(q):
        return rows_of(q)[0]
    db.execute("create table calendar(d date primary key,period varchar,source_status varchar,total bigint)")
    db.executemany("insert into calendar values (?,?,?,?)",[(r['day'],r['period'],r['status'],int(r['pairs'])*2) for r in rows])
    db.execute("""create table daily as with grouped as (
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
          from calendar left join grouped using(d)""",[params['calibration']['min_score_quotes'],params['calibration']['min_score_expiries']])
    counts=one("""select sum(raw_sides),sum(dropped),sum(fit_before),sum(retained_fit),sum(score_total),sum(score_ok),
      sum(unavailable),sum(bounds),sum(fit_ready::integer),count(*) filter(where reason='covered') from daily""")
    raw,out,before,fit,score,ok,unavailable,outside,fit_days,both=counts
    if raw!=2*role_counts[0] or raw!=27094788 or before+score!=16503010 or raw-out!=fit+ok+unavailable+outside or shocks!=2*(role_counts[0]-role_counts[1]):
        raise ValueError('Full census drift')
    cal=params['calibration']
    if one("""select count(*) from daily where raw_sides<>total or
        fit_ready<>(retained_fit>=? and fit_terms>=?) or score_ok>score_total or
        (source_status<>'observed' and retained_fit+score_total>0)""".replace('>=?', '>='+str(cal['min_fit_quotes']),1).replace('>=?', '>='+str(cal['min_fit_expiries']),1))[0]:
        raise ValueError('Day spine imbalance')
    if one('select count(*) from fit')[0]!=fit or one('select count(*) from score')[0]!=score:
        raise ValueError('Separate readers disagree')
    if one("select count(*) from forwards where fwd is not null and (used not between 3 and 5 or not isfinite(carry) or fwd<=0 or len(chosen)<>used)")[0]:
        raise ValueError('Unexpected carry')
    db.execute("""create table repeated as select contract_key,count(distinct d) as sessions,
        count(distinct year(d)) as years,min(d) as first_seen,max(d) as last_seen,
        count(distinct role) as role_count from roles group by contract_key""")
    repeats=one("""select count(*),count(*) filter(where sessions>1),count(*) filter(where years>1),
            count(*) filter(where first_seen<date '2020-01-01' and last_seen>=date '2020-01-01'),
            count(*) filter(where role_count>1) from repeated""")
    if one('select count(*) from roles where reporting_label is null or d>=date \'2023-01-01\'')[0]:
        raise ValueError('Role drift')
    carry=one("""select count(*),count(fwd),count(*) filter(where unusual),count(*) filter(where used=3 and fwd is not null),
        count(*) filter(where used=4 and fwd is not null),count(*) filter(where used=5 and fwd is not null),
        median(span) filter(where fwd is not null),quantile_cont(span,.95) filter(where fwd is not null),
        max(span) filter(where fwd is not null) from forwards""")
    if sum(carry[3:6])!=carry[1]:
        raise ValueError('Usage mismatch')
    counts_by=rows_of("""select period,reason,count(*),sum(retained_fit),sum(score_total),sum(score_ok)
                             from daily group by all order by 1,2""")
    ledger=rows_of("""select side,sum(raw),sum(screened_out),sum(fit_before),sum(fit),sum(all_score),
                      sum(compatible_score),sum(unavailable),sum(outside_bounds),sum(boundary_count)
                      from populations group by all order by 1""")
    tags=rows_of("select reporting_label,role,count(*) from roles group by all order by all")
    reasons=rows_of("select verdict,count(*) from score group by all order by all")
    # IS DISTINCT FROM counts both missing support and a numeric change.
    # Rebuild the lost-key column from the two forward tables independently.
    for row in sensitivity:
        m,case=row[:2]
        if m not in months[-6:] or case not in ('am','pm','single','strict','regular'):
            raise ValueError('Unauthorised sensitivity')
        folder=partitions/m
        note=json.loads((folder/'evidence.json').read_text())
        path=folder/(case+'.parquet')
        if path.is_symlink() or digest(path)!=note['files'][path.name]:
            raise ValueError('Variant drift')
        original=folder/'forwards.parquet'
        direct=db.execute("""select count(*),count(h.fwd),
           count(*) filter(where h.fwd is null),
           count(*) filter(where h.fwd is not null and abs(h.fwd-g.fwd)>1e-10),
           count(*) filter(where h.fwd is distinct from g.fwd),
           avg(abs(h.fwd-g.fwd)),max(abs(h.fwd-g.fwd))
           from read_parquet(?) g left join read_parquet(?) h using(d,expiry)
           where g.fwd is not null""",[str(original),str(path)]).fetchone()
        if list(direct[:2])!=row[6:8] or direct[3]!=row[9] or direct[4]!=row[8] or direct[0]!=direct[1]+direct[2]:
            raise ValueError('Common-key support drift')
        row[8]=direct[2]
    if len({(r[0],r[1]) for r in sensitivity})!=30 or len(sensitivity)!=30:
        raise ValueError('Sensitivity grid incomplete')
    for table in ('daily','repeated'):
        db.execute("copy (from "+table+" order by 1) to ? (format parquet, compression zstd)",[str(base/(table+'.parquet'))])
    db.execute("copy (from daily order by d) to ? (header, delimiter ',')",[str(base/'daily.csv')])
    db.execute("copy (from populations order by d,expiry,side) to ? (header, delimiter ',')",[str(base/'day_expiry_side.csv')])
    db.close()
    with (base/'settlement.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['month','case','retained','fit','all_score','compatible_score','supported_base',
                         'supported_both','removed','changed_forward','mean_abs_difference','max_abs_difference'])
        writer.writerows(sensitivity)
    report=dict(months=len(months),role_counts=role_counts,shocks=shocks,counts=counts,
              repeats=repeats,carry=carry,by_period=counts_by,side=ledger,roles=tags,
              score_reasons=reasons,inside_labels=windows,purged=withheld,
              model_result=False,market_test_open=False)
    with (base/'checks.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(['task','control','evidence'])
        for name,keys in [('D09',['role_counts','roles']),('D10',['shocks','carry']),
                          ('D11',['repeats','inside_labels','purged']),('D12',['counts','by_period','side','score_reasons'])]:
            for k in keys:
                w.writerow([name,k,json.dumps(report[k])])
    (base/'summary.json').write_text(json.dumps(report,indent=2))
    return report
