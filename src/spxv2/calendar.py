"""Audit dates and archive metadata only. OpenAI Codex drafted this ingestion contract.

The transport layer reads the packaged quality index. It never opens an option chain.
The only projected columns are archive ID and date. Opaque ZIP hashing processes bytes
without decompressing quote payloads. Pre-supplied daily diagnostics are not features.
"""
from collections import Counter
from datetime import date
import json
import os
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import re

from .splits import split_for
from .stage import ROOT, digest


def unique_mapping(items):
    mapping={}
    for key,value in items:
        if key in mapping:
            raise ValueError('Repeated manifest key')
        mapping[key]=value
    return mapping


def safe_read(pack, info, seen):
    """Metadata allowlist. The file stream cannot be used to open inner option archives."""
    if Path(info.filename).name not in ('integrity.json','daily_quote_quality.csv'):
        raise ValueError('Not an authorised index member')
    seen.append(Path(info.filename).name)
    return pack.open(info)


def confirm_file(month, filename, local_map):
    if local_map.get(month)!=filename:
        raise ValueError('Cross-pack or incorrect month ownership')


def partition_index(archives, scope):
    """Validate 168 date partitions from the two private archive manifests."""
    files,months,observations,events = {},{},[],[]
    for name in scope['sources'][:2]:
        path = archives / name
        if not path.is_file():
            raise FileNotFoundError('Missing SPX archive. See docs/SOURCES.md.')
        initial = (path.stat().st_size, path.stat().st_mtime_ns)
        checksum = digest(path)
        with ZipFile(path) as pack:
            members = pack.infolist()
            def unique(suffix):
                matches = [i for i in members if Path(i.filename).name == suffix]
                if len(matches) != 1:
                    raise ValueError('Missing or duplicate archive component: '+suffix)
                return matches[0]
            local_map, seen = {}, []
            with safe_read(pack, unique('integrity.json'), seen) as stream:
                manifest=json.loads(stream.read(),object_pairs_hook=unique_mapping)['files']
            for entry in manifest.values():
                base = Path(entry['file']).name
                member = unique(base)
                if base in files or member.file_size != entry['bytes']:
                    raise ValueError('Archive ID collision or length disagreement')
                if not re.fullmatch('[a-fA-F0-9]{64}',entry['sha256']):
                    raise ValueError('Invalid declared fingerprint')
                files[base] = dict(parent=checksum,archive=base,size=member.file_size,
                                   crc32=f'{member.CRC:08x}',declared_sha256=entry['sha256'])
                if not entry['months']:
                    raise ValueError('Empty declared month list')
                for m in entry['months']:
                    if m in months or len(m)!=6 or not m.isdecimal():
                        raise ValueError('Invalid or repeated month')
                    months[m] = local_map[m] = base
            if sum(x.filename.endswith('.7z') for x in members)!=len(manifest):
                raise ValueError('Unlisted archive')
            # Limit the only tabular reader to the first two fields of the calendar sidecar.
            with safe_read(pack,unique('daily_quote_quality.csv'),seen) as stream:
                if stream.readline().split(b',',2)[:2]!=[b'archive',b'date']:
                    raise ValueError('Unknown date inventory schema')
                for line in stream:
                    file_id,raw_day,_=line.split(b',',2)
                    day=date.fromisoformat(raw_day.decode('ascii'))
                    base = Path(file_id.decode('utf8')).name
                    confirm_file(day.strftime('%Y%m'),base,local_map)
                    observations.append(day)
            events.append(dict(source=name,sha256=checksum,permitted_columns=['archive','date'],
                               opened_quote_members=sum(k.endswith('.7z') for k in seen),members=seen,content='provider date metadata only'))
        if initial!=(path.stat().st_size,path.stat().st_mtime_ns):
            raise ValueError('Input changed during reconciliation')
    expected={f'{year}{m:02d}' for year in range(2010,2024) for m in range(1,13)}
    if len(files)!=22 or set(months)!=expected:
        raise ValueError('Archive/month population mismatch')
    return files,months,observations,events


def reconcile(calendar_days, delivered, periods):
    """Include every expected session, every unexpected day, gaps and multiplicity."""
    count=Counter(delivered)
    scheduled=set(calendar_days)
    if len(scheduled)!=len(calendar_days) or not scheduled:
        raise ValueError('Invalid calendar population')
    if not count:
        raise ValueError('Empty provider inventory')
    dates=sorted(scheduled.union(count))
    ledger=[]
    for day in dates:
        role=split_for(day,periods)
        if day not in scheduled:
            status='off_calendar'
        elif day not in count:
            status='missing'
        else:
            status='observed'
        ledger.append(dict(day=day.isoformat(),year=day.year,month=day.strftime('%Y%m'),
                           period=role,status=status,multiplicity=count[day]))
    if len(scheduled)!=sum(r['status']!='off_calendar' for r in ledger):
        raise ValueError('Calendar discrepancy')
    if len(delivered)!=sum(r['multiplicity'] for r in ledger):
        raise ValueError('Inventory discrepancy')
    return ledger


def compact(ledger,key,labels):
    """Keep zero-count buckets and segregate off-calendar days from coverage."""
    result={label:Counter() for label in labels}
    for row in ledger:
        result[row[key]][row['status']]+=1
        result[row[key]]['repeats']+=row['multiplicity']-int(row['multiplicity']>0)
    return {str(k):dict(scheduled=c['observed']+c['missing'],observed=c['observed'],
                        missing=c['missing'],off_calendar=c['off_calendar'],repeats=c['repeats'])
            for k,c in result.items()}


def calendar_audit():
    scope=json.loads((ROOT/'config/scope.json').read_text())
    if scope['market_test_open']:
        raise RuntimeError('This adapter is restricted to date reconciliation')
    root=Path(os.environ.get('SPX_ARCHIVES',Path.home()/'Desktop/DATA'))
    cal=ROOT/'data'/scope['local'][0]
    if not cal.exists() or not all((root/f).exists() for f in scope['sources'][:2]):
        raise FileNotFoundError('Two packs and the dated session inventory are required')
    files,months,observations,events=partition_index(root,scope)
    calendar_days=[]
    initial_calendar=digest(cal)
    with cal.open('rb') as handle:
        if handle.readline().partition(b',')[0]!=b'date':
            raise ValueError('Session ID must be first')
        for line in handle:
            day=date.fromisoformat(line.partition(b',')[0].strip().decode('ascii'))
            if 2010<=day.year<=2023:
                calendar_days.append(day)
    if digest(cal)!=initial_calendar:
        raise ValueError('Changed reference calendar')
    ledger=reconcile(calendar_days,observations,scope['periods'])
    # Independent set membership check without the grouped status function.
    official=set(calendar_days)
    actual=set(observations)
    for label,dates in [('observed',official & actual),('missing',official-actual),('off_calendar',actual-official)]:
        if {r['day'] for r in ledger if r['status']==label}!={d.isoformat() for d in dates}:
            raise ValueError('Date set mismatch')
    annual=compact(ledger,'year',range(2010,2024))
    monthly=compact(ledger,'month',sorted(months))
    totals=compact(ledger,'period',scope['periods'])
    for y,counts in annual.items():
        if counts['scheduled'] != sum(monthly[m]['scheduled'] for m in months if m[:4]==y):
            raise ValueError('Inconsistent session year')
    pooled={k:sum(row[k] for row in totals.values()) for k in next(iter(totals.values()))}
    if not all(sum(v[k] for v in monthly.values())==pooled[k] for k in pooled):
        raise ValueError('Monthly sum differs from calendar')
    expected=dict(scheduled=3522, observed=3487,missing=35,off_calendar=12,repeats=0)
    audit=dict(acquisition='private provider date inventory',dates=ledger,inventory=files,
               events=events,month_files=months,annual=annual,monthly=monthly,periods=totals,
               calendar_sha256=digest(cal),counts=pooled,consistent=pooled==expected)
    content=json.dumps(audit,sort_keys=True,indent=2)
    stamp=sha256(content.encode()).hexdigest()
    folder=ROOT/'runs'/'inventory'/'01_calendar'/stamp
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/'private_calendar.json'
    if not out.exists():
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(mode='w',dir=folder,delete=False) as handle:
            handle.write(content)
        Path(handle.name).replace(out)
    if digest(out)!=stamp:
        raise ValueError('Calendar receipt mismatch')
    return dict(archives=len(files), months=len(months), calendar=pooled, annual=annual,
                periods=totals, source_sha256=[e['sha256'] for e in events], calendar_sha256=audit['calendar_sha256'],
                evidence_sha256=stamp, inventory_matches_notice=audit['consistent'],
                missing_january_third_2023=any(r['day']=='2023-01-03' and r['status']=='missing' for r in ledger),
                quote_members_read=sum(e['opened_quote_members'] for e in events),
                month_ids=sorted(months), union_hash=sha256(json.dumps(ledger,sort_keys=True).encode()).hexdigest())


def contract(report):
    """Reference totals are calendar facts for this input version; never force quote filters."""
    target = {
        'development': (2516,2495,21,3),
        'validation': (756,743,13,9),
        'test': (250,249,1,0),
    }
    fields=['scheduled','observed','missing','off_calendar']
    observed={k:tuple(row[f] for f in fields) for k,row in report['periods'].items()}
    if observed!=target or not report['inventory_matches_notice'] or not report['missing_january_third_2023']:
        raise ValueError('Unresolved calendar revision: inspect private evidence before proceeding')
    if report['archives']!=22 or report['months']!=168 or report['quote_members_read']!=0:
        raise ValueError('Inventory scope mismatch')
    if any(sum(year[k] for year in report['annual'].values())!=report['calendar'][k] for k in fields):
        raise ValueError('Annual ledger is incomplete')
    reference=json.loads((ROOT/'config/session_reference.json').read_text())
    required={f'{y}{m:02d}' for y in range(2010,2024) for m in range(1,13)}
    if len(report['month_ids'])!=len(required) or set(report['month_ids'])!=required:
        raise ValueError('Missing or duplicate partition ID')
    for field,value in reference.items():
        if report.get(field)!=value:
            raise ValueError('Unexpected evidence revision: '+field)
    return True


def exception_register(ledger):
    """Classify date metadata only. Keep cause and calendar context separate."""
    closures = {
        '2012-10-29': 'Sandy', '2012-10-30': 'Sandy',
        '2018-12-05': 'national mourning',
        '2022-01-17': 'MLK Day', '2022-02-21': 'Washington birthday',
        '2022-04-15': 'Good Friday', '2022-05-30': 'Memorial Day',
        '2022-06-20': 'Juneteenth observed', '2022-07-04': 'Independence Day',
        '2022-09-05': 'Labor Day', '2022-11-24': 'Thanksgiving',
        '2022-12-26': 'Christmas observed',
    }
    result = []
    run = 0
    previous = None
    seen = set()
    for row in ledger:
        day = row['day']
        if previous is not None and day <= previous:
            raise ValueError('Expected strictly increasing date IDs')
        previous = day
        status = row['status']
        if status == 'missing':
            run += 1
            context = 'scheduled'
            action = 'retain gap'
        elif status == 'off_calendar':
            context = closures.get(day, 'unclassified')
            action = 'quarantine'
            seen.add(day)
        elif status == 'observed':
            run = 0
            continue
        else:
            raise ValueError('Unknown calendar status')
        result.append(dict(day=day, status=status, context=context, action=action,
                           cause='unresolved', consecutive_missing=run if status == 'missing' else 0))
    if seen != set(closures):
        raise ValueError('Review changes to closure dates')
    return result
