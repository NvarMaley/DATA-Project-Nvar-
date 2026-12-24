"""Private daily, monthly and annual inventory ledgers. OpenAI Codex assisted."""
import csv
from collections import Counter
from pathlib import Path
from datetime import date
import json
from hashlib import sha256
from .stage import ROOT, digest
from .census import census, allow
from .calendar import unique_mapping, exception_register


def balance(audit, counts):
    observed = {r['day'] for r in audit['dates']
                if r['year'] < 2023 and r['status'] != 'missing'}
    if set(counts) != observed or any(type(v) is not int or v <= 0 for v in counts.values()):
        raise ValueError('Raw dates disagree with the date index')
    exceptions = {item['day']: item for item in exception_register(audit['dates'])}
    daily = []
    monthly = {f'{year}{m:02d}': 0 if year < 2023 else None
               for year in range(2010, 2024) for m in range(1, 13)}
    for row in audit['dates']:
        day = row['day']
        value = counts.get(day, 0) if row['year'] < 2023 else None
        if value is not None:
            monthly[row['month']] += value
        daily.append(dict(day=day, period=row['period'], status=row['status'], pairs=value,
                          context=exceptions.get(day, {}).get('context', 'scheduled'),
                          reason='index only' if value is None else {
                              'missing': 'absent from raw files and index; cause unresolved',
                              'off_calendar': 'present outside reference; quarantine',
                              'observed': 'matched'}[row['status']]))
    return daily, monthly


def rollup(monthly, periods):
    annual = {}
    for y in range(2010, 2024):
        values = [monthly[f'{y}{m:02d}'] for m in range(1, 13)]
        annual[y] = None if None in values else sum(values)
    splits = {}
    for label, (first, last) in periods.items():
        values = [annual[y] for y in range(first, last + 1)]
        splits[label] = None if None in values else sum(values)
    return annual, splits


def run_ledger(folder, receipt, rebuild=False):
    scope = json.loads((ROOT / 'config/scope.json').read_text())
    if scope['market_test_open'] is not False or json.loads((ROOT / 'config/comparisons.json').read_text())['test_access'] is not False:
        raise PermissionError('Preparation only')
    if digest(folder / 'private_calendar.json') != folder.name:
        raise ValueError('Calendar receipt changed')
    audit = json.loads((folder / 'private_calendar.json').read_bytes(), object_pairs_hook=unique_mapping)
    key = sha256((folder.name + receipt + digest(Path(__file__).with_name('census.py'))
                  + digest(ROOT / 'config/scope.json') + digest(ROOT / 'config/comparisons.json')).encode()).hexdigest()
    target = folder / key
    target.mkdir(mode=0o700, exist_ok=True)
    log = target / 'guard-tests.jsonl'
    for invalid in (['202301'], ['202212', '202301'], ['202213'], [], ['201001', '201001']):
        try:
            allow(invalid, log)
        except PermissionError:
            continue
        raise RuntimeError('Forbidden partition accepted')
    cache = target / 'dates.json'
    if rebuild or not cache.exists():
        counts = census(folder, receipt)
        balance(audit, counts)
        content = json.dumps(counts, sort_keys=True).encode()
        if cache.exists() and cache.read_bytes() != content:
            raise ValueError('Changed census')
        cache.write_bytes(content)
        (target / 'dates.sha256').write_text(sha256(content).hexdigest())
    raw = cache.read_bytes()
    if sha256(raw).hexdigest() != (target / 'dates.sha256').read_text():
        raise ValueError('Invalid cache')
    counts = json.loads(raw, object_pairs_hook=unique_mapping)
    daily, monthly = balance(audit, counts)
    annual, splits = rollup(monthly, scope['periods'])
    if sum(counts.values()) != splits['development'] + splits['validation'] or splits['test'] is not None:
        raise ValueError('Split conservation failed')
    for name, data in [('sessions', daily), ('months', monthly), ('years', annual), ('splits', splits)]:
        (target / (name + '.json')).write_text(json.dumps(data, indent=2))
    output = ROOT / 'runs' / key / 'preparation' / '01_calendar'
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    owners = audit['month_files']
    detail = json.loads((folder / ('catalogue-' + receipt + '.json')).read_text(), object_pairs_hook=unique_mapping)
    monthly_rows = [dict(month=m, owner=owners[m], pairs=v,
                         maximum_sides=None if v is None else 2*v,
                         status='sealed' if v is None else 'counted')
                    for m, v in monthly.items()]
    tables = {'sessions': daily, 'monthly_counts': monthly_rows,
              'exceptions': [r for r in daily if r['status'] != 'observed'],
              'archive_index': [dict(row, months=' '.join(row['months'])) for row in detail.values()]}
    for label, rows in tables.items():
        with (output / (label + '.csv')).open('w', newline='') as dest:
            table = csv.DictWriter(dest, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
    with (output / 'checks.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['task','level','key','pairs','maximum_sides','status'])
        for level, data in [('month', monthly), ('year', annual), ('period', splits)]:
            for label, value in data.items():
                writer.writerow(['D03', level, label, value, None if value is None else 2*value,
                                 'sealed' if value is None else 'counted'])
        for row in daily:
            if row['status'] != 'observed':
                writer.writerow(['D02','day',row['day'],row['pairs'],None,row['reason']])
        writer.writerow(['D04','negative tests',5,None,None,'denied'])
    return monthly, annual, splits, Counter(row['status'] for row in daily if row['pairs'] is not None), digest(output / 'checks.csv')
