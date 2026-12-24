"""Development partition controls. OpenAI Codex assisted with quote accounting and regression examples.

Canonical input is paired, SPX-only and already mapped by a provider adapter. No raw
archive reader lives here. Do not merge two close snapshots to manufacture a pair.
"""
import json
from collections import Counter, defaultdict
from datetime import date, time
from decimal import Decimal, InvalidOperation, Context, localcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import re

import duckdb

from .quotes import assign_pair


def decimal_value(x):
    """Finite decimal tokens only. Preserve the original string alongside the typed value."""
    if not isinstance(x, str) or not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)',x.strip(),re.ASCII):
        return None
    if len(x)>32:
        return None
    try:
        value=Decimal(x.strip())
    except InvalidOperation:
        return None
    if not value.is_finite() or abs(value)>10**10 or value.as_tuple().exponent < -8:
        return None
    return value


def valid_date(value):
    if not isinstance(value,str) or not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}',value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def fixture_partition():
    """Fourteen invented physical pairs with no vendor observations."""
    base = dict(archive='A', member='201801', line=1, asof='2018-01-02',
                expiry='2018-02-01', quote_time='16:00:00', series='unknown',
                strike='100', spot='100', multiplier='100',
                cb='9', ca='11', pb='8', pa='9', cv='10', pv='0')
    changes = [{},dict(cb='17',pb='0'),dict(ca=None,cv='not_reported'),
               dict(ca='15',pb='9',pa='9'),dict(spot='nan'),dict(strike='102.0'),
               dict(archive='B',member='201801_B',strike='102.000'),dict(expiry='2018-01-09'),
               dict(expiry='2019-01-02'),dict(asof='2018-01-06'),dict(strike='70'),
               dict(strike='130'),dict(quote_time='25:09:00'),dict(strike='100.0001')]
    return [dict(base,**{'line':i+1, 'strike':str(100+i), **update}) for i, update in enumerate(changes)]


def partition(rows, days, market):
    """Use the complete same-date universe across all participating files before assigning roles."""
    # Claude Desktop flagged sensitivity to the invoking notebook's decimal precision.
    # OpenAI Codex implemented this guard on the entire transformation, including thresholds.
    with localcontext(Context(prec=28)):
        return _partition(rows, days, market)


def _partition(rows, days, market):
    rows = list(rows)
    required = set(('archive','member','line','asof','expiry','quote_time','series','strike','spot',
                    'multiplier','cb','ca','pb','pa','cv','pv'))
    if not isinstance(days,(set,frozenset)) or not days or any(type(d)!=date or not 2010<=d.year<=2019 for d in days):
        raise ValueError('Use a development-only session set')
    seen=set()
    keys=Counter()
    sides=[]
    for row in rows:
        if set(row)!=required:
            raise ValueError('Reject unknown column or missing canonical field')
        if type(row['line']) is not int or row['line']<1 or any(
                not isinstance(row[k],str) or not row[k].strip() for k in ('archive','member')):
            raise ValueError('Invalid physical key')
        raw_id=(row['archive'],row['member'],row['line'])
        if raw_id in seen:
            raise ValueError('Repeated physical key')
        seen.add(raw_id)
        day, expiry = valid_date(row['asof']),valid_date(row['expiry'])
        if not day or not 2010 <= day.year <= 2019:
            raise ValueError('Date absent or outside development. Stop before computing side metrics.')
        spot,k=map(decimal_value,(row['spot'],row['strike']))
        if k is not None and (k<=0 or k*1000 != int(k*1000)):
            k=None
        if spot is not None and spot<=0:
            spot=None
        terms_ok = decimal_value(row['multiplier'])==100 and row['series'] in ('SPX','SPXW','unknown')
        valid_contract=terms_ok and expiry is not None and expiry>day and k is not None
        cp=json.dumps(['SPX',day.isoformat(),row['expiry'],int(k*1000) if k else None,
                       'European',100],separators=(',',':')) if valid_contract else None
        if cp:
            # Settlement assignment is deferred. Quarantine collisions under any root
            # until the labelled crosswalk can disambiguate economic terms.
            keys[cp]+=1
        for side in ['C','P']:
            leg=side.lower()
            bid,ask,volume=[decimal_value(row[leg+fld]) for fld in 'bav']
            flags=[]
            if not expiry or expiry<=day or not k:
                flags.append('invalid_contract')
            if not terms_ok:
                flags.append('unconfirmed_terms')
            try:
                if not isinstance(row['quote_time'],str) or not re.fullmatch('[0-9]{2}:[0-9]{2}:[0-9]{2}',row['quote_time']):
                    raise ValueError('Expected a complete exchange-local clock')
                t=time.fromisoformat(row['quote_time'])
                if t.tzinfo is not None or not time(9,30)<=t<=time(16,15):
                    raise ValueError
            except (ValueError,TypeError):
                flags.append('invalid_time')
            if not spot:
                flags.append('invalid_spot')
            if bid is None or ask is None:
                flags.append('missing_or_unparseable')
            elif bid<0 or ask<=0 or ask<bid:
                flags.append('invalid_market')
            if day not in days:
                flags.append('off_calendar')
            metrics=dict(mid=None,relative_spread=None,strike_to_spot=None,days=None,tau=None)
            if bid is not None and ask is not None and ask>=bid>=0 and ask>0:
                mid=(bid+ask)/2
                metrics.update(mid=float(mid),relative_spread=float((ask-bid)/mid))
            if k and spot:
                metrics['strike_to_spot']=float(k/spot)
            if expiry and expiry>day:
                metrics.update(days=(expiry-day).days,tau=(expiry-day).days/market['day_count'])
            metrics['within_band'] = None if not k or not spot else (
                Decimal(str(market['strike_to_spot'][0]))*spot <= k <= Decimal(str(market['strike_to_spot'][1]))*spot)
            metrics['within_spread'] = (None if metrics['mid'] is None else
                2*(ask-bid) <= Decimal(str(market['max_relative_spread']))*(ask+bid))
            sides.append(dict(archive=row['archive'],member=row['member'],line=row['line'],side=side,
                              asof=row['asof'],raw=json.dumps(row,sort_keys=True),flags=flags,
                              volume_issue=volume is None or volume<0 or volume!=int(volume),
                              volume=float(volume) if volume is not None and volume>=0 and volume==int(volume) else None,
                              bid=float(bid) if bid is not None else None,ask=float(ask) if ask is not None else None,
                              pair=cp,role=assign_pair(cp,market) if cp else 'unassigned',**metrics))
    for row in sides:
        flags=row['flags']
        if row['pair'] and keys[row['pair']]>1:
            flags.append('ambiguous_pair')
        if row['bid']==0:
            flags.append('zero_bid')
        if row['days'] is not None and not market['maturity_days'][0]<=row['days']<=market['maturity_days'][1]:
            flags.append('maturity')
        if row['within_band'] is False:
            flags.append('moneyness')
        if row['within_spread'] is False:
            flags.append('spread')
        row.update(first=flags[0] if flags else 'eligible',eligible=not flags)
    verify_original(rows,sides)
    if len(sides)!=2*len(rows):
        raise ValueError('Unexplained side loss')
    return sorted(sides,key=lambda r:(r['archive'],r['member'],r['line'],r['side']))


def verify_original(rows,sides):
    """Start from physical source keys: removing a whole balanced pair must fail."""
    expected=Counter((r['archive'],r['member'],r['line'],leg) for r in rows for leg in ('C','P'))
    actual=Counter((r['archive'],r['member'],r['line'],r['side']) for r in sides)
    if not expected or actual!=expected or any(x!=1 for x in expected.values()):
        raise ValueError('Missing, changed or repeated original contract')
    original={(r['archive'],r['member'],r['line']):json.dumps(r,sort_keys=True) for r in rows}
    if any(original[r['archive'],r['member'],r['line']]!=r['raw'] for r in sides):
        raise ValueError('Source payload mismatch')
    return len(expected)


def verify_schema(description):
    types = [str(column[1]) for column in description]
    expected = ('VARCHAR VARCHAR BIGINT VARCHAR VARCHAR VARCHAR VARCHAR[] BOOLEAN DOUBLE DOUBLE '
                'DOUBLE VARCHAR VARCHAR DOUBLE DOUBLE DOUBLE INTEGER DOUBLE VARCHAR BOOLEAN BOOLEAN BOOLEAN').split()
    if types!=expected:
        raise ValueError('Unexpected logical types')


def arrow_free_roundtrip(sides):
    """Check saving a complete partition across two DuckDB connections, without PyArrow."""
    if not sides:
        raise ValueError('No side records')
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'sides.parquet'
        with duckdb.connect(':memory:') as con:
            schema = """archive VARCHAR, member VARCHAR, line BIGINT, side VARCHAR, asof_date VARCHAR,
                        raw VARCHAR, flags VARCHAR[], volume_issue BOOLEAN, volume DOUBLE, bid DOUBLE, ask DOUBLE,
                        pair VARCHAR, role VARCHAR, mid DOUBLE, relative_spread DOUBLE, strike_to_spot DOUBLE,
                        days INTEGER, tau DOUBLE, first VARCHAR, eligible BOOLEAN, within_band BOOLEAN, within_spread BOOLEAN"""
            con.execute('CREATE TABLE ledger (' + schema + ')')
            names = [x.strip().split()[0] for x in schema.split(',')]
            names[names.index('asof_date')]='asof'
            if any(set(r)!=set(names) for r in sides):
                raise ValueError('Output column would be lost in SQL insert')
            wanted=sorted([tuple(r[k] for k in names) for r in sides],key=lambda fields:fields[:4])
            con.executemany('INSERT INTO ledger VALUES ('+','.join('?' for _ in names)+')',
                            [[r[k] for k in names] for r in sides])
            con.execute('COPY ledger TO ? (FORMAT PARQUET, COMPRESSION ZSTD)',[str(path)])
            before=con.execute('select * from ledger order by archive,member,line,side').fetchall()
            verify_schema(con.description)
            columns=[d[0] for d in con.description]
        with duckdb.connect(':memory:') as con:
            after=con.execute('select * from read_parquet(?) order by archive,member,line,side',[str(path)]).fetchall()
            verify_schema(con.description)
            if wanted!=before or wanted!=after or columns!=[d[0] for d in con.description] or len(after)!=len(sides):
                raise ValueError('Partition mismatch')
        return len(after)


def attrition(sides):
    """Reconcile first reasons and coexisting flags at the physical-side grain."""
    if not sides:
        raise ValueError('No sides')
    rejected=Counter()
    multiple=Counter()
    groups=defaultdict(list)
    for side in sides:
        flags=side['flags']
        if side['eligible']!= (len(flags)==0) or side['first']!=(flags[0] if flags else 'eligible'):
            raise ValueError('Inconsistent exclusion evidence')
        rejected[side['first']]+=1
        multiple.update(flags)
        groups[side['archive'],side['member'],side['line']].append(side)
    economic = Counter(r['pair'] for r in sides if r['pair'] and r['side']=='C')
    for r in sides:
        if r['pair'] and (('ambiguous_pair' in r['flags']) != (economic[r['pair']] > 1)):
            raise ValueError('Inconsistent cross-file collision flags. Rebuild the complete session.')
    for items in groups.values():
        if (sorted(r['side'] for r in items)!=['C','P'] or
            len({(r['pair'],r['role'],r['raw']) for r in items})!=1):
            raise ValueError('Physical option pair does not balance')
    if 2*len(groups)!=len(sides) or sum(rejected.values())!=len(sides):
        raise ValueError('Unexplained exclusion')
    return dict(input_pairs=len(groups),sides=len(sides),eligible=rejected['eligible'],
                first=dict(rejected),all_flags=dict(multiple),
                volume_issues=sum(r['volume_issue'] for r in sides))


def panel_demo(market):
    """The same population is evaluated under one-factor-at-a-time settings."""
    from datetime import timedelta
    rows=fixture_partition()
    day=date(2018,1,2)
    for i,change in enumerate([dict(strike='92',cb='7',ca='9'),
                               dict(strike='95',expiry=(day+timedelta(days=8)).isoformat()),
                               dict(strike='71'),dict(strike='112',cv='unknown'),
                               dict(strike='112.5',pa='18',pb='0',ca='10',cb='10')]):
        rows.append({**rows[0],'line':100+i,**change})
    panel = {}
    keys=None
    for label,rule in [('primary',{}),('spread20',{'max_relative_spread':.20}),
                       ('maturity14',{'maturity_days':[14,365]}),
                       ('maturity180',{'maturity_days':[7,180]}),
                       ('spot_band',{'strike_to_spot':[.8,1.2]})]:
        output=partition(rows,{day},{**market,**rule})
        current=[(r['archive'],r['member'],r['line'],r['side'],r['pair'],r['role']) for r in output]
        if keys is not None and keys!=current:
            raise RuntimeError('Screen changed raw population or role')
        keys=current
        panel[label]=attrition(output)
        if label=='primary':
            base=output
            if partition(rows[::-1],{day},market)!=base:
                raise RuntimeError('Input order affects classification')
    if len(rows)!=19 or len(base)!=38 or panel['primary']['eligible']!=18:
        raise ValueError('Unexpected hand-labelled fixture')
    verify_original(rows,base)
    n=arrow_free_roundtrip(base)
    if n!=panel['primary']['sides']:
        raise RuntimeError('Unexpected partition size')
    return base,panel
