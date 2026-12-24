"""Normalise canonical paired rows with DuckDB. OpenAI Codex drafted this teaching example.

The input is an iterable of dictionaries already mapped to canonical raw field names.
The fixture never requests a provider file. Keep the global key check ahead of screening.
"""
from collections import Counter
from datetime import date
from decimal import Decimal
import json

import duckdb

from .quotes import screen, assign_pair

FIELDS = ('archive','member','line','quote_date','expire_date','underlying_last','strike',
          'c_bid','c_ask','p_bid','p_ask','series')


def normalise_fixture(rows, calendar, market):
    """Audit one complete invented partition. Production needs a cross-partition collision scan."""
    if any(set(row) != set(FIELDS) for row in rows):
        raise ValueError('Unmapped or missing field')
    physical = [(row['archive'],row['member'],row['line']) for row in rows]
    if len(set(physical)) != len(rows) or any(not all(k) for k in physical):
        raise ValueError('Non-unique physical source')
    with duckdb.connect(':memory:') as db:
        db.execute('CREATE TABLE raw (' + ','.join(f'"{key}" VARCHAR' for key in FIELDS) + ')')
        if rows:
            db.executemany('INSERT INTO raw VALUES (' + ','.join('?' for _ in FIELDS) + ')',
                           [[row[f] for f in FIELDS] for row in rows])
        # Keep raw strings to distinguish parse failures from genuinely missing values.
        data = db.execute("""
            SELECT archive, member, line, side, trim(quote_date), trim(expire_date),
                   try_cast(underlying_last AS DOUBLE), trim(strike), series,
                   try_cast(raw_bid AS DOUBLE), try_cast(raw_ask AS DOUBLE),
                   raw_bid, raw_ask
            FROM raw CROSS JOIN LATERAL (
                VALUES ('C',c_bid,c_ask), ('P',p_bid,p_ask)
            ) AS legs(side,raw_bid,raw_ask)
            ORDER BY archive, member, line, side
        """).fetchall()

    def read_date(raw):
        try:
            return date.fromisoformat(raw)
        except (ValueError, TypeError):
            return None

    def ticks(raw):
        try:
            x = Decimal(raw)
            if not x.is_finite() or not Decimal('0') < x <= 100000000:
                return None
            if x.as_tuple().exponent < -8:
                return None
            return int(x*1000) if x*1000 == int(x*1000) else None
        except (TypeError, ArithmeticError, ValueError):
            return None

    keys = [(q, e, ticks(k), series or 'unknown') for _,_,_,_,q,e,_,k,series,*_ in data]
    counts = Counter((key,row[3]) for key,row in zip(keys,data))
    output = []
    for raw,key in zip(data,keys):
        archive,member,line,side,q,e,spot,raw_k,series,bid,ask,raw_bid,raw_ask = raw
        day,expiry = read_date(q),read_date(e)
        pair = json.dumps(['SPX',*key],separators=(',', ':'))
        row = dict(date=day, expiry=expiry, spot=spot, side=side,
                   strike=key[2]/1000 if key[2] else None, bid=bid, ask=ask,
                   in_calendar=day in calendar, ambiguous=counts[key,side] != 1)
        result = screen(row,market)
        output.append(dict(physical=[archive,member,line,side],pair=pair,
                           raw_bid=raw_bid,raw_ask=raw_ask,
                           role=assign_pair(pair,market),**result))
    if len(output) != 2*len(rows):
        raise ValueError('Each paired input must generate two sides')
    return output


def paired_example(market):
    """Six fictitious pairs: retained, crossed, zero, duplicate, malformed and wide."""
    template = dict(archive='demo',member='month',quote_date='2018-01-02',
                    expire_date='2018-02-01',underlying_last='100',strike='100',
                    series='unknown',c_bid='9',c_ask='11',p_bid='8',p_ask='9')
    rows = [dict(template,line=i+1,**v) for i,v in enumerate(
        [{},dict(strike='101',c_bid='12',p_bid='0'),dict(strike='102'),
         dict(strike='102.000'),dict(strike='invalid'),dict(strike='103',c_ask='19')])]
    calendar = {date(2018,1,2)}
    out = normalise_fixture(rows,calendar,market)
    if out != normalise_fixture(list(reversed(rows)), calendar, market):
        raise ValueError('Order affects results')
    tally = Counter(r['first'] for r in out)
    if sorted(tally.values()) != [1,1,1,2,3,4]:
        raise ValueError(tally)
    for a,b in zip(out[::2],out[1::2]):
        if (a['pair'],a['role']) != (b['pair'],b['role']):
            raise ValueError('Call and put separated')
    if len({tuple(row['physical']) for row in out}) != len(out):
        raise ValueError('Physical key collision')
    return out,dict(tally)
