"""Quote screening in index points. OpenAI Codex drafted the screening and pairing checks."""
from collections import Counter
from datetime import date
from hashlib import sha256
from math import exp, isfinite, log
from statistics import median


def measured(value):
    """Reject placeholders and boolean data before arithmetic."""
    return isinstance(value, (float, int)) and not isinstance(value, bool) and isfinite(value)


def screen(row, market):
    """Classify one normalised quote. The caller must identify duplicates across files first."""
    day, expiry = row['date'], row['expiry']
    bid, ask, strike, spot = (row[k] for k in ('bid', 'ask', 'strike', 'spot'))
    reasons = []
    if type(day) is not date or type(expiry) is not date or expiry <= day:
        reasons.append('invalid_dates')
    if row['side'] not in ('C', 'P'):
        reasons.append('invalid_side')
    if not all(measured(x) and x > 0 for x in (strike, spot)):
        reasons.append('invalid_underlying_or_strike')
    if not all(measured(x) for x in (bid, ask)):
        reasons.append('missing_quote')
    elif bid < 0 or ask <= 0 or ask < bid:
        reasons.append('invalid_market')
    if row['in_calendar'] is not True:
        reasons.append('off_calendar')
    if row['ambiguous'] is not False:
        reasons.append('ambiguous_series')
    if reasons:
        return dict(first=reasons[0], flags=reasons, eligible=False)
    mid = (bid + ask) / 2
    spread = (ask - bid) / mid
    days = (expiry - day).days
    ratio = strike / spot
    lo, hi = market['maturity_days']
    lower, upper = market['strike_to_spot']
    if bid == 0:
        reasons.append('zero_bid')
    if not lo <= days <= hi:
        reasons.append('maturity')
    if not lower <= ratio <= upper:
        reasons.append('strike')
    if spread > market['max_relative_spread']:
        reasons.append('wide')
    return dict(mid=mid, relative_spread=spread, days=days, tau=days / market['day_count'],
                strike_to_spot=ratio, first=reasons[0] if reasons else 'eligible',
                flags=reasons, eligible=not reasons)


def assign_pair(economic_key, market):
    """One role per series-date-strike, independent of option side and quote values."""
    token = f"{market['contract_split_seed']}:{economic_key}".encode('utf-8')
    bucket = int.from_bytes(sha256(token).digest()[:8], 'big')
    return 'fit' if bucket < market['fit_fraction'] * 2**64 else 'score'


def implied_forward(pairs, spot, r, tau, rules):
    """Input: one expiry, synchronised sides, keys already assigned; rates are decimal."""
    pairs = list(pairs)
    if any(item.get('role') not in ('fit', 'score') for item in pairs):
        raise ValueError('Unknown assignment')
    if not all(measured(x) for x in (spot, r, tau)) or spot <= 0 or tau <= 0:
        raise ValueError('Invalid forward inputs')
    fit = [p for p in pairs if p['role'] == 'fit']
    if any(not measured(p['strike']) or p['strike'] <= 0 for p in fit):
        raise ValueError('Invalid strike')
    if any(n > 1 for n in Counter(p['strike'] for p in fit).values()):
        raise ValueError('Multiple series at a strike')
    close = [p for p in fit if abs(p['strike']-spot) <= rules['carry_near_atm_relative_distance'] * spot
             and all(measured(p[x]) and p[x] > 0 for x in ('call', 'put'))]
    close.sort(key=lambda p: (abs(p['strike'] - spot), p['strike']))
    selected = close[:rules['carry_max_pairs']]
    if len(selected) < rules['carry_min_pairs']:
        raise ValueError('Insufficient parity pairs')
    values = [p['strike'] + exp(r*tau)*(p['call']-p['put']) for p in selected]
    forward = median(values)
    if not isfinite(forward) or forward <= 0:
        raise ValueError('Invalid forward')
    return forward, r - log(forward/spot)/tau, [p['strike'] for p in selected]


def screening_demo(market):
    """Return a hand-checkable attrition ledger for invented observations."""
    sample = dict(date=date(2018, 1, 2), expiry=date(2018, 2, 1), spot=100,
                  strike=100, bid=9, ask=11, side='C', in_calendar=True, ambiguous=False)
    variants = [{}, {'bid': 0}, {'bid': 12}, {'ask': None}, {'strike': 0},
                {'ambiguous': True}, {'in_calendar': False}, {'strike': 131},
                {'bid': 10, 'ask': 10}, {'expiry': date(2018, 1, 2)}]
    ledger = [screen({**sample, **changes}, market) for changes in variants]
    if [row['first'] for row in ledger] != [
        'eligible', 'zero_bid', 'invalid_market', 'missing_quote',
        'invalid_underlying_or_strike', 'ambiguous_series', 'off_calendar',
        'strike', 'eligible', 'invalid_dates'
    ]:
        raise ValueError('Fixture status mismatch')
    return ledger


def parity_demo(market):
    """An excluded score quote must have no influence on the forward."""
    pairs = [dict(strike=k, call=105-k, put=5, role='fit') for k in (99,100,101)]
    score = dict(strike=102, call=3, put=5, role='score')
    args = (100, 0, 30/365, market)
    before = implied_forward(pairs + [score], *args)
    after = implied_forward(pairs[::-1] + [dict(score, call=999)], *args)
    if before != after or before[:2] != (100, 0):
        raise ValueError('Failure of fit-only parity')
    return before
