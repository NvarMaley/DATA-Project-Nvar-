"""OpenAI Codex assisted with the Svensson decimal/percentage and information-time checks.
Source for the formula: Federal Reserve Board, https://www.federalreserve.gov/data/nominal-yield-curve.htm
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from math import isfinite, exp, expm1


def curve_at(parameters, maturity, *, convention="continuous_zero_percent"):
    """Require percentage zero-rate coefficients with continuous compounding, maturity in years.

    Claude Desktop reviewed the financial convention. OpenAI Codex drafted the explicit tag check.
    An input adapter must separately verify the declaration from the actual source metadata.
    """
    if convention != "continuous_zero_percent":
        raise ValueError("Convert and verify the source before using this curve")
    if len(parameters)!=6 or any(not isfinite(i) for i in [*parameters,maturity]) or maturity<=0:
        raise ValueError('Invalid parameters or maturity')
    level,slope,curvature,second,t1,t2=parameters
    if min(t1,t2)<=0:
        raise ValueError('Decay scales must be positive')
    a,b=maturity/t1,maturity/t2
    f1,f2=-expm1(-a)/a,-expm1(-b)/b
    rate=(level+slope*f1+curvature*(f1-exp(-a))+second*(f2-exp(-b)))/100
    return rate,exp(-rate*maturity)


def choose_curve(candidates,cutoff):
    """Require a strictly past observation and publication. Unknown release is not evidence."""
    if not isinstance(cutoff,datetime) or cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError('Cutoff needs a timezone')
    valid=[]
    exchange = ZoneInfo("America/New_York")
    for row in candidates:
        obs,published=row['observation'],row['release']
        if published is None:
            continue
        if any(not isinstance(t,datetime) or t.tzinfo is None or t.utcoffset() is None
               for t in (obs,published)) or obs.astimezone(timezone.utc)>published.astimezone(timezone.utc):
            raise ValueError('Invalid observation and release order')
        if (obs.astimezone(exchange).date()<cutoff.astimezone(exchange).date()
                and published.astimezone(timezone.utc)<cutoff.astimezone(timezone.utc)):
            valid.append(row)
    if not valid:
        raise ValueError('No previously released observation')
    def instant(r):
        return tuple(r[k].astimezone(timezone.utc) for k in ('observation','release'))
    latest=max(map(instant,valid))
    chosen=[r for r in valid if instant(r)==latest]
    if len(chosen)!=1:
        raise ValueError('Curve collision')
    return chosen[0]
