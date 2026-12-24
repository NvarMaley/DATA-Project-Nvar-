"""Small, preparation-only loss and ledger controls drafted with OpenAI Codex."""
from math import ceil, fsum, isfinite
from decimal import Decimal
from pathlib import PurePosixPath
from collections import Counter


def paired_mae(contracts):
    """Demonstrate the difference between session weights and quote weights on matched records."""
    errors = {}
    ids = set()
    for session, key, reference, candidate in contracts:
        if (session, key) in ids or any(not isfinite(v) for v in (reference,candidate)):
            raise ValueError("Duplicate or missing matched key")
        errors.setdefault(session, []).append(abs(candidate-reference))
        ids.add((session,key))
    if not ids:
        raise ValueError("No common records")
    return dict(session_equal=fsum(fsum(v)/len(v) for v in errors.values())/len(errors),
                quote_equal=fsum(map(fsum,errors.values()))/len(ids),
                sessions=len(errors), matched=len(ids))


def tail(losses, confidence):
    """Use exact decimal ranks for equal-weight empirical loss VaR and ES."""
    alpha = Decimal(str(confidence))
    if not 0 < alpha < 1 or not losses or any(not isfinite(v) for v in losses):
        raise ValueError("Invalid risk input")
    ranked = sorted(losses,reverse=True)
    capacity = (1-alpha)*len(ranked)
    whole = int(capacity)
    fraction = capacity-whole
    numerator = fsum(ranked[:whole])+float(fraction)*ranked[whole]
    return {'var': ranked[len(losses)-ceil(alpha*len(losses))],
            'es': numerator/float(capacity), 'tail_mass':float(capacity)}


def verify_partition(expected, rows):
    """Reject silent failure deletion and duplicate economic keys."""
    if len(set(expected)) != len(expected) or Counter(expected) != Counter(k for k,status in rows):
        raise ValueError("Economic keys do not reconcile")
    if any(status not in {'success','failed','missing','ineligible'} for k,status in rows):
        raise ValueError("Unknown status")
    return dict(Counter(status for key,status in rows))


def review_input(path, phase, max_date):
    """Negative tests of a declared policy, not a filesystem access control."""
    p = PurePosixPath(path)
    if phase not in ('development','validation') or p.is_absolute() or '..' in p.parts:
        raise ValueError('Disallowed path or phase')
    limit = {'development':2019,'validation':2022}[phase]
    if len(p.parts)<2 or p.parts[0]!=phase or max_date.year>limit:
        raise ValueError('Unauthorised period')
    return True


def rehearsal():
    """Intentionally invalid examples must be refused."""
    from datetime import date
    cases = [
        (review_input, ('development/2019.csv','development',date(2020,1,1))),
        (review_input, ('validation/2023.csv','validation',date(2023,1,3))),
        (review_input, ('development/../reserved/file','development',date(2010,1,1))),
        (review_input, ('reserved/file','test',date(2010,1,1))),
        (verify_partition, (['a','b'],[('a','success')])),
        (verify_partition, (['a','b'],[('a','success'),('a','failed')])),
        (verify_partition, (['a'],[('a','unreported')])),
        (tail, ([float('nan')],0.95)),
    ]
    for operation,args in cases:
        try:
            operation(*args)
        except ValueError:
            continue
        raise AssertionError((operation.__name__,args))
    return {'injections_rejected':len(cases)}
