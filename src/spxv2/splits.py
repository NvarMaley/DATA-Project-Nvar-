"""Preparation tests of partition boundaries. OpenAI Codex drafted the overlap policy."""
from datetime import date
from itertools import combinations


def split_for(day, periods):
    if type(day) is not date:
        raise ValueError("Expected an exchange date")
    matches = [key for key,(first,last) in periods.items() if first <= day.year <= last]
    if len(matches) != 1:
        raise ValueError("Unknown or overlapping period")
    return matches[0]


def check_disjoint(groups):
    for a,b in combinations(groups,2):
        if set(groups[a]).intersection(groups[b]):
            raise ValueError(f"Overlap between {a} and {b}")
    return True


def boundary_rehearsal(periods):
    """Test phase boundaries and a deliberately contaminated surface without accessing files."""
    fixtures = [date(2019,12,31),date(2020,1,1),date(2022,12,31),date(2023,1,1)]
    roles = [split_for(day,periods) for day in fixtures]
    if roles != ['development','validation','validation','test']:
        raise ValueError('Incorrect period boundaries')
    check_disjoint({'fit':['a','b'], 'score':['c']})
    try:
        check_disjoint({'development':['a','b'], 'reserved':['b']})
    except ValueError:
        return dict(boundaries=roles, contaminated_example_rejected=True)
    raise RuntimeError("Leakage demonstration failed")
