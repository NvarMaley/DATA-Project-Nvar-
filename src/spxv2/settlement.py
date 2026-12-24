"""Synthetic settlement reconciliation controls. OpenAI Codex assisted."""
from collections import Counter, defaultdict
from datetime import date, datetime


def reconcile(left, right, sessions):
    """Rows contain source ID, New York snapshot, expiry, strike mills, side, label.

    Labels are compared only after joining. Preserve multiplicity on both sides.
    """
    groups = defaultdict(lambda: [[], []])
    status = [{}, {}]
    matrix = Counter()
    for provider, rows in enumerate((left, right)):
        for identifier, stamp, expiry, strike, side, label in rows:
            if not isinstance(identifier, str) or not identifier.strip() or identifier in status[provider]:
                raise ValueError("Missing or repeated source ID")
            if (not isinstance(stamp, datetime) or
                    getattr(stamp.tzinfo, "key", None) != "America/New_York" or
                    type(expiry) is not date or type(strike) is not int or strike <= 0 or
                    side not in ("C", "P") or label not in ("AM", "PM", None)):
                raise ValueError("Invalid normalized observation")
            if not date(2022, 7, 1) <= stamp.date() <= date(2022, 12, 31):
                raise ValueError("Outside the labelled window")
            if stamp.date() not in sessions or expiry <= stamp.date():
                status[provider][identifier] = "quarantined"
                continue
            status[provider][identifier] = "pending"
            groups[stamp, expiry, strike, side][provider].append((identifier, label))

    for a, b in groups.values():
        if not a or not b:
            outcome = "unmatched"
        elif len(a) != 1 or len(b) != 1:
            outcome = "collision"
        else:
            labels = (a[0][1], b[0][1])
            if None in labels:
                outcome = "unknown"
            else:
                matrix[labels] += 1
                outcome = "agree" if labels[0] == labels[1] else "disagree"
        for records, ledger in zip((a, b), status):
            for identifier, _ in records:
                ledger[identifier] = outcome
    cardinality = {key: (len(a), len(b)) for key, (a, b) in groups.items()}
    return status, matrix, cardinality
