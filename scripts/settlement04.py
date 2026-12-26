"""Rebuild H2 2022 settlement diagnostics or audit existing private tables. Codex assisted."""
import argparse
import json
from pathlib import Path

import duckdb
from spxv2.overlap import run_overlap
from spxv2.stage import ROOT, digest

CACHE = ROOT/'evidence/04'
PRIVATE = ROOT/'runs/settlement'


def aggregate(folder):
    """Independent frequency tables with no individual quote, strike or price."""
    db = duckdb.connect(config={'threads': 1, 'memory_limit':'600MB'})
    def rows(query):
        return [list(r) for r in db.execute(query).fetchall()]
    try:
        for name in ('keys04', 'matched', 'assignment_masks'):
            db.read_parquet(str(folder/(name+'.parquet'))).create_view(name)
            if db.execute(f"""select count(*) from {name}
                where d is null or d not between date '2022-07-01' and date '2022-12-31'
                or expiry<=d""").fetchone()[0]:
                raise ValueError('Wrong window or nonpositive tenor')
        counts = rows("""select n_a, n_b, labels_count, count(*) from keys04
                         group by all order by all""")
        matched = rows("""select proxy, settlement, count(*), count(stamp),
            count(*) filter(where eligible),
            count(*) filter(where isfinite(spot_error)),
            count(*) filter(where abs(spot_error)>0.005 and isfinite(spot_error)),
            count(*) filter(where isfinite(bid_error) and isfinite(ask_error)),
            count(*) filter(where isfinite(bid_error) and isfinite(ask_error)
                            and (abs(bid_error)>0.005 or abs(ask_error)>0.005))
            from matched group by all order by all""")
        months = rows("""select strftime(d,'%Y%m'), count(*),
            count(*) filter(where result='unique'),
            count(*) filter(where result='unique' and mixed=false),
            count(*) filter(where result='unique' and mixed=false and settlement='PM' and proxy='PM'),
            count(*) filter(where scenario is null),
            count(*) filter(where n_b=2 and labels_count=2),
            count(*) filter(where r_date=1), count(*) filter(where r_am=1 and r_pm<>1),
            count(*) filter(where r_am<>r_pm), sum(abs(r_am-r_pm)),
            count(*) filter(where r_am<>r_pm and d<>date '2022-11-25')
            from assignment_masks group by all order by all""")
        if db.execute("""select count(*) from assignment_masks
            where abs(date_score-abs(logks-0.04*days/365)) > 1e-12 or
                  abs(early_score-abs(logks-0.04*(days-if(coalesce(scenario,'AM')='AM',6.5/24,0))/365)) > 1e-12 or
                  abs(late_score-abs(logks-0.04*(days-if(coalesce(scenario,'PM')='AM',6.5/24,0))/365)) > 1e-12""").fetchone()[0]:
            raise ValueError('Incorrect clock scores')
        return dict(counts=counts, matched=matched, months=months)
    finally:
        db.close()


def check(report, tables):
    """Reconcile independently grouped key counts and physical sides."""
    derived = [[a,b,n,n*a,n*b,n*a*b] for a,b,labels,n in tables['counts']]
    if derived != report['cardinality']:
        raise ValueError('Key cardinality changed')
    n = sum(q[2] for q in tables['matched'])
    if n != report['discrepancies'][0] or sum(q[3] for q in tables['matched']) != report['strict_pairs']:
        raise ValueError('Match or timestamp coverage changed')
    if [row[:6] for row in tables['months']] != report['monthly_mask']:
        raise ValueError('Monthly settlement masks changed')
    if sum(m[8] for m in tables['months']) != report['top'][1]:
        raise ValueError('Changed winners differ')
    if sum(m[10] for m in tables['months']) != report['rank_stability'][1]:
        raise ValueError('Rank movement differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rebuild', action='store_true', help='Read the input archive and stage 02 ledgers')
    mode.add_argument('--audit', type=Path, help='Reconcile existing H2 2022 private settlement tables')
    args = parser.parse_args()
    folder = PRIVATE if args.rebuild else args.audit
    report = run_overlap() if args.rebuild else json.loads((folder/'audit.json').read_text())
    tables = aggregate(folder)
    check(report, tables)
    reference = json.loads((CACHE/'audit.json').read_text())
    if report['source_hash'] not in (reference['source_hash'], reference['reference_hash']):
        raise ValueError('Unknown settlement source')
    for key in reference.keys()-{'ledger_hashes','session_hash','module_hash','source_hash'}:
        if json.loads(json.dumps(report[key])) != reference[key]:
            raise ValueError('Published evidence differs in '+key)
    if tables != json.loads((CACHE/'tables.json').read_text()):
        raise ValueError('Reconstructed frequency tables differ')
    print('H2 2022 settlement checks passed. Local audit SHA-256',digest(folder/'audit.json'))


if __name__ == '__main__':
    main()
