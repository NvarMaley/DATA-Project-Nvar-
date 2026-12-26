"""Aggregate log diagnostics and build stage 13. OpenAI Codex assisted."""
from collections import Counter
import argparse
import gzip
import json
import pandas as pd
import search13 as s
from render1213 import build


def diagnostics(out):
    receipt=json.loads((out/'complete.json').read_text())
    if receipt['proof']!=s.signature(13) or receipt['parent']!=s.parent():
        raise ValueError('Unexpected input')
    counts=Counter()
    days=s.schedule()
    for i in range(3*len(days)):
        f=s.path(out,i)
        if s.digest(f)!=receipt['tasks'][f.name]:
            raise ValueError('Changed trace')
        doc=s.validate(json.loads(gzip.decompress(f.read_bytes())),i,days,receipt['parent'],receipt['proof'])
        for arm,h in doc['history'].items():
            key=(doc['engine'],arm)
            def add(name,n=1):
                counts[key+(name,)]+=n
            for a in h['exits']:
                add('local_'+a['status'])
            for r in h['rows']:
                add('request_'+r['mode'])
                add('pricing_fallbacks',r.get('fallback',0))
                add('failed_jitters',len(r.get('failed_jitter',[])))
                add('variance_floors',r.get('variance_floors',0))
                if 'jitter' in r:
                    add('jitter_'+str(r['jitter']))
            for a in h['audit']:
                for name in a['errors']:
                    add('failed_audit_'+name)
            if arm in ('ei','explore') and not any('mu' in r for r in h['rows']):
                add('no_gp_review')
    return pd.DataFrame([(*k,v) for k,v in sorted(counts.items())],columns=['engine','arm','event','count'])


cells=[
('m',r"""
# 13 · Does active sampling improve Heston calibration?

Can we find a better parameter vector with 100 attempts on the same daily option surface? The primary comparison is the difference between expected improvement with periodic exploration and uniform search, using classical scalar Heston for both search and audit on the fit quotes at 100 calls. Pool 2020–2022 sessions and use five-session blocks for the primary comparison. All other comparisons help diagnose where differences arise.

This **exploratory** study uses the 2020–2022 validation calendar only. The selected pricing network and the original evaluation were already known when this extension was designed. The GP predicts the objective of a search, whereas stage 12 modelled prices. Follow the [locked plan](../plans/13.md) and course lectures 10–11. OpenAI Codex assisted with implementation, orchestration and verification.

## 1 · Bind the inputs and define the estimand

Run all cells from this checkout. The default replay verifies the stage 12 receipt, original release, calibration calendar and every result table. The private collection additionally retains compressed request histories for independent aggregation. The last section explains a full rebuild.
"""),
('c',"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from IPython.display import display
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'extensions/scripts/search13.py').is_file())
sys.path[:0]=[str(root/'extensions/scripts'),str(root/'scripts'),str(root/'src')]
import search13 as s
from render1213 import chart
days=s.schedule()
out=s.OUT
key=s.parent()
proof=s.signature(13)
assert proof=='b1fad8e281f870752ff0d082393a32b23aeee8cdd4fd4ca0962d0f8024cec7c9'
calendar=pd.DataFrame(days)
display(calendar.groupby(['source_status','fit_ready']).size().rename('scheduled sessions').to_frame())
print('Pinned stage 12',key)
display(pd.DataFrame([s.LOW,s.HIGH,*s.cal.STARTS],columns=s.cal.ORDER,index=['low','high','start 1','start 2','start 3']))
print({k:v for k,v in s.cal.C.items() if k.startswith('min_') or k in ('spread_floor_index_points','jacobian_box_step')})
"""),
('m',r"""
For session $d$, engine $e$ and parameters $p$, minimise
$$L_{de}(p)=\sqrt{\sum_i w_i (P_{ei}(p)-m_i)^2},\qquad
w_i=\frac{\max(a_i-b_i,c)^{-2}}{\sum_j \max(a_j-b_j,c)^{-2}}.$$
Here $m_i$ is the observed midpoint, $a_i-b_i$ the spread and $c$ the displayed floor. Prices and errors are in index points. The contract sample, expiry checks, compatible rows and forward assumptions follow stage 09. Each engine uses its own fit residuals. The scalar implementation is classical Heston, guarded is the optimised implementation and MLP is frozen trial 14.

A worker receives only the day's fit objective during the search. Monthly files can be cached, but the day's score rows enter the evaluation only after all strategies have fixed their choices. No score outcome chooses a proposal, stopping rule or winner. The date index begins at zero. Within each date the task suffixes 0, 1 and 2 correspond to scalar, guarded and MLP, respectively.
"""),
('m',r"""
## 2 · Proposals and charges

Map the five parameters linearly into the unit cube. The local least-squares strategy uses a bounded trust region and one-sided finite differences. Allocate 34, 33 and 33 fresh calls across the three starts, restarting uniformly on early exit. Every new Jacobian probe can win. An exact cached vector costs time but no new call. A numerical failure consumes its slot. The first finite minimum wins a tie, even if the optimiser later stops at its limit.

Uniform and GP searches share the three initial vectors and seven random points. The GP fits a Matérn 5/2 model to successful evaluations, requiring six distinct observations. Fewer observations trigger uniform sampling. Refit the hyperparameters after the initial design and before proposals 31, 51, 71 and 91, with a 20-iteration limit. Update the posterior on each successful observation. Retain finite estimates with their optimiser flags. A failed acquisition costs a slot and resets the hyperparameters.

For each adaptive proposal, score 2,048 uniform candidates. With incumbent $b$, GP mean $m$, scale $s$ and $z=(b-m)/s$, maximise $(b-m)\Phi(z)+s\phi(z)$, taking the positive part of $b-m$ at zero scale. The exploration arm uses an independent uniform probe at slots 15, 20, …, 100. Random numbers derive from SeedSequence([131301, YYYYMMDD, stream, slot]). Streams 0 to 4 cover initialisation, uniform sampling, candidate pools, exploration and local restarts. The engines share streams.
""")]

results=[
('c',"""
assert s.digest(out/'complete.json')=='__RECEIPT__'
assert s.digest(out/'events.csv')=='__EVENTS__'
receipt=json.loads((out/'complete.json').read_text())
assert receipt['proof']==proof and receipt['parent']==key
assert set(receipt['tasks'])=={s.path(out,i).name for i in range(2268)}
for name,value in receipt['files'].items():
    assert s.digest(out/name)==value
sessions,coverage,cost,pred,gaps,events=[pd.read_csv(out/(k+'.csv'),float_precision='round_trip') for k in
    ('sessions','coverage','cost','calibration','contrasts','events')]
assert coverage.id.tolist()==list(range(2268))
assert coverage.date.tolist()==np.repeat(calendar.d,3).tolist()
assert coverage.engine.tolist()==list(s.ENGINES)*756
np.testing.assert_array_equal(coverage.eligible,np.repeat(calendar.fit_ready,3))
assert len(sessions)==2268*12 and not sessions.duplicated(['id','budget','arm']).any()
assert len(cost)==4*coverage.eligible.sum() and cost.calls.eq(100).all()
assert set(cost.id)==set(coverage.loc[coverage.eligible,'id']) and not cost.duplicated(['id','arm']).any()
print('Total charged slots',cost.calls.sum(),'Independent audit attempts',cost.audits.sum())
display(coverage.groupby(['engine','source','eligible']).size().rename('sessions').to_frame())
display(cost.groupby(['engine','arm'])[['cache','failed','acquisition_failures','gp_refit_flags']].sum())
display(events.pivot(index='event',columns=['engine','arm'],values='count').fillna(0).astype(int))
if events.event.eq('no_gp_review').any():
    print('Review required. At least one adaptive run never produced a GP prediction.')
"""),
('m',r"""
## 3 · Fit and same-day transfer to distinct contracts

Read the best finite vector available by calls 25, 50 and 100. Reprice it with scalar Heston on the fit sample (ref_fit). The score metrics measure unweighted mean absolute error on distinct compatible quotes, using the search engine (score) and the scalar engine (ref_score). A missing incumbent, inadequate score sample or failed reprice leaves a missing entry. Distinguish missing entries from observed zero errors.

The matching rule requires all four strategies for this engine, metric and budget. The contrast is first arm minus control. Negative gaps favour the first arm. Sessions receive equal weight. The quote-weighted score sensitivity averages session gaps with compatible quote counts as weights. The fit audit uses the same quotes as the optimisation, so it measures in-sample performance. The score audit uses distinct contracts from the same sessions. Compatibility depends in part on observed midpoints passing no-arbitrage bounds. Score MAE therefore describes that filtered population only. Neither audit predicts future sessions.

Different metrics and budgets can have different matched dates. If those dates change, a difference between budget columns can reflect composition as well as additional calls. The intervals reflect calendar variation conditional on one seeded trajectory per strategy and session. They do not include search-seed uncertainty.
"""),
('c',"""
print('Scheduled score quotes passing compatibility',int(calendar.score_ok.sum()),'of',int(calendar.score_total.sum()))
print('Sessions without an eligible fit, including missing sources',int((~calendar.fit_ready).sum()))
def compare(engine,budget,metric):
    part=sessions.loc[(sessions.engine==engine)&(sessions.budget==budget)]
    table=part.pivot(index='date',columns='arm',values=metric)
    table['score_count']=part.groupby('date').score_count.first()
    return table
for (e,b,m),block in gaps[gaps.period=='all'].groupby(['engine','budget','metric']):
    t=compare(e,b,m)[list(s.ARMS)].dropna()
    assert block.matched.eq(len(t)).all()
    for row in block.itertuples():
        np.testing.assert_allclose(row.gap,(t[row.arm]-t[row.control]).mean(),atol=1e-10)
primary=compare('scalar',100,'ref_fit')
chart(primary[list(s.ARMS)].dropna().mean().to_dict(),'Classical fit after 100 calls','Mean weighted RMSE in index points on common sessions')
display(sessions.groupby(['engine','arm','budget'])[list(s.ENDPOINTS)].count())
"""),
('m',r"""
## 4 · How uncertain is the paired comparison?

Use 2,000 paired moving-block resamples within years with seed 131302. Resample uninterrupted runs, retaining shorter runs as possible blocks. Excluded days break runs. Five sessions is the main length, with ten and twenty as checks. Suppress intervals when fewer than two nominal blocks of observations or no long enough run is available. Report marginal 95% percentile intervals. The centred two-sided bootstrap uses a one-draw correction. Holm covers the four comparisons within a given period, metric, engine, budget and block length. It does not provide simultaneous intervals or adjust across this entire exploratory study.
"""),
('c',"""
primary_rows=gaps.query("engine=='scalar' and metric=='ref_fit' and budget==100 and arm=='explore' and control=='random'")
display(primary_rows[['period','length','scheduled','matched','runs','short','lag1','gap','lo','hi','p','holm']])
saved=primary_rows.query("period=='all' and length==5").iloc[0]
replay=next(s.paired(primary,'ref_fit',5))
assert (replay['arm'],replay['control'])==('explore','random')
for k in ('gap','lo','hi','holm'):
    np.testing.assert_allclose(saved[k],replay[k],atol=1e-10)
direction=('below zero' if saved.hi<0 else 'above zero' if saved.lo>0 else
           'includes zero' if np.isfinite(saved.lo) else 'unavailable')
print(f"Exploration minus uniform, {saved.matched} matched sessions. Gap {saved.gap:.5g} index points. Marginal interval {direction}.")
detail=gaps.query("period=='all' and length==5")
head_to_head=detail.query("budget==100 and arm=='explore' and metric in ['ref_fit','ref_score','timed']").copy()
head_to_head['excluded']=head_to_head.scheduled-head_to_head.matched
display(head_to_head[['engine','metric','control','matched','excluded','gap','lo','hi','holm']].sort_values(['engine','metric','control']))
display(detail.query("budget==100 and metric in ['ref_fit','ref_score']")[
    ['engine','metric','arm','control','matched','gap','quote_gap','lo','hi','holm']])
display(detail.query("arm=='explore' and control=='random'").pivot(
    index=['engine','metric'],columns='budget',values=['matched','gap']))
"""),
('m',r"""
## 5 · GP calibration and timing

Compare each recorded predictive interval with the next observed objective at that same proposal. These are conditional diagnostics under adaptive selection. The coverage denominator excludes failed observations. Uniform probes separate deliberate exploration from selecting high expected improvement.

Wall time starts after common data setup. It includes GP fitting, acquisition, cache lookups and numerical probes. Strategy order rotates by date. At each budget take the shortest elapsed time across the four strategies, then compare the best fit loss affordable by this common cutoff. Independent audits occur afterwards. Shared-host scheduling and compilation affect total elapsed times. A high wall-to-CPU ratio can indicate contention or waiting. These timings cannot establish hardware-independent speedups.
"""),
('c',"""
for pct in (50,90,95):
    from scipy.special import ndtri
    check=pred.loss.notna()
    hit=(pred.loss-pred.mu).abs()<=ndtri((1+pct/100)/2)*pred.sd
    col=pred['covered'+str(pct)]
    assert col.isna().equals(~check)
    np.testing.assert_array_equal(hit[check],col[check].astype(bool))
display(pred.groupby(['engine','arm','mode']).agg(proposals=('slot','size'),observed=('loss','count'),
    coverage50=('covered50','mean'),coverage90=('covered90','mean'),coverage95=('covered95','mean')))
display(coverage[coverage.eligible].groupby('engine')[['setup','compilation','seconds']].median())
display(cost.assign(wall_cpu=cost.wall/cost.cpu).groupby(['engine','arm'])[
    ['wall','cpu','wall_cpu','pricing_seconds','acquisition_seconds','audit_seconds']].median())
display(detail.query("budget==100 and metric=='timed'")[['engine','arm','control','matched','gap','lo','hi']])
"""),
('m',r"""
## 6 · Scope and reproduction

Lower fit loss can coexist with worse held-out marks. Neither implies better hedging or lower tail risk. An apparent advantage over uniform sampling also needs to be read alongside the local solver, the different effective sample sizes and the time-matched sensitivity. Do not transfer a 2020–2022 vector to 2023.

For a complete rerun, install the parent requirements and C++ toolchain and restore the original stage 09 validation panels, stage 12 reference receipt and trial 14. From the repository root, use the commands below. The Python launcher honours SPX_PYTHON. Keep the original stage 12 reference in place even if replicating stage 12 in another directory. The release and input digests are deliberately fixed. Use an empty destination. The loop runs sequentially and can take hundreds of core hours. Parallel workers may each take a disjoint subset of IDs in separate directories. Collect exactly one verified file per ID under the new jobs directory before merging.

```sh
./python.sh -B extensions/tests/test_search13.py
work=extensions/rebuild13
for i in $(seq 0 2267)
do
    ./python.sh -B extensions/scripts/search13.py --out "$work" --ids "$i" || exit 1
done
./python.sh -B extensions/scripts/search13.py --out "$work" --merge
./python.sh -B extensions/scripts/search13.py --out "$work" --verify
```

Compare the rebuilt coverage and objective tables by date, engine, arm and budget. Failures and missing days must remain visible. Runtime-dependent endpoints, environment records, receipt hashes and floating-point search paths can differ. Use the opt-in audit below on a **complete** trace collection. It recomputes the pooled tables, resamples and status counts without refitting any model.
"""),
('c',"""
VERIFY_TRACES=False
if VERIFY_TRACES:
    from build_search13 import diagnostics
    trace_root=out  # change to root/'extensions/rebuild13' to audit a new run
    print(s.merge(trace_root,check=True))
    counts=diagnostics(trace_root)
    if trace_root==out:
        pd.testing.assert_frame_equal(counts,events)
    display(counts)
""")]


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--progress',action='store_true')
    args=cli.parse_args()
    if args.progress:
        build('13_search',cells+[('m','**Collection in progress.** No interim estimates are reported. Rerun the generator after all 2,268 tasks pass verification.')])
    else:
        out=s.OUT
        events=diagnostics(out).to_csv(index=False).encode()
        f=out/'events.csv'
        if not f.exists():
            s.publish(f,events)
        if f.read_bytes()!=events:
            raise ValueError('Changed diagnostics')
        build('13_search',[(kind,text.replace('__RECEIPT__',s.digest(out/'complete.json')).replace('__EVENTS__',s.digest(f))) for kind,text in cells+results])
