"""Build the SPY study. Do not infer missing model outputs. OpenAI Codex assisted."""
import argparse
from render1213 import build

cells=[
('m',r"""# 19 · American exercise under a lagged dividend scenario
**Separate exercise study · ADA 3, 6 and 10** | SPY is a physically delivered American ETF option. The main study remains about European index options.

How well can calibrated classifiers reproduce a theoretical early-exercise decision? Compare boosted trees and a sparse Gaussian process against never exercising. The target is the dollar opportunity cost of a **single** choice at the close. We have no record of holder decisions, historical exercise notices, individual assignment or verified deliverables. No result here measures realised policy profits.

### Review and reconstruction
Run all for the saved audit. For full reconstruction install `extensions/requirements-19.txt`, use Python 3.12 and a C++17 compiler, then set `REBUILD=True` in the first cell and point `SPY_RAW` at the `spy` directory of the [preservation mirror](https://github.com/anahatsingh-ui/options-dataset-hist/tree/37f6c456fe1a4775c875673fb8ef907d5cd2fd66/spy) at the pinned revision. Alternatively, from the project root use

```bash
git clone --filter=blob:none --no-checkout https://github.com/anahatsingh-ui/options-dataset-hist.git runs/market19
git -C runs/market19 checkout 37f6c456fe1a4775c875673fb8ef907d5cd2fd66 -- spy
./python.sh extensions/scripts/rebuild19.py --raw runs/market19/spy --out runs/rebuild19 --workers 2
```

This is a numerical reconstruction from the audited market clock. The command verifies all 19 raw file digests, uses the supplied rate and share clock, constructs monthly labels on the full eligible universe and checks the validation freeze before evaluation. The worker count controls monthly parallelism. Classifier threads are capped at the smallest detected native pool size to avoid resizing OpenBLAS upwards. The project launcher starts these pools at one thread. For up to five classifier threads on Linux with OpenBLAS, set both OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 5 before starting Python directly and use five workers. Detection depends on the numerical backend. On systems with MKL or Accelerate also set MKL_NUM_THREADS or VECLIB_MAXIMUM_THREADS as appropriate. Thread counts can affect wall time and floating-point rounding. A full reconstruction is compute intensive and needs several GB of temporary storage. OpenAI Codex assisted with implementation and review."""),
('c',"""from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from IPython.display import display
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'extensions/scripts').is_dir())
sys.path[:0]=[str(root/'src'),str(root/'extensions/scripts')]
import review19 as review
from render1213 import chart
REBUILD=False
SPY_RAW=root/'runs/market19/spy'
dest=review.OUT
print('Mode','full numerical reconstruction' if REBUILD else 'saved evidence')"""),
('m',"""### 1 · Population and market calendar
Use Philipp D. Dubach’s 2008–2025 SPY archive through 12 December 2025. Annual files are scanned separately in `spy19.annual`. The basic mask requires positive strike and bid, an ordered ask, recognised side and non-expired quote. It is only the first eligibility check. Reconcile standard identifier components, quote dates and unique side keys. Record missing chains, without filling them.

The 2023 embargo excludes all option decisions and labels for that year. Earlier underlying levels, cash histories and interest rates are available to later decisions. Expiries that cross from training into validation or from validation into the embargo are purged. Evaluation includes theoretical marks on live contracts and flags right censoring."""),
('c',"""years,overlap,missing,extra=review.audit()
display(years)
print('Missing quote days',missing,'· off-calendar dates',extra)
chart(dict(zip(years.year.astype(str),years.basic/1e6)),'SPY basic eligibility','Millions of contract-day observations, including embargo for this audit only')"""),
('m',r"""### 2 · Independent file comparison
The [HistoricalData.net samples](https://historicaldata.net/samples.html) supply another file set for July–December 2022. Join raw share closes and ex cash on date. Compare options on date and standard identifier. Reference eligibility requires positive bid and ordered ask. Source systems may overlap, so agreement is a check on extraction and units. See `overlap19.check`. The source package and helper in `spy19.py` retain byte-level provenance. Check the unmatched key explicitly."""),
('c',"""display(pd.Series(overlap,name='Observed value').to_frame())
assert overlap['valid']-overlap['matched']==1
print('Exact bid and ask matches',overlap['equal_bid_and_ask'])"""),
('m',r"""### 3 · Observation clock
Use raw ETF levels. The ex-cash total return is $\log[(S_t+D_t)/S_{t-1}]$. Estimate volatility from 21 **prior** returns with sample SD and annualise by $\sqrt{252}$. Approximate the flat continuous rate by the prior available [GSW one-year zero yield](https://www.federalreserve.gov/data/nominal-yield-curve.htm). These rates are historical research series with possible revisions. Never invert the target American quote to construct volatility.

The 2022 overlap does not certify any earlier or later calendar year. The archive lacks time-stamped notices proving when each cash amount became known. This blocks a strict historical exercise study. The scenario uses the last **previous** cash amount from the same quarter for future quarterly events. Roll regular third Fridays to the preceding session for Good Friday and Juneteenth. Assume immediate payment. An ex date at today's close has already passed. Check exceptional observed expiries outside the calendar and keep unresolved ones out of the decision set. Dates past the observation cutoff follow the model calendar only. Even with standard identifiers and no recorded split, the assumed 100-share multiplier is a convention."""),
('c',"""clock=review.p.clock()
for key in ['rate_day','vintage1','vintage2','vintage3','vintage4']:
    assert (clock[key]<clock.index).all()
display(clock.iloc[[0,1000,-1]].T)
print('Maximum historical rate age in days',clock.rate_lag.max())
print('Verified notice vintages',years.verified_cash_notices.sum())"""),
('m',r"""### 4 · Continuation and exercise
Between dividends evolve the value using
$$V_\tau=\tfrac12\sigma^2 S^2 V_{SS}+r S V_S-rV.$$
Use projected implicit Euler in log spot. Align the 100, 200 and 400 node and time-step grids on the next decision and cash jumps. Holding today prevents exercise until the next close. After that, exercise is approximated at all numerical steps, including between trading closes. Immediately after the last cum-dividend close, map spot to $\max(S-D,0)$ by interpolation. The immediate exercise comparison occurs on the cum side of this jump. Approximate the lower boundary using the zero-stock value. The latter can overstate continuation for a zero-stock put during the first no-exercise interval. Keep boundary flags and do not treat the tolerance as a certified error bound.

Define $g=I-C_{400}$ using intrinsic value $I$, and $u=\max(0.01,|C_{400}-C_{200}|)$. Exercise for $g>u$, continue for $g<-u$, retain indifference for $|g|\le u$. Record solver failures separately. The one-step regret is $100|g|$ for disagreement with the theoretical action and zero for agreement. The numerical controls include no-dividend calls, European lower bounds, exact dividend timing and puts. See `extensions/tests/test_fd19.py`."""),
('c',"""if REBUILD:
    import rebuild19
    dest=rebuild19.rebuild(SPY_RAW,root/'runs/rebuild19',workers=2)
print('Months outside the embargo',len(review.p.MONTHS))
print('Cum-dividend example',review.p.dates('2008-03-19','2008-03-22'))
print('Execution source identifiers',review.p.proof())""")]
classified=[
('m',"""#### From market quotes to decision labels

Each contract-day enters one branch of the filtering sequence. First remove quotes that fail basic eligibility, then observations without a usable trading session. Resolve expiration, remove contracts with no positive exercise horizon and purge maturities spanning sample boundaries. Check the monthly totals against the original daily audit and the input hashes of all three classifier stages. The 2023 embargo is absent from this table.

Among accepted rows, distinguish numerical failures, unresolved choices within the tolerance band, clear continuation and clear exercise. Exercise frequency below is conditional on a clear decision. A low rate can make accuracy misleading. The separately reported ambiguous share measures the scale of the selection problem. Worker seconds sum elapsed solver jobs, including input and output, and depend on hardware and concurrency."""),
('c',"""monthly=review.monthly(dest)
by_phase=monthly.groupby('phase',sort=False).sum(numeric_only=True)
by_phase['clear']=by_phase.hold+by_phase.exercise
by_phase['exercise_pct_clear']=100*by_phase.exercise/by_phase.clear
by_phase['ambiguous_pct_accepted']=100*by_phase.ambiguous/by_phase.accepted
display(by_phase.T)
annual=monthly.groupby(monthly.index.str[:4]).sum(numeric_only=True)
chart((100*annual.ambiguous/annual.accepted).to_dict(),'Numerically ambiguous decisions','Percent of accepted contract-days by year, excluding the embargo')"""),
('m',r"""### 5 · Paired classification and validation freeze
See [the fixed classification protocol](../plans/19-classification.md) and `learn19.py`. Fit on clear decisions with actual prevalence. The features are known scenario inputs. They exclude the solver margin, future quotes, decision, censoring and eventual dividends. Fit the transformations separately in each fold. Use forecasts from 2016–17 after fitting through 2015, and from 2018–19 after fitting through 2017. Use these out-of-fold scores for logistic recalibration. Then fit both models through 2019.

The booster minimises binary log loss with 200 depth-three trees. The logistic GP uses 512 inducing inputs, a whitened Gaussian approximation, five full Jaakkola–Jordan updates and 20-node Gauss–Hermite predictive integration. This is a fixed numerical budget. Check the variational bound instead of assuming convergence.

Choose each side-specific action threshold by total validation regret over 2020–22. A threshold above one means never exercise. Keep the higher threshold on a tie. This decision rule weights contracts. The headline evaluation separately gives each session equal weight. The evaluation reads the exact validation receipt before accessing 2024–25 labels."""),
('c',"""tables=review.classifiers(dest)
model=json.loads((dest/'train/models.json').read_text())
display(pd.read_csv(dest/'train/oof_counts.csv'))
display(pd.DataFrame(model['fold']).drop(columns='gp'))
steps=pd.DataFrame([dict(last=fold['last'],**step) for fold in model['fold'] for step in fold['gp']])
display(steps)
for last,g in steps.groupby('last'):
    assert list(g.epoch)==list(range(1,6)) and (np.diff(g['bound'])>=-1e-5).all()
    print('Fit through',last,'· final change in variational mean',round(g.delta.iloc[-1],3))
print('An improving bound over five updates does not establish convergence.')
print('Frozen decision thresholds',json.loads((dest/'freeze/thresholds.json').read_text()))
print('Validation SHA-256',review.p.digest(dest/'freeze/receipt.json'))
display(tables['freeze']['summary'].query("mask=='clear'"))"""),
('m',r"""### 6 · Coverage and operating points
Sides −1 and +1 denote puts and calls. Include the total number of ambiguous and numerically invalid rows along with known raw-feature support violations. Never count an absent class as proof of accuracy. The Brier score averages $(p-y)^2$. Precision and recall are undefined when the relevant denominator is zero. The threshold curve and binned reliability estimates use the evaluation data only for description. Plot precision against recall at thresholds spaced by 0.001 and at the frozen decision threshold. Omit undefined points, including the marker when no exercise is predicted."""),
('c',"""e=tables['evaluate']
display(e['coverage'].groupby(['side','decision']).sum(numeric_only=True))
display(e['summary'].query("mask=='clear'"))
display(e['reliability'].query("mask=='clear' and method!='never' and n>0"))
display(e['pr'].query("mask=='clear' and method!='never' and cut in [0.1,0.25,0.5,0.75,0.9]"))
review.precision_recall(e)
q=e['summary'].query("mask=='clear'")
chart({('Call' if row.side==1 else 'Put')+' · '+row.method:row.regret_mean for row in q.itertuples()},'One-step decision regret','USD per eligible contract, quote weighted')"""),
('m',"""### 7 · Paired inference
The primary table averages daily mean regret differences. Use 2,000 paired year-stratified moving-block draws, retaining short runs as intact blocks and avoiding jumps across gaps. Compare 5, 10 and 20 sessions. Apply Holm adjustment to three method contrasts on both sides per period, mask, weighting and block length. The detailed CSV also reports calendar-year and quote-weighted estimates. Intervals condition on this forecast convention and these trained models."""),
('c',"""t=e['contrasts']
show=t[(t.period=='all')&(t.weighting=='session')]
display(show[(show['mask']=='clear')|(show.block==5)])
for row in show[(show['mask']=='clear')&(show.block==5)&(show.control=='never')].itertuples():
    print(('Call' if row.side==1 else 'Put'),row.method,'minus never in USD per contract',
          round(row.gap,5),'95% interval',round(row.lo,5),round(row.hi,5))"""),
('m',"""### 8 · Where the exercise rule breaks down

Check the support of the fitted inputs before reading a pooled average. Compare the largest training spot encoded in feature three with the range on actual evaluation dates. Count distinct dates with any clear call exercise label and measure the share of total session-weighted regret concentrated on the ten most costly sessions. The concentration check describes the realised errors and does not select a policy."""),
('c',"""coverage=e['coverage']
with np.load(dest/'train/fit2019.npz',allow_pickle=False) as fitted:
    top=np.exp(fitted['xmax'][2])
spot=clock.loc[coverage.date.unique(),'close']
print('Training maximum and evaluation range in USD',top,spot.min(),spot.max())
print('Outside at least one training range',coverage.outside.sum(),'of',coverage.n.sum())
calls=e['daily'].query("mask=='clear' and side==1 and n>0")
for method,a in calls.groupby('method'):
    daily=a.regret/a.n
    print(method,len(a),'sessions,',int((a.tp+a.fn>0).sum()),'with positive labels,',
          int(a.fp.sum()),'false positives, top-ten regret share',round(daily.nlargest(10).sum()/daily.sum(),3))
display(t[(t.period!='all')&(t.block==5)&(t.weighting=='session')&(t['mask']=='clear')&
          (t.control=='never')][['period','side','method','gap','lo','hi','holm']])"""),
('m',"""### Interpretation of the recorded evaluation

All 4,313,868 observations fall outside the training range in at least one feature. Spot alone explains this flag. The training maximum was USD 322.94 and the evaluation minimum was USD 467.28. The comparison measures extrapolation. No attempt was made to remove a feature or retune a threshold in response.

For clear puts, the trees and GP reduced mean one-step regret relative to never exercising by about USD 1.20 and USD 0.80 per contract respectively, with equal weight per session. The GP minus tree difference was USD 0.40, with a five-session 95% interval from −0.07 to 0.72 and a Holm-adjusted p-value of 0.057. The evidence does not establish a put winner between the two learners. The tree comparison with never exercising is also less precise in 2025 alone.

For clear calls, regret increased by USD 0.55 for trees and USD 9.24 for the GP. Only seven of 490 sessions contained any positive call labels. False exercise decisions were costly even though the probability scores appeared small in absolute terms. Restricting the comparison to uncensored contracts reduces the differences to USD 0.06 and USD 2.63, with adjusted p-values of 0.656 and 0.060. This sensitivity and the concentration of exercise dates limit inference about other years. Including ambiguous rows preserves the direction of the pooled comparisons under the chosen sign convention.

### Scope of the conclusion
This exercise asks how accurately a classifier can imitate a numerical decision. It cannot establish that a holder could have acted on these exact distributions. Future dividend surprises, transaction frictions, broker-specific exercise cutoffs and actual adjusted deliverables remain unobserved. Keep the evidence separate from inferences on European SPX pricing or hedge losses.""")]

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--complete',action='store_true')
    args=cli.parse_args()
    if args.complete:
        cells.extend(classified)
    else:
        cells.insert(1,('m','**Interim audit.** The solver panel is still being assembled. No fitted classifier, ranking or evaluation is reported in this snapshot.'))
    build('19_spy',cells)
