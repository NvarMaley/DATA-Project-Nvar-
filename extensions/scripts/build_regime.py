"""Render the ANN02 exploratory appendix. OpenAI Codex assisted."""
from render1213 import build

cells = [('m',r"""
# ANN02 · Does a Heston equation penalty help across 30 calibrated laws?

The [first physics-informed experiment](ANN01_pinn.ipynb) used one parameter vector. Here we ask whether its finding carries over to other Heston dynamics. For each calibration, **how much does adding the equation change call price error on new states?** Spot delta is the companion measure. A negative difference favours the equation penalty.

This exploratory appendix follows the original SPX study and ANN01. Their conclusions were visible at design time. The [protocol](../plans/ANN02_regimes.md) reuses the [chapter 17b roster](17b_regimes.ipynb). Neither network selection nor the original 2023 evaluation changes. All price labels here are synthetic. OpenAI Codex assisted with design, implementation and verification.

## 1 · Verify the experiment

Run the notebook from this directory or the repository root in a fresh Python 3.12 kernel. The [saved replay](../scripts/regime_summary.py) verifies the [design](../evidence/ann02/design.json), the [global freeze](../evidence/ann02/freeze.json), all checkpoint and input hashes, per-law receipts and summary tables. It recomputes the paired errors from predictions and the summaries from these comparisons. It reads saved diagnostic and timing records. Section 8 gives instructions for independently recomputing network outputs and derivatives, or rebuilding everything.
"""),
('c',"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from IPython.display import SVG, display

root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p/'extensions/scripts/regime_summary.py').is_file())
sys.path[:0] = [str(root/'src'), str(root/'extensions/scripts')]
import regime_summary as rs

folder = root/'extensions/evidence/ann02'
tables = rs.review(folder)
audit = tables['audit']
diag = tables['diagnostics']
assert len(audit)==30 and len(diag)==450 and diag.groupby('law_index').size().eq(15).all()
assert audit.scheduled.eq(1024).all() and audit.common.eq(audit.scheduled).all()
print('Verified laws', len(audit), '· fitted networks', len(diag))
print('Paired law–state observations', int(audit.common.sum()), '· distinct test coordinates', 1024)
print('Design SHA-256', rs.sha(folder/'design.json'))
print('Global freeze SHA-256', rs.sha(folder/'freeze.json'))
"""),
('m',r"""
## 2 · Which parameters change?

From 3,272 scheduled SPX sessions in 2010–2022, chapter 17b retained dates with admissible, jointly converged numerical fits and the exact previous session's VIX close. Within each of three VIX groups, eligible dates were split chronologically into ten consecutive strata. One date was drawn uniformly per stratum using PCG64 with seed sequence $[571071,g]$, where $g=0,1,2$. This selection predates the present question. The [selection replay](../scripts/select17b.py) checks the entire roster and its calibration receipts. Of the scheduled sessions, 2,960 met the rules. The calibration uses prices from the selected session itself. The prior VIX labels that session, but the full historical roster and same-day coefficients would be unavailable to a trader at the previous close. The design therefore supports a retrospective comparison conditional on successful fits. It cannot establish forecasting performance.

Each date supplies the guarded fit's mean-reversion speed $\kappa$, long-run variance $\theta$, volatility of variance $\xi$ and correlation $\rho$. The starting variance $v$ varies over the same synthetic states for each law. The fitted $v_0$ is shown only for context. A VIX label belongs to a calibration date. It is neither an input feature nor a realised volatility label for the synthetic states. Each model learns one law, so the test concerns unseen states under known coefficients.

The [numerical adapter](../scripts/regime_data.py) uses three independent scrambled Sobol designs shared across all 30 laws. Seeds 582011, 582012 and 582013 supply 16,384 training, 2,048 validation and 1,024 test states per law. The coordinates are $x=S/K\in[0.65,1.4]$, $v\in[0.01,0.16]$ and remaining years $\tau\in[30/365,0.75]$. Adaptive scalar Heston integration provides labels. We require ordinary and tighter integrations to agree within the numerical tolerances and satisfy price and delta bounds. Warnings trigger a comparison of two and four subdivisions, with recursion capped at depth four. An unresolved failure blocks a complete comparison.
"""),
('c',"""
labels = {-1:'All dates', 0:'Below 20', 1:'20 to <30', 2:'30 or more'}
import select17b
register = select17b.verify(full=True)
roster = register['dates']
eligible = sum(row['count'] for row in register['coverage'] if row['eligible'])
assert eligible == 2960
sessions = [row['day'] for row in select17b.rows('evidence/01/calendar.csv')
            if row['status'] != 'off_calendar' and '2010-01-01' <= row['day'] < '2023-01-01']
assert len(sessions)==3272
vix_close = {row['DATE']:float(row['CLOSE']) for row in
             select17b.rows('extensions/inputs/20b/vix_cboe.csv')}
for i,row in enumerate(roster):
    assert row['prior'] == sessions[sessions.index(row['date']) - 1] < row['date'] < '2023-01-01'
    assert row['vix'] == vix_close[row['prior']]
    with np.load(folder/f'{i:02}/train.npz',allow_pickle=False) as dev, np.load(
            folder/f'{i:02}/test.npz',allow_pickle=False) as reserved:
        assert all(name.startswith(('train_','val_')) for name in dev)
        np.testing.assert_array_equal(dev['train_law_params'],row['params'][1:])
        np.testing.assert_array_equal(reserved['law_params'],row['params'][1:])
        rs.ann.data.distinct(dev['train_x'],dev['val_x'],reserved['test_x'])
print('Reproduced date selection from',eligible,'eligible sessions and verified 60 calibration receipts.')
print('All 30 previous-session VIX labels agree. Within-law splits are disjoint at training precision.')
law = pd.DataFrame([dict(law_index=i, date=r['date'], prior=r['prior'], group=r['group'],
                         vix=r['vix'], stratum_size=r['size'], **dict(zip(
                         ['fitted_v0','kappa','theta','xi','rho'], r['params'], strict=True)))
                    for i,r in enumerate(roster)])
assert law.groupby('group').size().to_dict()=={0:10,1:10,2:10}
assert (law.prior < law.date).all() and law.date.is_unique
assert law.date.tolist()==audit.date.tolist()
display(law.round(5))
print('Support refers to the original supervised MLP. Counts below are law–state observations.')
display(audit.groupby('group')[['scheduled','common','in_support','out_of_support',
    'guarded_call_fallback','guarded_put_fallback']].sum().rename(index=labels))
print('Training bundle includes validation. Depth is a maximum. Refined panels count retries.')
display(audit[['date','train_refined_panels','train_max_depth','test_refined_panels','test_max_depth']])
"""),
('m',r"""
## 3 · Equation and paired interventions

With strike $K=100$, risk-free rate $r=0.03$ and dividend yield $q=0.015$, set $u=C/K$. Under the risk-neutral law, spot and variance have drifts $(r-q)S$ and $\kappa(\theta-v)$, diffusion coefficients $S\sqrt v$ and $\xi\sqrt v$, and instantaneously correlated shocks. Since $\tau=T-t$, $C_t=-Ku_\tau$ and $C_S=u_x$. Substitution in the discounted generator gives

$$R=u_\tau + ru -(r-q)xu_x-\kappa(\theta-v)u_v
-\tfrac12 v(x^2u_{xx}+2\rho\xi x u_{xv}+\xi^2u_{vv})=0.$$

At zero variance only the first-order terms and discounting remain. On the upper variance face we extend the equation as a finite-domain assumption. At expiry the target is $(x-1)^+$. At the left and right spot faces the respective targets are zero and the discounted approximation $4e^{-q\tau}-e^{-r\tau}$. The network transforms inputs to $(x/2-1,4v-1,2\tau-1)$. The physical mixed derivative therefore carries a factor of two. The [derivative controls](../tests/test_regime_train.py) include the discounted claim with terminal value $xv$ for all 30 sets of coefficients.

Each [law-specific fit](../scripts/regime_train.py) uses the [ANN01 trainer](../scripts/pinn_train.py) with four hidden layers of 128 tanh units. With $M$ denoting a mean squared error, the full loss is

$$M_{data}+M_{expiry}+\frac{M_{left}+M_{right}}{2}
+\lambda\left[M_{R,interior}+\frac{M_{R,0}+M_{R,0.5}}{2}\right].$$

| Arm | Terms active | Interpretation |
|---|---|---|
| data | Supervised call prices only | Label-only control |
| boundary | Supervision, expiry and both spot faces | Zero-equation control |
| pde0.1, pde1, pde10 | All terms with the indicated weight | **pde1 minus boundary** is primary |

The three seeds 571201–571203 pair the five arms by initialisation. The same random streams across laws and arms give common batches for each active term. Each Adam update uses 1,024 supervised examples drawn with replacement. Independent draws cover the wider box $[0,4]\times[0,0.5]\times[0,1]$ with 1,024 expiry states, 256 per active face and 4,096 interior states. The boundary arm has no variance-face residual. Adding spatial and payoff constraints changes both objectives and input coverage.

Each fit uses one CPU thread and 2,000 updates with cosine decay from 0.001 to 0.00001. The first minimum validation call price MSE over 80 checks selects the checkpoint. All 450 fits were sealed together before test evaluation. No test outcome selected a model, seed or weight.
"""),
('c',"""
arms = list(rs.ann.ARMS)
method_arm = dict(zip(rs.ann.MODELS, arms*3, strict=True))
assert diag.best_step.between(25,2000).all() and diag.best_step.mod(25).eq(0).all()
assert diag.groupby(['law_index','arm']).seed.nunique().eq(3).all()
print('Training budget', len(diag)*2000, 'updates and', len(diag)*80, 'validation checks')
print('Validation MSE is in squared normalised price units.')
display(diag.groupby('arm').agg(fits=('method','size'), earliest=('best_step','min'),
    median_step=('best_step','median'), final_step=('best_step','max'),
    median_mse=('val_mse','median')).reindex(arms).round(9))
"""),
('m',r"""
## 4 · Primary paired comparison

The [evaluation](../scripts/regime_eval.py) uses the intersection of finite call and put values and deltas across 21 methods. It retains estimates outside economic bounds. For law $d$, seed $s$ and state $i$, let $e_{dsi}^{a}$ be the absolute difference between the model's call price and the tight scalar price in currency units. We average within seed, then within date,

$$D_{ds}=\frac{1}{n_d}\sum_i (e_{dsi}^{pde1}-e_{dsi}^{boundary}),\qquad D_d=\frac13\sum_s D_{ds}.$$

The second panel repeats this calculation for dimensionless spot delta. Each row shows one date. The diamond is its three-seed average and the line spans the three individual estimates. The span describes initialisation sensitivity. It is not a confidence interval. Negative values favour the equation term.
"""),
('c',"""
dates = tables['dates']
groups = tables['groups']
contrasts = tables['contrasts']
primary = dates.query("comparison=='primary' and subset=='all' and side=='C'").copy()
ranges = tables['seed_ranges'].query("comparison=='primary' and subset=='all' and side=='C'")
primary = primary.merge(ranges[['law_index','price_min','price_max','delta_min','delta_max']],
                        on='law_index',validate='1:1').sort_values(['group','date'])
assert len(primary)==30 and primary.seeds.eq(3).all()
assert all((primary[k+'_min']<=primary[k+'_gap']+1e-12).all() and
           (primary[k+'_max']>=primary[k+'_gap']-1e-12).all() for k in ('price','delta'))
"""),
('c',"""
def paired_chart(frame):
    ink, muted = '#153446', '#486575'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 1010" width="940" role="img">',
           '<title>Change in mean absolute error for 30 fitted laws, equation weight one minus boundary</title>',
           '<rect width="940" height="1010" fill="#ffffff"/>',
           f'<g font-family="sans-serif" font-size="13" fill="{ink}">']
    def text(x,y,s,anchor='start',size=13,colour=ink,bold=False):
        weight='bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{colour}" font-weight="{weight}">{s}</text>')
    text(16,25,'Effect of adding the equation term  ·  change in call MAE',size=18,bold=True)
    text(16,47,'Diamond   three-seed mean      Line   seed range      Negative   smaller error with the penalty',colour=muted)
    text(16,75,'Calibration date',bold=True)
    text(182,75,'VIX','end',bold=True)
    axes = [('price',360,'Price  ·  currency units',566), ('delta',724,'Spot delta',928)]
    for i,r in enumerate(frame.itertuples()):
        y = 135+26*i+32*(i//10)
        if i%10==0:
            svg.append(f'<rect x="10" y="{y-46}" width="920" height="24" fill="#eaf2f6"/>')
            text(17,y-29,['Prior VIX below 20','Prior VIX from 20 to below 30','Prior VIX of 30 or more'][r.group],bold=True)
        if i%2:
            svg.append(f'<rect x="10" y="{y-12}" width="920" height="24" fill="#f7fafb"/>')
        text(16,y+4,r.date)
        text(182,y+4,f'{r.vix:.2f}','end',colour=muted)
    for metric,centre,title,edge in axes:
        limit=max(1e-8,float(abs(frame[[metric+'_min',metric+'_max']].to_numpy()).max())*1.08)
        text(centre,75,title,'middle',bold=True)
        text(edge,75,'Mean','end',bold=True)
        for g in range(3):
            top=122+292*g
            svg.append(f'<path d="M{centre},{top}v260" stroke="#93a9b3" stroke-dasharray="3 3"/>')
        for i,r in enumerate(frame.to_dict('records')):
            y=135+26*i+32*(i//10)
            lo,hi,m=[r[metric+'_'+s] for s in ('min','max','gap')]
            x0,x1,xm=[centre+139*v/limit for v in (lo,hi,m)]
            colour='#00716d' if m<0 else '#a34421' if m>0 else muted
            svg.append(f'<path d="M{x0},{y}H{x1}" stroke="{colour}" stroke-width="2.4" stroke-linecap="round"/>')
            svg.append(f'<path d="M{xm},{y-5}l5,5 -5,5 -5,-5z" stroke="#fff" fill="{colour}"/>')
            text(edge,y+4,f'{m:+.4f}','end',colour=colour)
        for pos in (-1,0,1):
            text(centre+pos*139,989,f'{pos*limit:.3g}','middle',colour=muted)
    return SVG(''.join(svg+['</g></svg>']))

display(paired_chart(primary))
"""),
('m',r"""
## 5 · Do a few dates drive the average?

Each group mean gives equal weight to ten dates. The overall mean gives each date weight $1/30$, so each VIX group receives one third regardless of its historical frequency. Counts classify the signs of unrounded **date means**, including exact ties. Averages of seed-specific differences remain paired. The [seed-level contrasts](../evidence/ann02/summary/contrasts.csv) retain the individual differences.

The leave-one-date-out range recomputes each mean after dropping one date in turn. We separately remove every represented calendar year from the pooled sample and the high-VIX group. Each remaining date has equal weight, so the composition of the pooled sample can change. These sensitivity checks address concentration in a few episodes. They do not supply sampling intervals.
"""),
('c',"""
def primary_only(frame):
    return frame.query("comparison=='primary' and subset=='all' and side=='C'").copy()

def named(frame):
    return frame.assign(group=frame.group.map(labels))

print('Call MAE differences at weight 1 relative to the boundary control')
display(named(primary_only(groups)).drop(columns=['subset','side','comparison']).round(6))
yearly = primary_only(tables['years'])
assert yearly[['n_low','n_mid','n_high']].sum(axis=1).eq(yearly.dates).all()
display(named(yearly).pivot(index=['group','omitted_year','dates','n_low','n_mid','n_high'],
                            columns='metric',values='mean').round(6))
print('Date-level averages and all three paired seed differences')
paired = primary_only(contrasts).pivot(index='law_index',columns='seed',values=['price_gap','delta_gap'])
paired.columns = [f'{metric}_{seed}' for metric,seed in paired.columns]
display(primary[['date','vix','law_index','price_gap','delta_gap']].set_index('law_index')
        .join(paired,validate='1:1').round(6))
"""),
('m',r"""
## 6 · Other weights, benchmarks and coverage

The table compares each positive weight against the same boundary arm. The boundary minus data contrast measures the combined change from payoff and spatial constraints. Every comparison is reported, including adverse results. Common random numbers improve comparability, while shared coordinates and seeds induce dependence across laws.

The original supervised model, trial 14, learned many different Heston laws under a different budget. Homogeneity maps $(S,K)=(100x,100)$ to $(2500,2500/x)$ and preserves spot delta. We distinguish states within and beyond that model's training box. The split concerns **trial 14**, even when shown for the new models. The scalar reference defines zero error by construction. Guarded Heston can fall back to adaptive quadrature. The finite-difference solver uses three successively refined grids of $(80,40,40)$, $(160,80,80)$ and $(320,160,160)$ intervals in log spot, variance and time.

For neural models fitted here, puts follow from $p=u-xe^{-q\tau}+e^{-r\tau}$ and $p_x=u_x-e^{-q\tau}$. Put parity is consequently an identity check. Numerical Heston calls and puts share complementary probability formulas. The original MLP and grid solver evaluate the two sides separately. We count joint price and delta admissibility for each side. Finite coverage alone cannot establish economic validity.
"""),
('c',"""
pooled = groups.query("group==-1 and side=='C'")
display(pooled.pivot(index=['subset','comparison'],columns='metric',
                     values=['mean','negative','positive','ties']).round(6))
display(named(groups.query("subset=='all' and side=='C' and group>=0")).pivot(
    index=['group','comparison'],columns='metric',values=['mean','median','minimum','maximum']).round(6))

def with_arm(frame):
    return frame.assign(arm=frame.method.map(method_arm).fillna(frame.method))

metrics = with_arm(tables['metrics'])
coverage = with_arm(tables['coverage'])
order = [*rs.ann.BASE,*arms]
print('Mean MAE over dates and, for each trained arm, its three seeds')
price_delta = metrics.groupby(['arm','subset','side'])[['price_mae','delta_mae']].mean()
display(price_delta.xs('C',level='side').unstack('subset').reindex(order).round(8))
display(price_delta.xs('P',level='side').unstack('subset').reindex(order).round(8))
print('Mean number of states per law and model. Parity columns show the worst absolute gap.')
display(coverage.query("subset=='all'").groupby('arm').agg(
    scheduled=('scheduled','mean'), finite=('finite','mean'), paired=('common','mean'),
    legal_calls=('call_legal','mean'),legal_puts=('put_legal','mean'),
    price_parity=('parity_max','max'),delta_parity=('delta_parity_max','max')).reindex(order).round(9))
"""),
('m',r"""
## 7 · Diagnostics, computational budget and interpretation

Fresh scrambled Sobol streams 582014–582019 provide 4,096 interior points and 1,024 points for each of expiry, the two spot boundaries and the two variance faces. We evaluate the operator for each date's coefficients. Residuals are in normalised price per year. The payoff and spot-face discrepancies are in $C/K$. The finite-difference checks compare the network's spot derivative with central differences in $x$ at $h=10^{-4}$ and $5\times10^{-5}$. Small discrepancies show internal consistency without establishing closeness to the economic solution.

The first table averages model-specific RMS values. The second reports worst absolute discrepancies over all checkpoints retained for evaluation. Timing is for one recorded batch per method and law. Scalar integration includes both tolerances. The grid solver constructs surfaces for both sides. Neural inference excludes fitting and loading, and the appendix models reuse call predictions for puts. Training time includes validation. Parallel processes can overlap. Adding their durations does not recover elapsed project time. Differences in hardware and workload prevent a general speed claim.
"""),
('c',"""
faces = ['interior','payoff','left','right','zero','upper']
display(diag.groupby('arm')[[k+'_rms' for k in faces]].mean().reindex(arms).round(8))
display(diag.groupby('arm')[[k+'_max' for k in faces+['fd','fd_half']]].max().reindex(arms).round(9))
timing = with_arm(tables['timing'])
fits = timing[timing.method.isin(rs.ann.MODELS)]
assert len(fits)==450 and fits.threads.eq(1).all()
display(fits.groupby('arm').agg(fits=('method','size'),median_seconds=('train_seconds','median'),
    total_seconds=('train_seconds','sum'),cpu_seconds=('cpu_seconds','sum'),
    peak_process_MiB=('peak_rss_mib','max')).reindex(arms).round(3))
display(timing.groupby('arm').agg(batches=('method','size'),scope=('scope','first'),
    median_seconds=('inference_seconds','median'),minimum=('inference_seconds','min'),
    maximum=('inference_seconds','max')).reindex(order).round(6))
"""),
('m',r"""
### What changed across laws?

**The penalty reduced the equation residual but increased both errors on every date after averaging the three seeds.** At weight 1, call price MAE rose from 1.3696 to 1.6462 currency units at strike 100. The paired increase was 0.2766 for price and 0.03128 for delta. The mean price gap was 0.3253 in the low VIX group, 0.3026 in the middle group and 0.2018 in the high group. Omitting one calendar year at a time left the pooled price gap between 0.2670 and 0.2944. Within the high group it remained between 0.1720 and 0.2365. These ranges describe sensitivity to the sample.

The date averages hide exceptions. Of 90 paired seed comparisons, five favoured the equation for price and five for delta. Four favoured it for both. The mean delta gap was larger outside the original MLP box (0.05736) than inside (0.02634). All 30,720 law–state pairs remained available. At weight 1 only 684 of 1,024 calls on average satisfied both price and delta bounds, compared with 623 for the boundary arm. A method can meet bounds more often while missing the reference by more.

The mean interior RMS residual fell from 0.5183 to 0.0140. Meanwhile, the payoff RMS error rose from 0.01972 to 0.02475. The boundary arm itself raised price MAE by 1.0627 relative to the data-only arm. Much of the loss of accuracy thus preceded the addition of the operator. Weights 0.1 and 10 also increased mean price error relative to the boundary arm. These findings support a trade-off at this budget. A small differential equation residual alone is insufficient evidence of an accurate price or hedge ratio.

For context, the frozen MLP's call price MAE was 0.0619, and grid refinement reduced the independent solver's mean error from 0.01257 to 0.00417 and 0.00191. Guarded integration used 744 fallbacks per side. Its close agreement with the reference partly reflects shared integration routines. No trading decision changes here. Training used Linux CPUs and PyTorch 2.7.1, totalling 28.54 CPU hours. Evaluation used macOS with PyTorch 2.7.0 and an independent NumPy check.

**Limits.** Selection requires joint numerical convergence. The thirty dates represent unequal time strata, and several may reflect the same market episode. Shared coordinates and seeds exclude an independent-row interpretation. The exercise tests a particular finite training budget, loss scaling, box and boundary approximation. It does not identify a causal VIX effect, a generally best penalty weight, or any realised hedging benefit.

## 8 · Reproduction

For quick replay use the [base dependencies](../../requirements.txt) and run all cells. The summary includes complete [metrics](../evidence/ann02/summary/metrics.csv), [coverage](../evidence/ann02/summary/coverage.csv), [date means](../evidence/ann02/summary/dates.csv), [group estimates](../evidence/ann02/summary/groups.csv), [omitted years](../evidence/ann02/summary/years.csv), [quadrature and fallback counts](../evidence/ann02/summary/audit.csv), [diagnostics](../evidence/ann02/summary/diagnostics.csv) and [timings](../evidence/ann02/summary/timing.csv). The original law folders 00 through 29 contain the training histories and prediction arrays. Verify all dates with the first command. The optional loop also recomputes the network outputs and diagnostics using NumPy, without training.

~~~sh
export SPX_PYTHON="$(command -v python)"
base=extensions/evidence/ann02
./python.sh -B extensions/scripts/regime_summary.py --root "$base" --verify
for i in $(seq 0 29)
do
    ./python.sh -B extensions/scripts/regime_eval.py --root "$base" --index "$i" --verify || exit 1
done
~~~

For a full numerical reconstruction start from the repository root on Linux or macOS. Use Python 3.12, a C++17 compiler, a local filesystem supporting locks and hard links, and the [PyTorch requirements](../requirements-18.txt). Allocate a fresh output directory outside the evidence tree. The [driver](../scripts/regime_rebuild.py) rebuilds labels and registrations, trains each model, verifies all checkpoints before opening test inputs, evaluates every law and verifies the aggregate. A full single-process rebuild can take many hours. Restart the same command after interruption to resume at verified file boundaries. Never overwrite the published results.

~~~sh
export SPX_PYTHON="$(command -v python)"
./python.sh -B -m unittest discover -s extensions/tests -p 'test_regime_*.py'
./python.sh -B extensions/scripts/regime_rebuild.py --root runs/ann02_replication
./python.sh -B extensions/scripts/regime_summary.py --root runs/ann02_replication --verify
~~~

Compare laws, states, denominators and unrounded errors before comparing summaries. Solver warnings, floating-point reductions, training paths, hashes and timings may vary by environment. A reconstruction uses the same design and cannot supply independent new evidence.
""")]

if __name__=='__main__':
    build('ANN02_regimes',cells)
