"""Render chapter 17b from a completed result only. OpenAI Codex assisted."""
from render1213 import build
import merge17b as m


CELLS = [
('m',r"""
# 17b · Does the hedge ranking persist across calibrations?

On [1 February 2023](../../notebooks/17_confirmation.ipynb) the MLP minus optimised Heston ES95 gap was −240.60 USD on 29,603 matched paths, with a paired 95% interval [−255.82, −224.78]. A [covariance hedge](../notebooks/17_controls.ipynb) changed that ranking. Here we repeat the hedge experiment under 30 fitted risk-neutral models from 2010–2022. We ask whether the direction persists within three groups defined by the previous session's VIX close.

**Exploratory analysis.** Earlier results were known when we wrote [the plan](../plans/17b.md). These additional simulations cannot change the G1 result. The search in chapter 13 and the portfolio attribution in chapter 21 determine execution order only. Their estimates and the calibration sensitivity results do not enter the selection or simulation. No new network was trained.

Run all cells in a fresh Python 3.12 kernel from the project root or notebook directory. The compact check authenticates the selected inputs and saved records, recomputes the estimates from path losses and recomputes intervals from the archived paired draws. The last section gives the optional numerical reconstruction. OpenAI Codex assisted with implementation, analysis and documentation.
"""),
('c',"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from IPython.display import display, SVG
root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p/'extensions/scripts/merge17b.py').is_file())
sys.path[:0] = [str(root/'src'), str(root/'extensions/scripts')]
import merge17b as m

assert m.digest(m.OUT/'result/complete.json') == '__COMPLETE__'
gate, blocks, tables = m.review()
dates = pd.DataFrame(gate['dates'])
coverage = pd.DataFrame(gate['coverage'])
policies, comparisons, groups, omissions, reversals = [tables[key] for key in m.TABLES]
assert coverage['count'].sum() == 3272 and len(blocks) == 3600 and len(dates) == 30
print('Verified job records', len(blocks), 'across', len(dates), 'calibrations')
print('Largest reconstructed cash discrepancy in the block records (USD)', blocks.cash_error.max())
print('Summed block hours, excluding compilation', round(blocks.seconds.sum()/3600, 2))
print('Block statuses')
display(blocks.groupby(['group','status']).size().rename('blocks').to_frame())
"""),
('m',r"""
## 1 · Which sessions could be selected?

The [selection script](../scripts/select17b.py) takes the VIX close on the exact preceding scheduled SPX day, starting with 31 December 2009. A missing value stays missing. Group −1 means unavailable, group 0 below 20, group 1 from 20 to below 30, group 2 at least 30. The comparison against the archived 2020–2022 convention records date, value and group differences in that order.

Both baseline fits must have converged within the admissible box. This selects a subset of historical sessions. A high exclusion rate in a volatility group may remove its hardest calibrations. Inspect exclusions before interpreting the selected dates.

Within each group, order eligible dates and split them into ten consecutive strata of nearly equal size with NumPy array_split. Choose one date per stratum uniformly using PCG64 with SeedSequence([571071, group]). Save every identity before starting the simulations. Do not replace a failed date. The [dated register](../evidence/17b/gate.json) includes the fit hashes and all five parameters. Spacing is measured in calendar days.
"""),
('c',"""
print('Prior-date, close and group differences vs chapter 09', gate['lag_audit'])
print('Missing labels', coverage.loc[coverage.group.eq(-1), 'count'].sum())
for column in ('scalar','guarded','eligible'):
    display(coverage.pivot_table(index=['year','group'], columns=column, values='count', aggfunc='sum', fill_value=0))
assert dates.date.is_monotonic_increasing and dates.date.is_unique
assert dates.groupby('group').size().tolist() == [10]*3
for g, frame in dates.groupby('group'):
    assert frame.stratum.tolist() == list(range(10))
    assert frame['size'].sum() == coverage.loc[coverage.eligible & coverage.group.eq(g), 'count'].sum()
dates['previous_gap'] = pd.to_datetime(dates.date).diff().dt.days
dates['within_group_gap'] = dates.groupby('group').date.transform(lambda x: pd.to_datetime(x).diff().dt.days)
display(dates[['date','prior','vix','group','stratum','size','previous_gap','within_group_gap','seeds']])
display(pd.DataFrame(dates.params.tolist(), columns=gate['order'], index=dates.date).round(6))
"""),
('m',r"""
## 2 · Compare identical simulated paths within a date

Use one short European call with spot and strike 2,500, maturity 30 calendar days and USD 100 per index point. Funding is 3%, dividend carry 1.5% and transaction costs one basis point on every trade including liquidation. Within a date, all five rules use the same guarded fit and initial scalar premium. The only market inputs that vary across experiments are the fitted parameters. The simulation does not replay the historical index level.

The [worker](../scripts/hedge17b.py) uses 30 log-spot steps with full-truncation Euler variance dynamics, retaining raw variance for the next update. For valuation take the nonnegative part. Rebalance daily, finance cash, credit dividends on the beginning position, liquidate and pay the option payoff. Positive net loss is adverse. Financed fees include accrual to expiry. A per-block cash check compares independent ledger expressions and reconciles the difference between net and gross loss within USD 0.000001.

Classical Heston is scalar integration. The guarded engine falls back to the same integration routine with tighter settings. The MLP uses frozen trial 14. The local diffusion projection holds
$$h=V_S+\rho\xi V_v/S.$$
It offsets instantaneous covariance with spot shocks. At zero variance we adopt the right-hand limit. Estimate the variance derivative by a forward difference with step $10^{-6}$ (projection1) and repeat at $2\times10^{-6}$ (projection2). Keep all positions unbounded. A difference between these two numerical estimates checks sensitivity to the step, without proving convergence or optimality.

For chronological index $d$ starting at zero and stream $j=0,1,2$, seed $571100+3d+j$ supplies 10,000 paths. The 40 disjoint blocks per stream each contain 250 paths. Filter complete paths separately for each comparison. State counts include the shared first decision once per path. Rejected decisions, solver retries, out-of-domain inputs and zero-variance states can overlap. Failed blocks contribute no observed decisions.
"""),
('c',"""
names = list(m.POLICIES)
diagnostics = ['decisions','outside','zero','fallback','paired_bumps']
counts = blocks.groupby('date')[diagnostics].sum()
counts['max_bump_difference'] = blocks.groupby('date').bump_max.max()
display(counts)
print('Available paths per policy out of 30,000 per date')
display(blocks.groupby('date')[[name+'_available' for name in names]].sum())
print('Decision flags across all valid blocks. Projection retry flags also include base retries.')
display(pd.DataFrame({name: [blocks[name+'_retried'].sum(),blocks[name+'_rejected'].sum()]
                      for name in names}, index=['accepted after retry or fallback','unavailable']))
print('Every block and its stream identity, coverage, flags and provenance are listed in result/blocks.csv.')
"""),
('m',r"""
## 3 · Use the date as the unit of analysis

For each method, sort the net losses **separately** on the matched paths. For tail fraction $p$ and $n$ observations, sum the largest $\lfloor np\rfloor$ losses, add the next loss times $np-\lfloor np\rfloor$, then divide by $np$. Use $p=0.05$ for ES95 and $0.01$ for ES99. The primary gap is the MLP ES95 minus the guarded ES95. Negative gaps favour the MLP. These are differences of two tail estimates. Applying ES to pathwise differences would answer another question.

The [aggregator](../scripts/merge17b.py) preserves three stream sizes after masking. Draw 2,000 bootstrap samples with replacement inside each stream using PCG64 with SeedSequence([571072, d]). Share the resampled IDs across methods on that mask, then rerank each tail. For each group mean, combine the same replicate number across the independently seeded dates. Report the marginal 2.5th and 97.5th percentiles. The intervals quantify simulation uncertainty conditional on these dates, fits and accepted paths.

Require at least 9,000 matched paths in **each** stream. Otherwise show only descriptive estimates and suppress the group interval. A failed simulation block or missing premium disqualifies the date from group inference. Keep any partial point estimate visibly labelled. The plot uses the two-policy mask. Points without intervals are descriptive. Missing estimates remain blank.
"""),
('c',"""
primary = comparisons.query("sample=='primary' and metric=='ES95'").sort_values(['group','date'])
display(primary[['group','date','status','n0','n1','n2','matched','thin','gap','low','high']].round(3))
display(policies.query("sample=='primary'").pivot(index='date', columns='policy',
        values=['Mean','Fees','ES95','ES99']).round(2))
"""),
('c',"""
def forest(frame):
    data = frame[['gap','low','high']].to_numpy(float)
    bound = max(1., np.abs(data[np.isfinite(data)]).max(initial=0.))
    def x(value):
        return 470 + 228*value/bound
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 890 828" width="890">',
           '<rect width="890" height="828" fill="#ffffff"/>',
           '<g font-family="sans-serif" font-size="13" fill="#143249">',
           '<text x="12" y="21" font-weight="bold">MLP minus optimised Heston · daily net ES95 in USD per contract</text>',
           '<text x="12" y="44">Prior VIX</text><text x="124" y="44">Date</text>',
           '<text x="249" y="44">Lower with MLP</text><text x="568" y="44">Lower with Heston</text>',
           '<text x="748" y="44">Difference</text>']
    for i, row in enumerate(frame.itertuples()):
        y = 67 + 24*i
        label = ['Below 20','20 to &lt;30','30 or more'][row.group]
        if i%10 == 0:
            out.append(f'<path d="M10,{y-15}H868" stroke="#ccd7dc"/>')
            out.append(f'<text x="12" y="{y+4}">{label}</text>')
        out.append(f'<text x="124" y="{y+4}">{row.date}</text>')
        if np.isfinite(row.gap):
            colour = '#006e75' if row.infer else '#aa4e12'
            if row.infer:
                out.append(f'<path d="M{x(row.low)},{y}H{x(row.high)}" stroke="{colour}" stroke-width="2"/>')
            out.append(f'<circle cx="{x(row.gap)}" cy="{y}" r="4" fill="{colour}"/>')
            out.append(f'<text x="748" y="{y+4}">{row.gap:+.2f}</text>')
    out.append('<path d="M470,52V778" stroke="#657485" stroke-dasharray="4 4"/>')
    for value in [-bound,0,bound]:
        out.append(f'<text x="{x(value)}" y="796" text-anchor="middle">{value:.0f}</text>')
    out.append('<text x="12" y="820">Lines show marginal 95% paired simulation intervals. Orange points have insufficient support.</text>')
    return SVG(''.join(out+['</g></svg>']))
display(forest(primary))
"""),
('m',r"""
## 4 · Does the sign persist?

Each group contains ten prespecified dates. Count signs using unrounded point estimates on available dates. Report a complete group mean only when all ten are available. The main summary gives each selected date equal weight. The second uses $\sum_h N_h D_h/\sum_h N_h$, where $N_h$ is the eligible stratum size and $D_h$ its sampled gap. This checks sensitivity to unequal stratum sizes. We never pool the simulated paths across dates.

Inspect leave-one-date-out and leave-one-calendar-year-out averages separately. These are sensitivity checks without a population confidence interpretation. Nearby dates can belong to one volatility episode. Removing a year may remove more than one date.
"""),
('c',"""
headline = groups.query("sample=='primary' and metric=='ES95'")
display(headline.round(3))
for row in headline.itertuples():
    print(f'Group {row.group} · {row.dates}/10 usable dates. MLP lower on {row.negative}, higher on {row.positive}, tied on {row.ties}.')
    if row.dates == 10:
        print(f'Equal-date average {row.mean:+.2f} USD. Size-weighted average {row.size_weighted:+.2f} USD.')
    if not row.infer:
        print('Group interval withheld.')
display(groups.query("sample=='primary' and metric!='ES95'")[[
    'group','metric','dates','mean','low','high','size_weighted','weighted_low','weighted_high']].round(3))
leave = omissions.query("sample=='primary'")
display(leave.groupby(['group','unit']).agg(available=('mean','count'), minimum=('mean','min'),
        maximum=('mean','max'),fewest_dates=('dates','min'),most_dates=('dates','max')).round(3))
display(leave.query("unit=='year'")[['group','omitted','scheduled','dates','mean']].round(3))
"""),
('m',r"""
## 5 · Does the ranking change with the hedge?

Compare the MLP with the classical delta on all pairs. The three-delta mask recreates the intersection rule from the original confirmation. For a reversal use only the **four-way** intersection of classical, guarded, MLP and projection1. Look for strictly opposite signs between the two MLP contrasts on the very same paths. Keep ties separate. For the numerical check add projection2 and recompute both bump contrasts on a five-way mask. The denominators can change between masks.
"""),
('c',"""
display(comparisons.query("metric=='ES95'").drop_duplicates(['date','sample']).pivot(
        index='date', columns='sample', values='matched'))
display(groups.query("metric=='ES95'")[['group','sample','first','reference','dates','thin',
        'negative','positive','ties','mean','low','high']].round(5))
display(reversals.round(3))
for group, panel in reversals.groupby('group'):
    n = panel.reversal.count()
    print(f'Group {group} · {int(panel.reversal.sum())} sign reversals on {n} four-way comparisons.')
"""),
('m',r"""
**Limits.** A lower simulated ES against one derivative can coexist with a higher ES against another hedge. These comparisons cannot reveal a causal effect of VIX or establish that a policy will lower realised losses. Even consistent signs would describe only these selected, jointly converged calibrations. We report all planned contrasts without multiplicity correction, significance tests or claims of equivalence. Failed pricing can remove difficult scenarios selectively. The simulation also fixes one time grid and a friction model.

### Evidence and full reconstruction

The [policy estimates](../evidence/17b/result/policies.csv), [paired comparisons](../evidence/17b/result/contrasts.csv), [group summaries](../evidence/17b/result/groups.csv), [omissions](../evidence/17b/result/omissions.csv), [reversals](../evidence/17b/result/reversals.csv) and [block register](../evidence/17b/result/blocks.csv) retain the full tables. Counts n0, n1 and n2 refer to matched paths in each of the three streams. Fees are in terminal dollars. Positions use the same premium, so differences in loss reflect the trading rules.

For a full rebuild use the root requirements, Python 3.12 and a C++17 compiler. Start in the repository root with a new folder. The compact review above needs no compiler. It uses archived path losses, fee arrays and bootstrap contrasts. Rechecking each decision flag and every simulation step requires a full reconstruction. The loop below runs 3,600 jobs sequentially and may take many hours. For parallel execution use separate folders with identical gate files, then gather a single verified archive per job into the same jobs directory. Repeat the command for an interrupted job only with its original inputs.

~~~sh
set -eu
work=extensions/rebuild17b
./python.sh -B -m unittest discover -s extensions/tests -p 'test_*17b.py'
./python.sh -B extensions/scripts/select17b.py --out "$work"
./python.sh -B extensions/scripts/select17b.py --out "$work" --verify
sha=$(./python.sh -B -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$work/gate.json")
for d in $(seq 0 29)
do
  first=$((120*d))
  ./python.sh -B extensions/scripts/hedge17b.py --out "$work" --sha "$sha" --jobs $(seq "$first" "$((first+119))")
done
./python.sh -B extensions/scripts/merge17b.py --out "$work" --workers 2
./python.sh -B extensions/scripts/merge17b.py --out "$work" --workers 2 --verify
~~~

Compare the new estimates by date and mask with the published tables. Solver warnings and last digits can change across systems. Keep the recorded estimate, disclose differences and investigate changed support before interpreting a rebuilt result.
""")]


if __name__=='__main__':
    m.review()
    build('17b_regimes', [(kind, text.replace('__COMPLETE__', m.digest(m.OUT/'result/complete.json')))
                          for kind, text in CELLS])
