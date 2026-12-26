"""Create the sensitivity chapter only with a complete, verified ledger. Codex assisted."""
from render1213 import build
import merge_diagnostic17 as m

CELLS=[
('m',r"""
# 17 · Why might a less accurate price improve a simulated hedge?

The [original comparison](../../notebooks/17_confirmation.ipynb) found lower simulated tail losses with the MLP. Two questions follow. Does the difference survive finer time steps in the simulator? Can a hedge that responds to spot–variance covariance change the ranking?

These diagnostics are exploratory. The 2023 outcomes were known before this [plan](../plans/17-diagnostics.md). The network, pricing parameters, initial premium and daily trading rule remain fixed. **Classical Heston** is the reference here because it supplies all original decisions. Its unfiltered sample differs from the primary comparison with optimised Heston. The new results cannot replace that endpoint.
"""),
('c',"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from IPython.display import display
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'extensions/scripts/merge_diagnostic17.py').is_file())
sys.path[:0]=[str(root/'src'),str(root/'extensions/scripts')]
import merge_diagnostic17 as m
from render1213 import chart
from spxv2.hedge_ledger import tail
assert m.digest(m.FILE)=='__CONTROL_SHA__'
with np.load(m.FILE,allow_pickle=False) as archive:
    saved=dict(archive)
m.check_archive(saved)
assert str(saved['source'])==m.d.fingerprint()
assert str(saved['config'])==m.CONFIG==m.digest(root/'config/acceptance.json')
manifest=json.loads(str(saved['manifest']))
assert [b['job'] for b in manifest]==list(range(120))
assert len({b['sha256'] for b in manifest})==120 and all(b['source']==str(saved['source']) for b in manifest)
loss,seeds=saved['loss'],saved['seeds']
assert loss.shape==(8,2,30000) and not np.isinf(loss).any()
assert np.isfinite(saved['error']).all() and abs(saved['error']).max()<=1e-6
with np.load(m.d.SRC/'hedge16.npz') as original:
    np.testing.assert_array_equal(seeds,original['seeds'])
    np.testing.assert_array_equal(original['path'],np.tile(np.arange(10000),3))
    np.testing.assert_allclose(loss[:2],original['losses'][[0,2],0],rtol=1e-11,atol=1e-7)
print('Distinct block receipts in the archived manifest',len(manifest))
print('Streams and paths',np.unique(seeds,return_counts=True))
print('Largest absolute cash discrepancy (USD)',abs(saved['error']).max())
"""),
('m',r"""
## 1. Keep the trading days fixed

The simulation starts at spot and strike 2,500 with one short 30-day European call, multiplier 100 USD per index point, funding 3% and carry 1.5%. The risk-neutral parameters come from 1 February 2023. For each of 30,000 paths the [simulator](../../src/spxv2/hedge_ledger.py) draws 120 pairs of normal shocks. Summing adjacent Brownian increments couples the coarser grids to the same randomness. Log spot uses the positive part of the current variance. The full-truncation Euler update retains raw variance for the next step. Pricing uses its nonnegative projection.

Only the simulation grid changes. The [worker](../scripts/diagnostic17.py) trades once per calendar day on each grid, credits dividends, finances the cash balance and charges one basis point on traded notional including liquidation. Gross loss excludes fees. Financed fees equal net minus gross terminal loss. Positive losses are shortfalls. The [aggregation code](../scripts/merge_diagnostic17.py) regenerates each spot path and reconciles the ledgers. Failed prices remain missing. The availability table counts complete paths before and after taking the intersection of all six policies.

For each policy compute ES95 by averaging its own worst 5% of losses with fractional boundary weight. For grid $g$, let $D_g=ES_{95}(L_{MLP,g})-ES_{95}(L_{classical,g})$. A change in the gap between grids $g$ and $h$ is $D_g-D_h$. This differs from the tail of a pathwise difference. For each of 2,000 bootstrap draws, resample path IDs within each seed stream, sharing indices across all policies and grids. Recompute the tails and changes jointly. Seed 571017 fixes the resampling. All intervals are marginal 95% percentile intervals in USD per contract.
"""),
('c',"""
def analyse(name):
    policy,interval=m.paired(loss,seeds,name,reps=2000)
    ids=m.GROUPS[name]
    complete=np.isfinite(loss[ids]).all((0,1))
    # Independent fractional-tail calculation, including ties.
    reference=[tail(loss[k,1,complete],.95)['es'] for k in ids]
    np.testing.assert_allclose(policy['Net ES95'],reference,atol=1e-8,rtol=1e-11)
    display(policy.round(3))
    display(interval.round(3))
    chart(dict(zip(policy.Policy,policy['Net ES95'])),name+' · daily hedge loss ES95','USD per short call on common paths')
    print('Excluded paths per stream',[(int(s),int((~complete & (seeds==s)).sum())) for s in np.unique(seeds)])
    return policy,interval
grid,changes=analyse('Refinement')
"""),
('m',r"""
## 2. Separate the price derivative from covariance exposure

For spot $S$, variance $v$ and option price $V$, the instantaneous covariance of the option increment with the spot increment is
$$d[V,S]_t=(S^2 v V_S+\rho \xi S v V_v)dt.$$
Dividing by $d[S,S]_t=S^2 v\,dt$ gives the stock position $h=V_S+\rho\xi V_v/S$ that locally minimises residual diffusion variance with continuous trading. At $v=0$ we use its right limit as a convention. Discrete trading and costs break the equivalence between this instantaneous criterion and minimising terminal loss variance. It also differs from minimising ES95.

On the 30-step grid use the archived classical delta and estimate $V_v$ with $[V(v+b)-V(v)]/b$ for $b=10^{-6}$ and $2\times10^{-6}$ in variance units. Hold spot, strike, time and the other parameters fixed. Do not clip positions. Compare both bumps with classical Heston and the MLP on the four-way intersection. This sample can differ from the six-way grid intersection. Assess ranking changes within the exposure panel only. The table below counts solver decisions across paths, including the shared initial position. A mixed retry means some of the three valid classical evaluations needed the tighter tolerance while others did not. The final columns measure the absolute difference between the two projection positions. Agreement cannot rule out common integration error.
"""),
('c',"""
flags=saved['flags']
assert flags.shape==(5,30000,30) and np.isin(flags,[0,1,2]).all()
for method,rows in [(2,[3]),(4,[4]),(6,[0,1]),(7,[0,2])]:
    invalid=(flags[rows]==2).any((0,2))
    np.testing.assert_array_equal(np.isnan(loss[method]),np.tile(invalid,(2,1)))
display(pd.DataFrame({'Evaluation':['Base','Bump 1e-6','Bump 2e-6','60 steps','120 steps'],
                      'Retry accepted':(flags==1).sum((1,2)),'Rejected':(flags==2).sum((1,2))}))
display(m.bumps(flags,saved['diff'],saved['boundary']).round(9))
exposure,contrasts=analyse('Exposure')
"""),
('m',"""
## 3. Interpretation and limits

Read the direct interval for a change in the gap. Overlap between two individual intervals does not test that change. These diagnostics hold the model, market fit and simulation law fixed. The streams are independent random draws under one calibration. They do not span distinct historical regimes. No adjustment for selecting among these exploratory contrasts is made.
"""),
('c',"""
def describe(row):
    sign='lower' if row.Gap<0 else 'higher' if row.Gap>0 else 'unchanged'
    if row.Contrast.startswith('Gap change'):
        sign='gap decreased' if row.Gap<0 else 'gap increased' if row.Gap>0 else 'gap unchanged'
    limits='contains zero' if row.Low<=0<=row.High else 'excludes zero'
    decimals=5 if abs(row.Gap)<.01 else 2
    print(f'{row.Contrast}: {sign} ({row.Gap:+.{decimals}f} USD). The marginal interval [{row.Low:.{decimals}f}, {row.High:.{decimals}f}] {limits}.')
for index in (0,1,2,4):
    describe(changes.iloc[index])
for index in (1,2,3,4,5):
    describe(contrasts.iloc[index])
"""),
('m',"""
**Grid sensitivity.** On 29,997 common paths, moving from 30 to 120 time steps raises the classical ES95 from 4,523.58 to 4,626.11 USD. The MLP estimate rises as well. Their difference changes by +1.47 USD with a paired interval from −4.03 to +6.94 USD. The sign of the gap persists across the three grids. These finite grids do not establish continuous-time convergence or equivalence.

**Benchmark sensitivity.** On 29,998 paths with both variance bumps available, the MLP reduces ES95 by 240.88 USD against the classical price delta. Relative to the covariance hedge at the smaller bump, the MLP instead increases ES95 by 678.75 USD. The latter interval runs from +635.83 to +719.48 USD. The projection also has lower net loss dispersion and lower average financed fees. Doubling the bump changes the projection ES95 by less than one cent, an economically negligible difference,, despite larger position discrepancies near expiry. This numerical check does not establish optimality.

The choice of hedge matters for interpreting a pricing approximation. The network improves on one price derivative in this scenario, yet a hedge derived from the same Heston model reduces simulated losses in the tail further. This ranking cannot identify why the network changes exposure or establish a reduction in realised trading losses. The projection was tested only on the original grid.

## Reproduction

Run all cells for a replay from the archived paths' losses, decision flags and block receipts. This recomputes the paired intervals. For a complete reconstruction with a C++17 compiler, start from a fresh checkout and run the commands below from the repository root. The first command processes all 120 blocks and checks completed blocks on resume. The second rebuilds the ledgers and compares with the published evidence without overwriting it. Independent builds may have different solver warnings. Comparison requires identical rejection masks, absolute loss differences at most 0.0001 USD and bump-discrepancy differences at most 0.000001.

```sh
./python.sh extensions/scripts/diagnostic17.py
./python.sh extensions/scripts/merge_diagnostic17.py --out extensions/runs/r17/rebuilt.npz --compare extensions/evidence/17/controls.npz
./python.sh extensions/tests/test_diagnostic17.py
```

Claude suggested the numerical checks during review. OpenAI Codex assisted with their implementation and verification.
""")]

if __name__=='__main__':
    # Always verify the complete source blocks before producing a notebook.
    m.compare(m.assemble(),m.FILE)
    sha=m.digest(m.FILE)
    build('17_controls',[(kind,text.replace('__CONTROL_SHA__',sha)) for kind,text in CELLS])
