"""English attribution notebook. No synthetic estimates in the saved study. OpenAI Codex assisted."""
from render1213 import build
import argparse

CELLS=[
('m',r"""
# 21 · Which interface changes ten-day Expected Shortfall?

**Exploratory extension H5.** Compare a frozen neural pipeline with two numerical Heston pipelines. A change in ES may come from the premium, fitted parameters, hedge decisions or the mark of the unexpired call. Feature importance within a network answers a separate question. The 2023 results were already known. These attributions are conditional on the simulator, the contracts and the chosen reference.

Run all cells for checked replay with the repository requirements. Set FULL_INFERENCE for all 2,000 resamples. Complete rebuilding is optional and requires a C++17 compiler plus the completed stage 13 validation records. OpenAI Codex assisted with implementation and verification. See the [study plan](../plans/21.md).
"""),
('c',"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from IPython.display import display
root=next(d for d in [Path.cwd(),*Path.cwd().parents] if (d/'extensions/scripts/merge21.py').is_file())
sys.path[:0]=[str(root/'src'),str(root/'extensions/scripts')]
import game21 as g, worker21 as w, merge21 as m
from render1213 import chart
FULL_INFERENCE=False
REBUILD=False
g.isolate()
parameters=w.inputs()
display(pd.DataFrame.from_dict(parameters,orient='index',columns=['v0','kappa','theta','xi','rho']))
"""),
('m',r"""
## 1 · Identification before attribution

Each mask selects reference or neural implementations in bit order P (1), C (2), H (4), R (8). P supplies the initial premium. C selects the dated parameter vector. H supplies daily hedge targets. R marks the remaining option on day ten. Changing C alters the inputs to P, H and R. It leaves their implementations unchanged.

The common scenario law uses the guarded 1 February 2023 calibration for every coalition. C uses the archived baseline fit for each engine at that date. Stage 13 checks the search procedure on validation dates only. No stage 13 optimiser was fitted on 2023 for this exercise. Neither a change in physical dynamics nor an alternative search policy can be inferred from this game.

Static portfolios have no hedge intervention. The exogenous premium sensitivity also fixes P to the stage 17 scalar price. Such dummy effects are mechanical. The analytical checks below test a deliberately coupled switch and a cooperative game with known effects.
"""),
('c',"""
def coupled(ref,mask):
    return g.selectors(ref,mask | 2 if mask & 1 else mask)
try:
    g.isolate(coupled)
except ValueError:
    print('Coupled premium and calibration correctly rejected')
else:
    raise AssertionError('Failed identification check')
mask=np.arange(16)
demo=2*((mask&3)==3)+3*((mask&4)==4)
np.testing.assert_allclose(g.explain(demo)[0],[1.,1.,3.,0.],atol=1e-10)
print('Known interaction split passed')
"""),
('m',r"""
## 2 · External paths and the trading account

Use 120 streams of 250 paths each, keyed by 371008 and block. Regenerate stage 17 interim states and reconcile the archived day-ten spots and variance. Each contract starts at spot 2,500 with 30 ACT/365 days to expiry. One book shorts an ATM call. The ladder shorts one call each at 95%, 100% and 105% of spot. The external projected variance replaces fitted initial variance after day zero.

For inventory $a_j$ and trade $u_j=a_j-a_{j-1}$ the daily balance is
$$ B_{j+1}=(B_j-S_ju_j-10^{-4}S_j |u_j|)e^{0.03/365}+0.015 S_j a_j/365 .$$
Start with zero shares and the premium. Hedge the net book on days zero through nine. Liquidate shares with costs on day ten and deduct the remaining 20-day option mark. Loss is minus the resulting cash times USD 100 per point. The reconstruction checks trading costs through an independent cumulative-gains identity.

The archived static risk study also includes two inner Monte Carlo replications. Direct residual marks use the same outer sample once. Duplicating it would understate uncertainty.
"""),
('c',"""
folder=w.OUT
if REBUILD:
    import os, subprocess, time
    folder=root/'extensions/evidence'/('21_rebuild_'+str(time.time_ns()))
    env=dict(os.environ,PYTHONPATH=str(root/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1')
    def call(script,*args):
        subprocess.run([sys.executable,root/'extensions/scripts'/script,'--out',folder,*args],
                       env=env,cwd=root,check=True)
    call('worker21.py','--gate')
    call('worker21.py','--sha',w.digest(folder/'gate.json'),'--jobs',*map(str,range(120)))
    call('merge21.py')
tables=m.review(folder,full=FULL_INFERENCE)
print('Gate and stage 13 receipt',w.digest(folder/'gate.json'),json.loads((folder/'gate.json').read_text())['parent'])
display(pd.read_csv(folder/'result/checks.csv'))
display(pd.read_csv(folder/'result/blocks.csv').seconds.describe())
"""),
('m',"""
## 3 · Common support

Keep the intersection of all masks and both numerical references within each trading rule and book. Do not fill failures. The first table shows accepted paths and losses of coverage. The second identifies where pricing failures occurred. Fallbacks and retries can resolve successfully. A failed interim hedge need not invalidate a static book. Neural support, price and delta flags count evaluations, retaining every finite extrapolation. The sum of affected path-days is not the number of unique paths. The archived guarded-calibration marks reconcile the guarded and MLP residuals. Scalar uses its own fitted parameters.
"""),
('c',"""
coverage=tables['availability']
display(coverage.groupby(['book','trading','reference']).agg(
    minimum_available=('n_available','min'),matched=('matched','first'),excluded=('excluded','first')))
display(tables['diagnostics'].groupby(['engine','calibration'])[
    ['requests','fallback_or_retry','invalid_states','invalid_path_days','outside_support','price_violations','delta_violations']].sum())
"""),
('m',r"""
## 4 · Exact allocation and uncertainty

Each game value $v(A)$ is ES at 97.5% with fractional boundary weights. For module $i$ and predecessor set $A$, multiply $v(A\cup\{i\})-v(A)$ by $|A|!(3-|A|)!/4!$ and sum over subsets. Compare with all 24 orderings and require that contributions sum to the total gap within $10^{-8}\max(1, |v(N)-v(\varnothing)|)$ dollars. For two-player interactions use the weighted second difference with $|A|!(2-|A|)!/3!$. These interactions are separate diagnostics.

The primary comparison uses the ATM dynamic hedge and model-specific premium. Resample paths within the same 120 streams 2,000 times. Preserve matched samples across masks and numerical references. Rerank each changed loss distribution. Constant premium shifts preserve rank. Percentile intervals condition on all fitted parameters. Two-sided centred resampling tests are Holm adjusted over the nonstructural main effects of each game. Comparisons across sensitivities are exploratory.
"""),
('c',"""
display(tables['coalitions'].query("book=='ATM' and trading=='dynamic' and premium=='model'").pivot(
    index=['mask'],columns='reference',values='es975').round(4))
effects=tables['effects']
main=effects[effects.effect.isin([*g.PLAYERS,'total'])]
primary=main.query("book=='ATM' and trading=='dynamic' and premium=='model'")
display(effects.query("book=='ATM' and trading=='dynamic' and premium=='model' and effect=='absP_minus_absH'")[
    ['reference','estimate','low','high']].round(5))
display(primary[['reference','effect','estimate','low','high','p','holm']].round(5))
for reference,part in primary.groupby('reference'):
    signed=part.set_index('effect').estimate
    chart({label:abs(signed[label]) for label in g.PLAYERS},'Absolute contribution vs '+reference,
          'USD per contract. Signed contributions appear in the table.')
    print(reference,'total neural minus reference',round(signed.total,2),'USD')
    print('Absolute premium minus absolute hedge contribution',round(abs(signed.P)-abs(signed.H),2),'USD')
"""),
('m',"""
## 5 · Sensitivity and residual ambiguity

Positive module effects raise tail losses. Compare the static and dynamic books, external versus endogenous premiums, and both numerical implementations. The paired magnitude contrast is absolute P minus absolute H in each bootstrap draw. Positive values indicate a larger premium contribution in this specified game. Sign reversals or wide intervals should limit the interpretation. None of these allocations proves why one pipeline would outperform another in actual trading.
"""),
('c',"""
display(main.pivot(index=['book','trading','premium','reference'],columns='effect',values='estimate').round(3))
interactions=effects[effects.effect.str.len().eq(2)]
display(interactions.query("book=='ATM' and trading=='dynamic' and premium=='model'")[
    ['reference','effect','estimate','low','high']].round(4))
print('Structural dummy rows',effects.dummy.sum())
""")]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    build('21_shapley',CELLS,execute=not args.prepare)
