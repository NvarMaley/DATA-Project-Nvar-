"""Produce two independent review notebooks. OpenAI Codex assisted."""
from render1213 import build

setup = """from pathlib import Path
import sys, json, time
import numpy as np
import pandas as pd
from IPython.display import display
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'extensions/scripts').is_dir())
sys.path[:0] = [str(root/'src'), str(root/'extensions/scripts')]
from render1213 import chart
REBUILD = False
print('Mode', 'fresh independent run' if REBUILD else 'verified replay')"""

build('20a_basket',[
('m',r"""# 20a · How many directions does a basket call need?
**Exploratory numerical extension · ADA 11** | Independent of the frozen SPX evaluation

A surrogate may look effective because the payoff is mainly driven by one common shock. Here we estimate the useful directions from **training gradients** and ask how close a compressed regression gets to the same regression on all ten independent shocks. This tests a mechanism in a controlled example. A basket projection cannot establish hedge performance on SPX.

### Reproduction
Install the root requirements and select that Python kernel. Run all for stored evidence. For a full CPU reconstruction set `REBUILD=True` below. A new run is written under `runs/`. Equivalently use `./python.sh extensions/scripts/basket20.py --out runs/basket-new`. Source and plan hashes protect the saved review. OpenAI Codex assisted with implementation, analysis and checks."""),
('c',setup),
('m',r"""### 1 · Inputs and independence
Use synthetic equal weights, no dividends and constant volatilities, with positive definite equicorrelation. The six child streams of the reported seed govern fit, validation, evaluation, spectrum uncertainty, random rotations and paired evaluation uncertainty, in that order. We retain stage 08 simulation controls. Each draw group is one independent ten-dimensional vector."""),
('c',"""import basket20 as b
dest = b.OUT
if REBUILD:
    dest = root/'runs'/f'basket-{time.time_ns()}'
    dest.mkdir(parents=True)
    b.build(dest)
meta, spectrum, scores, paired = b.review(dest)
print(meta['config'])
print('Independent paths',sum(meta['config']['groups']))
print('First three group keys', [('basket', 'training', i, meta['config']['seed']) for i in range(3)])"""),
('m',r"""### 2 · Analytical derivative and independent checks
For $Z\sim N(0,I)$ and $LL^\top=\Sigma$, set $X_i=S_i\exp[(r-\sigma_i^2/2)T+\sigma_i\sqrt T(LZ)_i]$. Discount the payoff $Y=e^{-rT}(w^\top X-K)^+$. Then
$$\partial_jY=e^{-rT}\mathbf{1}_{w^\top X>K}\sqrt T\sum_i w_iX_i\sigma_i L_{ij}.$$
Use zero derivative at equality. Exclude kink crossings from central bumps. Check the training moment $C=\mathbb E[\nabla Y\nabla Y^\top]$, the trace and ordering. Each bootstrap resamples 20,000 entire gradient rows. The angle is the largest principal angle to the original subspace of the same rank."""),
('c',"""with np.load(dest/'spectrum.npz') as s:
    assert s['values'].shape == s['angles'].shape == (1000,10)
    np.testing.assert_allclose(np.linalg.eigvalsh(s['moment'])[::-1],spectrum.eigenvalue,atol=1e-10)
    np.testing.assert_allclose(np.quantile(s['values'],.025,0),spectrum.low)
print('Kink crossings, maximum smooth bump error, training gradient and spectrum seconds')
print(meta['crossings'],meta['fd_max'],meta['spectrum_s'])
display(spectrum.round(6))
chart(dict(zip('Direction '+spectrum['rank'].astype(str), spectrum.eigenvalue**.5)), 'Root mean square directional sensitivity', 'Discounted payoff units per standardised shock')"""),
('m',r"""### 3 · Rank choice
Fit least squares on intercept, linear, squared and distinct pair products in each subspace. The smallest rank within one standard error of the lowest validation MAE is selected before generating the test stream. This is a compression heuristic. The selection rule does not guarantee equal accuracy."""),
('c',"""decision=json.loads((dest/'decision.json').read_text())
valid=pd.DataFrame(decision['validation']).query("method=='active'")
best=valid.loc[valid.val_mae.idxmin()]
k=int(valid.loc[valid.val_mae<=best.val_mae+best.val_se,'rank'].min())
assert k==decision['rank']==meta['rank']
display(valid[['rank','val_mae','val_se','fit_s']])
print('Selected rank',k,'· polynomial coefficients',(k+1)*(k+2)//2,'versus 66')"""),
('m',r"""### 4 · Evaluation on 10,000 new groups
Compare ten random orthonormal rotations at equal rank and the complete regression. All 111 fits have the same training count. The tail column averages the largest 250 absolute prediction errors. Price is the average predicted discounted payoff. Timings are local wall seconds. Predictions are left unclipped so that negative values remain auditable."""),
('c',"""chosen=scores[(scores['rank']==k)|(scores.method=='full')]
assert scores.loc[scores['rank']==10,'mae'].std()<1e-9
display(chosen.round(6))
print('Direct Monte Carlo price and standard error',meta['price'],meta['mc_se'])
chart(dict(zip(chosen.method,chosen.mae)),'Prediction error at the selected rank and full size','Mean absolute error per payoff')
display(paired)"""),
('m',r"""### 5 · Interpretation and limits
Six directions cut the number of coefficients from 66 to 28. The first direction alone accounts for about 99.1% of gradient energy, yet smaller directions help approximate the kink. The selected model beats the mean random projection by about 3.87 payoff units in MAE. It also loses about 0.011 to the full regression. Both signs survive the 2,000 paired resamples and Holm adjustment across the two contrasts. These intervals condition on the fitted regressions and rotations.

The rank-six regression produces 2,667 negative predictions even though the true payoff is nonnegative. Its average value is close to direct Monte Carlo, but individual predictions are unsuitable as tradable prices. The constant parameter model excludes smiles, correlation changes and execution costs. Keep this as a diagnostic of dimension reduction, separate from the main hedging evidence.""")])

build('20b_regimes',[
('m',"""# 20b · Does the pricing gap grow with volatility?
**Exploratory extension · ADA 12** | The full 2023 outcomes, including January, were already known.

The question concerns the difference in absolute pricing errors, in SPX points, between the neural proxy and each numerical engine. Use soft probabilities learned before the evaluation period. No trading signal or independent test is claimed.

Install the root requirements and run all in a fresh kernel for verified replay. Set `REBUILD=True` to re-estimate and resample on CPU. The command-line equivalent is `./python.sh extensions/scripts/mixture20.py --out runs/mixture-new`. OpenAI Codex assisted with implementation and checks."""),
('c',setup),
('m',r"""### 1 · Calendar and source checks
The bundled [SPX history](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv) and [VIX history](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) extracts contain 2009–23 dates and closing levels. The source manifest records the original file and extract hashes. Exclude off-calendar quotes but retain scheduled days without options. Use log VIX and the logarithm of annualised sample standard deviation of 21 daily log returns. The 22 closes end strictly before each session. Missing data are never carried forward. Cboe histories are retrospective and publication vintages have not been established."""),
('c',"""import mixture20 as m, duckdb
dest=m.OUT
if REBUILD:
    dest=root/'runs'/f'mixture-{time.time_ns()}'
    m.run(dest)
receipt=json.loads((dest/'receipt.json').read_text())
for folder,key in [(root,'inputs'),(dest,'files')]:
    for path,expected in receipt[key].items():
        assert m.digest(folder/path)==expected
w=duckdb.read_parquet(str(dest/'regime_weights.parquet')).df()
source=m.lagged()
pd.testing.assert_frame_equal(source,w[source.columns],check_dtype=False)
display(w.groupby('period').complete.agg(['size','sum']))
display(w.head(3))"""),
('m',r"""### 2 · Estimation and stability
Standardise the two features on 2010–19 only. Fit Gaussian mixtures via EM with diagonal ridge $10^{-6}$, maximum 1,000 iterations and absolute mean log likelihood change below $10^{-6}$. For each covariance family and $K=1,\ldots,5$ retain ten starts. Minimise $-2\ell+p\log n$ over converged fits. Sort by fitted log VIX mean and break ties using log realised volatility. Compare sorted hard labels across starts on all dates as a retrospective stability diagnostic only. Entropy $-\sum p_k\log p_k$ measures attribution ambiguity."""),
('c',"""info=json.loads((dest/'model.json').read_text())
bic=pd.read_csv(dest/'bic.csv')
cols=info['components']
assert len(bic)==100 and info['row']==bic.loc[bic.converged,'bic'].idxmin()
display(bic.groupby(['covariance','k']).agg(best=('bic','min'),converged=('converged','sum'),agreement=('aligned_agreement','mean')))
p=w.loc[w.complete,cols].to_numpy()
np.testing.assert_allclose(p.sum(1),1,atol=1e-10,rtol=0)
centres=np.exp(np.asarray(info['parameters'][1])*info['scale']+info['mean'])
display(pd.DataFrame(centres,index=cols,columns=['VIX geometric centre','Realised volatility']))
display(w.groupby('period')[cols+['entropy']].mean())
chart(dict(zip(cols,centres[:,0])),'Estimated volatility components','VIX centre · index points')"""),
('m',r"""### 3 · Three-engine coverage and paired errors
Fixed uses shared parameters. Own lets each engine calibrate. Restrict each comparison to compatible contracts priced by all three. For date weights $w_d$ use $\sum w_de_d/\sum w_d$ and Kish size $(\sum w_d)^2/\sum w_d^2$. Compare to quote weighting, a one-component model, the training median split and the calendar stress label for 2020 and 2022. Suppress inference below 30 effective days or 30 days with probability above one half. Positive mass alone can be misleading."""),
('c',"""e=pd.read_csv(dest/'conditional_errors.csv')
e['gap']=e.mlp-e.guarded
display(e[['period','panel','group','mass','ess','days_over_half','thin','coverage','scalar','guarded','mlp','gap','mlp_quote']].round(4))
for _,g in e.groupby(['period','panel']):
    np.testing.assert_allclose(g.loc[g.group.isin(cols),'mass'].sum(),g.loc[g.group=='one','mass'].item())"""),
('m',r"""### 4 · Uncertainty and sensitivity
Draw 2,000 paired moving-block resamples, by year, without joining dates across gaps. Exclude and count runs shorter than each block. Here the gap is recomputed on that eligible subset and can differ from the full-panel mean. Intervals are marginal. Holm adjusts tests within period, panel and length. The full CSV also includes the other contrasts and control labels."""),
('c',"""ci=pd.read_csv(dest/'intervals.csv')
focus=ci[ci.group.isin(cols)&ci.contrast.eq('mlp-guarded')]
display(focus[['period','panel','group','length','short','n','gap','low','high','holm']].round(4))
print('2023 own-calibration session errors')
subset=e[(e.period=='test')&(e.panel=='own')&e.group.isin(cols)&~e.thin]
chart({r.group+' · '+key:getattr(r,key) for r in subset.itertuples() for key in m.NAMES},'Supported regimes only','Session-equal MAE in index points')"""),
('m',"""### 5 · Financial scope
Reconcile the daily one-basis-point short-call hedge with stage 16 and the two static day-ten books with stage 17. Attach weights once to their common anchor date. The 30,000 simulations are conditional scenarios. They cannot supply 30,000 independent market days."""),
('c',"""books=pd.read_csv(dest/'portfolio.csv')
pd.testing.assert_frame_equal(books,m.portfolio(w,cols),check_dtype=False)
display(books.round(4))"""),
('m',"""### Conclusion
The four-component model detects substantial changes in the distribution of volatility. In validation the own-calibration neural MAE gap falls from roughly 1.19 points in G3 to 0.51 in G4. In 2023 it rises from about 0.28 in G2 to 0.58 in G3. These are different pairs of supported components. The data do not establish a monotone regime effect. No difference between components is tested by simply comparing two marginal confidence intervals. Sparse components, the single portfolio date and retrospective histories limit interpretation.""")])
