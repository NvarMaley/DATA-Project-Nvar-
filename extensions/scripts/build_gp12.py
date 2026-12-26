"""Build the standalone Gaussian process audit. OpenAI Codex assisted."""
from render1213 import build
cells=[
('m',r"""
# 12 · Can Gaussian processes identify hard options?

**Exploratory extension.** This study revisits the grouped synthetic validation data after the main evaluation. It leaves the submitted model and the reserved datasets unchanged. The question is whether a probabilistic surrogate flags contracts for which Heston prices and fixed-strike deltas are difficult to approximate. We also check whether uncertainty statements remain calibrated when the Heston parameters vary.

[Plan and budgets](../plans/12.md) · [Regression code](../scripts/gp_core.py) · [Experiment](../scripts/gp12.py) · [Unit controls](../tests/test_gp12.py)

The teaching grids follow Advanced Data Analytics, lecture 10, slides 59–62. The calculations use the project's independent Heston integration. The mesh extents, derivative treatment, comparisons and uncertainty checks are project choices. OpenAI Codex assisted with implementation, execution and review. Run all cells in a fresh Python 3.12 kernel to verify the packaged arrays and recompute the tables. Full generation commands appear at the end.
"""),
('c',"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from IPython.display import display
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'extensions/scripts/gp12.py').is_file())
sys.path[:0]=[str(root/'extensions/scripts'),str(root/'scripts'),str(root/'src')]
import gp12 as run
from render1213 import chart
from spxv2.stage import digest
out=run.OUT
key=run.verify(out)
assert key=='a3f3256e0c3cb0d1dc23d6cd74617966552ebc74777d8ee869ae440ee51ff2d6'
assert digest(root/'evidence/G1/release.json')=='22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415'
print('Verified task arrays, numerical gates, tables and receipt',key)
metrics,intervals,diagnostics=[pd.read_csv(out/(k+'.csv')) for k in ('metrics','intervals','diagnostics')]
"""),
('m',r"""
## 1 · Disjoint groups and paired contracts

The variable experiment uses 2,800 training groups and 600 validation groups with 16 cells each. Each cell has both a call and a put. An exact GP on both sides of 1,024 complete surfaces would require 8 GiB for one covariance matrix. Following the historical plan, select one valid call per training group, cycle through the 16 cells and derive its put by parity. A permutation with seed 121201 makes the budgets nested. Retain all paired valid validation cells. One excluded reference pair reduces the 9,600 validation pairs to 9,599. Training excludes an invalid pair when sampling. This changes the number of observed labels relative to the full network.

The following check independently reconstructs the training order and reference columns from the 213 stage 10 batches. Validation outcomes have already informed selection of the full network. Its comparison is descriptive.
"""),
('c',"""
frames=run.archived_frames()
train,val=frames['train'],frames['validation']
valid=val['valid'].all(axis=1)
assert not set(train['group']) & set(val['group'])
for name,n in run.SIZES.items():
    ids=run.select(train,n)
    with np.load(out/(name+'.npz'),allow_pickle=False) as z:
        for saved,k in [('train','X'),('train_group','group'),('train_pair','pair')]:
            np.testing.assert_array_equal(z[saved],train[k][ids])
        np.testing.assert_array_equal(z['p'],train['price'][ids,0])
        np.testing.assert_array_equal(z['x'],val['X'][valid])
        np.testing.assert_array_equal(z['true'],np.stack([val['price'][valid],val['delta'][valid]],axis=-1))
        print(name,'training cell counts',np.bincount(z['train_pair']%16),'validation pairs',valid.sum())
print('Invalid pairs by split', {s:int((~f['valid'].all(1)).sum()) for s,f in frames.items()})
"""),
('m',r"""
## 2 · Price, derivative and posterior variance

Let $m=\log(K/S)$ and $f=V/S$. Holding strike fixed gives $\Delta=f-\partial f/\partial m$. The GP models a normalised call or its residual from Black–Scholes with volatility $\sqrt{v_0}$. The constant mean is the training average fixed before fitting. For the analytic case, add the analytic price and delta back after estimating a zero-mean residual. The put price subtracts $Se^{-qT}-Ke^{-rT}$ and its delta subtracts $e^{-qT}$. The paired sides thus share posterior errors, up to reference integration error.

For $d^2=\sum_j ((u_j-u'_j)/\ell_j)^2$ on standardised active features, compare $a^2\exp(-d^2/2)$ with $a^2(1+\sqrt{5}d+5d^2/3)\exp(-\sqrt{5}d)$. Fit length scales, amplitude and observation noise by bounded marginal likelihood. The training covariance is $C=K+\sigma^2 I+ja^2 I$. Cholesky solves evaluate the conditional mean. For cross-covariance $k$, the posterior variance of a linear functional $L$ is $L L' K(u,u')|_{u'=u}-(Lk)^T C^{-1}(Lk)$. Price uses $L=S$ and delta uses $L=1-\partial_m$. Its prior variance equals $a^2[1+c/(s_m\ell_m)^2]$, with $c=1$ for RBF and $5/3$ for Matérn and $s_m$ the training standard deviation. Output standardisation is reversed before scoring.

Jitter begins at $10^{-10}$ and is distinct from the learned noise. The reported intervals target latent values. Negative numerical variance beyond the declared tolerance fails the task. Finite-difference checks perturb physical spot while keeping strike fixed across the first 16 points, 128 evenly spaced rows and coordinate extremes.
"""),
('c',"""
gp=diagnostics[diagnostics.model.isin(run.VARIANTS)].copy()
assert len(gp)==28 and gp.fd_max.max()<2e-4
display(gp[['task','model','n','success','iterations','noise_sd','jitter','failed_jitter',
            'variance_floors','dense_bytes','peak_mib','fd_max']])
print('Optimiser flags')
display(gp.loc[~gp.success.astype(bool),['task','model','optimisation']])
"""),
('m',"""
Six fits did not report convergence. Four reached the 45-iteration limit and two reported abnormal line-search termination. Retain their finite predictions and show the flags. Numerical validity does not demonstrate a likelihood optimum. Comparisons involving these fits warrant caution.
"""),
('m',"""
## 3 · Fixed-parameter teaching meshes

The class example sets K=100, rate 0.002, kappa 0.1, theta 0.15, xi 0.1 and rho −0.9. Use zero carry. The plotted maturities are 0.1, 0.5 and 1 year. The parameter table adds 2 years. Each fitted process uses 30×30 states and two 40×40 evaluation meshes, one aligned with training limits and one extending them. Volatility enters as initial variance after squaring. Keep training coincidences separate so that they cannot make interpolation look artificially precise.
"""),
('c',"""
for name,t in run.MAT.items():
    a,b,r=run.grids(t)
    with np.load(out/(name+'.npz'),allow_pickle=False) as z:
        np.testing.assert_allclose(z['train'],a,rtol=1e-14)
        np.testing.assert_allclose(z['x'],b,rtol=1e-14)
        np.testing.assert_array_equal(z['region'],r)
        print(name,t,'years',dict(zip(*np.unique(r,return_counts=True))),json.loads(str(z['receipt']))['inputs'])
lecture=metrics[metrics.task.isin(run.MAT) & metrics.region.str.contains('interpolation|extrapolation')]
display(lecture.query("side=='C' and outcome=='price'").pivot(index=['task','region'],columns='model',values='mae'))
display(lecture.query("side=='P' and outcome=='delta'").pivot(index=['task','region'],columns='model',values='coverage95'))
"""),
('m',"""
## 4 · Variable parameters and matched controls

The smaller network fits a ridge output on 128 fixed random tanh features using the same labels and analytic anchor. Its output weights are fitted once. The full MLP learned every layer using the full training data. The two benchmarks answer different questions. Compare errors in index points at spot 2,500 and in shares for delta. The full table also contains all 16 strike and tenor regions and both sides.
"""),
('c',"""
ordinary=metrics[metrics.task.isin(run.SIZES)]
overall=ordinary.query("region=='all'")
display(overall.groupby(['task','model','outcome'])[['mae','rmse']].mean().unstack().round(6))
for what,unit in [('price','Index points'),('delta','Shares per option unit')]:
    entry=overall[(overall.task=='n1024') & (overall.outcome==what)]
    chart(entry.groupby('model').mae.mean().to_dict(),what.title()+' MAE at 1,024 groups',unit)
display(intervals.query("task=='n1024'"))
"""),
('m',"""
The paired intervals use 2,000 resamples of complete validation groups. They measure variation within a fixed Latin hypercube design, conditional on the fitted models. The 1,024-group constant Matérn GP has call price MAE around 4.39 and delta MAE around 0.0196. It improves substantially on the matched small network. The larger supervised network has lower errors with a much larger label budget. These results cannot separate training size from model class.

## 5 · Is uncertainty informative?

For a Gaussian predictive distribution, the negative log score penalises both large residuals and overconfidence. Empirical coverage counts the proportion of errors within the stated interval. Compare widths as well as coverage. Quintiles rank by predicted standard deviation before using true errors. A rising error profile would support screening difficult contracts. These are marginal diagnostics.
"""),
('c',"""
cols=['nll','coverage50','width50','coverage90','width90','coverage95','width95']
display(overall.query("task=='n1024' and side=='C' and model in @run.VARIANTS").set_index(['model','outcome'])[cols].round(5))
ranked=ordinary[(ordinary.task=='n1024') & ordinary.region.str.startswith('uncertainty')]
display(ranked.groupby(['model','outcome','region']).mae.mean().unstack().round(6))
entry=overall.query("task=='n1024' and outcome=='delta' and side=='C'").dropna(subset=['coverage95'])
chart(entry.set_index('model').coverage95.to_dict(),'Empirical 95% delta coverage','Dashed line marks 0.95',.95)
"""),
('m',"""
## 6 · Compute and limitations

Timing depends on hardware, training size and how often the likelihood is evaluated. The diagnostics CSV records the cost for every fitted model. Preparation time is shared within a task. The next cell also times regional predictions on this host using the archived ARD parameters. Rebuild the posterior by a fresh factorisation before timing. Compare with archived predictions subject to numerical tolerance. Timing includes price and derivative means, posterior scales and the parity conversion.
"""),
('c',"""
from time import perf_counter
display(diagnostics[['task','model','prep_seconds','setup_seconds','predict_seconds','peak_mib']])
times=[]
with np.load(out/'n1024.npz',allow_pickle=False) as z:
    settings=json.loads(str(z['receipt']))['variants']
    for name in run.VARIANTS:
        report=settings[name]
        analytic=name.startswith('analytic')
        target=(z['p']-(run.anchor(z['train'])[0] if analytic else 0))/z['train'][:,0]
        theta=np.log(np.r_[report['length'],report['amplitude']/report['output_scale'],
                           report['noise_sd']/report['output_scale']])
        fit=run.Emulator.__new__(run.Emulator)
        fit.analytic=analytic
        fit.model=run.GP(run.features(z['train']),target,report['kernel'],theta=theta,
                         optimise=False,constant=not analytic)
        for region in np.unique(z['region']):
            ix=z['region']==region
            batch=z['x'][ix]
            before=perf_counter()
            pred,sd=fit.predict(batch)
            times.append([name,region,len(batch),1000*(perf_counter()-before)])
            np.testing.assert_allclose(pred,z[name][ix],atol=1e-4,rtol=1e-6)
            np.testing.assert_allclose(sd,z[name+'_sd'][ix],atol=1e-4,rtol=1e-6)
display(pd.DataFrame(times,columns=['model','region','pairs','ms']).pivot(index='region',columns='model',values='ms'))
"""),
('m',"""
The RBF call-delta intervals at 1,024 groups cover roughly 82–86% at the nominal 95% level. The Matérn variants are closer to nominal coverage. A GP uncertainty score is therefore a candidate for exploration, with no guarantee of calibrated probabilities. The next stage estimates a different function, the loss of a complete calibration surface.

## Reproduce from the repository root

Python 3.12, the parent requirements and a C++17 compiler are sufficient. Set CXX to the executable on this host. Allow about 1 GiB per process. The recorded experiment used seven disjoint tasks on a Linux CPU host. The first grid launches found no g++ executable. They were rerun with the installed clang++ after the unit checks. All seven output files passed independent collection checks. Do not overwrite the published results.

    export SPX_PYTHON="$PWD/.venv/bin/python"
    export CXX=clang++
    ./python.sh extensions/tests/test_gp12.py
    for job in grid01 grid05 grid10 grid20 n256 n512 n1024
    do
        ./python.sh extensions/scripts/gp12.py --task "$job" --out extensions/replay12
    done
    ./python.sh extensions/scripts/gp12.py --merge --out extensions/replay12
    ./python.sh extensions/scripts/gp12.py --verify --out extensions/replay12

Check numerical predictions, masks, effective sample sizes and optimisation flags before comparing timings. Timings and archive hashes can change on a new host. Preserve the original registered receipt.
""")]
if __name__=='__main__':
    build('12_gp',cells)
