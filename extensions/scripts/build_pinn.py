"""Build the isolated PINN research appendix. OpenAI Codex assisted."""
from render1213 import build

cells=[('m',r"""
# ANN01 · Does the Heston equation improve a supervised option price model?

**Exploratory appendix.** We ask whether adding an equation residual improves price and delta accuracy on one synthetic law. The comparison is paired by initialisation and evaluation state. The main SPX network and G1 decision remain fixed. The [design](../plans/ANN01_pinn.md) was specified after the main study and before this experiment's own held-out evaluation.

The primary comparison adds an equation weight of one to the model with payoff and spatial boundary constraints. The supervised-only arm measures the combined effect of adding payoff and spatial constraints beyond the label domain. The primary comparison isolates the additional equation loss under this training design. Every estimate is conditional on the chosen solution, training budget and three initialisations. A pricing experiment alone cannot establish a hedging benefit.

## 1 · Equation, units and controls

Under risk-neutral dynamics, $dS=(r-q)S\,dt+\sqrt{v}S\,dW_S$ and $dv=\kappa(\theta-v)\,dt+\xi\sqrt{v}\,dW_v$, with $dW_S dW_v=\rho\,dt$. Write $x=S/K$, $\tau=T-t$, and $u=C/K$. Thus $C_t=-Ku_\tau$, $C_S=u_x$, $C_{SS}=u_{xx}/K$, $C_v=Ku_v$, $C_{Sv}=u_{xv}$. Applying the discounted generator gives

$$R=u_\tau + ru -(r-q)xu_x-\kappa(\theta-v)u_v
-\tfrac12 v(x^2 u_{xx}+2\rho\xi x u_{xv}+\xi^2 u_{vv})=0.$$

The two symmetric covariation terms cancel the factor one half on the mixed term. At zero variance all second-order terms vanish, while $\kappa\theta u_v$ persists. With inputs $(x/2-1,4v-1,2\tau-1)$, the physical first derivatives multiply the network derivatives by $1/2,4,2$. Multiply the factors for each second derivative, giving $2$ for the mixed derivative. The [trainer](../scripts/pinn_train.py) differentiates through this map. The [review](../scripts/pinn_evaluate.py) propagates derivatives independently with NumPy.

We fix $K=100$, $\kappa=2$, $\theta=0.04$, $\xi=0.3$, $\rho=-0.7$, $r=0.03$, $q=0.015$. At expiry $u=(x-1)^+$. At $x=0$ set the target to zero. At $x=4$ approximate the far-field value by $4e^{-q\tau}-e^{-r\tau}$. On $v=0.5$ use continuation of the equation. This is a finite-domain assumption. The [manufactured tests](../tests/test_pinn_train.py) check signs, mixed derivatives and zero variance.
"""),
('c',"""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from IPython.display import SVG, display
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'extensions/scripts/pinn_evaluate.py').is_file())
sys.path[:0] = [str(root/'src'), str(root/'extensions/scripts')]
import pinn_evaluate as pe
folder = root/'extensions/evidence/pinn'
design = json.loads((folder/'design.json').read_text())
assert pe.sha(folder/'design.json') == '2719e7e27c45ca8da7aa077e75bfdb9aa1b828eb63f9a1e90539ab8c4e2429fa'
development, models = pe.verify_development(folder)
print('Development models verified',len(models))
print('Training design', design['trial_count'], 'jobs of', design['steps'], 'updates')
"""),
('m',r"""
## 2 · Synthetic labels and validation

The [numerical design](../scripts/pinn_data.py) uses independent scrambled Sobol sequences for train, validation and test, seeds 581011, 581012 and 581013. The coordinates span $[0.65,1.4]$ in $x$, $[0.01,0.16]$ in variance and $[30/365,0.75]$ years. No input is a historical quote. We require unique states at float32 precision and agreement between ordinary and tighter adaptive quadrature. The scalar delta is available for audit. Only call prices supervise the network.

Each of four hidden layers has 128 tanh units. Adam uses 2,000 updates with cosine decay from 0.001 to 0.00001. Three initialisation seeds (571201–571203) pair five variants. Within a seed, independent streams supply common supervised batches (1,024 states with replacement), expiry draws (1,024), boundary draws (256 per face) and interior draws (4,096). Physics draws cover $[0,4]\times[0,0.5]\times[0,1]$. Consequently even the zero-residual boundary model sees constraints beyond the supervised box.

Let $M$ denote mean squared error in the indicated units. The objective is
$$M_{\rm data}+M_{\rm payoff}+(M_{\rm left}+M_{\rm right})/2
+\lambda[M_{R,\rm int}+(M_{R,0}+M_{R,0.5})/2].$$
The data-only arm retains just the first term. The next arm sets $\lambda=0$, followed by 0.1, 1 and 10. The residual is expressed per year on a one-year domain. Report the earliest minimum validation price MSE among 80 checks after updates 25 through 2,000. Component gradients are unweighted before the update. Inactive terms and unmeasured steps have missing entries. No checkpoint is chosen by delta or test performance.
"""),
('c',"""
for split in ('train','val'):
    print(split, len(development[split+'_x']), 'states, outside the original MLP box',
          int(development[split+'_ood'].any(axis=1).sum()))
    print('Maximum refinement changes in price and delta',
          100*abs(development[split+'_refinement_y']).max(),
          abs(development[split+'_refinement_delta']).max())
histories = {}
for name in pe.MODELS:
    z = pe.load(folder/'jobs'/(name[3:]+'.npz'))
    histories[name] = pd.DataFrame(z['history'],columns=z['columns'])
run = pd.DataFrame([{**{k:m[k] for k in ('job','seed','arm','best_step','best_val_mse','threads','seconds','peak_rss_mib')},
                     'validation_rmse':100*np.sqrt(mse)} for m,_,mse in models])
display(run.round(8))
display(pd.DataFrame({k:h.loc[h.val_mse.idxmin()] for k,h in histories.items()}).T.round(7))
"""),
('m',r"""
## 3 · Compare prices and Greeks on identical states

After [freezing the checkpoints](../evidence/pinn/freeze.json), evaluate 1,024 new states. Use the common finite intersection of both call and put prices and deltas across all 21 rows, including grid checks. Retain economically inadmissible finite estimates. Report joint price and delta legality separately from availability. Compare each method with the tight scalar reference in currency units at strike 100 and dimensionless delta. The guarded implementation may fall back to adaptive integration.

For the original trial 14 network, homogeneity maps the same state to spot 2,500 and strike $2500/x$. Price rescales linearly and delta is unchanged. Its training box in $K/S$ excludes some states. The common in-support comparison helps distinguish extrapolation. The supervised MLP learned a broader family of Heston laws, so the matched ablations are more informative about adding the equation.

The independent finite-difference solver uses three ADI grids with spatial and temporal counts $(80,40,40)$, $(160,80,80)$ and $(320,160,160)$. Inspect successive refinements rather than assuming the finest grid is exact. PINN puts use $p=u-xe^{-q\tau}+e^{-r\tau}$ and $p_x=u_x-e^{-q\tau}$. Their parity check is an algebraic identity. Scalar pricing also shares probability terms across sides.
"""),
('c',"""
pred, tables = pe.review(folder)
metrics, coverage, contrasts = (tables[k] for k in ('metrics','coverage','contrasts'))
print('New states',len(pred['x']), 'common',int(pred['common'].sum()),
      'inside original MLP support',int(pred['in_support'].sum()))
print('Guarded fallback counts, call and put',pred['guarded_fallback'].sum(axis=0))
display(coverage.query("subset=='all'"))
display(metrics.query("subset=='all'").pivot(index='method',columns='side',
          values=['n','price_mae','delta_mae','price_max','delta_max']).round(7))
display(metrics.query("subset!='all' and side=='C'").pivot(index='method',columns='subset',
          values=['n','price_mae','delta_mae']).round(6))
display(contrasts.query("seed==0 and side=='C' and subset=='all'").round(7))
"""),
('m',r"""
## 4 · Paired evidence across seeds

For each seed subtract the comparator's absolute error from the first model's error on each common state and average. Negative gaps favour the first model. The colour identifies the arm, and each dot is one seed. These are descriptive ranges. Three seeds and one scrambled test design cannot identify population uncertainty.
"""),
('c',"""
focus=contrasts.query("side=='C' and subset=='all' and seed!=0")
display(focus[['comparison','seed','first','reference','price_gap','delta_gap']].round(7))
display(tables['seed_ranges'].query("side=='C'").round(7))
def seed_plot(df):
    colours=['#006b65','#375a85','#985016','#6c4a9d']
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 272" width="860">',
           '<rect width="860" height="272" fill="white"/><g font-family="sans-serif" font-size="13" fill="#16314d">',
           '<text x="12" y="22" font-weight="bold">Change in mean absolute error · call · 3 paired seeds</text>']
    for j,(col,title) in enumerate([('price_gap','Price at K = 100'),('delta_gap','Spot delta')]):
        v=max(1e-10,abs(df[col]).max())*1.1
        centre=333+j*348
        lines.append(f'<text x="{centre}" y="49" text-anchor="middle">{title}</text>')
        lines.append(f'<path d="M{centre},58v158" stroke="#a0abb5" stroke-dasharray="4,3"/>')
        for h,(key,d) in enumerate(df.groupby('comparison',sort=False)):
            y=78+39*h
            if not j: lines.append(f'<text x="12" y="{y+4}">{key}</text>')
            xx=centre+149*d[col].to_numpy()/v
            lines.append(f'<path d="M{xx.min()},{y}H{xx.max()}" stroke="{colours[h]}" stroke-width="2"/>')
            for k,x in enumerate(xx):
                lines.append(f'<circle cx="{x}" cy="{y+10*(k-1)}" r="4" fill="{colours[h]}"/>')
        for z in [-1,0,1]:
            lines.append(f'<text x="{centre+z*149}" y="235" text-anchor="middle">{z*v:.3g}</text>')
    lines.append('<text x="12" y="261">Left of zero favours the first arm. Primary compares equation weight 1 with payoff and boundary supervision.</text></g></svg>')
    return SVG(''.join(lines))
display(seed_plot(focus))
"""),
('m',r"""
## 5 · Numerical and computational diagnostics

The [diagnostic grids](../scripts/pinn_evaluate.py) are independent of the supervised samples and use new scrambled Sobol seeds 581014 through 581019. Report the root mean square and maximum absolute error over 4,096 interior points and 1,024 points on each face and at expiry. Price constraints use $C/K$ and the residual uses $C/K$ per year. The central difference at $x\pm h$ checks the network's own derivative at two step sizes. Agreement with that derivative does not demonstrate economic accuracy.

Times are observed batch durations. The scalar calculation includes both tolerances and both option sides. The PDE builds grids for both sides. Neural timings exclude fitting and checkpoint loading. The PINNs derive puts by parity. Use the resource rows to judge computational scale. Different devices, thread counts and workloads preclude a universal speed ranking.
"""),
('c',"""
diag=tables['diagnostics']
display(diag[['method','seed','arm','interior_rms','payoff_rms','left_rms','right_rms',
              'zero_rms','upper_rms','fd_max','fd_half_max']].round(8))
display(diag.filter(regex='method|_max$').round(8))
display(tables['timing'].round(6))
"""),
('m',r"""
## 6 · Interpretation and limits

**The equation reduced the residual but worsened price and delta accuracy at this budget.** All 1,024 states survived the finite comparison. Across the three paired seeds, adding weight 1 increased call price MAE by 0.2030 to 0.3873 currency units at strike 100 and delta MAE by 0.04190 to 0.04802. The direction held inside the original MLP support (861 states) and outside (163). Put gaps coincide by parity. Both alternative positive weights also raised both errors in every seed on the full sample.

The interior residual RMS fell from 0.387–0.599 to 0.0124–0.0169 at weight 1. Yet only 653–672 of 1,024 predictions per side passed the joint economic bounds at that weight. The test starts at 30 days to expiry, so these observations cannot isolate behaviour at the payoff kink. The separate supervised controls had call price MAE 0.258–0.300, compared with 1.226–1.352 after adding payoff and spatial boundary losses alone. Much of the deterioration therefore preceded the equation term. The experiment cannot separate the effects of competing gradients, domain size and finite optimisation.

For scale, the original MLP had call price MAE 0.0472. The independent grid solver fell from 0.00932 through 0.00234 to 0.000585 as resolution doubled. The guarded calculation agreed with the reference within numerical precision on average. A better fit to these synthetic prices alone would still leave the trading question open.

Training used Linux CPUs with PyTorch 2.7.1, one to four threads per fit and at most 620 MiB measured peak resident memory per process. The sum of fit durations was 39.5 minutes (74.7 CPU minutes), with individual equation fits taking 162–378 seconds. Parallel fits overlap. Evaluation used macOS and PyTorch 2.7.0 with an independent NumPy replay.

The sample spans one fixed parameter vector and one option family. The supervised box is narrower than the physics box. Additional gradient terms change the optimisation problem and cost. Three initialisations test sensitivity to training randomness but cannot support a significance claim. This appendix does not recalibrate the SPX market, replace the selected MLP or revise the reported loss estimates.

## 7 · Reproduce

For the saved replay start a clean Python 3.12 kernel with the base requirements and run the notebook from the first cell. It checks the training design, model hashes, all 30,000 updates, validation selections, diagnostics, predictions and comparison tables. It uses NumPy for network evaluation. No training or solver run is required.

For new labels, training and a new numerical reconstruction use a fresh environment with a C++17 compiler and the [PyTorch dependencies](../requirements-18.txt). Run from the repository root. The new output directory must not exist. The [driver](../scripts/pinn_rebuild.py) reads the original thread counts, rebuilds training data, performs all 15 fits, seals their validation checkpoints, reconstructs the same test design and verifies the new tables. A repeated test design is not fresh evidence. Compare the resulting tables by method, seed, side and subset. Small floating-point differences may affect the training path.

~~~sh
export SPX_PYTHON="$(command -v python)"
./python.sh -B -m unittest discover -s extensions/tests -p 'test_pinn_*.py'
./python.sh -B extensions/scripts/pinn_evaluate.py --verify
./python.sh -B extensions/scripts/pinn_rebuild.py --out runs/ann01_new
~~~

The complete [metric table](../evidence/pinn/result/metrics.csv), [contrasts](../evidence/pinn/result/contrasts.csv), [diagnostics](../evidence/pinn/result/diagnostics.csv) and [timings](../evidence/pinn/result/timing.csv) are retained with the saved predictions and histories.
""")]

if __name__=='__main__':
    build('ANN01_pinn',cells)
