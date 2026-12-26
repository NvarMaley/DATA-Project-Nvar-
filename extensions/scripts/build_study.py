"""Join the verified SPX analyses without changing the G1 release. OpenAI Codex assisted."""
from render1213 import build

cells=[
('m',"""# SPX · Does neural pricing change the risk of a delta hedge?

**Reading guide and reproducible checks** · European SPX options, 2010–2023

The classical numerical Heston engine supplies the reference. The optimised engine checks whether numerical acceleration changes the answer. The multilayer perceptron (MLP) learns the pricing map. Its economic test is the change in the 95% Expected Shortfall of matched hedging losses. A price error alone cannot answer that question.

### 1. Study design and data

Read [the protocol](../../notebooks/00_protocol.ipynb) and [data cleaning](../../notebooks/02_quotes.ipynb) before comparing results. The [calendar](../../notebooks/01_calendar.ipynb), [forwards](../../notebooks/03_forward.ipynb), [settlement](../../notebooks/04_settlement.ipynb) and [implied volatility](../../notebooks/05_iv.ipynb) determine which contracts can be matched.

Use 2010–2019 for development and 2020–2022 for validation. January 2023 was examined before the [G1 release](../../notebooks/14_freeze.ipynb). Report it separately and retain February–December as a sensitivity alongside the full evaluation. G1 pins the model and scoring rules. The complementary analyses are exploratory because 2023 outcomes were available when they were developed. The integrity check below establishes the identities of the inputs and recalculates published statistics. It cannot establish who saw which outcomes.

### 2. Pricing and approximation

Start with [Heston integration](../../notebooks/06_heston.ipynb), [finite differences](../../notebooks/07_pde.ipynb), [Monte Carlo](../../notebooks/08_mc.ipynb) and [daily calibration](../../notebooks/09_calibration.ipynb). Follow the construction of [synthetic examples](../../notebooks/10_synthetic.ipynb) and [the MLP](../../notebooks/11_mlp.ipynb). [Gaussian process regression](12_gp.ipynb) gives a second learned pricing map and uncertainty diagnostics. Its smaller training sample prevents an equal-budget claim.

Check [validation and timings](../../notebooks/14_validation.ipynb) and [synthetic errors](../../notebooks/14_synthetic.ipynb). The network met the delta target but missed the joint price and delta criterion. This motivates a separate economic test.

### 3. What changes when January is excluded?

Compare [validation prices](../../notebooks/15_market.ipynb) and [2023 prices](../../notebooks/15_evaluation.ipynb). On each matched session compute the mean absolute price error and subtract the reference error before averaging across sessions. Positive gaps favour Heston. Preserve all three windows, both samples and the original block lengths. The table highlights five-session blocks. The compatible sample is primary. The broader sample checks sensitivity."""),
('c',"""from pathlib import Path
import sys
from IPython.display import display
root=next(d for d in (Path.cwd(),*Path.cwd().parents) if (d/'extensions/scripts').is_dir())
sys.path.insert(0,str(root/'extensions/scripts'))
import exposure_audit
summary,tests=exposure_audit.run()
shown=tests.query("panel=='fixed' and block==5 and pair=='mlp − guarded'")
display(shown[['sample','window','days','gap','lo','hi','descriptive']].round(5))"""),
('m',"""In the compatible sample the mean absolute price error gap is 0.992 points for the full year and 1.017 for February–December. Excluding January leaves the ordering intact. The intervals are conditional on the fitted models and observed sessions. The windows overlap, so they do not provide independent replications.

[Prior VIX groups](../../notebooks/20b_regimes.ipynb) and the [lagged mixture](20b_regimes.ipynb) ask whether errors vary systematically by market conditions. Sparse groups limit a monotone interpretation. [Grouped feature attribution](../../notebooks/21_shapley.ipynb) describes the fitted pricing function.

### 4. From prices to losses

[Delta hedging](../../notebooks/16_hedging.ipynb), [nested risk](../../notebooks/17_nested.ipynb) and [the frozen comparison](../../notebooks/17_confirmation.ipynb) provide the economic evidence. Read the matched denominator, bootstrap intervals and extrapolation diagnostics together. Ten-day portfolio risk and the primary hedge-loss tail are separate outcomes.

For one short ATM call, compare net losses with daily rebalancing and a one-basis-point fee. Each resample keeps the same paths across engines and the original size of each simulation stream. Rank the worst 5% of losses separately for each method. Fractional weight at the tail boundary keeps the mass exactly at 5%. The interval measures simulation variability under one risk-neutral calibration, not uncertainty over future markets."""),
('c',"""import numpy as np, json
from spxv2.hedge_review import upper_mean
rule=json.loads((root/'config/evaluation.json').read_text())['confirmation']
file=root/'evidence/confirmation/hedge16.npz'
exposure_audit.verify(file,'b5dece51576a1a06bb677e826cdfe0929f8902851aef6d902521788f51b0e6b9')
with np.load(file,allow_pickle=False) as h:
    net=h['losses'][:,0,1]
    keep=np.isfinite(net).all(axis=0)
    losses=net[:,keep]
    streams=h['seeds'][keep]
groups=[np.flatnonzero(streams==s) for s in rule['hedging_seeds']]
assert sum(map(len,groups))==keep.sum()==29603 and keep.size==rule['paths']
rng=np.random.default_rng(rule['bootstrap'])
def gap(x):
    return upper_mean(x[2],.95)-upper_mean(x[1],.95)
estimates=[]
for _ in range(2000):
    draw=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
    estimates.append(gap(losses[:,draw]))
result=np.r_[gap(losses),np.quantile(estimates,[.025,.975])]
np.testing.assert_allclose(result,[-240.597972,-255.821403,-224.783047],atol=1e-5,rtol=0)
print('Matched paths',keep.sum(),'of',keep.size)
print('MLP minus optimised ES95, USD per contract and paired 95% interval',result.round(2))"""),
('m',"""On the 29,603 matched paths, the MLP reduced simulated 95% Expected Shortfall by USD 240.60 per contract relative to optimised Heston. The paired interval for MLP minus optimised Heston is −255.82 to −224.78 USD. This is compatible with worse price accuracy. A tail loss depends on the hedge positions along each path. The mean loss difference is much smaller and changes sign in the all-path comparison with classical Heston. The result does not establish lower realised risk.

The [LSTM](18a_lstm.ipynb) and [reinforcement learning](18b_policy.ipynb) studies change the hedge decision itself. The comparison uses 29,603 matched paths out of 30,000 and one calibration date. The MSE control outperformed the tail-trained LSTM in the recorded tail comparison. Reinforcement learning showed greater seed sensitivity. Neither experiment isolates replacement of the pricing engine.

### 5. Transfer limits

[American SPY options](19_spy.ipynb) introduce an exercise choice absent from European SPX. The classifier test lies outside the training spot range. Both models reduced simulated put regret and increased call regret on the clear evaluation sample. [The ten-asset basket](20a_basket.ipynb) tests dimension reduction in simulation. Six directions beat random projection but lost accuracy against the full regression. These studies have different targets and do not enter the primary estimate.

### Verification and reconstruction

Consult [the bias audit](../../notebooks/22_audit.ipynb), [exhibits](../../notebooks/23_exhibits.ipynb) and [reproduction instructions](../../notebooks/25_reproduction.ipynb). Run this guide in the full repository with Python 3.12 and the root requirements. Its cell recomputes the market comparisons from daily evidence, including the original paired block calculations. Use the linked numerical notebooks to rebuild their upstream inputs. The [reviewed notebook runner](../README.md) covers the complementary analyses separately. OpenAI Codex assisted with implementation, analysis and documentation.""")]
if __name__=='__main__':
    build('00_study',cells)
