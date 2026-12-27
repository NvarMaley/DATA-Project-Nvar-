# SPX study scope and acceptance criteria

## Guiding question

How do machine learning approximations of the Heston model affect pricing accuracy, computational efficiency, hedging performance and portfolio risk across different market regimes?

This question links the studies by task. It does not define additional confirmatory tests. The [paper](report/paper.pdf) and [study guide](notebooks/00_study.ipynb) distinguish price prediction, timing, hedge decisions and portfolio valuation. Regimes are studied where repeated market observations or multiple fitted laws are available.

## Primary experiment

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

The decision concerns one substitution. Compare scalar adaptive integration, guarded batch integration and the selected supervised network. Retain Black–Scholes as a control and residual anchor. Numerical checks establish the credibility of the reference. The [evaluation protocol](config/evaluation.json) fixes the selected network, sample and outcome. The null hypothesis is that MLP ES95 minus guarded Heston ES95 equals zero for the matched daily hedge. This is a conditional simulation test. The 2023 same-day pricing errors measure cross-sectional fit.

## What would count as evidence?

| Outcome | Design | Interpretation |
|---|---|---|
| Primary economic outcome | Matched 30-day short-call paths, common premium, daily hedge, one basis point, multiplier 100. Estimate MLP minus guarded Heston ES95 with 2,000 paired path resamples. | Show mean loss alongside tail loss. Report ES99, costs, trading interval, grid refinement and coverage. |
| Synthetic accuracy | Calls and puts remain paired by surface. At 2,500 spot require both price MAE below 1 and fixed-strike delta MAE below 0.01. Show tails and group-bootstrap uncertainty. | Missing a target is a result. Report unsupported references and stress results separately. |
| Computational cost | Price-only inference on 1,024 heterogeneous contracts is primary. Rotate all methods on one host. Show shared-parameter batches, individual contracts and joint price/delta work. | Report hardware and timing units. Repeated-batch speed cannot establish faster end-to-end calibration. |
| Market fit | Use the same eligible side keys and report exclusions. Compare both shared parameters and independent three-start refits. Weight sessions equally. Also show quote weighting and bid–ask coverage. | Report validation and evaluation separately. Use paired session blocks of 5, 10 and 20 days. |
| Ten-day risk | Hold positions fixed. Revalue a call and three-strike ladder with all engines and independent nested simulations. | ES97.5 is a liability estimate. Lower estimated risk need not imply lower realised loss. |

## Exploratory comparisons and limits

| Question | Evidence | Interpretation |
|---|---|---|
| Does the choice of benchmark matter? | [17 controls](notebooks/17_controls.ipynb) and [17b](notebooks/17b_regimes.ipynb) compare pricing deltas and the covariance hedge under fitted laws. | The 30 additional dates were selected within lagged VIX groups. Path intervals condition on these dates. |
| What if the network chooses a position? | [18c](notebooks/18c_transfer.ipynb) evaluates nine rules on one path intersection. | Trading policies and pricing rules have different inputs, objectives and constraints. Their common outcome is hedging loss. |
| What else changes the price? | [12](notebooks/12_gp.ipynb), [13](notebooks/13_search.ipynb) and [C04](notebooks/C04_sensitivity.ipynb) separate surrogate error, search quality and calibration assumptions. | The label budget, calibration objective and scoring sample must be stated for each comparison. |
| Which choices move portfolio risk? | [21](notebooks/21_modules.ipynb) varies calibration, premium, hedge and day-ten valuation. | A lower liability estimate can reflect a pricing bias. |
| Does enforcing a pricing equation help? | [ANN01](notebooks/ANN01_pinn.ipynb) and [ANN02](notebooks/ANN02_regimes.ipynb) use synthetic states. | Compare price and delta errors within each design. The equation residual is a training diagnostic. |

The separate SPY exercise and simulated basket applications address early exercise and high-dimensional regression. Neither supplies evidence for the primary SPX hedge test. The [checklist](PROJECT_CHECKLIST.md) covers all supplementary studies.

## Explanatory diagnostics

These analyses were added after viewing development results. They do not determine model selection, thresholds or the main endpoint.

* **Financial restrictions** in 14, 16 and 17. Report price bounds, delta bounds and put–call parity, including the size of deviations and the effect of bounding positions or prices.
* **Market regimes** in 20b. Use strictly prior VIX observations to stratify validation errors. Compare method differences and error levels.
* **Grouped SHAP** in 21. Attribute absolute price and delta discrepancies to six groups on validation surfaces. Vary the training background and check additivity.

## Separation and handoff

The historical split is 2010–2019 development, 2020–2022 validation and 2023 evaluation. January 2023 was previously examined. Disclose it separately and also show February–December. Never use evaluation outcomes to change the selected network. Freeze code, data identities, parameters and analysis rules before accessing reserved labels. Distinguish exploratory simulations from independent confirmation and state any previous exposure.

The [reproduction guide](notebooks/25_reproduction.ipynb) separates verification of saved evidence from fresh numerical fits. The [paper guide](report/PLAN.md) identifies the sources of the three tables and two figures. The [submission checklist](PROJECT_CHECKLIST.md) records the remaining author checks.
