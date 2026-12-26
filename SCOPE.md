# SPX study scope and acceptance criteria

## Primary question

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

The decision concerns one substitution. Compare scalar adaptive integration, guarded batch integration and the selected supervised network. Retain Black–Scholes as a control and residual anchor. Numerical checks establish the credibility of the reference. Forecast quality, execution time, hedging loss and mark-to-market risk are different quantities.

## What would count as evidence?

| Outcome | Design | Interpretation |
|---|---|---|
| Primary economic outcome | Matched 30-day short-call paths, common premium, daily hedge, one basis point, multiplier 100. Estimate MLP minus guarded Heston ES95 with 2,000 paired path resamples. | Show mean loss alongside tail loss. Report ES99, costs, trading interval, grid refinement and coverage. |
| Synthetic accuracy | Calls and puts remain paired by surface. At 2,500 spot require both price MAE below 1 and fixed-strike delta MAE below 0.01. Show tails and group-bootstrap uncertainty. | Missing a target is a result. Report unsupported references and stress results separately. |
| Computational cost | Price-only inference on 1,024 heterogeneous contracts is primary. Rotate all methods on one host. Show shared-parameter batches, individual contracts and joint price/delta work. | Report hardware and timing units. Repeated-batch speed cannot establish faster end-to-end calibration. |
| Market fit | Use the same eligible side keys and report exclusions. Compare both shared parameters and independent three-start refits. Weight sessions equally. Also show quote weighting and bid–ask coverage. | Report validation and evaluation separately. Use paired session blocks of 5, 10 and 20 days. |
| Ten-day risk | Hold positions fixed. Revalue a call and three-strike ladder with all engines and independent nested simulations. | ES97.5 is a liability estimate. Lower estimated risk need not imply lower realised loss. |

## Explanatory diagnostics

These analyses were added after viewing development results. They do not determine model selection, thresholds or the main endpoint.

* **Financial restrictions** in 14, 16 and 17. Report price bounds, delta bounds and put–call parity, including the size of deviations and the effect of bounding positions or prices.
* **Market regimes** in 20b. Use strictly prior VIX observations to stratify validation errors. Compare method differences and error levels.
* **Grouped SHAP** in 21. Attribute absolute price and delta discrepancies to six groups on validation surfaces. Vary the training background and check additivity.

## Separation and handoff

The historical split is 2010–2019 development, 2020–2022 validation and 2023 evaluation. January 2023 was previously examined. Disclose it separately and also show February–December. Never use evaluation outcomes to change the selected network. Freeze code, data identities, parameters and analysis rules before accessing reserved labels. Distinguish exploratory simulations from independent confirmation and state any previous exposure.

Only executed English notebooks with reproducible evidence belong in the submission. Default replay reads cached evidence. Optional reconstruction commands must identify external requirements and resource costs. The author prepares the paper, presentation, tool disclosure and final submission. The technical deliverable supplies the code, numerical evidence, tables, figures and reproduction checks. Other research extensions remain outside the delivery tree.
