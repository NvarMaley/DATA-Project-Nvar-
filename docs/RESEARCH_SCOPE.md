# SPX option risk · Revised analysis plan

## Research question

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

The development scope changed on 26 December 2026 to prioritise the question in the original project brief. The change followed a review of computing time and partial development coverage. The original task inventory and the completed work remain available. The change precedes formal test evaluation. Previously viewed January 2023 observations must still be disclosed. No access gate is opened by this document.

## Active checklist in execution order

- [ ] 00–09. Preserve all completed data and numerical checks. Verify the 2010–2022 baseline receipts for both Heston implementations and the validation coverage. Keep unresolved controls visible. Record C04 as interrupted. Exclude its partial results from confirmatory inference.
- [ ] 10. Generate paired calls and puts on the fixed synthetic design. Separate complete surfaces, record invalid labels and regenerate the input digest. Use training and validation only for selection.
- [ ] 11. Compare the direct and residual MLP with the linear and Black–Scholes controls. Restore checkpoints, validate fixed-strike deltas and separate training cost from pricing latency. Retain the original seed, split, error tolerances and selection budget.
- [ ] 14. Freeze the design, data hashes, endpoints, path counts, seeds and statistical comparisons before reserved access. After authorisation evaluate the synthetic holdout and stress sets once.
- [ ] 15. Compare classical Heston, optimised Heston and MLP on matched contracts. Separate fixed-parameter pricing from refitting. Report coverage losses, failures and end-to-end time with identical timing populations. Keep the 2023 exposure split.
- [ ] 16. Use the same paths, contracts, funding, transaction costs and rebalancing dates. Compare the paired hedging losses and isolate the effect of replacing only the delta. Reconcile cash flows.
- [ ] 17. Retain nested reference repricing and MLP repricing on identical scenarios. Report VaR, Expected Shortfall at 97.5%, paired differences, tail counts, inner simulation error and uncertainty. Keep the registered simulation budgets.
- [ ] 22–26. Audit numerical errors, coverage, leakage and uncertainty. Rebuild all tables from recorded evidence. Complete the English SIAM article, code, dependency list, saved outputs, runtime and hardware statement, reproduction checks, presentation and submission.

## Scope decisions

C04 varied the calibration settings. It stopped for runtime reasons after faster jobs had completed first. Preserve every receipt and original plan. The partial sample cannot establish robustness across settings. Report claims conditional on the baseline specification. Never convert the incomplete C04 task into a pass.

Defer notebooks 12 and 13, active selection in R04, 18a and 18b, 19, 20a and 20b, 21 and ANN01. The main analysis uses a supervised price network and its derivative. Additional Gaussian processes, hedge policies, American contracts, baskets, clustering, full Shapley decomposition and PINN training are outside the primary comparison. Preserve prior code and outputs. Keep the descriptive VIX and maturity breakdowns already planned for the main sample. Remove dependent model comparisons from exhibits and conclusions.

Use paired uncertainty intervals at the sampling unit appropriate to each endpoint. Resample dates in blocks for market errors, whole paths for hedging and matched outer scenarios for tail differences. Recompute tail membership for each method inside each replicate. Retain the original confidence levels and report estimates even when intervals include zero. A precise price fit alone does not establish hedge or risk equivalence.

[Course requirements, sections 3–5 and 7](https://unil-ada.github.io/materials/project/project-requirements.pdf)
