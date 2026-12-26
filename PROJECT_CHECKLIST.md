# Submission checklist

A checked item requires evidence in the submission folder. Computations performed elsewhere remain pending here until their evidence is included and checked.

## Research question

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

## Required evidence

- [ ] 00–05 · Protocol and SPX data. Reconcile 2010–2023 coverage, splits, quotes, settlement, forwards and implied volatilities. Disclose prior January 2023 exposure.
- [x] 06 · [Numerical Heston](notebooks/06_heston.ipynb) including fallbacks, parity and delta checks.
- [x] 07 · [PDE benchmark](notebooks/07_pde.ipynb) including mesh and boundary error.
- [x] 08 · [Monte Carlo checks](notebooks/08_mc.ipynb) and numerical diagnostics.
- [ ] 09 · [Baseline results](notebooks/09_calibration.ipynb) verified. Include the full raw-input calibration route. Restrict conclusions to the baseline settings.
- [x] 10 · [Synthetic development labels](notebooks/10_synthetic.ipynb). Check 213 files, group separation, parity, validity and exclusions.
- [x] 11 · [Network selection](notebooks/11_mlp.ipynb). Compare direct and residual networks with Black–Scholes and a linear control. Audit fixed-strike delta and sensitivity to seeds.
- [ ] 14 · Freeze source, inputs, statistical design and selected model before reserved access. Report out-of-sample price, delta and timing comparisons.
- [ ] 15 · Compare the three engines on matched market contracts with fixed parameters and separate refits. Report failures and coverage by session.
- [x] 16 pilot · Run the three hedge rules on 32 matched development paths and verify the cash identities.
- [x] 16 · [Development hedge ledger](notebooks/16_hedging.ipynb) and paired 95% interval. Check 30, 60 and 120 simulation steps.
- [ ] 16 · Confirm separately after the freeze. Compare matched self-financing hedges, transaction costs and net losses. Primary endpoint is the paired change in 95% Expected Shortfall. Report the 99% sensitivity.
- [x] 17 · [Development simulation](notebooks/17_nested.ipynb) with two independent nested replications.
- [ ] 17 · Confirm after the freeze. Measure ten-day portfolio risk at 97.5% using matched scenarios, nested reference repricing and uncertainty checks.
- [ ] 22–23 · Audit leakage, paired uncertainty, numerical error, selection and coverage. Generate tables and figures from evidence.
- [ ] 24–26 · Complete the English SIAM paper, tool disclosure, clean reproduction, presentation and submission.

## Interpretation

Estimate each difference as MLP minus optimised Heston. Retain classical Heston as an independent numerical benchmark. Hold initial premium, contract, scenario and trading costs fixed for the delta comparison. Report estimates and confidence intervals even when zero is included. Use the same scenarios for the tail comparison and recompute tail membership by method. Distinguish model training cost from inference and full calibration time.
