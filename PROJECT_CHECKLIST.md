# Submission checklist

A checked item requires evidence in the submission folder. Computations performed elsewhere remain pending here until their evidence is included and checked.

## Guiding question

For European SPX options, how does approximating Heston prices with machine learning affect computation time and estimated portfolio risk, and how do pricing errors and hedging losses vary across volatility regimes?

## Primary experiment

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

The null hypothesis is zero difference in ES95 between the MLP and guarded Heston daily hedges. The [evaluation protocol](config/evaluation.json) defines the primary comparison. The [original scope](SCOPE.md) records the G1 design. The [study guide](notebooks/00_study.ipynb) links the exploratory studies by outcome.

## Evidence in reading order

The [data guide](SOURCES.md) distinguishes included inputs, frozen extracts and independent source checks. Checkmarks below refer to the evidence in this checkout. The analysis plans preserve the decisions recorded when the methods were specified. Their original task annotations are historical.

- [x] 00 · [Study guide](notebooks/00_study.ipynb). Verify frozen identities, reaggregate all market windows and recompute the paired tail interval.
- [x] 00 · [Protocol](notebooks/00_protocol.ipynb), primary outcomes and prior exposure.
- [x] 01 · [Date coverage](notebooks/01_calendar.ipynb), exceptions and split reconciliation.
- [x] 02 · [Rebuild the pretest quote screens](notebooks/02_quotes.ipynb) and reconcile monthly attrition.
- [x] 04 · [Settlement and contract ambiguity](notebooks/04_settlement.ipynb) in the labelled overlap.
- [x] 03 · [Forward panels](notebooks/03_forward.ipynb). Reconstruct fit-only carry, freeze roles and verify panel identities.
- [x] 05 · [Implied volatility](notebooks/05_iv.ipynb) and independent Black–Scholes inversion checks. Recompute the smile and export the bin medians and SVG from the three expiry slices.
- [x] 06 · [Numerical Heston](notebooks/06_heston.ipynb) including fallbacks, parity and delta checks.
- [x] 07 · [PDE benchmark](notebooks/07_pde.ipynb) including mesh and boundary error.
- [x] 08 · [Monte Carlo checks](notebooks/08_mc.ipynb) and numerical diagnostics.
- [x] 09 · [Baseline results](notebooks/09_calibration.ipynb) with saved session evidence and full recalibration from prepared panels. Restrict conclusions to the baseline settings.
- [x] 10 · [Synthetic development labels](notebooks/10_synthetic.ipynb). Check 213 files, group separation, parity, validity and exclusions.
- [x] 11 · [Network selection](notebooks/11_mlp.ipynb). Compare direct and residual networks with Black–Scholes and a linear control. Audit fixed-strike delta and sensitivity to seeds.
- [x] 12 · [Gaussian processes](notebooks/12_gp.ipynb). Retain all 28 fit outcomes and identify unequal budgets.
- [x] 13 · [Active calibration](notebooks/13_search.ipynb). Compare four parameter searches on the same 2020–2022 sessions at 25, 50 and 100 calls. Require all 2,268 job receipts, matched scalar fit and separate score errors, timing, exclusions, paired block intervals and Holm adjustment.
- [x] 14 · [Validation accuracy, financial restrictions and timing](notebooks/14_validation.ipynb).
- [x] 14 · [Freeze and exposure audit](notebooks/14_freeze.ipynb) before reserved evaluation.
- [x] 14 · [Synthetic test and stress](notebooks/14_synthetic.ipynb) with price and delta errors, exclusions and surface uncertainty. Resample complete groups within the fixed synthetic design. Interpret intervals conditionally on the design and fitted network.
- [x] 15 · [Validation on 2020–2022 market contracts](notebooks/15_market.ipynb) with matched pricing and independent refits.
- [x] 15 · [2023 evaluation](notebooks/15_evaluation.ipynb). Compare the three engines on matched market contracts with fixed parameters and separate refits. Report failures and coverage by session.
- [x] 15 · Check the fixed-parameter MAE gap with 40-session blocks and Bartlett HAC intervals, both with and without January.
- Optional 16 pilot · Run `./python.sh scripts/hedge16.py --count 32` to inspect matched counts and the three cash discrepancies. The pilot has no separate archived result. The full ledger supplies the accounting evidence.
- [x] 16 · [Development hedge ledger](notebooks/16_hedging.ipynb) and paired 95% interval. Check 30, 60 and 120 simulation steps.
- [x] 17 · [Primary daily hedge after the freeze](notebooks/17_confirmation.ipynb). Compare 29,603 matched daily hedges, transaction costs and net losses. The other 397 paths have rejected guarded decisions. Bound the empirical ES95 gap on all 30,000 paths. Primary endpoint is the paired change in 95% Expected Shortfall. Report the 99% sensitivity. Compare mean MLP minus classical losses on matched paths (−USD 0.64) and all paths (+USD 2.33). Report how often the hedge extrapolates. Both paired mean intervals include zero.
- [x] 17 · Inspect signed positions by maturity and spot, symmetric shifts, stream-level ES95, paired gross means and the [optional rejection audit](scripts/review_rejections.py).
- [x] 17 · [Development simulation](notebooks/17_nested.ipynb) with two independent nested replications.
- [x] 17 · [Separate static portfolio comparison](notebooks/17_confirmation.ipynb). Measure ten-day portfolio risk at 97.5% using matched scenarios, nested reference repricing and uncertainty checks.
- [x] 17 · [Grid and exposure checks](notebooks/17_controls.ipynb), R17.1–R17.4. Reconcile 120 blocks on 30,000 paths, compare 30/60/120 steps at fixed daily trading times, retain both variance bumps, account for missing decisions and compute 2,000 paired resamples within streams.
- [x] 17b · [Compare matched hedge losses](notebooks/17b_regimes.ipynb) under 30 historical calibrations following [protocol 17b.1–17b.10](extensions/plans/17b.md). Preserve group counts, failures, selection rules and all 3,600 blocks. Interpret sign changes on common paths. Verify 60 fit receipts, 900,000 paths, the independent cash account, paired resampling and both variance bumps. Report high-VIX sensitivity to omitting 2011 separately from simulation uncertainty.
- [x] 18a and 18b · [Sequence models](notebooks/18a_lstm.ipynb) and [learned policies](notebooks/18b_policy.ipynb). Preserve the paired mask, validation selection and seed sensitivity.
- [x] 18c · [Joint transfer](notebooks/18c_transfer.ipynb). Follow [T01–T04](extensions/plans/18c.md) after 17b and 18a–b. Keep 15 original fits and 35 new fits at fixed widths. Verify 30 paired ledgers, coverage by stream, all 300,000 date replicates, 144 Holm-adjusted contrasts, calendar omissions, costs and seed sensitivity. Check the compact replay against the path-level evidence.
- [x] 19 · [SPY](notebooks/19_spy.ipynb). Reconcile 204 monthly receipts, frozen action thresholds, ambiguity and extrapolation under the lagged scenario. Actual exercise is unobserved.
- [x] 20a · [Basket](notebooks/20a_basket.ipynb). Check gradients, random control and full-dimensional performance.
- [x] 20b · [Market regimes](notebooks/20b_regimes.ipynb) using lagged VIX.
- [x] 20b · [Mixture](notebooks/20b_mixture.ipynb). Check lagged features and matched regime contrasts.
- [x] 21 · [Grouped SHAP](notebooks/21_shapley.ipynb) for network errors and background sensitivity.
- [x] 21 · [Attribute portfolio tail discrepancies](notebooks/21_modules.ipynb) across premium, calibration, hedge and residual mark. Require verified chapter 13, the frozen confirmation paths, 120 blocks and all 16 coalitions. Check additivity and paired uncertainty.
- [x] 22 · [Audit](notebooks/22_audit.ipynb) completed for development and synthetic tests. Confirmation and annual reserved market results checked.
- [x] 23 · [Tables and figures](notebooks/23_exhibits.ipynb) generated for development and synthetic tests. Include confirmation and 2023 results. Contrast fixed-date and resampled-date ES95 intervals with the estimate excluding 2011.
- [x] C04 · [Sensitivity appendix](notebooks/C04_sensitivity.ipynb). Verify 156 monthly tables, 63,184 unique records and 31,592 engine pairs against chapter 09. Recompute 144 summary rows and 432 block comparisons. Report support, fit and scoring failures, Holm adjustments and sensitivity to sample, weights and block length.
- [x] ANN01 · [Physics-informed pricing under one law](notebooks/ANN01_pinn.ipynb). Verify 15 retained fits, 1,024 paired states and price, delta and equation diagnostics against the frozen design.
- [x] ANN02 · [Physics-informed pricing across 30 laws](notebooks/ANN02_regimes.ipynb). Verify the 17b roster, 450 fits, 30,720 law–state pairs and 90 paired seed comparisons. Distinguish the boundary control from the data-only control. Keep these descriptive findings separate from hedging and G1.
- [x] 25 · [Reproduction guide](notebooks/25_reproduction.ipynb). Compare the command order with the complete notebook inventory on macOS and Linux. The [README](README.md) records costs, dependencies and the scope of AI assistance. Reconciled the [evidence manifest](config/evidence_sha256.json) and restored the annual market archives to an empty directory. Reaggregation reproduced the published table hashes.

## Author and submission checks

- [x] 24 · [English SIAM paper](report/paper.pdf). Ten pages including references. The [source guide](report/PLAN.md) maps the three tables and two figures to their inputs. Section 9 of [notebook 23](notebooks/23_exhibits.ipynb) verifies the regenerated exhibits.
- [x] 24 · Appendix A identifies OpenAI ChatGPT and Codex, Anthropic Claude and their respective roles in the research, code, checks and manuscript. The [article source](report/paper.tex) identifies the SIAM typesetting tools.
- [ ] 24 · Author review. Read the final text, confirm the tool declaration is complete for the materials being submitted and verify any subsequent edits against the evidence.
- [ ] 26 · Include the approximately 15-minute individual presentation or, if too large for GitHub, a working link. Verify anonymous access to the recording and the PDF.
- [ ] 26 · Verify the registered full name on the GitHub profile and public access to the exact submission commit. Repeat the clean check after packaging. Keep the submitted history and repository available until grading is final.
- [ ] 26 · Email the teaching assistant by 27 December 2026 at 23:59 Zurich time. Use the subject “ADA 2026 submission — Lastname Firstname” and include the repository URL and the full 40-character commit SHA.

## Interpretation

For the primary hedge comparison, subtract optimised Heston ES from MLP ES. For other comparisons, use the reference method and sign specified in each table. Use classical Heston as the scalar reference. The guarded engine also uses that solver for fallback states. Agreement on those states cannot validate two independent implementations. Hold initial premium, contract, scenario and trading costs fixed for the delta comparison. Report estimates and confidence intervals even when zero is included. Use the same scenarios for the tail comparison and recompute tail membership by method. Distinguish model training cost from inference and full calibration time.
