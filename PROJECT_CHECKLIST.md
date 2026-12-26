# SPX–Heston 2010–2023 • Master checklist

**Active scope from 26 December 2026.** Follow the [research question and active checklist](docs/RESEARCH_SCOPE.md). The historical register below preserves prior work and original identifiers. C04 stopped early. Its completion box stays open. Deferred sections are outside the active workload. The reserved evaluation gate stays closed.

## Stage evidence

| Stage | Implemented and executed | Scientific acceptance | Independent review |
|---|---|---|---|
| [00](executed/00_protocol.ipynb) | Calendar roles and matched economic choices | Pending access and capacity decisions | [Scope and release controls](docs/REVIEWS.md) |
| [01](executed/01_calendar.ipynb) | Date reconciliation and full-year ledger on provider indexes | Pending raw reconciliation and investigations | [Two independent reviewers](docs/REVIEWS.md) |
| [02](executed/02_quotes.ipynb) | 156 real monthly partitions, physical arithmetic checks, attrition and retrospective discount factors | D05–D07 accessible population verified. GSW release timestamps unavailable. Reserved months deferred. | [Two implementation and two follow-up reviews](docs/REVIEWS.md) |
| [04](executed/04_settlement.ipynb) | 127 reference sessions, 126 shared dates, 1,589,170 unique date keys | D13–D15 labelled H2 2022 audit complete. No synchronised pairs. | [Two Codex reviewers](docs/REVIEWS.md) |
| [03](executed/03_forward.ipynb) | 13,547,394 pairs, 68,323 supported forwards and 187,480 group ledgers | D09–D12 preparation controls complete on accessible partitions. Model tests pending | [Two Codex reviewers](docs/REVIEWS.md) |
| [05](executed/05_iv.ipynb) | Numerical European prices, deltas and 15,484,559 verified volatility roots | B01–B03 input audit on accessible dates. No price prediction or Heston comparison. | [Two Codex reviewers](docs/REVIEWS.md) |
| [06](executed/06_heston.ipynb) | B04–B07 numerical preparation on 838 sides | B08 pilot on 205 scenarios complete. Full synthetic and hedge ledgers pending. | [Two Codex reviewers](docs/REVIEWS.md) |
| [07](executed/07_pde.ipynb) | B09–B11 independent PDE convergence on 44 synthetic surfaces | Joint refinement improves both quantities. Accuracy outside the tested states remains open. | [Two Codex reviewers](docs/REVIEWS.md) |
| [08](executed/08_mc.ipynb) | B12–B14 coupled Monte Carlo grid, four streams, pilot and stress controls | Synthetic only. Unresolved wing intervals retained. | [Two Codex reviewers](docs/REVIEWS.md) |
| [09](executed/09_calibration.ipynb) | C01–C03 and C05 verified. Both engines reconciled 3,272 dates and 18,804 starts. Validation retained 743 observed sessions. | C04 stopped early. Partial coverage is excluded from inference. The market test remains sealed. | [Two Codex reviewers](docs/REVIEWS.md) |

- [x] Reconcile the synthetic settlement example, including source denominators, ambiguous keys and timestamp differences.
- [x] Independent controls for 02 on 38 constructed sides, with 32 regression tests and a documented audit.
- [x] 00.4.1 • Verify nine source fingerprints against the initial receipt and replay both identifier streams. G06, V02 and full G08 remain open.
- [x] Register 35 gaps and quarantine 12 extra dates in 01.2a. Provider explanations remain pending.
- [x] Date-only reconciliation: 3,522 scheduled = 3,487 matched + 35 gaps. 3,499 inventory dates = 3,487 matched + 12 quarantined dates.
- [x] Two independent calendar review passes, correction of the release gate and rejection of counterexamples.
- [x] 04 H2 2022 • Retain both populations with the original denominators and private session, series and physical-key masks. Keep settlement uncertainty explicit on 300,598 screened sides.
- [ ] Carry the diagnostic masks to 03. Recheck parity eligibility at pair level. Compare actual fit and hedge rankings only after their respective stages.
- [x] D04 restricted quote adapter • Reject 2023 month names, changed manifests, symlinks and out-of-month dates at staging. Keep feature and scoring readers restricted separately.
- [x] D08 retrospective reconstruction • Preserve unknown release times, verify one-year knots and publish short-end sensitivity. Point-in-time publication remains unverified.
- [x] D04 calendar reader only • Reject reserved and mixed routing, record attempts and use date metadata only for the sealed year. Verify future pricing readers separately.
- [x] D03 accessible census • 156 months, 13,547,394 physical rows and 27,094,788 potential sides before filters.
- [x] Reconcile the 2010–2022 physical date census and keep the 2023 date-only register separate.
- [ ] After G1 verify reserved dates against raw files and complete D03 without using subtraction to infer sealed totals.

## Start here

[Author update and proposed launch decisions](docs/READINESS.md) · Oral approval reported. Formal evidence, technical decisions and workspace feasibility remain separate checks. Current experiments are pending.

1. Follow the [author decision](docs/DECISIONS.md). Proceed with development preparation under oral approval. Written evidence and full capacity certification are deferred. Keep the evaluation embargo in force.
2. Follow [the stage order](docs/REPRODUCTION.md). Inspect the [financial protocol](docs/PROTOCOL.md), [cleaning rules](docs/CLEANING.md), [bias register](docs/BIASES.md), [course crosswalk](docs/COURSE.md) and [28 brief entries](docs/BRIEF.md).
3. The acceptance test below each item is part of its definition. The [evidence register](docs/ACCEPTANCE.md) names the owner. For every task save a machine-readable record plus its primary evidence under runs/<id>/<phase>/<stage>/<task>/. Keep rights and approval records private.
4. Use the proposed values only after the relevant decision. A failed hypothesis is reportable. A failed integrity control blocks the dependent claim. Never replace an uncontrolled result with a zero.
5. For 16 and 17 require both validation and reserved evidence. Before G1 use pilots, validation and authorised metadata only. After G1 evaluate without retuning. English is the submission language throughout.

## Gates

| Gate | Required evidence | State |
|---|---|---|
| G0 | Email sign-off, agreed scope and resources, named assumptions and prior exposure | Development preparation only (author decision) |
| G1 | T01, authorisation, signed code, models, parameters, statistical design and input hashes | Closed |
| G2 | Q06, reconciled evaluation ledgers, numerical accuracy, uncertainty and limitations | Closed |
| G3 | F10, independently reproduced release, accessible paper, code and recording | Closed |

## Preparation and scope

- [x] **G00** Separate the working tree and restricted data.
  - Verify the repository root, ignore rules, local permissions and active Python import path. Keep licensed inputs and preliminary outputs out of Git.
- [x] **G01** Reconcile the discussion brief and proposal.
  - Record changes in underlying, methods, horizon, extensions and the condition for attribution. Identify the source of each decision.
- [x] **G02** Read the official rules and course materials.
  - Record the term, binding clauses and relevant slide pages. Distinguish course examples from requirements and proposed research choices.
- [x] **G03** Inventory the source archives.
  - Identify both SPX archives and all supporting packs. Record what exists, what is covered and what still needs content or licence verification.
- [x] **G04** Disclose prior access.
  - Log January 2023, archive-level inspections, previous synthetic targets and simulated scenarios. Separate known results and reserved evaluation units.
- [x] **G05** Keep preliminary work isolated.
  - Confirm no scientific job is running. Identify interrupted fits, preliminary labels and checkpoints and prohibit silent reuse.
- [ ] **G06** Obtain evidence of academic sign-off.
  - Keep the approval email private. Verify the SPY to SPX change, all extensions and the PINN appendix against the accepted scope. Record the decision date and any clarification.
- [x] **G07** Record the adopted research decisions.
  - Record the approved full population, information history, financial endpoint, controls, cost accounting and scientific appendix. Keep numerical settings provisional until G1.
- [ ] **G08** Verify workspace resources and recovery.
  - Validate peak RAM and disk including scratch, observed throughput, complete workload and one verified restart. Do not drop methods, months or controls to meet a time target.
- [x] **G09** Prepare the repository structure.
  - Verify stage map, configuration, shared package, report outline and notebook files. Keep partial experiments outside the active module path.
- [x] **G10** Verify the preparation environment.
  - Check dependency versions, nine local file sizes and isolated notebook startup. Presence alone cannot certify the contents or scientific results.

## Evidence and access controls

- [ ] **V01** Trace every decision to evidence.
  - Rebuild the evidence index from manifests. Resolve every missing cell, population, unit, input hash and unexplained deviation before accepting a result.
- [ ] **V02** Reconcile the brief with the approved scope.
  - Check all 28 links against the source text and the teaching assistant's written response. Record disagreements privately and date the resolution.
- [ ] **V03** Reject stale or foreign inputs.
  - Inject a changed date, expired cache and interrupted write. Reject both invalid inputs and reproduce a clean run after resumption without duplicate rows.
- [ ] **V04** Separate development from evaluation.
  - Require training, hyperparameter selection, risk pilots, all policies, extensions and appendix training to precede G1. Log every reserved access and check it against the freeze time.
- [ ] **V05** Reconcile three complete evaluation populations.
  - Report one status per method and session, every failure and the cost of each attempt. Distinguish an independent rebuild from a confirmatory test.

## Rules for every stage

- [ ] **P01** Write one independently readable stage per notebook.
  - Explain each calculation before its code. Include the question, assumptions, units, examples, validation outputs, interpretation, limitations and links to downstream claims.
- [ ] **P02** Execute in an empty kernel.
  - Read only declared upstream artifacts. Compare source and executed cells after removing outputs and execution counters. Require zero unexpected exceptions and no hidden state.
- [ ] **P03** Share reusable logic and credit its authors.
  - Identify the origin, licence, URL and adaptations for Python, compiled kernels, course examples and AI contributions at the point of use. Test imports from a clean checkout.
- [ ] **P04** Produce a run manifest.
  - Record UTC times, SHA, input and output SHA-256, data counts, commands, Python, compiler, package versions, seeds, parameters, cost and failure reasons. Reject any modified artifact.
- [ ] **P05** Rehearse deterministic recovery.
  - Run the whole pipeline and each stage separately. Interrupt a partition, resume only on matching hashes and compare canonical keys and values. Record every cap.
- [ ] **P06** Audit the public file list.
  - Scan the submitted tree and release archive for secrets, local paths, licensed quotes, caches, environments, editor settings and unrelated files. Investigate every match.

## [00_protocol](notebooks/00_protocol.ipynb) — Project scope and source inventory

- [ ] **A01** Specify falsifiable questions and estimands.
  - Record H1–H5 with population, currency, comparator, hypothesis family, expected direction, decision rule and interpretation of null effects. Freeze before inspecting reserved comparisons.
- [ ] **A02** Benchmark resource requirements.
  - Profile installation, peak RAM, scratch space, per-session workload, CPU time and wall time by engine. Record architecture, accelerators, threads and limits for a fresh reproduction.
- [ ] **A03** Document source acquisition and usage rights.
  - Record one row per vendor, URL, account requirement, acquisition timestamp, revision, licence, schema, time zone and reconstruction command. Verify access from a clean environment.

## [01_calendar](notebooks/01_calendar.ipynb) — Monthly coverage and session ledger

- [x] **D01** Build the immutable SPX catalogue.
  - Reconcile 22 internal archives and 168 distinct months by source path, size and hash. Flag missing or duplicate partitions. Lock licensed extracts outside Git.
- [x] **D02** Reconcile the independent session calendar.
  - Compute both date differences. Investigate 35 expected gaps and 12 off-calendar dates, including 3 January 2023. Retain missing-session records with reasons.
- [ ] **D03** Balance the input ledger.
  - Reconcile 15,556,477 strike-pair records and up to 31,112,954 option sides by month, year and split. Include empty months. Treat catalogue totals as expectations to investigate.
- [ ] **D04** Protect reserved observations.
  - Before G1 use an approved calendar-only inventory for 2023. Deny access to held-out quotes, labels and statistics. Log attempted access and any unexpected exposure.

## [02_quotes](notebooks/02_quotes.ipynb) — Quote exclusions and rate curves

- [x] **D05** Normalise the two option sides.
  - Preserve file, member, line and side. Check schema changes, local timestamps, expiry, strike, spot, volume, identifiers, crossed quotes and malformed numbers. Quarantine unresolved conflicts.
- [x] **D06** Validate quotation arithmetic.
  - Check midpoint, spread divided by midpoint, K/S, calendar days and ACT/365 on liquid, locked, crossed and boundary examples. Retain the original fields and invalid denominators.
- [x] **D07** Measure the effects of filtering.
  - Reconcile raw = retained + exclusive first exclusions. Keep overlapping flags. Apply the proposed eligibility rules and vary one filter at a time. Rebuild the monthly Parquet in a clean kernel.
- [ ] **D08** Construct the as-of discount curve.
  - Record release and observation dates, decimal conversion and interpolation. Verify a one-year GSW rate within 6e−7 in decimal units and test discount factors at knots and boundaries. Flag retrospective vintages.

## [04_settlement](notebooks/04_settlement.ipynb) — Settlement matching and ambiguity

- [x] **D13** Audit the settlement-labelled overlap.
  - Verify 127 expected sessions in July–December 2022. Inspect SPX/SPXW roots, AM/PM labels, expiry and timestamp conventions. Test weekend, holiday and special expiration cases.
- [x] **D14** Reconcile the two providers.
  - Count unique matches, collisions, unmatched records on both sides and disagreements. Reconcile each original population. Report the confusion matrix and join cardinality.
- [x] **D15** Quantify settlement uncertainty.
  - Compare unambiguous, excluded and alternative AM/PM assignments on fixed keys. Report coverage and rank changes. Limit any inference about label quality to the overlapping period.

## [03_forward](notebooks/03_forward.ipynb) — Fit and score keys, implied forwards

- [x] **D09** Split economic pairs before computing carry.
  - Hash the settlement-aware contract key with the configured seed. Target 70% fit. Require identical call/put roles, zero fit/score overlap and invariance to row order.
- [x] **D10** Estimate forwards from fit pairs only.
  - Use three to five synchronised near-ATM pairs within 3% of spot. Compute F = K + exp(rT)(C−P). Perturb every score quote and recover the same carry, fit weights and selection.
- [x] **D11** Enforce chronological boundaries.
  - Verify 2010–2019, 2020–2022 and 2023 boundaries. Reject overlapping forward labels and leaked normalisation. Distinguish repeated contract identities from independent observations.
- [x] **D12** Register every fit and scoring population.
  - By day, expiry and side show fit, compatible score, all score and unavailable counts. Verify compatible is a subset of all score. Never let score availability determine fit eligibility.

- [x] Reconcile all 156 preparation months with 02. Stress 8,122,964 score slots and repeat the full hash assignment in descending input order.
- [x] Apply the five H2 2022 composition controls, including separate AM and PM forwards. Reconcile 30 common-support comparisons.
- [x] In stage 09 repeat the score perturbation after calibration and verify fitted parameters. The development control changes the held-out midpoints by 17 points and reconciles all six starts, parameters and prices.
- [ ] In 16 purge realised outcomes with their actual end dates.

## [05_iv](notebooks/05_iv.ipynb) — Implied volatility and inversion failures

- [x] **B01** Verify Black–Scholes prices and deltas.
  - Test expiry, zero volatility, negative rates, both wings and parity. Check price parity to 1e−9 × max(1,S) outside singular cases. Declare the delta convention at the kink.
- [x] **B02** Invert market midpoints.
  - Assign a status to every side, including unavailable carry, values outside bounds and unbracketed roots. Reprice every success within 1e−7 index points and reconcile counts by date.
- [x] **B03** Diagnose implied volatility smiles.
  - Plot reconstructed IV versus strike and expiry, mark sample sizes and missing bins and distinguish vendor fields. Check three maturities against source quotes.

- [x] Reconcile all 27,094,788 physical sides independently with 02 and 03. Preserve 1,018,451 failed inversions among the 16,503,010 selected sides. The reserved year stays closed.
- [x] Check all available original midpoints on three 2019 maturities and generate the [observed smiles](docs/figures/05_iv.png) with missing and suppressed bins.
- [ ] After G1 run the locked evaluation adapter separately. Keep bounds failures and missing carry in the full-side failure record.

## [06_heston](notebooks/06_heston.ipynb) — Scalar and optimized price and delta fixtures

- [x] **B04** Derive the risk-neutral Heston equations.
  - Declare v0, κ, θ, ξ, ρ, units, drift, Feller diagnostic and transform convention. Verify the zero-frequency value, discounted first moment and deterministic-variance limit.
- [x] **B05** Build the classical scalar Heston reference.
  - Use independent per-contract adaptive integration. Compare Python and compiled callbacks on 352 fixtures. Keep warnings, tail diagnostics and compilation cost separate.
- [x] **B06** Validate the optimised Heston engine.
  - Reuse kernels only on compatible expiries. Reprice permuted and heterogeneous contracts, both sides, and log all scalar fallbacks. Require no key drift.
- [x] **B07** Test quadrature and spot derivatives.
  - Run 352 fixtures and 243 corners, parity and independent spot bumps. Cross 64/128/256/512 nodes with cutoffs 100/200/400/800. Flag errors above 1e−4 point or 1e−6 delta.
- [ ] **B08** Trace numerical errors through the portfolio.
  - Compare both numerical engines across synthetic and hedge states, not only successful cases. Reprice breaches with stricter settings and report effects on P&L and ES.

## [07_pde](notebooks/07_pde.ipynb) — Finite difference convergence

- [x] **B09** Derive the two-dimensional Heston PDE.
  - Write the log-spot and variance operator in remaining time. Include the mixed derivative, terminal payoff and variance-zero limit. Verify by substitution at constant variance.
- [x] **B10** Implement an independent finite-difference solver.
  - Propose Hundsdorfer–Verwer ADI. Check boundaries, degeneracy and the log-to-spot delta conversion. Inspect terminal kinks and domain truncation.
- [x] **B11** Establish grid convergence.
  - Start at 80×40×40 points, double each axis separately and jointly twice, then extend the domain by 50% at fixed spacing. Report observed orders, oscillations and price/delta errors.

## [08_mc](notebooks/08_mc.ipynb) — Monte Carlo confidence intervals

- [x] **B12** Validate the independent Monte Carlo scheme.
  - Declare Q, time step and correlated innovations. Compare sample moments and discounted spot to theory with standard errors. Count negative raw variances.
- [x] **B13** Measure variance reduction.
  - Compare plain, antithetic, control-variate and combined estimates on paired shocks. Estimate coefficients on a disjoint pilot. Treat each antithetic pair as one independent unit.
- [x] **B14** Separate sampling error from discretisation bias.
  - Cross 32/64/128/256 steps and 4,096/16,384/65,536 paths. Compare price, delta, 95% intervals, variance times runtime and bias against both Heston solvers and the PDE.

## [09_calibration](notebooks/09_calibration.ipynb) — Session fits and identification

**Reproduction.** Run the [two baseline fits](scripts/run_calibration.py) with scalar and guarded as positional arguments. The [sensitivity runner](scripts/sensitivity09.py) uses disjoint pretest tasks. The [validation runner](scripts/validation09.py) resumes previous-session parameter transfers. Execute [09](notebooks/09_calibration.ipynb) to check every session and solver request. The main ledger and the sensitivity ledger have different denominators. See the [result note](docs/CALIBRATION09.md).

- [x] **C01** Define an identical calibration objective.
  - Verify the parameter box and three starts in acceptance.json. Hand-check weighted RMSE using spreads 0.1, 0.5 and 2 index points. Use common bounds, normalisation and stops.
- [x] **C02** Fit both numerical engines on every eligible pretest date.
  - Demonstrate one development session then reconcile all 3,272 calendar sessions through 2022. Keep two statuses per date until N05 adds the third.
- [x] **C03** Account for all solver calls.
  - Record every start, exit, loss, elapsed time and Jacobian probe. Stop at 100 real surface calls per start. Separate exhausted budgets, weak identification, insufficient input, bounds and numerical failures.
- [ ] **C04** Interrupted sensitivity analysis. Preserve partial receipts for audit only.
  - Vary weights, OTM eligibility, 20% spread cap, deterministic half-fit, maturity, settlement and wider ξ bounds separately. Preserve the full score and report paired coverage losses.
- [x] **C05** Evaluate the validation sessions.
  - Reconcile 756 calendar and 743 expected observed dates. Report MAE, RMSE, spread coverage, fitted and transferred parameters by side, maturity, moneyness and regime.

## [10_synthetic](notebooks/10_synthetic.ipynb) — Independent parameter groups

**Preparation evidence.** [Executed input and restart checks](executed/10_synthetic.ipynb) cover the split, regeneration and a numerical pilot. Full pricing, failure counts and market support remain open.

- [ ] **S01** Specify the synthetic design.
  - Record all parameter ranges, rates, carry, T, K/S and sampling density. Report market extrapolation by coordinate and year without adapting to the test.
- [ ] **S02** Split by entire parameter surface.
  - Require zero overlapping parameter groups and zero split call/put pairs. Reserve independent random streams for training, validation, test, stress and financial simulations.
- [ ] **S03** Build and verify the full synthetic population.
  - Reconcile 89,600/19,200/19,200/2,048 sides, totalling 130,048 sides or 65,024 pairs. Check bounds, parity, prices and analytical spot deltas without clipping.
- [ ] **S04** Regenerate the surface partitions.
  - Rebuild sorted inputs from seeds and compare hashes. Seal stress and test predictions until G1. Keep all extrapolation and invalid-label flags.

## [11_mlp](notebooks/11_mlp.ipynb) — Validation selection and delta checks

**Preparation evidence.** [Executed six-group rehearsal](executed/11_mlp.ipynb) covers paired controls, best-epoch recovery, 256 boundary probes per network and four fixed-strike bumps. The registered training grid, full validation and market refits remain open.

- [ ] **N01** Construct features and benchmarks.
  - Document ten inputs, price/S target and training-only moments. Test zero variance and scale invariance. Compare linear regression and the Black–Scholes anchor alone.
- [ ] **N02** Train direct and residual MLPs.
  - Register 8 Softplus configurations + 1 SiLU + 2 seed repeats + 2 learning fractions, then 2 residual rates + 2 repeats + 2 fractions. Select by validation MAE without picking a favourable seed.
- [ ] **N03** Explain and verify optimisation.
  - Show forward pass, gradient and Adam update. Use batches of 512, maximum 100 epochs and patience 12. Restore best validation MSE. Reload and compare 256 fixed predictions.
- [ ] **N04** Differentiate the complete price function.
  - Compute delta with strike fixed through scaling, log(K/S), anchor and residual. Compare to four independent central differences. Report errors at preprocessing boundaries.
- [ ] **N05** Complete the third calibration ledger.
  - Join on session, contract and role. Require identical fit keys, weights and scores across all three methods. Separate fixed-parameter approximation from independent refits.

## Deferred · [12_gp](notebooks/12_gp.ipynb) — Predictive intervals for prices and Greeks

**Preparation evidence.** [Executed GP handoff](executed/12_gp.ipynb) reuses six development groups with both kernels and both means. The full budgets, lecture replication and coverage study remain open.

- [ ] **GPR01** Fit probabilistic price and delta models.
  - Compare constant and analytic means, ARD Matérn 5/2 and RBF kernels on 256, 512 and 1,024 groups. Log noise, derivative handling, jitter, failed Cholesky and memory.
- [ ] **GPR02** Replicate and extend the lecture GP example.
  - Use the lecture grids separately from variable-parameter tests. Report MAE, RMSE, log score, interval width, empirical 50/90/95% coverage and time by region on disjoint groups.

## Deferred · [13_search](notebooks/13_search.ipynb) — Calibration under equal evaluation budgets

- [ ] **GPR03** Run active search over calibration loss.
  - Compare expected improvement, random search and the classical optimiser. Charge all evaluations and failures. Use matched total budgets of 25/50/100 calls on the same fit.
- [ ] **GPR04** Check whether GP uncertainty helps.
  - Publish objective trajectories, independent score gaps, interval coverage and setup overhead. Never feed score labels to the acquisition function.

## [16_hedging](notebooks/16_hedging.ipynb) — Matched cash ledgers

**Preparation evidence.** [Executed ledger rehearsal](executed/16_hedging.ipynb) balances a worked example and two invented holdings on 30,000 paired paths at three resolutions. H01–H04 remain subject to the approved initial state, all three independent engines and the matched loss ledger.

- [ ] **H01** Define the self-financing ledger.
  - Hand-calculate opening, rebalancing, dividends, interest, fees, payoff and liquidation. Show premium-only and delta-only perturbations separately. Require zero fees at rate zero.
- [ ] **H02** Simulate independent matched paths.
  - Test 30, 60 and 120 steps with aggregated shocks. Reconcile three seeds of 10,000 paths. Count raw negative variances and extrapolations per seed and time.
- [ ] **H03** Calculate three genuine hedge decisions.
  - Reconcile 900,000 pre-expiry decisions and 870,003 distinct input keys per engine if only the initial state is shared within seed. Verify no rebalance at expiry and no copied deltas.
- [ ] **H04** Reconcile hedging losses and tail risk.
  - 30,000 × 3 × 2 × 2 = 360,000 base records. Balance each path to 1e−6 USD. For ES at 95% and 99% verify tail weights 1,500 and 300. Match paths before sorting losses.

## [17_nested](notebooks/17_nested.ipynb) — Nested tail losses and selection costs

- [ ] **R01** Specify the risk horizon and loss definition.
  - Propose a 30-day ATM short call and a separate ladder, h = 10 days, identical external states and contract positions. Verify h precedes every maturity and record currency and measure.
- [ ] **R02** Run genuinely nested conditional repricing.
  - Use 30,000 outer states, 256/1,024/4,096 inner paths coupled by prefixes and two independent inner replications. Compare direct numerical revaluation and all three engines. Report rank reversals and variance reduction.
- [ ] **R03** Measure VaR and Expected Shortfall.
  - At 95/97.5/99% verify 1,500/750/300 tail weights for 30,000 losses. Check fractional tails, ties, constants and changes between inner replications. Report paired USD differences.
- [ ] **R04** Deferred active scenario selection.
  - Compare GP and uniform selection at 5/10/25/50% of the candidate pool. Use a disjoint fully repriced evaluation pool. Report signed ES bias, tail recall, acquisition overhead and inclusion probabilities.

## Deferred · [18a_lstm](notebooks/18a_lstm.ipynb) — Sequential hedge positions

- [ ] **H05** Define a causal LSTM hedge.
  - Perturb future paths and require unchanged positions through t. Reset memory per path, mask padding after expiry and separate initial inventory from the first action.
- [ ] **H06** Train and evaluate sequential policies.
  - Propose 32 and 64 units, three seeds each. Select by validation ES at 95% after costs. Match turnover, losses and paired intervals to the three deltas at equal fees.

## Deferred · [18b_policy](notebooks/18b_policy.ipynb) — Policy gradient returns

- [ ] **H07** Specify the reinforcement-learning environment.
  - Use a policy-gradient candidate with action-independent baseline. Verify bounded trades, log-probability gradient and terminal reward on two deterministic episodes including liquidation.
- [ ] **H08** Compare frozen policies fairly.
  - Match transitions, training budgets and holdout paths across three proposed seeds. Report saturation, instability, turnover and fees against the LSTM and all three delta strategies.

## Deferred · [19_spy](notebooks/19_spy.ipynb) — American exercise probabilities

- [ ] **E01** Prepare a separate SPY universe.
  - Use 2008–2019 training, 2020–2022 validation, 2023 embargo and 2024–12 December 2025 evaluation. Check contract adjustments, raw underlying levels, split factors and dividend announcement and ex-dates by year.
- [ ] **E02** Construct American exercise targets.
  - Double the numerical grid and test the no-dividend call and European lower bound. Flag decisions within the refinement error of indifference. Call these theoretical exercise labels.
- [ ] **E03** Compare boosted trees and GP classification.
  - Choose the decision threshold on validation. Report precision–recall, Brier loss, reliability, confusion counts and USD cost by option side versus never exercising.

## Deferred · [20a_basket](notebooks/20a_basket.ipynb) — Ten asset sensitivity spectrum

- [ ] **E04** Estimate active directions in ten dimensions.
  - Check that ten weights sum to one and the covariance is positive semidefinite. Compute the mean outer product of gradients on training draws only. Bootstrap eigenvalues.
- [ ] **E05** Test dimension reduction on the basket.
  - Choose ranks 1–10 on validation. Compare the selected projection with full dimension and ten random projections at equal budgets. Report principal angles, MAE, tails and runtime.

## Deferred · [20b_regimes](notebooks/20b_regimes.ipynb) — Lagged regime probabilities

- [ ] **E06** Estimate volatility regimes without hindsight.
  - Fit scaling and Gaussian mixtures on development only. Propose K = 1 to 5 and ten initialisations per K. Select by BIC. Order by fitted volatility and check probabilities sum to one within 1e−10.
- [ ] **E07** Report conditional errors without forcing a regime story.
  - Reconcile soft masses to total observations. Give effective sample sizes, all engine errors, coverage, portfolio losses and block intervals. Flag regimes with fewer than 30 distinct days.

## Deferred · [21_shapley](notebooks/21_shapley.ipynb) — Paired coalitions and attribution residual

- [ ] **Y01** Test whether four stages can be switched independently.
  - Specify pure interfaces for initial price, calibration, hedge and residual repricing. Toggle each on a toy case. Check the direct change and allow downstream effects to propagate.
- [ ] **Y02** Build the complete coalition table.
  - Require 16 unique masks × 2 numerical references = 32 rows per replication. Match states and contracts. Verify both endpoints against independent full pipelines.
- [ ] **Y03** Calculate exact Shapley contributions.
  - Compare subset weights with all 24 orderings. Require an absolute efficiency residual ≤ 1e−8 × max(1, absolute total gap) USD per replication. Report interactions and paired intervals.
- [ ] **Y04** Block invalid attribution.
  - Inject one coupled switch and verify rejection. Preserve system-level discrepancies and explain any failed identification without inventing missing coalitions.

## Deferred · [ANN01_pinn](notebooks/ANN01_pinn.ipynb) — Scientific appendix • Heston PDE residual, prices and deltas

- [ ] **A11** Derive the PINN equations in the scientific appendix.
  - Test remaining-time signs, mixed derivative and zero-variance limit with an analytic solution. Separate collocation, payoff, boundary and validation populations.
- [ ] **A12** Train the PINN before the freeze.
  - Propose three seeds and normalised residual weights 0.1/1/10 with a zero-residual ablation. Save all component losses, gradient norms and best validation checkpoints.
- [ ] **A13** Report the reserved PINN comparison in the appendix.
  - Compare the PINN, supervised MLP, PDE and both Heston solvers on common states. Give price, delta, residual, boundary, parity, memory and time by seed, including negative findings.

## [14_freeze](notebooks/14_freeze.ipynb) — Frozen inputs and access record

- [ ] **T01 — G1** Freeze choices before reserved evaluation.
  - Hash code, data inventories, models, seeds, uncertainty rules, pilot decisions and access logs. Reject a modified weight file. Require a dated release authorisation before opening any reserved split.

## [14_synthetic](notebooks/14_synthetic.ipynb) — Reserved synthetic accuracy and timing

- [ ] **T02** Assess synthetic accuracy and stress.
  - Evaluate each engine on 19,200 held-out sides and 2,048 stress sides. Report MAE, RMSE, median, p95, p99, maximum and violations. Test price MAE < 1 point at spot 2,500 and delta MAE < 0.01 jointly.
- [ ] **T03** Benchmark the three implementations fairly.
  - Record 4 sizes × 2 input geometries × 2 tasks × 3 engines × 20 rotations = 960 timed blocks per environment after warmup. Include price alone, price plus delta, all-session calibration and full amortised cost.

## [15_market](notebooks/15_market.ipynb) — Full market comparison and exposure split

- [ ] **T04** Evaluate the full 2023 calendar.
  - Reconcile 250 dates × 3 methods = 750 statuses. Distinguish the three missing-session statuses from solver failures. Account for every attempted start on each observed date.
- [ ] **T05** Separate fitting from temporal transfer.
  - Publish same-day fit with disjoint score strikes, previous-session parameters with current inputs and a strictly lagged forecast separately. Time-stamp contemporaneous inputs and identify missing lagged contracts.
- [ ] **T06** Compare matched market errors and dependence.
  - Report all 2023, known January and February–December separately. Reconstruct totals from counts and losses. Show day- and quote-weighted MAE, RMSE, bid–ask coverage, paired intervals and all three contrasts.

## [22_audit](notebooks/22_audit.ipynb) — Bias and numerical reconciliation

- [ ] **Q01** Test the information boundary.
  - Inject a future date, split pair, shared synthetic group, future label, score-dependent forward, validation scaler, reused path and modified checkpoint. Require rejection of each.
- [ ] **Q02** Audit selection and specification sensitivity.
  - Repeat excluding January, by year, with uncensored extremes and prespecified cutoffs, alternate settlement and tighter numerical settings. Identify any reversal in sign or scope.
- [ ] **Q03** Reconcile timing and compute parity.
  - Rotate method order on the same hardware and operation counts. Include failed starts, cold preparation, training time, throughput and break-even volume separately.
- [ ] **Q04** Trace reference errors to financial outputs.
  - Reconcile the full price and delta population, matched calibration reruns and hedge cash flows against tighter tolerances. Keep status, economic violations and breaches by engine.
- [ ] **Q05** Quantify dependence and multiplicity.
  - Use 2,000 paired replicates, blocks of 5 then 10/20 consecutive sessions. Never cross a gap. Resample groups or paths for simulation. Give 95% intervals and raw and Holm-adjusted p-values by family.
- [ ] **Q06 — G2** Reconcile all claims before drafting results.
  - Trace every number to code, units, denominator, sample keys, filters and input hashes. Require all reserved evaluations, failure counts, conflicting signs and uncertainty before G2.

## [23_exhibits](notebooks/23_exhibits.ipynb) — Reproducible exhibits

- [ ] **Q07** Generate every exhibit from code.
  - Rebuild each table from unrounded values. Check labels, axes, scale, legibility and final PDF placement. Register code, CSV, vector PDF and preview for every exhibit.

## [24_paper](notebooks/24_paper.ipynb) — SIAM manuscript and tool disclosure

- [ ] **F01** Check scope, individual work and permission.
  - Check the private approval record, dated scope changes, attribution and the student's ability to explain every component. Keep approval correspondence private.
- [ ] **F02** Compile and inspect the English SIAM article.
  - Use the official class. Target ten pages with at least eight excluding references. Check body and appendix pagination, legibility and unresolved references after compilation.
- [ ] **F03** Check the nine required headings in order.
  - Compare the rendered PDF with report/PLAN.md. Connect hypotheses, literature, methods, cleaning, implementation, findings and limitations. Follow the tool declaration with the PINN appendix.
- [ ] **F04** Audit citations, licences and tool use.
  - Verify every source and link, course attribution at use, external permissions and AI tool name and role in the appendix. Exclude unattributable material.

## [25_reproduction](notebooks/25_reproduction.ipynb) — Clean checkout verification

- [ ] **F05** Verify stage-by-stage reproduction.
  - Run all 31 stages from documented parents in clean kernels. Require matching source cells, execution counts, dependency pins and no unexplained exceptions.
- [ ] **F06** Write actionable reproduction instructions.
  - From a new account locate data rights, exact download and setup steps, hardware, runtime, memory, recovery commands and exceptions for results requiring external resources.
- [ ] **F07** Reproduce from a clean public clone.
  - Compare input, group and deterministic output hashes. Use frozen numerical tolerances for floating outputs. Independently reconstruct a market partition, synthetic groups, hedge ledger and exhibits.
- [ ] **F08** Verify public access and identity.
  - Check the registered full profile name, unauthenticated access, every README link, tracked file size and absence of private inputs and caches.

## [26_delivery](notebooks/26_delivery.ipynb) — Presentation and submission checks

- [ ] **F09** Record the English presentation.
  - Introduce the student, demonstrate the question, evidence, limitations and individual contribution in about 15 minutes. Check sound, duration, slide readability and anonymous playback throughout.
- [ ] **F10 — G3** Inspect the exact release commit.
  - Open the paper, video, acquisition instructions and code from a second clone at the full 40-character SHA. Confirm access and the clean reproduction record before G3.
- [ ] **F11** Prepare one submission notification.
  - Verify the teaching assistant, registered name, subject ADA 2026 submission — Lastname Firstname, repository URL and full commit SHA. Keep the draft private and publication consent separate.
- [ ] **F12** Confirm the authorised submission and preserve access.
  - Only the author authorises sending. Verify delivery by Sunday 27 December 2026 at 23:59 Zurich time. Keep the repository public and submitted SHA reachable without rewriting history until grading is final.
