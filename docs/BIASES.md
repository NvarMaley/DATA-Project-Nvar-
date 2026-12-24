# Threats to validity, diagnostics and stopping decisions

<!-- stage:00,22 -->
### Review table

| Threat | Detection or intervention | Remaining limitation |
|---|---|---|
| Prior exposure | Log every 2023 access, compare January separately and forbid post-test retraining | Previously observed information cannot be made unseen |
| Missing sessions and stale quotes | Report full calendar, issue codes, side-level survival and plausible failure bounds | Liquidity selection changes the target population |
| Synthetic circularity | Separate high-precision approximation, actual SPX score and conditional scenario loss | Heston can be misspecified even when all approximations agree |
| Look-ahead | Use release timestamps and earlier supplementary closes, train-only scalers and purged labels | Reconstructed vintage data may be retrospective |
| Settlement and duplicates | Collision register, independent labelled overlap, uncertainty sensitivities | Coverage in 2022 has limited transportability |
| Empirical dependence | Pair by session and block actual adjacent sessions, group synthetic surfaces and complete policies | A short tail and a small number of regimes give weak effective counts |
| Feasibility selection | Count failures, costs, missing starts and fallback by method | Conditioning on common success can change rankings |
| Benchmark dependence | Independent PDE, path simulation and convergence ladders | Reference tolerance is conditional on domain and truncation |
| Execution conventions | Net costs, alternative spreads and delayed rebalancing | A midpoint close and index proxy are not executable orders |
| Survivorship | Separate SPY corporate actions and simulated basket decisions | A modern constituent basket is conditional on selection |
| Selection of scenarios | Reserve a full scenario pool, log acquisition and probabilities | Biased sampling and noisy inner labels distort tails |
| Multiple comparisons | Lock the families, contrasts and primary endpoint before evaluation | Stress findings remain secondary |
| Attribution | Audit complete coalitions and no-op substitutions | Reference dependence and interactions are not causal identification |
| Provenance | Check rights, prior work, code licences and tool names | No public redistribution of restricted materials |

For each risk store a proposed direction of bias, falsification, empirical change with uncertainty, unresolved ambiguity and which claim is affected. Do not close a row just because its diagnostic ran.

<!-- stage:02,03,04,05,09,15 -->
### Where market conclusions can break

A simple midpoint screen changes both the strike population and the denominator for spread-scaled errors. Count structurally valid, liquid, forward-supported, fit-compatible, score-compatible and successfully priced sides individually. Report all-selected score alongside the compatible score. Treat a case missing a forward as a missing input rather than a valuation success or a price error of zero.

Predeclare a missing-outcome sensitivity. For a bounded metric such as in-spread success give worst and best rates over all eligible rows by assigning all failures to zero first, then to one. For an unbounded error report coverage, common support and a sensitivity with a cost per failure agreed on development. Never assume a finite worst-case MAE unless a valid bound exists. Remove each year once in the development ledger and inspect selection under low and high lagged volatility.

A price match uses today's smile. A delta reference is a derivative of a model, not a latent observable trading decision. Compare sensitivities under alternative spot conventions, including the carry dependence of the implied forward. Calculate step changes in spot while holding strike fixed. Distinguish partial delta from a fully recalibrated spot bump.

<!-- stage:10,11,12,14_synthetic,ANN01 -->
### Detect indirect label reuse

Before comparing errors, rebuild hashes for group, option pair and state. Check both continuous inputs and exact integer encodings. Detect a training surface duplicated with another ID. Compute train moments twice, once after altering only validation fixtures. The values must agree. When using identical shocks to compare methods, keep the same pairing in the uncertainty estimate. A shared calibration reference may favour a network trained on its own errors. Repeat the tolerance audit using independent labels on the most difficult groups.

<!-- stage:16,17,18a,18b,21 -->
### Avoid false precision in the tail

Pair by path before ranking. Holding the same premium isolates the hedge. Vary premiums later to quantify pricing effects. No confirmation seed may have selected the loss weights or pilot parameters. Construct separate substreams for policy training and each test stage using the configured base seeds and stable integer offsets. Test for collisions after expansion. Use 2,000 paired path resamples within each simulation seed. Recompute the statistic in every draw. Report the three estimates individually and label between-seed dispersion as descriptive.

Repeated inner pricing can move states across the ES threshold. Compare common random numbers across substitutions against fully independent batches for numerical noise. Report ES differences with and without adaptive acquisition on an untouched outer distribution. Show results by level before estimating the attribution. An intervention learned on future scenarios must be retrained on an independent development pool before the freeze.

<!-- stage:19,20a,20b -->
### Avoid a circular stress narrative

Exercise labels come from a financial rule, not account records. Flag adjusted contracts and timing ambiguity. A ten-asset projection fitted on target prices would encode future sensitivity. Estimate every direction without test gradients. Fit regimes on lagged features, require stable identification and display posterior uncertainty. If the basket uses today's membership, state the selection date and avoid claiming a survivorship-free index history.

<!-- stage:22,24,25 -->
### Evidence audit

A clone test must recover the exact sample from licensed inputs, including dates with no reliable model fit. Repeat all matched calibrations with the same timing controls, then compare the strict numerical settings and reconcile failure codes. Test the timing table, all synthetic labels, every pre-expiry hedge state, all grouped metrics, independent bootstrap indices and the joint failure denominator. Preserve a signed issue log even when no finding changes direction.

Reliability requires a negative control: inject one known error at a time and log the specific diagnostic that caught it. Evidence that a static checklist parsed successfully does not establish that a future model is unbiased. A finding driven by a previously exposed month or by a particular model filter must be qualified in the opening paragraph of the relevant result.
