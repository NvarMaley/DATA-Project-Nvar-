# Evidence boundary and computational recipe

<!-- stage:00,01,14_freeze,25 -->
## Access matrix and a clean rerun

| Layer | Allowed before G1 | Only after G1 |
|---|---|---|
| Dates | Calendar and approved inventory counts, access log | Reserved keys, fitted contracts and failures |
| Market | 2010–2019 development for fitting research choices, 2020–2022 validation for model selection and robustness | 2023 per-session fits under a frozen algorithm, outcomes and transfer statistics |
| Synthetic | Model inputs and labels of authorised development groups | Synthetic test labels and stresses. Independent generation if there was any prior exposure |
| Policies | Training and validation trajectories, checkpoints and diagnostics | Paired paths, conditional states, final thresholds evaluated on held-out scenarios |
| Extensions | SPY through 2022 for development and validation. Keep 2023 as an embargo, with pilot baskets and frozen regime rules | SPY from 2024 through the approved end, reserved basket and exercise examples and regime errors |
| Deliverables | Paper outline, figure code and invented formatting examples | Actual estimates, signed quantitative claims, paper and public submission |

Use the most restrictive applicable phase. For SPY reserve 2023 as a chronological embargo and exclude those dates from model selection. Even development paths can carry revised releases, future-selected constituents or a future distribution. List every exception.

## Artifacts and stage recovery

The preparation runner is available now. A scientific implementation must additionally validate parent signatures, stage and phase, compute hashes before transformations, then use only whitelisted columns and authorised rows. Supply settings in one immutable bundle. Write a hidden temporary output on the same filesystem, close, validate, hash and atomically promote. Treat the manifest as the last completion marker. Store the variable UTC time in the run log, separate from deterministic scientific content. Require matching parent row counts and hashes on resume. Never load an untrusted pickle to inspect its metadata.

## Use of the source notebooks

Run from the root using ./python.sh scripts/replay.py all for a preparation replay. To replay only this notebook pass its exact filename stem instead of all. Use ./python.sh -m spxv2.plan_check before debugging a mismatch. On a fresh checkout install Python 3.12.6, create a virtual environment, install requirements-preparation.txt and point SPX_PYTHON to its interpreter. No acquisition is needed for these checks. Stage inputs and examples are prepared, but the production readers and research operations remain separate pending work.

<!-- stage:01,02,04,03,05 -->
## Cleaning evidence expected at every join

For each operation retain previous count, eligible count, failed computation count, distinct physical and economic keys, matched count, unmatched left and right counts, multiplicity histogram and reason. A row with three flags contributes once to exclusive attrition and three times to the overlapping matrix. For many-to-many matches, count unique source IDs before multiplying records. Verify that a duplicate in the next monthly partition cannot bypass a local unique constraint. For series with the same printed strike and expiry across components, preserve their identities through all steps.

Test a development day with reliable synchronous inputs, an early closing day, the transition from daylight time, the 7/365-day endpoints, year-end, a stale spot, an expired discount source and a corrupted header with normalising collisions. Compare independent examples to the assigned economic conventions. Report the cell where any assumption fails, never patch a vendor price invisibly.

### Point-in-time features

The zero-coupon series is Gürkaynak–Sack–Wright. Convert percent to decimal exactly once. Never substitute constant maturity par yields. Proposed screen: mark a source stale after five scheduled sessions, report results with and without flagged staleness and count unsupported tenors. GSW estimates can be revised. A dataset with observation date but no release history supports retrospective valuation only. Never interpret an earlier observation alone as proof of publication. Attach the audit timestamp and source to every curve and regime row.

Primary quote time is the vendor snapshot in exchange local time. Check actual half-days against the observed snapshot. Use unadjusted contemporaneous spot for valuation and appropriately adjusted returns for realised-volatility features. Use only information actually available at the forecast origin. Distinguish forwarding a parameter estimate from applying it with a new day's spot. Disclose how settlement, latency and the assumption of a frictionless spot proxy change the interpretation.

<!-- stage:03,09,15 -->
## Leakage and selection: exact retrieval contract

Keep one role per pair across transformations. Same-day cross-strike evaluation permits other strikes from that day in calibration. It does not establish unseen-contract forecasting across dates. For a stricter sensitivity hash the persistent series ID without quote date and measure role changes. For a horizon label drop training keys with endpoint ≥ start of validation or confirmation, and require any lookback statistics to use only observations strictly before the information cutoff. Record groups that repeat across dates, the largest overlap length and the calendar gap between test and most recent eligible fit.

For session t and engine m, residual e(t,i,m) uses the same held-out key i. Average the absolute errors within each nonempty matched day then average over dates. For quote weighting divide the grand sum by the total quote count. Show bid–ask hit rate on eligible sides alongside failures. Report a parameter-transfer estimate for every scheduled date with a reason when yesterday's model is unavailable. A discount or forward recomputed from the score side invalidates the calibration comparison even if the error is small.

<!-- stage:05,06,07,08 -->
## Independent pricing experiment

Start with analytic controls where the correct result is known. The log-space solver, characteristic-function quadrature and variance-reduced path estimator solve related problems using distinct numerical errors. For a given volatility, use identical option style, strike units, maturity clock, dividend treatment and curve. Check the independent Black–Scholes limit, near-zero density, high vol-of-vol and near-perfect correlation. Test the issuer's option style and multiplier rather than assuming a vendor name identifies the contract. Every failure must remain visible in the denominator. Independently verify at least one price and delta using an alternative implementation outside the labelling routine.

<!-- stage:10,11,14_freeze,14_synthetic -->
## Grouping, seeds and selection

Fix the design distribution on authorised dates. One surface groups maturities and both option sides. Stratification checks do not permit swapping difficult samples after seeing their errors. The reference spot, rate, carry, variance and metric units must agree everywhere. For synthetic labels, benchmark prices and independent deltas, keep the validation used to choose training settings away from confirmation groups. Grouped inference is necessary even when contract rows appear unique.

Set Python, NumPy, TensorFlow and accelerator seeds. Record the bit generator and each child stream, backend, device, package versions, deterministic settings and thread counts. Never silently reuse a training seed for a reserved experiment. The listed seeds are candidates until the exposure journal and group hash checks pass. Retain five CPU warmups and twenty measured rotations per setting. A network cast at the input does not imply float64 hidden-layer arithmetic. Declare actual weight, activation and derivative precision and show a matched-precision comparison where feasible.

<!-- stage:06,09,11,14_synthetic,15,16,22 -->
## Three implementations and fair cost

| Method | Fixed-state operation | Calibration and risk |
|---|---|---|
| Classical Heston | Adaptive, unbatched per-contract transform. Track Python and compiled callback independently. | Refit the whole population. Evaluate every required decision. Time repeated calls separately from any exact state cache. |
| Optimised Heston | Same measure and parameter order, vectorised kernels and expiry reuse with documented fallback | Report the entire wall time including packaging, numerical retries and failed restarts. |
| Supervised MLP | Frozen direct or anchored model. Include normalisation, anchor, derivative and conversion. | Fit the same eligible keys under the same solver budget and portfolio cash ledger. Include generation and training costs separately. |

With three engines retain a row-level diff against each reference at common parameters. Run a second comparison after separate fits. The reference implementation cannot generate both the target and an independent validation of its own accuracy. A favourable restricted comparison must not replace the exhaustive success and coverage ledger.

<!-- stage:16,17,18a,18b,21 -->
## From option prices to decision errors

Track losses per USD contract and retain index points in the pricing population. Primary 30-day simulation is separate from day-10 nested exposure. Use the same generated shocks, calendar, contract and position units across matched policies. Fit-only policy parameters, starting premium and each valuation input must be separable. A second measure for outer stress needs its own documented drift and estimation uncertainty. For true historical backtesting, mark the real hedge vehicle, basis, borrowing, bid/ask and settlement source. Do not assert real trading performance on simulated index states.

For a practical sensitivity, rerun with proportional costs 0, 1 and 5 basis points plus a one-interval implementation delay and day-ahead carry. Keep the original 0/1 bp panel separate from any new robustness cells. Use a common premium to isolate hedge decisions before changing the pricing contribution. Include an implementation with an independently preserved training freeze, no transaction and no-cost checks. Compute turnover in notional dollars and ES in dollars per position.

<!-- stage:17,21 -->
## Attribution and risk budget

For a four-player set with independent entry points, the exact weight for a predecessor set of size 0, 1, 2 or 3 is respectively 1/4, 1/12, 1/12 or 1/4. There are four distinct marginal differences per ordering. Use each state's held positions and net trading costs, then recompute the tail ordering over the resulting loss distribution for that coalition. Averaging losses pathwise before applying ES defines a different functional. In a zero-difference game report contributions in levels even when percentages are undefined. If external market premiums are identical, report the premium module as inactive in that alternative.

Inner paths are conditional and must be simulated separately for each initial state. Freeze accrual and fee conventions across all engines. A single agreed set of nested labels may be reused only on demonstrably identical economic inputs, including all calibrated parameters and remaining maturities. Count each acquisition and control probe. Budget the classical reference on the full population before any release. Pooling a reference subset with targeted predictions and calling the result a ground truth would invalidate this comparison.
