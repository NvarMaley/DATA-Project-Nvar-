# Measurement conventions and error propagation

<!-- stage:02,03,04,05 -->
## Audit the order of operations

A vendor row is a source observation, a side is a quote and a paired key is a split unit. Let P be the number of source rows and I the number of structurally invalid sides. Check 2P = I + admissible before economic filtering. Two identical feeds do not create twice the statistical sample. Record the physical IDs of a repeated delivery even after deduplication. Never apply a carry or a parity test to two identical copies of one side.

Proposed construction: use DuckDB read_csv with explicit column types for raw text, a schema-selected value map, try_cast and a lateral two-row VALUES expansion. Avoid unnesting calls and puts independently, which can generate four rows. Run an explicit query for count(*) grouped by physical key and another across files on the economic key. Determine exact repeats by raw identity. Reconcile a full provider month against a second reader before treating the monthly parser as stable. The shared module paired.py operates on an already mapped example. Monthly import, header mapping, QC partitions and the cross-file duplicate pass remain pending.

An economic identifier combines date, canonical root, economic expiry, integer strike ticks, settlement, exercise style, multiplier and adjusted-series ID where available. Missing fields use explicit unknown markers, never vendor-implied AM or PM. Build a second identifier omitting the date to detect repeated listings across splits. Hash one UTF-8 compact JSON tuple for both sides. For each eligibility rule show original row and transformed row with a typed failure code underneath. Keep count by human-readable cause plus machine-readable status. The price fit cannot request the score branch, including its quote count.

The 2022 overlap is a measurement experiment. Match SPX only to a unique, compatible labelled record. Verify the labelled source time before calling two snapshots synchronous. Compare missing and ambiguous expiries at identical timestamps separately. Treat simultaneous call/put records and precomputed provider forwards as potential leakage sources. A supplied forward using both roles can serve only as an external retrospective diagnostic.

<!-- stage:05,06,09,15 -->
## Derive the financial checks explicitly

D is exp(−rT), F is S exp((r−q)T). A discount factor greater than one is possible for negative rates. When a bond quote is in percent, divide by 100 before exponentiation. Preserve spot in cash index points for midquote fitting. The primary loss is the weighted RMSE of residuals in points, not a weighted sum of already squared normalised prices. Freeze the start box, number of fit and score maturities and whether to count sides or unique pairs. Quote uncertainty enters the market objective but not scalar-versus-optimised fixture accuracy.

The complete scores include contracts outside numerical inversion support. For these, an error can still be defined when all model inputs and a raw prediction exist. Report that anti-selection diagnostic alongside feasible-contract error and a count of unpriced sides. Deviation in ticks is distinct from relative percentage deviation. Use price error in index points, delta error per spot unit and timing per full surface. Across both sides always report separate call/put numbers and an OTM-only sensitivity.

For a date-level loss Lᵢ, the sign of the paired difference is candidate minus reference. Decompose an approximation at reference θᵣ and an engine-specific fit θₘ using
Vₘ(θₘ) − Vᵣ(θᵣ) = [Vₘ(θᵣ) − Vᵣ(θᵣ)] + [Vₘ(θₘ) − Vₘ(θᵣ)].
These signed differences reconcile before taking absolute values. Do not claim exact additivity of two MAEs. Report the term Vᵣ(θᵣ)−mid separately. Project fitted parameter differences through the hedge and risk stages without treating either fit as the true state of the world.

<!-- stage:06,09,11,15,16,22 -->
## Identification versus fit

Report the smallest and largest singular values of the residual Jacobian in normalised coordinates, whether any component hit a bound, and variation across starts with nearly equal objective. A small objective and weak identification can occur together. Use a stricter reference integration on the same observations and all solver starts to identify whether a numerical change alters the optimum. Never substitute an optimised-engine update when timing classical Heston. Measure all three realised calibration ledgers on matched sessions across the full period. Publish unsupported contracts by side, duration, annual sample size and volatility regime. Reweight the errors by session to avoid allowing a dense session to dominate.

<!-- stage:10,11,14_synthetic,ANN01 -->
## Known pitfalls in price prediction

Test log strike ratio, maturity in years, continuous rates and units of v0 and θ. A model can achieve a tiny training loss by memorising both sides of put–call parity. Fit direct and residual labels by complete surface and report their surface-level distribution. The anchored network requires the anchor delta in addition to the residual derivative. A differentiable target normalised by S requires differentiation of both the output normalisation and K/S. Do not backpropagate through the optimiser when calculating the partial derivative. Use a separate benchmark for a refitted sensitivity.

Log each validation choice and the selected checkpoint. Validation set tuning is part of the training cost. Preserve rejected checkpoints by identifier and configuration in the private evidence layer. Selection can occur on price even though the scientific question concerns a hedge. A validation delta rule would change the estimand and must be prespecified as a separate development sensitivity.

<!-- stage:12,13,17 -->
## Exact budget and uncertainty checks

Replicate the course's Heston example on 30×30 states and 40×40 evaluation states for each maturity. Annotate interpolation, coincidences and points beyond the training mesh distinctly. Keep that teaching grid separate from the full experiment. For n independent contracts a dense GP needs O(n²) space and O(n³) operations. Record the actual scalar dimension of a joint price/derivative kernel. Choose the labelled subset and kernel before evaluating held-out derivatives.

The chargeable unit is one expensive surface or one conditional scenario as declared in the activity ledger. Price GP, objective GP and risk GP must have distinct IDs and independent training/score ledgers. For expected improvement under minimisation use m* = lowest real loss, z = (m*−μ)/σ and EI = (m*−μ)Φ(z)+σφ(z) when σ>0. If σ=0 take the positive part of m*−μ. If an acquisition fails, count the attempt. Reserve uniform exploration so the tail learner can find missed regions. Compare to equal-call and equal-wall-clock controls.

<!-- stage:16,17,18a,18b,21 -->
## Self-financing and tail consistency

At time t record the previous shares, accrued balance, received dividends, cash used for the trade, position after execution and remaining cash. The hedge must not see the next return. Whenever a hedge position is changed the total wealth before and after at the same price changes only by its trading cost. Verify this in USD after applying the contract multiplier exactly once. At expiry settle the payoff and liquidate once. Compare a common premium with separate model premiums to isolate the pricing effect. A different initial premium changes wealth even if all deltas agree.

Calculate empirical loss ES using the worst fraction of the sample with half weights where necessary. With constant losses ES must equal that constant at every level. With matched paths, take the difference of separately ranked tails. The loss of a short option has the opposite sign from the option holder's payoff. Quote spreads measure mark uncertainty. Hedge costs apply to actually traded hedge notional. Avoid charging the option spread as if it were a spot fee.

For inner path loops the conditional measure is Q even in a physical-measure sensitivity. Check the reference under separate inner shocks. Never report a conditional exercise horizon after the terminal payoff already settled. A nested risk engine must have positive time left on the book. A universal law of possible physical scenarios cannot be inferred from a risk-neutral calibration.

<!-- stage:14_freeze,15,22 -->
## Reporting a negative result

Close pre-exposure claims when an input version, parameter set, timing population or access history changes after the freeze. Define the primary H3 development contrasts in points, the primary H4 contrasts in USD and the primary H2 workload in actual service time. Correct the three pairwise market comparisons within H3 and the three hedge comparisons within H4. Report both raw and adjusted p-values. Evaluate H1 as a joint price-and-delta target. State H5 in monetary terms and report the feasibility of attribution regardless of direction. Never infer a win from removing a failed engine or scoring only a favourable year.

For daily errors report counts, gap runs, attrition, a time series of differences, block length, random seed, matched session blocks, actual year weights and the independent reconstruction. For an empirical moving-block bootstrap resample overlapping contiguous blocks until the required number of dates in that segment, then truncate and calculate the day-level statistic. For segments shorter than the requested block include the whole segment deterministically in that sensitivity and flag the reduced variability. Publish a leave-segment-out diagnostic. Keep exposed dates separate from any claim of independent evidence.
