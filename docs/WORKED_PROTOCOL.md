# Implementation decisions to display during the research run

<!-- stage:00,14_freeze,22,25 -->
## What a scientific run must preserve

Keep UTC time, the exact commit, dirty-tree diff or an explicit clean verdict, environment and hashes, seed streams, source ownership and logs in the private evidence layer. For every counter show the expected population, actual population, scientific status, failure flags and exclusion reasons. The current configuration names proposed settings only. A reserved pass requires the final signed policy, separate immutable inputs and independently verified access permissions.

The original discussion describes European SPX, whereas the initial proposal mentions American SPY. A later discussion does not establish the content of a formal email. Before running the market study confirm that the approved project covers the change. The current study retains the full period, price and delta engines, nested risk, three controls on external validity and a PINN appendix. This scope exceeds the course's list of mandatory deliverables. Any change belongs in a dated signed decision. The question of an empirical improvement remains open.

<!-- stage:02,03,04 -->
## Field dictionary for the acquisition implementation

| Vendor family | Canonical fields | Conversion | Quarantine condition |
|---|---|---|---|
| QUOTE_DATE, QUOTE_READTIME | quote_day, asof_local, source_time | Parse ISO date first and preserve vendor timestamp | Unexpected timezone offset or date reversal |
| EXPIRE_DATE, DTE | expiry, calendar_days, source_days | Recompute expiry minus quote day with ACT/365 convention | Invalid or nonpositive maturity, unexplained clock |
| STRIKE, UNDERLYING_LAST | strike_ticks, spot, spot_source | Exact decimal strike × 1,000, unadjusted index snapshot | Fractional tick without a documented unit, nonpositive or nonfinite values |
| C_BID, C_ASK, P_BID, P_ASK | bid, ask, side | One C and one P observation. Prices in SPX index points | Nonnumeric, missing or negative side, ask below bid or nonpositive |
| C_VOLUME, P_VOLUME, IV, Greeks | side_volume, vendor_iv, vendor_sensitivity | Preserve raw tokens, unit and provider | Never discard a valid price solely for missing vendor Greeks |
| Release date, curve date, tenor | release_time, observation_day, r, T, tenor | Latest available prior curve, rates as decimals | No valid earlier release, changed vintage or unsupported tenor |
| Contract labels and settlement | known_root, settlement, evidence_source | Verify against external labels only in their coverage period | Unresolved collision and ambiguous economic key |

Unpivot in a single operation and emit both sides even if a field is missing. Use this equivalent DuckDB pattern after verifying archive headers and format, with raw_pairs already mapped to canonical names. Run the same physical key assertion across all chunks and after writing. The in-memory example runs in 02_quotes. The SQL below is the source-to-stage design, not a claim of a complete reader.

    SELECT archive_hash, member_path, raw_line, quote_date, expire_date, strike,
           leg.side, leg.bid_text, leg.ask_text,
           TRY_CAST(TRIM(leg.bid_text) AS DOUBLE) AS bid,
           TRY_CAST(TRIM(leg.ask_text) AS DOUBLE) AS ask
    FROM raw_pairs
    CROSS JOIN LATERAL (
        VALUES ('C', c_bid, c_ask), ('P', p_bid, p_ask)
    ) AS leg(side, bid_text, ask_text)

After screening, for each year, month, side, maturity bucket, strike bucket and source report before, exclusions, eligible, fit keys, score keys, model failures, total rows and distinct dates. Before G1 table headers may describe 2023 but raw summaries must remain unavailable. A physical duplicate with a different raw line number is detected by economic key, not by the unique physical key. To test the proposed split, mutate all price columns in the reserved score branch and recompute preprocessing from the original partition. Compare forwards, fitted weights, starts and optimiser calls byte for byte. This end-to-end mutation test remains mandatory even if the small notebook example passes.

<!-- stage:03,04,05 -->
## Example: cash carry with a lagged zero curve

If spot and strike are 100, T=0.5, r=0.02 and synchronous call minus put equals 1, the forward equals 100+exp(0.01). The put-call spread uses the full index-point convention. A continuous implied dividend yield equals 0.02−log(F/100)/0.5. Using the difference as a forward without discounting understates F. For each expiry retain strike list and exact rate identifier. When the curve file only contains a prior-observation column, retain a second raw-source date to guard against shifting twice.

Separate release-day lag, quote time, spot convention and settlement. If the information set for a carry proxy contains any same-session midpoint, it is not a prior-session prediction. Test a full removal of inferred carry, a lagged carry and a strictly quality-controlled subset, with coverage before and after. Do not generate a missing rate by reading forward in time.

<!-- stage:09,13,15 -->
## Replay one optimisation by hand

Read the starting vectors printed in this notebook. For v0, κ, θ, ξ and ρ compute the coordinate (x−lower)/(upper−lower) and invert it. For a residual d, return d times the square root of its normalised inverse-spread-squared weight. A single true forward surface request counts once whether its vendor hardware executes contracts as a vector or in a loop. A Jacobian probe at a second point is a second surface request. A repeated request that is served by a cache records its lookup but must not be charged as a new numerical surface evaluation. Show both raw solver calls and expensive calls, including priors and unsuccessful acquisition attempts.

Report starts with objective within max(0.005 points, 0.5% of minimum) of the best. Inspect the maximum coordinate span after box normalisation. Publish the singular spectrum of the weighted Jacobian, not a scalar condition number alone. Heston sensitivity variants use independent run IDs. Working settings and proposed limits must be validated in development. No selected-only timing.

<!-- stage:10,11,14_synthetic -->
## Selection and tolerances

The proposed MAE joint target applies only to price and delta at the declared reference spot. A surface failing an analytic bound must remain in the violation count even if excluded from a target requiring finite inputs. Use the same labels to benchmark all candidates at a common fidelity. Include an absolute-price residual table and an unscaled delta error table, with the full distribution by side, tenor, strike, reference quality and stress flag. For the reproducibility exercise compare the deterministic feature and label hashes separately, ensuring that any reference retry is visible.

Use overall time = data generation + compilation + training + inference + any calibration or hedge logic needed for that task. State which terms amortise. For deployment, compare amortisation at different demand volumes using the same precision, vectorisation opportunity and labour-free setup. If all three methods need carry estimation, show its cost once per date in the complete pipeline and exclude it explicitly from isolated kernel timing.

<!-- stage:16,17,21 -->
## Cash ledger and a matched stress experiment

Use a short ATM call with a 100 USD multiplier. Time t=0 is the only repeated market state within each seed unless exact duplicates are identified and logged. For 30,000 paths and 30 active dates the counts before and after reusing the first state once per seed are 900,000 and 870,003. A single program invocation can price many states, so the number of paths, states, payoff sides, engine submissions and quadrature integrations are different quantities. Report them separately.

At a ten-day horizon a 30-day contract has 20 days remaining. Repricing at maturity would make a terminal revaluation switch spurious. Use the same path identifiers for every method before tail ranking. For additive changes in USD the contribution residual is tested on the signed value. Inclusion weights and the empirical tail threshold are recomputed per replication. Uncertainty in selected active scenarios is additional to finite outer and inner Monte Carlo error.

<!-- stage:17,19,20a,20b,21,ANN01 -->
## Interpretation rule for a stress result

Keep each separate dataset or simulated population in its own table. A stressed conclusion applies only to the exact intervention and distribution. Show its matched control, computational cost, number of fitted configurations and effective independent sample size. Log the selection step, the baseline that used no learning and the development-only rule for adjusting hyperparameters. A timed-out configuration is an execution failure, not a zero error.

When preparing the English article, put the question and the strongest directly measured evidence first. Move the PINN details to the additional appendix. Name unresolved limitations in the main results, including any failure to recognise the early-exercise boundary, exposure to January or inadequate precision in the tail.
