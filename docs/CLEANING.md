# How to construct a defensible market sample

**Status.** This is a proposed reconstruction protocol. The catalogue counts below come from the private acquisition notices. The preparation examples use invented rows. No new population has been fitted, counted from quotes or opened for testing. Run the date-only inventory before reading development prices. Keep the restricted provider folders outside the repository.

## Source and acquisition contract

1. Create a private working directory. Copy config/scope.json's source names verbatim and point SPX_ARCHIVES to their common parent. Retrieve the two SPX packs from [OptionsDX](https://www.optionsdx.com/product/spx-option-chain/) with authorised access. Preserve the exact annual members and monthly vendor headers. Verify the extraction date, vendor revision, terms of use and hash against the private acquisition ledger. Do not treat an independently downloaded revision as identical.
2. For the 127-session overlap request the dated 2022 second-half options sample from [HistoricalData.net](https://historicaldata.net/samples.html). Retain raw root and settlement. Obtain SPY option data, unadjusted prices and dividends from the [Dubach preservation mirror](https://github.com/anahatsingh-ui/options-dataset-hist) documented in the source notice. Distinguish source author from hosting service. Obtain [GSW](https://www.federalreserve.gov/data/nominal-yield-curve.htm), [Cboe histories](https://www.cboe.com/tradable_products/vix/vix_historical_data/) and the SPX trading calendar. Record release time separately from observation time. Verify any licence before use.
3. The private files ADA_DATA_SOURCES.md and the data bias notice are provenance leads. The frozen packs, any pre-cleaned archive and their extracts are overlapping views. Use one raw input per record. Do not append pre-cleaned quotes as extra training data. The calendar, prior curve, VIX and SKEW files require an independently tested builder. For each record the original member path, version, digest and rights. A named ZIP file is insufficient for a clean-room reproduction.
4. Require the acquisition notebook to produce sources.csv with provider, original URL or product ID, request and access steps, quote timezone, capture convention, retrieval UTC, release vintage, member path, bytes, hash, licence, rights contact, expected schema and permitted public output. Demonstrate a complete authorised re-download or document the exact obstruction. No public raw sample without rights. A small invented fixture is for testing the parser only.

### Provider pointers from the acquisition notice

These are acquisition leads. Check versions and the current terms before downloading. Do not redistribute data or assume that a sample licence applies to a full archive.

- [anahatsingh-ui/options-dataset-hist](https://github.com/anahatsingh-ui/options-dataset-hist)
- [Sample page](https://historicaldata.net/samples.html)
- [options archive](https://historicaldata.net/file/options_sample_2022H2.zip)
- [stocks archive](https://historicaldata.net/file/stocks_sample_2022H2.zip)
- [methodology](https://historicaldata.net/methodology.html)
- [licence terms](https://historicaldata.net/terms.html#license)
- [Nominal Yield Curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm)
- [data CSV](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv)
- [Cboe S&P 500 options product specifications and comparison](https://www.cboe.com/tradable_products/sp_500/spx_weekly_options/specifications)
- [Options Industry Council exercise FAQ](https://www.optionseducation.org/referencelibrary/faq/options-exercise)
- [VIX historical data](https://www.cboe.com/tradable_products/vix/vix_historical_data)
- [CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv)
- [Product and download page](https://www.optionsdx.com/product/spx-option-chain/)
- [field definitions](https://www.optionsdx.com/option-chain-field-definitions/)
- [terms](https://www.optionsdx.com/terms/)
- [SKEW CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv)

## 01 • Coverage before cleaning

Build the calendar without consulting prices. For reserved partitions use independently authorised date inventories. If a full scan needs quote access, delay it until the reserved phase. Do not equate a filename with a valid session.

| Period | Calendar | Reported observed | Missing | Proposed use |
|---|---:|---:|---:|---|
| 2010–2019 | 2,516 | 2,495 | 21 | Development |
| 2020–2022 | 756 | 743 | 13 | Validation |
| 2023 | 250 | 249 | 1 | Evaluation |
| Total | 3,522 | 3,487 | 35 | Reconcile, never impute |

Separate the 12 reported off-calendar dates before counting trading sessions. Initial source packs cover 96 and 72 monthly files. Cross-check 1,997 plus 1,490 observed dates by archive against the period totals. Keep a full calendar ledger even for a date with no fit. Investigate early closes, daylight saving, holidays and date shifts. Report monthly exclusion rates and whether gaps cluster in volatile periods. Never assume missing at random.

## 02 • From paired raw records to one record per option side

1. For each year inspect the original delimiter, names, encoding, decimal symbols, missing tokens and possible units. In a DuckDB staging table read raw fields as strings, with strict parsing, explicit schema per vintage, no silent line skipping and no sampling to infer types. Record file hash, annual and monthly member name and physical record number at ingestion. Preserve malformed rows separately. Reject header collisions after trimming brackets and whitespace and lowercasing. For large files stream one calendar month at a time with explicit scratch and memory limits.
2. Map quote_date, quote_readtime, expire_date, strike and underlying_last. For prefixes c and p map bid, ask, volume and IV separately. Retain source DTE, vendor greeks and any source timestamp for comparison only. Map side to C/P. Preserve empty strings, malformed values, zeros and not-applicable fields as distinct statuses. Do not replace absent open interest, IV, volume or rate with zero. Do not train a price predictor on the vendor's own IV, Greeks or contemporaneous target-side statistics.
3. Preserve physical key (archive hash, member, line, side). Define the contract key by underlying, economic expiry, strike in integer ticks, multiplier, exercise style, settlement when established and series. Add quote date and timestamp for the observation. Never cast monetary values to rounded strings before matching. Where series cannot be identified, prevent multiple possible matches from entering the core sample. Audit duplicates across files before filtering. Preserve the count and list of sources for byte-identical duplicates; collapse only verified redeliveries. Do not choose the tightest or latest conflicting quote retrospectively.
4. Order the first exclusion deterministically: malformed date/expiry, invalid side, spot or strike, missing/nonfinite quote, negative bid/nonpositive ask/crossed market, off-calendar record, unresolved collision, zero bid, maturity, K/S, spread. Keep concurrent flags, including flags from later screens when calculable. Distinguish missing, crossed, zero bid, stale, locked-positive and invalid. Zero volume or identical consecutive midpoints are diagnostics and sensitivity screens. The fixture assumes the calendar match and global collision flags were constructed upstream.
5. For the proposed primary retrospective sample use bid > 0, ask ≥ bid, 7 ≤ calendar DTE ≤ 365, 0.70 ≤ strike/spot ≤ 1.30, relative spread ≤ 0.30. A positive locked quote is admissible but receives a weight floor. Compute maturity from dates divided by 365, including leap-year intervals. Use exact threshold comparisons on scaled integers or decimals in the production reader. The preparation function tests normalised rows only. Keep an audit of every excluded side.
6. Verify the law of total counts at each step and after fitting. For each filter publish the excluded number, the fraction of the previous level, the fraction of raw input, a no-filter sensitivity and breakdowns by session, expiry, strike/spot bin, side and lagged volatility state. Report effects on price and hedge conclusions for eligible sensitivity samples, including the 20% spread cap, 14–365 and 7–180 days and K/S of 0.8–1.2. Keep raw input untouched. Verify both inclusive endpoints using strike 70 and 130 with spot 100. The current helper receives ordinary Python numbers. Normalise database dates and finite float values before passing a row to the demonstration. A raw empty vendor token must be accompanied by an explicit missing-value flag.
7. Produce deterministic Parquet partitions with source fingerprints, decimal strike scale, null counts, sorted column order and UTC generation time in a separate manifest. Re-read and compare schema, ordered economic keys, numeric fields, flags and totals. Rebuild one authorised development month in a fresh kernel and then reconcile the full authorised population. Test partition overlaps at annual boundaries. A row count alone is inadequate.

## 04 • Settlement before parity

The main vendor does not reliably identify AM versus PM settlement. A vendor expiry timestamp is not an official settlement time. Construct collision flags within each provider. In the labelled overlap, compare both one-to-one and ambiguous joins by session, expiration, strike and side. Keep root, label, underlying timestamp, spot difference and quote discrepancy. Determine the effect of excluding mixed expiries, verified AM/PM clocks and the date-only ACT/365 convention separately.

Use the second provider for diagnosis, never a second copy of the same target. Do not assign a provider label outside its verified scope. If labels are absent, identify the single remaining series as a date-based proxy with uncertain settlement, retain that flag and run an exclusion sensitivity. For multiple compatible series, block parity and exact-contract claims unless the root is verified. An ambiguous settlement stratum cannot be silently merged into the labelled primary comparison.

## 03 • Discount, carry and split integrity

Use the latest valid curve observation strictly preceding the quote date. Verify units, maturity basis and release lag. For Svensson loadings use L(z) = −expm1(−z)/z with limit one. With zᵢ = T/τᵢ, the continuous rate in decimals is [β0 + β1 L(z₁) + β2 (L(z₁)−exp(−z₁)) + β3 (L(z₂)−exp(−z₂))]/100 when the original coefficients are percentages. Reject nonpositive decay scales. Compare a published one-year knot, then use D=exp(−rT). Flag short-end extrapolation and compare a documented short-rate sensitivity. A revised historical series cannot certify real-time availability. Use only a strictly earlier close for VIX and SKEW.

Hash a canonical JSON-encoded key independently of quote values. Record the hash, seed and role for every economic pair before applying price-compatibility filters. Never split sides or derive a role from row order. Test a score-quote perturbation after the split. The scored set may change eligibility; the fitted forward, fitted sample and fitted parameters must be identical. A fit-only maturity without three valid parity pairs loses its model input and retains a reason. Use at most five nearest fit strikes within ±3% of spot, breaking ties by smaller strike. Estimate forward by the median, inspect dispersion, flag implied continuous carry outside [−0.05,0.10] and report the selection effect of dropping unsupported maturities. Include a matched paired carry benchmark using labelled series where possible.

## 05 • Market status and bias

Use D max(F−K,0) to DF for calls and D max(K−F,0) to DK for puts. Keep incompatible quotes in the all-selected score diagnostic. Never clip a market midpoint into a volatility solution. Record lower-bound failure, upper-bound failure, boundary, stale carry, unbracketed root and success separately. Check vertical-spread monotonicity and convexity within coherent slices on non-uniform strikes with bid/ask-aware tolerances. Calendar comparisons require consistent forward normalisation and carry. Publish flagged rates before considering a sensitivity exclusion.

Accumulate score denominators independently of solve success. Store date, method, contract, quote side, label status, carry source and role. Keep all observed eligible contracts, including optional diagnostics for bid=0, off-calendar and unknown settlement. The primary analysis estimates a discrepancy against EOD quotes. An execution claim needs synchronised tradable bid and ask data, an executable hedge proxy and a separate design. Never label the same-session exercise a forecast.


## Executed calendar checkpoint

The date-only pass reconstructed 3,499 unique provider dates and 3,522 scheduled dates. There are 3,487 shared sessions and 35 absent sessions. The 12 unmatched vendor dates comprise 3 development dates and 9 validation dates. They remain in quarantine. Using all provider dates would inflate development coverage from 2,495 to 2,498 and validation coverage from 743 to 752. The coverage denominator for validation is 756. One 2023 date is absent. The pre-release guard allows prior dated acquisition information only. Input sizes and coverage counts do not prove valid contracts, AM or PM settlement, price compatibility or successful calibration.

To reproduce this check use the two licensed packs listed in config/scope.json and the supplied local session calendar. Assign SPX_ARCHIVES to the folder containing the packs. Run notebook 00 then 01 in clean kernels. The privacy projection uses the archive identifier and date columns of the supplied daily index, without opening underlying option members. Annual and monthly reconciliation must be repeated during the independent raw reconstruction.

## Restricted evidence • 02.9–02.13

The preparation kernel now has a licensed reader for the accessible years. See the executed ledger in notebook 02. The private input inventory is rooted in 01. A physical month contains two linked tables under runs/quotes/monthly. Preserve the receipt with them. The source text retains original formatting including any blanks. Use the logical row counter for the exported raw table and the strike record's line plus its C or P suffix for side evidence. Read expiry, settlement, day-count and intraday flags separately. Collision control precedes the proposed screen. Retained slots still require settlement and carry review.

DuckDB receives full authorised monthly files only after calendar checks. Both evaluation flags must remain false. The SPX date and strike panel is restricted to 2010–2022. Manifest coverage for 2023 in 01 grants no quote access here. The empirical population is descriptive. Partition the subsequent hedge and risk evidence separately, preserve shared keys and keep the complete exclusion ledger. Discount vintage is historical. An absent release timestamp stays null. Do not state that a specific parameter vector was observable at a given market time.

Keep the month-level manifest, breakdown.csv, curve_inputs.parquet, discounts.csv, checks.csv and the 156 partition receipts private. The public outputs include aggregate counts and arithmetic tolerances only. Use a clean extraction whenever source digests change. Compare the summary before and after a separate restart.
