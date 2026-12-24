# Source paths, rights and units
These are local provider identifiers. Confirm the precise release and permission on the original site. No personal sign-in, correspondence or restricted observations go into the project.

### SPX EOD options — OptionsDX (2010–2023)
- [Product and download page](https://www.optionsdx.com/product/spx-option-chain/) / [field definitions](https://www.optionsdx.com/option-chain-field-definitions/) / [terms](https://www.optionsdx.com/terms/)

### SPY EOD options — Dubach dataset preservation mirror (2008–2025)
- [anahatsingh-ui/options-dataset-hist](https://github.com/anahatsingh-ui/options-dataset-hist)

### Explicit SPX/SPXW and equity option reference — HistoricalData.net (2022 H2)
- [Sample page](https://historicaldata.net/samples.html) / [options archive](https://historicaldata.net/file/options_sample_2022H2.zip) / [stocks archive](https://historicaldata.net/file/stocks_sample_2022H2.zip) / [methodology](https://historicaldata.net/methodology.html)
- [Cboe S&P 500 options product specifications and comparison](https://www.cboe.com/tradable_products/sp_500/spx_weekly_options/specifications) / [Options Industry Council exercise FAQ](https://www.optionseducation.org/referencelibrary/faq/options-exercise)
- [SPX daily data](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv)
- [SP500](https://fred.stlouisfed.org/series/SP500)
- [VIX historical data](https://www.cboe.com/tradable_products/vix/vix_historical_data) / [CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv)
- [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS)
- [VIX9D CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv)
- [VXVCLS](https://fred.stlouisfed.org/series/VXVCLS)
- [VVIX CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv)
- [SKEW CSV](https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv)
- [manisahni/marketdata](https://github.com/manisahni/marketdata) / [source CSV](https://raw.githubusercontent.com/manisahni/marketdata/main/daily_adjclose.csv)

## Expected local layout
Read the asset list in config/scope.json from the project root. The archive folder holds the five ZIP files. The local data folder holds the four derived or local series. Log retrieval rights per provider separately.

- ADA_OptionsDX_SPX_2010_2017.zip
- ADA_OptionsDX_SPX_2018_2023.zip
- ADA_SPY_2008_2025.zip
- ADA_data_complement_2026-12-07.zip
- ADA_data_figees_2026-12-07.zip
- raw/spx_cboe_sessions_through_2026-12-04.csv
- market/gsw_prior_observation.parquet
- market/vix_cboe.parquet
- market/SKEW_History.csv

## Private reconstruction requirements

For any author-created wrapper, obtain the authorised source, retain its native file, record all paths, verify the original working hash, build a member manifest and store the wrapper producer in the source inventory. Do not treat a vendor URL as an extractor. Separate direct sources, supplementary revisions and student-derived series in the acquisition notebook.

| Feed | Staging contract and rights decision |
|---|---|
| SPX | Two packs, 2010–2017 and 2018–2023. Vendor terms. Keep local and verify the rights for every derived release. |
| Labelled 2022 data | Options and equities for settlement checks, selected provider roots and their timestamp conventions. Do not release matched provider rows. |
| SPY | Separate archive, dated contract-day files and unadjusted spot with corporate actions. Verify the mirror's dataset terms, separate from source code licensing. |
| Fitted discount curve | Keep original Federal Reserve GSW parameters in percent, tenor in years and separate an earlier observation from an actual publication vintage. |
| Volatility and calendar | Cboe VIX and SKEW with release times. A daily close is an initial calendar proxy. Reconcile official open and early-close calendars independently. |
| Basket | Use the frozen synthetic exposure for the controlled ten-dimensional experiment. Treat any supplementary asset panel as a separately sourced sensitivity. |
| Scientific simulations | Generate from the signed settings and seed map. No real labels in preparation checks. |

For each input the clean-clone test needs a lawful route from source to exact consumed representation. A legal statement and a set of paths alone cannot close §4.15. Implement and test the acquisition code, the split-role assignment and zero-curve reconstruction on the approved workspace before release.
