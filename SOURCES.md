# Data sources and reproduction routes

[Study guide](notebooks/00_study.ipynb) · [Reproduction guide](notebooks/25_reproduction.ipynb) · [SPY exercise study](notebooks/19_spy.ipynb)

The default replay reads the submitted files. It needs no market-data account or download. The table distinguishes replay from rebuilding the underlying observations. The final section gives the external acquisition steps for [chapter 19](notebooks/19_spy.ipynb) under [course requirement 4.15](https://unil-ada.github.io/materials/project/project-requirements.pdf). Run commands from the repository root in the environment described in the [README](README.md). Keep published inputs unchanged.

## Inventory and reproducibility matrix

| Source and use | What the repository contains | What a reconstruction needs |
|---|---|---|
| [OptionsDX SPX end-of-day chains](https://www.optionsdx.com/product/spx-option-chain/), 2010–2022 | [18 compressed archives](evidence/02/archives.json) in 26 ordered parts, [156 monthly records](evidence/02/manifest.csv) and [part hashes](evidence/02/hashes.json). Each strike-expiry row has two option sides. [Screening](evidence/02/summary.json) starts with 27,094,788 sides and retains 16,503,010. | Use the supplied parts and the [chapter 02 extractor](src/spxv2/quote_source.py) with bsdtar. Follow [02](notebooks/02_quotes.ipynb), [04](notebooks/04_settlement.ipynb), [03](notebooks/03_forward.ipynb) and [05](notebooks/05_iv.ipynb) in that order. [09](notebooks/09_calibration.ipynb) also supports recalibration from 156 pairs of prepared fit and score partitions. |
| OptionsDX SPX end-of-day chains, 2023 | Four quarterly 7z files in `evidence/2023`. The [market release](evidence/2023/release.json) binds the 12 extracted monthly inputs to [G1](evidence/G1/release.json). [Monthly output hashes](evidence/market23/archives.json) cover the 12 scored archives. | Use the separate 2023 commands in [25](notebooks/25_reproduction.ipynb). January was previously examined. The full-year and February–December estimates share observations. |
| Cboe session dates and SPX and VIX closes | [Scheduled dates](evidence/01/scheduled.txt) and [vendor dates](evidence/01/vendor.txt) enter the [calendar reconciliation](notebooks/01_calendar.ipynb). The lagged analyses use [prior VIX](evidence/02/prior_vix.parquet) and the 2009–2023 [SPX](extensions/inputs/20b/SPX_History.csv) and [VIX](extensions/inputs/20b/vix_cboe.csv) extracts. [Source and extract hashes](extensions/inputs/20b/sources.json) identify their snapshots. | Use the supplied date lists and extracts. [Prior VIX](notebooks/20b_regimes.ipynb) and the [mixture models](notebooks/20b_mixture.ipynb) use earlier observations. Live [SPX](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv) and [VIX](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv) histories may extend or revise the series. |
| Federal Reserve Board, Gürkaynak, Sack and Wright [nominal Treasury yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) | [Frozen Board CSV](extensions/inputs/19/gsw_nominal_yield_curve.csv) with 17,078 dated rows from 14 June 1961 through 27 November 2026, [development parameters](evidence/02/gsw.csv), [evaluation parameters](evidence/2023/gsw.csv) and the [SPY clock](extensions/evidence/19/audit/clock.csv). The SPX curve uses fitted parameters. SPY uses the prior available one-year zero yield in decimal units. | Supplied inputs suffice for both pricing studies. Recreating the SPY clock from the original Board download is a separate optional check below. An earlier observation date alone cannot establish the publication vintage. |
| [HistoricalData.net](https://historicaldata.net/samples.html), US options and equities, July–December 2022 | [Seven ordered parts and checksums](evidence/04/source/manifest.json) of the options ZIP. The [settlement audit](evidence/04/audit.json) checks SPX and SPXW. The [SPY comparison](extensions/evidence/19/overlap_detail.json) records a separate stock and option cross-check. | [04](notebooks/04_settlement.ipynb) uses the bundled options parts. Repeating the upstream SPY comparison additionally needs the stock sample. Matching bids and asks on 1,003,910 shared rows do not prove independence of the two providers. |
| Philipp D. Dubach, SPY options and shares, 2008–12 December 2025 | [Annual counts](extensions/evidence/19/audit/checks.csv), [date and side counts](extensions/evidence/19/audit/dates.csv), [clock](extensions/evidence/19/audit/clock.csv), [input hashes](extensions/evidence/19/audit/receipt.json), [204 monthly receipts](extensions/evidence/19/months.json), fitted model and [validation freeze](extensions/evidence/19/frozen.sha256), [evaluation tables](extensions/evidence/19/evaluate/summary.csv). | Full-size external inputs are 18 annual option Parquet files and one underlying Parquet file. The audited population is 24,681,665 contract-days on 4,514 quote dates. Exclude 2023 option decisions, retaining earlier share, rate and cash histories for subsequent lagged features. See the acquisition commands below. |
| Project-generated numerical labels, model fits, simulated paths and risk measures | [Evidence register](config/evidence_sha256.json) and [supplementary register](extensions/inventory.json). These distinguish generated quantities from market quotes. | Use [25](notebooks/25_reproduction.ipynb) and the relevant chapter's reconstruction cells. The [basket experiment](notebooks/20a_basket.ipynb) uses simulated assets. The policy studies use simulated paths. Neither needs a separate equity-price download. |

**VIX observation dates.** The field `obs` in the [calibration register](evidence/09/regime.csv) dates the Treasury curve. Its `lag_vix` field uses the last finite VIX close strictly before the session. The [date check](src/spxv2/vix_clock.py) reconstructs that close and its date from the original VIX series. The two observation dates differ on 12 of 756 validation sessions. All recorded VIX levels match. [17b](notebooks/17b_regimes.ipynb) instead uses the close on the previous scheduled SPX session. Five dates and five closes differ between the two VIX conventions, with identical group assignments. [20b](notebooks/20b_regimes.ipynb) reproduces the comparison.

The physics-informed appendices use synthetic labels generated by numerical Heston integration. [ANN01](notebooks/ANN01_pinn.ipynb) uses one parameter vector and [ANN02](notebooks/ANN02_regimes.ipynb) takes four Heston coefficients from each entry in the [chapter 17b register](extensions/evidence/17b/gate.json). The test states are simulated across a fixed input domain. A calibration date identifies the coefficients and prior VIX group. It is not a date on which a price forecast or trade is scored. The [first design](extensions/evidence/pinn/design.json) and [second design](extensions/evidence/ann02/design.json) record the experiment inputs.

## Source terms

- **SPY mirror.** Philipp D. Dubach (2025), *Historic Stock Options Dataset*, preserved by [anahatsingh-ui](https://github.com/anahatsingh-ui/options-dataset-hist/tree/37f6c456fe1a4775c875673fb8ef907d5cd2fd66). The pinned [MIT licence](https://raw.githubusercontent.com/anahatsingh-ui/options-dataset-hist/37f6c456fe1a4775c875673fb8ef907d5cd2fd66/LICENSE) requires retaining the copyright and permission notices in copies or substantial portions of the software. The [mirror description](https://raw.githubusercontent.com/anahatsingh-ui/options-dataset-hist/37f6c456fe1a4775c875673fb8ef907d5cd2fd66/README.md) identifies the market observations as exchange-originated and describes the dataset as supplied for research and education without warranty. The study uses the SPY partition only.
- **HistoricalData.net.** Both sample archives include the same `LICENSE.txt`, dated 6 September 2026. The [data licence](https://historicaldata.net/terms.html#license) permits evaluation of free samples without purchase. Sections 1 and 3 limit redistribution of the files and reconstructible outputs. Section 5 requires credit and a link where feasible in published research. Obtain samples directly from [HistoricalData.net](https://historicaldata.net/samples.html) for separate use.
- **Federal Reserve Board.** The [Board's copyright policy](https://www.federalreserve.gov/disclaimer.htm) places its information in the public domain unless otherwise indicated and requests source credit. The GSW estimates are a Board staff research product subject to revision.
- **Cboe.** [Cboe website terms, section 2](https://www.cboe.com/terms/) describe limited personal, non-commercial use and restrictions on copying and redistribution. See also the [VIX historical series](https://www.cboe.com/tradable_products/vix/vix_historical_data/).
- **OptionsDX.** The [product page](https://www.optionsdx.com/product/spx-option-chain/) specifies the end-of-day contract data. The public [sales terms](https://www.optionsdx.com/terms/) address refunds and do not state an open redistribution licence.

## SPY acquisition and optional upstream checks

Use a fresh destination for each command that creates a dataset. The [full numerical rebuild](extensions/scripts/rebuild19.py) checks all 19 Parquet hashes before fitting. It uses the recorded clock. The second route independently reconstructs the input archives for the source audits. Only the optional stock overlap check needs another external download.

### 1. Retrieve the exact historical partition

Use Git, Python 3.12, a C++17 compiler and the [chapter 19 dependencies](extensions/requirements-19.txt). Keep the mirror notices with the local copy.

```sh
set -eu
python -m pip install -r extensions/requirements-19.txt
git clone --filter=blob:none --no-checkout https://github.com/anahatsingh-ui/options-dataset-hist.git runs/market19
git -C runs/market19 checkout 37f6c456fe1a4775c875673fb8ef907d5cd2fd66 -- spy LICENSE README.md
```

The `spy` directory must contain `options_2008.parquet` through `options_2025.parquet` and `underlying_prices.parquet`. To regenerate the theoretical decisions and both classifiers, run the following expensive step or follow [19](notebooks/19_spy.ipynb). Results go under a fresh directory. The evaluation must use the validation digest from that same reconstruction.

```sh
./python.sh extensions/scripts/rebuild19.py --raw runs/market19/spy --out runs/rebuild19 --workers 2
```

### 2. Recreate the optional provider audits

Fetch the [stock sample ZIP](https://historicaldata.net/file/stocks_sample_2022H2.zip) for the overlap check. Use the supplied rate file for the clock check because the [live Board CSV](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv) changes over time. Verify both files before constructing the wrappers.

```sh
set -eu
mkdir -p runs/provider19
curl -fL https://historicaldata.net/file/stocks_sample_2022H2.zip -o runs/provider19/stocks_sample_2022H2.zip
./python.sh - <<'PY'
import hashlib
from pathlib import Path
for name, expected in {
    'runs/provider19/stocks_sample_2022H2.zip': '3640e34b8de32d86a3e1fd83e68e99013e5c130f72ed3a93287a2b651b24f843',
    'extensions/inputs/19/gsw_nominal_yield_curve.csv': '87e048ddcd2633558a3c8c0e20f6d9559f2c88299cc40ffe9d31a1c7b59c13b2',
}.items():
    with Path(name).open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    print(name, actual)
    if actual != expected:
        raise SystemExit('Different source vintage. Keep the frozen evidence unchanged.')
PY
```

If both hashes match, run the [source adapter](scripts/prepare_spy_sources.py) and both checks. The adapter reassembles the options sample from chapter 04, reconstructs the stock CSV from the underlying Parquet and builds minimal ZIP wrappers containing the required members. Payload hashes identify the inputs. ZIP container metadata can differ.

```sh
set -eu
./python.sh scripts/prepare_spy_sources.py --mirror runs/market19/spy \
  --stocks runs/provider19/stocks_sample_2022H2.zip \
  --rates extensions/inputs/19/gsw_nominal_yield_curve.csv --out runs/spy_sources19
./python.sh extensions/scripts/spy19.py runs/spy_sources19 --out runs/spy_audit19
./python.sh extensions/scripts/overlap19.py runs/spy_sources19 --out runs/spy_overlap19.json
```

Each audit can run separately. Omit `--rates` to run only the overlap check or omit `--stocks` to run only the calendar and yield check. The adapter also accepts the matching archived wrappers `ADA_SPY_2008_2025.zip`, `ADA_data_figees_2026-12-07.zip` and `ADA_data_complement_2026-12-07.zip` as the respective mirror, stocks and rates inputs. If a provider has replaced a download and the archived vintage is unavailable, that upstream check remains unverified. Use the supplied clock and comparison tables for saved replay. Do not silently substitute a newer vintage.

OpenAI Codex assisted with this inventory and the reproduction instructions.
