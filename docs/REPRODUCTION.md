# Reproduction from an empty directory

## What runs today

A preparation replay launches a new kernel per stage. Notebooks 00–05 and 09 require private inputs or upstream receipts for the full route. For the public stage 09 example use `./python.sh scripts/run_review.py 09_calibration` after installation./python.sh scripts/run_review.py 09_calibration. See [the fresh checkout audit](NOTEBOOK_REVIEW.md). Local evidence remains private. For GitHub use the reviewed copies in executed/. The optional 01_calendar inventory reads calendar metadata only when both private ZIP archives and the session calendar are available. No individual quote file is opened or model trained. Without them the reserved-data rehearsal is marked fixture only. Scientific reconstruction has separate acceptance tests. No empirical result has been released.

### A. Create a new environment

From a checkout with Python 3.12.6, run the following commands. The pip check uses the interpreter selected by SPX_PYTHON. On a university workspace choose an approved base Python kernel and point SPX_PYTHON at it or create a virtual environment. Never point it at an unreviewed executable.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    export SPX_PYTHON="$PWD/.venv/bin/python"
    ./python.sh -m pip check
    ./python.sh -m spxv2.plan_check
    ./python.sh tests/test_plan.py
    ./python.sh tests/test_quotes.py
    ./python.sh tests/test_examples.py
    ./python.sh tests/test_contracts.py
    ./python.sh tests/test_inventory.py
    ./python.sh tests/test_reference.py
    ./python.sh tests/test_ledger.py
    ./python.sh tests/test_comparison.py
    ./python.sh scripts/capacity.py
    ./python.sh scripts/stream_check.py
    ./python.sh scripts/replay.py all

For preparation only, replace requirements.txt in the installation command with requirements-preparation.txt. This subset supports the basic protocol checks. Use the full environment for numerical notebooks and the executable calibration review. The heavier dependency inventory is used by check.sh. Verify backend and compiler availability before adding compiled scientific code. Use only an accessible location for the current checkout. The preparation runner creates a temporary kernel specification for the launching interpreter without modifying the user's installed kernels.

### B. Read each notebook

Open the stage indicated below. Its first cell lists its scientific acceptance tests. Review the proposed formulas and assumptions, then run the safe example manually by choosing the intended Python kernel and Run All. The command-line alternative is ./python.sh scripts/replay.py 02_quotes. The stage identifier is the full notebook stem. Repeat with 03_forward to test price perturbation. To check local archive presence only, set SPX_ARCHIVES to the authorised archive folder, install the full dependencies, place the four auxiliary files under data and run ./check.sh. See [cleaning](CLEANING.md) and [scope](../config/scope.json). Metadata checks never grant permission.

### C. Interpret and reproduce the records

Store the source notebook in notebooks. The runner writes an executed notebook and preparation.json beneath runs/preparation/<stage>/<digest>/. A run list records the source hashes, number of executed cells, executed notebook hashes and receipt IDs. Source and record versioning differ from a frozen research version. Reconstruct the receipt using a fresh interpreter and compare input fingerprints, tests and environment. Cell timing and kernels may change executed notebook bytes. Compare the canonical cells and deterministic quantities separately.

For scientific delivery require a new run ID, explicit phase, immutable parent manifests, code version, date and group allowlists, seeded generator, memory peak and budget balance. For each step, describe the observations, document the data path and display its attrition table. Run successive implementation cells, save the full product locally and show diagnostic extracts, sensitivity tables, exceptions and an English conclusion immediately below. Imported code belongs in src/spxv2 with source credit above the definition. Avoid inlining the same production algorithm throughout the notebooks. Require a generated registry of every saved result with one permitted owner.

### D. Rehearse and stop safely

A missing module requires an interpreter check and fresh installation. A missing quote pack requires licensed access and a provenance decision. A failed assertion requires an issue log and root-cause analysis, never suppression. A contaminated score requires a dated change of evidence status. No model may select its own test coverage. A cache is reusable only on matching stage, phase, sorted economic keys, settings, module versions, data and code hashes. Keep interrupted output separate. Verify a resumed pilot against an uninterrupted counterpart.

Metadata and checksums are not access control. Use a restricted filesystem or separate authorised custodian to provide development-only inputs. Refuse undeclared paths, symlinks escaping the permitted directory, reserved rows in combined archives, test statistics passed through parents and scalers, and fresh evaluation without the freeze record. The current preparation runner has no scientific reading interface. The production adapter must demonstrate these refusals experimentally. To review the research content see the [decision log](DECISIONS.md).

## Stage order and passes

Use config/stages.json and config/phases.json as the execution order. Inspect settlement before the forward even though the numbers are reversed. Before G1 use only approved development data and validation splits. Stage 14_freeze is a separate decision. Run 14_synthetic and 15_market in authorised evaluation, then each dual-pass stage again for its reserved results, then the audit through delivery. A repeated stage in evaluation consumes its development checkpoint and approved reserved parents. Never overwrite the pilot. Opening notebooks in file-number order would violate this design.

| Stage | Direct parents in preparation | Scientific evidence to produce |
|---|---|---|
| [00_protocol](../notebooks/00_protocol.ipynb) | None | Project scope and source inventory |
| [01_calendar](../notebooks/01_calendar.ipynb) | 00_protocol | Monthly coverage and session ledger |
| [02_quotes](../notebooks/02_quotes.ipynb) | 01_calendar | Quote exclusions and rate curves |
| [04_settlement](../notebooks/04_settlement.ipynb) | 02_quotes | Settlement matching and ambiguity |
| [03_forward](../notebooks/03_forward.ipynb) | 02_quotes, 04_settlement | Fit and score keys, implied forwards |
| [05_iv](../notebooks/05_iv.ipynb) | 03_forward | Implied volatility and inversion failures |
| [06_heston](../notebooks/06_heston.ipynb) | 05_iv | Scalar and optimized price and delta fixtures |
| [07_pde](../notebooks/07_pde.ipynb) | 06_heston | Finite difference convergence |
| [08_mc](../notebooks/08_mc.ipynb) | 06_heston | Monte Carlo confidence intervals |
| [09_calibration](../notebooks/09_calibration.ipynb) | 07_pde, 08_mc | Session fits and identification |
| [10_synthetic](../notebooks/10_synthetic.ipynb) | 09_calibration | Independent parameter groups |
| [11_mlp](../notebooks/11_mlp.ipynb) | 10_synthetic | Validation selection and delta checks |
| [12_gp](../notebooks/12_gp.ipynb) | 10_synthetic | Predictive intervals for prices and Greeks |
| [13_search](../notebooks/13_search.ipynb) | 09_calibration, 12_gp | Calibration under equal evaluation budgets |
| [16_hedging](../notebooks/16_hedging.ipynb) | 11_mlp, 08_mc | Matched cash ledgers |
| [17_nested](../notebooks/17_nested.ipynb) | 16_hedging, 12_gp | Nested tail losses and selection costs |
| [18a_lstm](../notebooks/18a_lstm.ipynb) | 16_hedging | Sequential hedge positions |
| [18b_policy](../notebooks/18b_policy.ipynb) | 18a_lstm | Policy gradient returns |
| [19_spy](../notebooks/19_spy.ipynb) | 00_protocol | American exercise probabilities |
| [20a_basket](../notebooks/20a_basket.ipynb) | 08_mc | Ten asset sensitivity spectrum |
| [20b_regimes](../notebooks/20b_regimes.ipynb) | 09_calibration, 16_hedging, 17_nested, 02_quotes | Lagged regime probabilities |
| [21_shapley](../notebooks/21_shapley.ipynb) | 13_search, 17_nested, 11_mlp | Paired coalitions and attribution residual |
| [ANN01_pinn](../notebooks/ANN01_pinn.ipynb) | 07_pde, 11_mlp | Scientific appendix • Heston PDE residual, prices and deltas |
| [14_freeze](../notebooks/14_freeze.ipynb) | 13_search, 18b_policy, 19_spy, 20a_basket, 20b_regimes, 21_shapley, ANN01_pinn | Frozen inputs and access record |
| [14_synthetic](../notebooks/14_synthetic.ipynb) | 14_freeze | Reserved synthetic accuracy and timing |
| [15_market](../notebooks/15_market.ipynb) | 14_synthetic | Full market comparison and exposure split |
| [22_audit](../notebooks/22_audit.ipynb) | 15_market | Bias and numerical reconciliation |
| [23_exhibits](../notebooks/23_exhibits.ipynb) | 22_audit | Reproducible exhibits |
| [24_paper](../notebooks/24_paper.ipynb) | 23_exhibits | SIAM manuscript and tool disclosure |
| [25_reproduction](../notebooks/25_reproduction.ipynb) | 24_paper | Clean checkout verification |
| [26_delivery](../notebooks/26_delivery.ipynb) | 25_reproduction | Presentation and submission checks |

### Recorded stage outputs

Compare the code under notebooks with the [executed copies](../executed/01_calendar.ipynb). Only public-safe preparation evidence is published. Run ./python.sh scripts/share_run.py 00_protocol then ./python.sh scripts/share_run.py 01_calendar. The calendar export refuses to substitute invented input for the authorised calendar inventory. Consult docs/CLEANING.md for the input paths and access conditions. Locally, runs/inventory/01_calendar contains the full monthly and daily exception evidence.

### Rebuild every shareable notebook

Use ./python.sh scripts/share_run.py all in the authorised environment. With no licensed file, use ./python.sh scripts/replay.py all instead. The latter exercises the examples and explicitly reports unavailable local inventory in stage 01. Only scripts/share_run.py creates the public copies. Verify the outputs locally before staging changes. The summary runs are labelled as preparation evidence rather than trained results.

### Verify the published notebooks without a licence

From the root use ./python.sh scripts/verify_evidence.py after installing the preparation packages. This compares each public notebook with its clean counterpart and its SHA-256 entry, checks code order and rejects errors or an unmarked substitution of the provider ledger. The manifest verifies the documents. Recomputing private calendar membership requires the sources. The public archive review is independent of the future scientific confirmation ledger.


### Restricted IV adapter

Install Clang++ or set CXX to a single executable supporting C++17 and shared libraries. Reproduce 02 and 03 first and preserve all 156 labelled partitions, the session inventory, GSW rate receipts and the authorised January 2019 extracted text. Launch ./python.sh scripts/share_run.py 05_iv. The C++ code is compiled in a temporary private directory. The numerical root routine receives only the original midpoints and the pre-existing market inputs. The forward is conditional on fit quotes. The optional REBUILD_05 switch refreshes all months from the stage inputs. A new compiler requires a deliberate cache rebuild. The private summaries are stored under runs/iv. The README links an aggregate development figure. No licensed raw surface is available in the repository.

## Heston numerical fixtures

Install a C++17 compiler (tested with Apple clang++) and run `./python.sh scripts/share_run.py 06_heston` in the configured environment. The notebook compiles the callback locally and records the compiler version. Keep runs/heston private. The frozen fixtures need no market quotes.

### Notebook 10 development schedule

Run `./python.sh scripts/plan10.py` after installation. This checks the deterministic input layout before pricing. The default queue has 213 batches with 44,800 training pairs and 9,600 validation pairs. Each of the 3,400 surfaces stays within one batch. Test and stress receive no pricing jobs. The development input digest observed on the reference Mac was `08ef9814d8f1fd5be214960a82dd050adf722fbc5f549b06b021379501425679`. It covers the ordered batch boundaries and the input arrays. Price and delta validation require the subsequent scientific run.

### Notebook 11 recovery

Use the same development inputs, software environment, training function and experiment mode for recovery. Call `schedule(train, validation, directory, rehearsal=True, workers=2)` on a fresh rehearsal directory from a guarded Python entry point. To resume a stopped run, pass `resume=True` with the same directory. Each completed trial has a JSON receipt. Successful trials also have a compressed weight file. The coordinator checks the input fingerprint and the saved file digest before reuse. It retains numerical failures in the screening ledger. A checkpoint without a receipt requires deterministic regeneration and an exact byte match. Keep one coordinator per directory. Use a separate directory for scientific fits after the input checks. Recorded seconds measure each trial independently, including checkpoint verification. Measure the complete schedule separately for elapsed time.

Each invocation creates an independent record in `attempts/`. Use elapsed_seconds for the duration of that invocation. For a full training cost require status complete, fresh_schedule true, rehearsal false and 19 receipts. A running record left by an abrupt shutdown has unknown elapsed time. Keep interrupted attempts and resumed runs separate. Trial fit_seconds covers the fit routine including its preprocessing and validation. Trial seconds additionally includes checkpoint handling and prediction checks. Restored trials retain their original durations. Parallel trial durations overlap. Never sum them to estimate wall time or use them as the pricing benchmark.

### Development labels under the amended scope

Use `./python.sh scripts/core10.py --main /path/to/baseline --check` for the private handover. The baseline checkout must contain the original recorded calibration evidence and the C04 pause markers. Remove the check flag to build or resume the training and validation labels. This route records the baseline revision and requires the sensitivity grid to remain incomplete. The original full-grid release check is a separate historical workflow. The scientific computation uses the same development dispatcher. Record every invalid pair, including its reason, in the development ledger. The test and stress labels remain sealed.
