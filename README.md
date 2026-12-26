# SPX–Heston • From option quotes to hedge losses, 2010–2023

**How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?** Compare classical and optimised Heston with a supervised MLP. Track price and delta errors, calibration cost and portfolio outcomes on matched inputs. Follow the [active checklist and scope decisions](docs/RESEARCH_SCOPE.md).

## Instructor quick start

Open [saved notebook 09](executed/09_calibration.ipynb) on GitHub or download this branch as a ZIP, extract it and run one command from the project directory with Python 3.12.

    python3 -I scripts/read_results.py

Open **runs/offline09/index.html** in a browser. The local reader checks both notebook copies against the saved index, displays all 31 stages with their recorded outputs and rebuilds the calibration tables. It requires no cluster, network or package installation. A missing or changed notebook stops the build. Only use the page after a successful command.

**Evidence status** — The calendar and development calibration baseline contain observed counts. Notebook 09 sensitivity checks stopped early and are excluded from the primary comparison. Subsequent examples illustrate the design. The final comparison and 2023 evaluation are pending. January 2023 was previously seen.

**Independent execution** — Follow [the kernel example](#start-from-an-empty-checkout) for a fresh calibration. See [reproduction coverage](docs/REPRODUCTION.md) before rerunning the market pipeline. A complete end-to-end replay from this checkout alone is pending.

| Start here | Purpose |
|---|---|
| [Linux server · notebook 09](handoff/CLOUD09.md) | Private SSH batches, independent replay, verified monthly returns and resume |
| [Resume on another computer](handoff/README.md) | WSL2 setup, public notebook 10 check and private 09 continuity |
| [00 • Study protocol](notebooks/00_protocol.ipynb) | Question, course evidence, controls and preparation check |
| [Master checklist](PROJECT_CHECKLIST.md) and [acceptance register](docs/ACCEPTANCE.md) | 123 individual tasks, evidence and gate states |
| [Reproduction guide](docs/REPRODUCTION.md) | Installation, commands, paths, phase order and failures |
| [Cleaning protocol](docs/CLEANING.md) · [02 • Quote example](notebooks/02_quotes.ipynb) | Pair expansion, filters, duplicate policy and attrition |
| [Financial protocol](docs/PROTOCOL.md) · [Bias register](docs/BIASES.md) | Model assumptions, sensitivity and interpretation |
| [Numerical controls](docs/NUMERICS.md) · [Extensions](docs/EXTENSIONS.md) · [PINN appendix](notebooks/ANN01_pinn.ipynb) | Three main engines, independent checks and further experiments |
| [Research decisions](docs/DECISIONS.md) · [Course](docs/COURSE.md) · [Brief](docs/BRIEF.md) | Outstanding author decisions, official rules, local lecture pages and evidence owners |
| [Report](report/PLAN.md) · [Exhibits register](report/exhibits.csv) | SIAM order, tool declaration and scientific appendix |

## Study design in one example

A call and put with the same strike and expiry must enter the fit together or both stay out. If changing a score call changes the fitted carry, the calibration has already seen its target. Notebook 02 demonstrates quote attrition in DuckDB. Notebook 03 changes an invented score price while verifying that the fit-only forward is unchanged. The proposed market pipeline must still pass the full population test.

Read [the worked protocol](docs/WORKED_PROTOCOL.md), [evidence boundaries](docs/REPLAY_RULES.md), [data acquisition](docs/SOURCES.md), [measurement conventions](docs/MEASUREMENT.md), [coverage links](docs/CONTROLS.md) and [the technical review](docs/AUDIT.md) for the remaining design details.

## Start from an empty checkout

Use **Python 3.12**. To reconstruct the [09 baseline](executed/09_calibration.ipynb) table from the recorded aggregates, run the following from the repository root. The script needs only Python's standard library, typically under one second locally. It checks the public source and execution hashes, reconciles the calibration counts and writes validation09.csv, cost09.csv and validation09.md under runs/offline09/. It cannot reconstruct individual market observations or verify the open C04 fits.

    python3 -I scripts/review09.py

To run the [independent calibration example](review/09_calibration.ipynb) from a new kernel, install requirements.txt and a C++17 compiler (clang++ or set CXX). Use the interpreter of the environment created below. The example runs the actual scalar and guarded engines with three starting vectors each on 50 invented fit and 25 separate score quotes. Allow approximately one minute including kernel startup, excluding installation. No account or remote server is required for these two checks. The numerical fixture cannot validate a market claim.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    SPX_PYTHON="$PWD/.venv/bin/python" ./python.sh scripts/run_review.py 09_calibration

For a full licensed rerun, start with the [input and execution guide](docs/REPRODUCTION.md). A preparation receipt, an archived aggregate and a fresh scientific recomputation answer different questions. See the [notebook review](docs/NOTEBOOK_REVIEW.md) before running the full sequence.

## Preparation replay

Use Python 3.12.6 and a compatible local virtual environment. For the preparation cells alone, see the lightweight installation in the reproduction guide. For a full local preflight, install the packages in requirements.txt and supply the authorised files named in config/scope.json.

    ./python.sh -m spxv2.plan_check
    ./python.sh tests/test_quotes.py
    ./python.sh scripts/replay.py 06_heston
    ./python.sh scripts/replay.py all

A fresh kernel starts for each stage. Source notebooks stay clean. Local receipts and executed copies go to runs/preparation/. The metadata-only command ./check.sh additionally requires the nine private local files and matching installed packages. It checks file presence, not content. No preparation command accepts a scientific run request.

## Resources and scope

**Measured stage 09 baseline.** Each engine used 9,402 optimisation starts. Reconstructing the aggregate timing table with the public review script yields about 373.09 CPU hours for the guarded engine and 207.94 for the scalar engine. These totals include unsuccessful starts. They exclude the sensitivity ledger, transfers, verification and unrelated sessions. The engines did different amounts of work. These totals alone cannot support a speedup claim. The calibration fleet uses six 16-vCPU servers, six 4-vCPU servers and seven low-priority Mac workers. The fast example runs locally with one numerical thread.


Initial machine: Apple M1, 8 cores, 16 GiB memory, roughly 15 GiB free disk at inventory. Allow minutes for the preparation replay, excluding environment installation. The independent review uses no GPU or vendor data. The full inventory, quote and calibration notebooks require authorised inputs. Full empirical runtime, workspace quotas, storage and software portability require a pilot before sign-off. The base calibration budget can reach 3,138,300 surface evaluations before sensitivity analysis. At the largest proposed inner count, one nested replication contains 122,880,000 conditional paths per position. Publish actual runtime, machine and reproduction exceptions before submission. Neither cap nor skip work silently.

The paper and notebooks are in English. Private paths, raw feeds, credentials, questionnaires, correspondence and preliminary trial outputs are outside the public evidence set. The [course requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf) take precedence over lecture examples. OpenAI Codex assisted with the English design, review, preparation code and tests. See the [tool register](report/PLAN.md).

## Recommended launch decision

Review the [recommended comparisons and capacity checklist](docs/READINESS.md) in 00_protocol. Run ./python.sh scripts/capacity.py on the intended workspace. The author reports oral approval. The documented launch gate and the test gate remain separate.

## Executed checkpoints

Open [00 • Protocol with recorded outputs](executed/00_protocol.ipynb) or the [clean source](notebooks/00_protocol.ipynb). Use ./prepare.sh 00_protocol for a fresh private replay or ./python.sh scripts/share_run.py 00_protocol to rebuild the public copy after configuring the interpreter. The latter creates files locally. It cannot push or send a submission. The code comments explain what each check verifies. Only stage-specific earned statuses count as evidence. Preparation is separate from science.

[01 • Calendar reconciliation, executed](executed/01_calendar.ipynb) · [clean notebook](notebooks/01_calendar.ipynb). Public outputs cover date metadata and examples. Restricted daily ledgers stay in runs. The next stage is 02_quotes on development only after approval.


[Run register](executed/index.json) · [Run guide](docs/REPRODUCTION.md)

Under executed/, the real date reconciliation is in 01_calendar. The remaining preparation runs contain worked checks, protocol decisions and operating controls. These are not completed scientific analyses. The metadata inventory contains no quote members. Use the clean notebooks in notebooks/ to revise a stage. Rebuild executed versions rather than editing their outputs by hand.

### Calibration through 2022

[Notebook 09 with results](executed/09_calibration.ipynb) · [clean notebook](notebooks/09_calibration.ipynb) · [interpretation and reproduction](docs/CALIBRATION09.md)

The baseline covers all 3,272 scheduled sessions. On the 727 validation sessions where both engines priced the held-out sides, their mean error difference was below one millionth of an index point. The guarded engine covered 16 additional sessions. The robustness grid remains in progress. The 2023 holdout remains closed.

### Replay status

The English preparation checkpoint now covers 31 executed notebooks and 193 code cells, including quote-ledger and curve checks. Run ./python.sh scripts/verify_evidence.py for offline integrity checks. The inventory totals are based on provider date metadata and a separate local calendar. The execution record does not assert any pricing accuracy or hedging performance. See [the calibration ledger protocol](executed/09_calibration.ipynb) and [the cleaning demonstration](executed/02_quotes.ipynb) for further checks.


### Quote-screening checkpoint

[02 • Quotes with full worked controls](executed/02_quotes.ipynb) · [clean source](notebooks/02_quotes.ipynb) · [independent reviews](docs/REVIEWS.md). This English run illustrates a tiny constructed side ledger. No vendor attrition or pricing outcome is inferred. Run ./python.sh tests/test_ledger.py and ./python.sh scripts/share_run.py 02_quotes. The next dependency is 04_settlement before 03_forward.

Notebook 02 includes an [additional Claude Desktop review](docs/REVIEWS.md). Run the two regression demonstrations in section 02.7a to inspect the seven-digit decimal trap, market checks and independent two-year discount-factor verification.


### Replaying the restricted quote screen

Start with the licensed source packs, the private development environment and the 01 inventory. The archive adapter uses macOS sandbox-exec and bsdtar. Execute ./python.sh scripts/share_run.py 02_quotes for a clean-kernel run. For a forced reconstruction use ./python.sh scripts/quote_census.py and then replay 02. An ordinary verified replay reuses the authorised monthly cache. Preserve the release and evaluation switches. Keep all per-session outputs private. The public notebook reports aggregated input preparation. No Heston fit, price comparison or hedge score is certified by these counts.


### Stage 03 restricted replay

Run 01, 02 and 04 before 03. Keep the licensed sources in the private workspace. Run ./python.sh scripts/share_run.py 03_forward for a checked replay. To regenerate the pair roles and forward partitions set REBUILD_03 to True inside 03. Rebuild only after checking the lineage. For 05 retain the entire score reader, including every incompatible price and missing-forward failure. Session statistics refer to labelled development and validation inputs. Parameters, prediction errors and hedge losses are still pending.


### Stage 05 • Numerical Black–Scholes and SPX inversion

[Executed analysis](executed/05_iv.ipynb) · [Development smile figure](docs/figures/05_iv.png) · [Source notebook](notebooks/05_iv.ipynb)

The restricted adapter uses OptionsDX inputs, a prior-observation historical discount curve and fit-only put–call parity. From 16,503,010 screened sides it reconstructs 15,484,559 implied volatilities with an independent repricing bound of 1e−7 SPX points. The result describes data quality and numerical coverage. Testing the relative performance of the three pricing engines is a later step.

Run 00, 01, 02, 04 and 03 in the licensed workspace. Local execution of 05 requires Python and the pinned scientific stack, Clang++ with a C++17 toolchain and the monthly 02 and 03 receipts. Use ./python.sh scripts/share_run.py 05_iv for a verified replay. The optional REBUILD_05 switch recomputes the entire accessible adapter. The development chart aggregates reconstructed volatilities by expiry and forward moneyness, with separate calls and puts. Bins with fewer than five solved quotes are withheld. Never upload individual observations.
