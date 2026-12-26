# Exploratory studies · SPX Heston

This branch extends submission commit 2694cdda41a97f5483b78ff17dde5779206b2848. Everything outside this directory stays frozen. The public submission remains independently runnable. Six studies have passed independent review and clean replay. Inclusion in the paper remains a separate decision. The 2023 outcomes are already known. No new result is a blind confirmation, and no new choice may change release G1 or use its evaluation data for tuning.

## Read the study

Start with [SPX pricing, hedging and tail losses](notebooks/00_study.ipynb). The guide connects the numerical benchmarks, MLP, competing methods, market regimes and hedge policies. It verifies all 59 files registered at G1 and reconstructs the 54 market summaries and 162 paired comparisons. The [sensitivity appendix](notebooks/C04_sensitivity.ipynb) remains separate while the inventory is incomplete. The approved submission remains available on its original branch.

## Separate exploratory appendix

[ANN01 · Heston equation constraints](notebooks/ANN01_pinn.ipynb) compares 15 synthetic fits on one fixed law. The equation residual fell while price and delta errors rose in all three matched initialisations at weight 1. The [protocol](plans/ANN01_pinn.md) and notebook include saved replay and full reconstruction instructions. This experiment has no role in model selection, SPX evaluation or hedging conclusions. Run it separately from the study replay below.

[ANN02 · Thirty Heston calibrations](notebooks/ANN02_regimes.ipynb) repeats the five-arm design with 450 fits across three prior VIX groups. The weight-one equation penalty increased date-average price and delta errors on all 30 dates, with exceptions for individual initialisations. The [study plan](plans/ANN02_regimes.md) fixes comparisons and sensitivity checks. The notebook verifies the source dates and saved comparisons and includes a sequential reconstruction command. Read both appendices as conditional synthetic evidence.

## Reproduce the reviewed studies

Use Python 3.12 with the [root dependencies](../requirements.txt). From a clean checkout of this branch run the following commands. They verify the published notebooks and execute each in a separate fresh kernel on one machine. No cloud accounts are needed.

```bash
python -m pip install -r requirements.txt
python extensions/scripts/replay.py
```

Use `--working-tree` on a source export without Git. Each notebook gives a second, compute-intensive route. For neural policy training use PyTorch 2.7.1 CPU and one BLAS thread per process. The numerical engines require a C++17 compiler. Full experiments write to new directories. The quick route requires neither a pricing cluster nor private training checkpoints. See the [acceptance record](REVIEW.md).

## Dependency graph and acceptance register

Read each plan in order. Every listed subtask starts pending unless marked otherwise. A prerequisite means verified output, never just existence. Plans preserve the archived study identifiers. All share the exit checks below.

| ID and plan | Verified upstream inputs required | Output to review | Status |
|---|---|---|---|
| [C04](plans/C04.md) | 02, 05, 06, 09 | paired sensitivity ledger, failures and intervals | appendix in progress, see executed inventory |
| [12](plans/12.md) | 06, 10, 11 | GP price, derivative and uncertainty panels | reviewed on macOS and Linux |
| [13](plans/13.md) | 09, 11, 12 | equal-cost search traces and scores | [2,268 verified records](notebooks/13_search.ipynb), local optimisation beats exploratory search |
| [R17](plans/17-diagnostics.md) | 14, 16, 17 | [coupled time steps and a covariance hedge](notebooks/17_controls.ipynb) | supplementary control, 120 verified blocks |
| [17b](plans/17b.md) | 09, 11, 17 controls, lagged VIX from 20b | paired hedge losses across 30 historical calibrations | [3,600 verified blocks](notebooks/17b_regimes.ipynb), ranking depends on calibration and benchmark |
| [18a](plans/18a.md) | 16, 17 | recurrent and memory-free losses | reviewed on macOS and Linux |
| [18b](plans/18b.md) | 16, 17 and shared 18a ledger | policy losses and diagnostics | reviewed on macOS and Linux |
| [19](plans/19.md) | 00 and independent SPY sources | theoretical decisions and regret | reviewed on macOS and Linux under the lagged dividend scenario only |
| [20a](plans/20a.md) | 08 | gradient spectrum and prediction errors | reviewed on macOS and Linux |
| [20b](plans/20b.md) | 02, 09, 16, 17 | mixture and conditional diagnostics | reviewed on macOS and Linux |
| [21](plans/21.md) | 11, 13, 17 | four-module risk game or documented identification failure | [120 verified blocks](notebooks/21_shapley.ipynb), relative importance varies by portfolio |

C04, 12, 18a, 19, 20a and 20b have independent starting points. Prioritise paired hedge risk and numerical robustness. Do not require C04 to train another method. Reuse the existing 19 development fits, calibration panels, 30,000 simulated paths with 29,603 complete three-way matches, original risk and market evaluations where compatible. Never substitute the existing feature attribution for a module switch or the old VIX split for a mixture. The archived notebooks are specifications, not executed evidence.

## Common gates

- [ ] X01 · For each plan verify SHA-256 inputs, source versions, data types, date coverage, counts before and after filtering, units and exclusion reasons. Check the G1 release hash 22014c4eb8f2056f676000f114d519e557d608820ce054f8e58ee15c6540a415. Preserve 2010–19 fitting, 2020–22 validation and 2023 evaluation for SPX. Keep simulation groups disjoint.
- [ ] X02 · Freeze budgets and random streams before evaluation. Use unique stage, configuration, date/group and seed keys, record dependencies, code/environment versions and timings. Verify complete atomic results on retrieval and backup before reuse. Retain numerical failures separately from infrastructure retries.
- [ ] X03 · Compare like-for-like masks and denominator loss. For market comparisons report session-equal and quote-weighted results, years, lag-one correlation and 2,000 paired moving-block replicates (5 sessions, 10/20 sensitivity), within year and uninterrupted runs proportional to eligible length. Tabulate short segments separately. Use 95% intervals and raw and Holm-adjusted tests within each endpoint family. For simulations preserve groups within seed, rerank tails and show extrapolation. Insufficient support means no inference. No equivalence claim based on a null test.
- [ ] X04 · Require two independent reviews, explicit failures, negative results and economic interpretation. Review relevance to the main question separately from code validity. A secondary experiment can remain outside the paper.
- [ ] X05 · Provide a standalone executed English notebook per study with theory, input audit, calls to shared Python, figures, tables, limitations, quick replay and full reconstruction. Test clean kernels on macOS and Linux, then Nuvolos when available. Record timings, hardware and dependencies. Exclude caches, credentials and operational files. Document any external acquisition steps.
- [ ] X06 · Verify the remote branch, restore its backup and recheck original submission before recommending integration.

Use the [ADA project requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf) and lectures 3, 4, 6–8 and 10–13. OpenAI Codex assisted with planning, implementation and checks. The author remains responsible for review, final disclosure, paper, video and submission.
