# Notebook review and execution routes

The [binding course requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf) §§4.7–4.12 and 4.21–4.25 govern the submission. The [shipping guide](https://unil-ada.github.io/materials/project/project-shipping-guidelines.pdf) recommends checking a new clone, following the README without improvisation, then comparing reconstructed exhibits. A preparation receipt cannot establish that an article result is reproducible.

## Public route

Start in the repository root with the environment described in README. Run `./python.sh scripts/verify_evidence.py` to check 31 source/output pairs against the index. This verifies order, code equality, recorded outputs and hashes. It executes no scientific calculation. For a targeted check run `python3 -I scripts/review09.py` and `./python.sh scripts/run_review.py 09_calibration`. The former extracts the public session counts, session MAE and RMSE and spread bounds. The latter also computes an invented panel in a fresh kernel. Both retain the canonical calibrated notebook as the original full experiment.

## Checkout audit

Run `./python.sh scripts/clean_audit.py` from a committed checkout using the installed environment. It clones the current branch into an empty directory, isolates the home directory, disables user-site imports and omits private archives and previous runs. It attempts the first ten stages separately in the specified order and records every failure in runs/review/clean-clone.json. This diagnostic returns a non-zero exit when a notebook fails. No step installs missing data, hides failures or opens the reserved market partition.

For the public route only, run `./python.sh scripts/clean_audit.py --public`. On a second empty local clone, the index check took 1.55 seconds, the baseline extraction 0.13 seconds and the independent 09 notebook 8.21 seconds including kernel startup. The script detected a missing scratch directory during development. The public runner now creates it before compilation.

An initial inspection on the development Mac yielded the following outcomes. Durations are observations on a loaded machine and include kernel startup. The test reused the installed environment. Installation in a fresh Nuvolos workspace is still pending.

| Stage | Empty clone, licensed inputs absent | Action for a scientific replay |
|---|---|---|
| 00 | Missing private inventory | Prepare the authorised inventory of nine inputs and verify the recorded digest. |
| 01 | Provider date index unavailable | Supply the approved date inventory, including the calendar-only boundary control. |
| 02 | Missing local input | Verify source access, then reconstruct the 156 development partitions. |
| 04 | Missing reference inputs | Check the licensed settlement reference and the 02 partitions. |
| 03 | Missing forward inputs | Require 02 and 04 receipts and rate inputs. |
| 05 | Missing volatility ledger | Check 03, then rebuild the 05 ledger with the documented compiler. |
| 06 | Fresh kernel passed, about 95 s | Synthetic numerical controls only. |
| 07 | Fresh kernel passed, about 27 s | PDE controls only. |
| 08 | Fresh kernel passed, about 46 s | Monte Carlo controls only. |
| 09 | Missing calibration ledger | Use verified local results or follow the full refitting instructions. |

The first audit recorded exception types, not a complete causal diagnosis. The inputs column lists the contractual requirements to investigate. A clean checkout still needs the applicable data rights and upstream artefacts to regenerate the full study. Do not represent a demonstration as a completed market replay.

## Release checks

Run each relevant stage independently in a fresh kernel. Keep reusable functions under src. Preserve warnings, exclusions, error counts and denominators. Cross-reference every paper exhibit to its generation command, version, inputs, hardware and elapsed time. Record licensed acquisition instructions and terms before release. The repository must exclude caches, unrelated material, personal credentials and restricted quotes.
