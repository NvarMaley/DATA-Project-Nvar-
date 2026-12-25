# Use a borrowed PC during baseline 09

Each (session, engine) starts from the fixed three vectors and consumes its own fit inputs. No previous fitted parameters enter the solver. Keep all starts together. The existing Mac workers advance from 2010. The additional runner works backwards from a specified pretest month on another machine. The previous-session transfer and paired reports come later, in calendar order.

Only the student operates the PC. Check the licence for use of processed market data on a second device and the course's workspace rules first. Use your own account, an encrypted local drive and an encrypted removable volume. A PC administrator can access local files. This helper creates private plaintext inside your chosen volume. Never share an archive key, expose inputs to a collaborator, enable cloud sync or use Git for data. If access is restricted to the original workspace, keep 09 there. The public smoke check needs no licensed files.

## 1 · Prepare one month on the Mac

Keep the four existing workers active. From the repository root with the same project interpreter, get the code revision, then prepare December 2022 only. The examples assume an encrypted volume called SPX on the Mac, mounted as E: under Windows. Adjust the paths to your actual drive.

```bash
git rev-parse HEAD
./python.sh handoff/split09.py prepare 202212 202212 /Volumes/SPX/job-dec --authorised-local-use
```

Use a new directory outside the checkout. The two month arguments are inclusive, earliest first. This copies the approved fit and score tables for the selected months, their evidence, the pretest daily calendar and the completion manifest. It rejects previously processed dates. Prepare more months only after checking the pilot. Never assign overlapping dates to two PC workspaces.

## 2 · Run under WSL2 Ubuntu on the PC

Follow the [PC setup](README.md) in a dedicated, clean clone at the same Git commit, under your Linux home directory. Keep the original line endings. Use the matching code on both computers until the results have been imported. A dedicated checkout is important because the PC needs an isolated ledger. Avoid the standard historical launcher and the 09 notebook on this clone.

```bash
cd ~/spx-study
source .venv-pc/bin/activate
mkdir -p runs/heston
time ./python.sh handoff/split09.py run /mnt/e/job-dec --workers 2 --pilot
```

The pilot attempts both methods for the latest scheduled session only. Check for two result lines and note the elapsed time. If one engine exits early, keep the failure and inspect it. Continue the month using the same folder. Work is saved in the Linux checkout on every completed engine-day. Each restart skips existing PC receipts.

```bash
./python.sh handoff/split09.py run /mnt/e/job-dec --workers 4
./python.sh handoff/split09.py return 202212 /mnt/e/back-dec
```

Keep the computer awake and plugged in. Results are published per job. Printed lines follow the assigned order, so a slow task may delay the display. If interrupted, repeat the run command. An incomplete month cannot be returned. Start with four CPU processes and measure before changing concurrency. The GPU is unused. Retain the PC copy until import passes.

## 3 · Reconcile on the Mac

Use only trusted return files. Verify the operator, physical medium and source. Checksums detect changes in transit and do not authenticate a third party.

```bash
./python.sh handoff/split09.py merge /Volumes/SPX/back-dec
./python.sh handoff/checkpoint.py status
```

The import checks the version, entire month, source evidence, score counts, restart budgets, parameter identity and file hashes. It rejects conflicting results and requires at least two intervening months of outstanding work on each Mac partition. Verified files appear atomically one at a time. If interrupted, repeat the merge. Existing identical files are skipped. The normal Mac workers skip imported dates when they next build that month's queue. Keep the original Mac running. If a local partition approaches an assigned month, stop allocating further work on the PC and check for conflicts before merging.

The worker metadata identifies PC timings. Keep hardware-specific costs separate and rerun paired benchmark cases on one machine before making a performance claim. Cross-platform floating-point and solver differences remain possible. This job covers the two baseline engines, not sensitivity studies, lagged transfer or the held-out year. Keep the 2023 gate closed.
