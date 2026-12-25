# Continue after notebook 09 on a Windows PC

[Split pretest calibration across two authorised machines](SPLIT09.md) · Independent monthly results with a checked return route.


The Mac runs the historical calibration. The second computer can work on synthetic data without receiving market files. Keep one owner of the calibration ledger. The 2023 market sample stays closed. Check course collaboration and data rights before giving anyone access. OpenAI Codex assisted with these migration utilities.

## On the second PC · no project data required

1. Install WSL2 with Ubuntu 24.04. From an administrator PowerShell run `wsl --install -d Ubuntu-24.04` if needed. Restart if prompted, then open Ubuntu. Install the **WSL** and **Jupyter** extensions in VS Code.
2. Run the following in Ubuntu. Copy the HTTPS clone URL from the GitHub **Code** button when prompted. For a private repository use your own authorised GitHub account. Keep credentials out of the URL.

```bash
sudo apt update
sudo apt install -y git python3.12 python3.12-venv clang build-essential gnupg
cd ~
read -rp "GitHub HTTPS URL: " repo
git -c core.autocrlf=false clone "$repo" spx-study
cd spx-study
git config core.autocrlf false
bash handoff/setup.sh
```

3. Look for **PC preparation passed**. This checks the published notebook inventory, compiles the C++ callback, compares two engines on a public call and put, verifies price and delta parity and replays only notebook 10 in a fresh kernel. All inputs are synthetic or tracked. The Mac can continue at the same time. The check uses CPU. Windows, CUDA and the RTX board are separate environments that require their own measurements.
4. Open the repository using `code .` in Ubuntu. In [10_synthetic.ipynb](../notebooks/10_synthetic.ipynb) choose the kernel **SPX project (Python 3.12)** from .venv-pc. Use the clean source under notebooks/ for editing. The executed/ directory contains recorded runs for inspection. The initial install targets 10 and the numerical engines. The full ML stack in requirements.txt will be needed for later stages. Never copy a macOS virtual environment or compiled library to Linux.

**Where to resume.** Read the [09 evidence](../executed/09_calibration.ipynb), the [review history](../docs/REVIEWS.md) and [S01–S04](../PROJECT_CHECKLIST.md#10_synthetic--independent-parameter-groups). The current 10 replay verifies design counts and split logic. Full synthetic generation, label checks and model training remain work to implement. Record the new scientific results in English, with code, seeds, exclusions, provenance and outputs. Preserve the test and stress seal. Avoid replaying all notebooks on a fresh clone: stages 00–09 use local evidence and 09 may initiate a first-session demonstration when no receipt exists.

For a later update on a clean checkout, run:

```bash
cd ~/spx-study
git pull --ff-only
bash handoff/check.sh
git switch -c work/synthetic-10
```

Use a separate branch for new work. Commit only reviewed code and approved public evidence. Reuse `bash handoff/check.sh` to check the environment. Outputs under runs/ are private. The check exercises the current 10 preparation notebook; reassess its compute cost when the full generator replaces it.

## Owner on the Mac · current baseline

From the project root, use the same interpreter as the running jobs. Read the status without launching a single fit:

```bash
./python.sh handoff/checkpoint.py status
```

The ledger expects two engines × 3,272 pretest sessions, with 6,268 eligible engine-days. Missing and insufficient sessions must also have records. A budget exit counts as processed and remains flagged. The checker reconciles the two reader inputs for 156 months, proof hashes, dates, roles, denominators, restarts and the physical-call ledger. A complete baseline still leaves C04 sensitivities and C05 validation to review. Review the [live checklist](../PROJECT_CHECKLIST.md) before declaring 09 finished.

For an **owner-only migration** use a clean committed checkout. Run `./python.sh handoff/checkpoint.py watch` once to wait for the complete baseline, or use `./python.sh handoff/checkpoint.py export` after completion. The watcher polls every two minutes. If it stops or the Mac restarts, rerun the watch command. Only one watcher can hold the lock. If the status is incomplete, inspect the worker logs on the original Mac. Never launch a second historical sweep on a different computer with overlapping dates.

The encrypted local copy goes to `~/.spx-owner-handoff/<commit>/baseline.tar.gpg`. Its SHA-256 is beside it. Store the separate key `~/.spx-owner-handoff/<commit>.key` securely and separately. A lost key makes the backup unusable. The watcher does not transmit files, grant access, push results or change a licence. The archive contains sensitive derived prices and parameters. Follow the [data restrictions](../docs/CLEANING.md). Keep it in an environment authorised for the original data holder. A GitHub invitation alone grants no data rights. Keep all raw feeds, keys and derived market artefacts out of Git, chat and public drives.

### What is preserved

* The matching Git commit contains source, English notebooks, published outputs, tests, settings and documentation. Use GitHub for these. A clean checkout must keep Linux line endings for file hashes.
* The private archive contains the daily table, completion proof, verified 2010–2022 fit and score tables with role assignments, forwards, populations and monthly evidence, local CSV/JSON/PDF controls from 06–09, both baseline engines' compressed session records, all starts and calls, identification fields, predictions and existing pilot controls. The import rebuilds the expected baseline layout. Reports can be regenerated from the records.
* Vendor archives, 2023, passwords, private logs, caches, local environments, other working directories and unimplemented or later sensitivity outputs remain outside this baseline copy. The public 00–08 outputs stay accessible on GitHub. Rebuilding earlier market stages from scratch requires original licensed inputs. The project does not redistribute them. Keep the original Mac and its backups until a separate migration has been validated.

### Restore in the owner's authorised environment only

Keep the original source available. On a **fresh** clone use the exact commit printed by export, run setup, and supply the archive, the separate key and the expected 64-character SHA-256 from a trusted channel. Use the matching project environment on both machines.

```bash
git checkout --detach <commit>
bash handoff/setup.sh
source .venv-pc/bin/activate
./python.sh handoff/checkpoint.py restore --archive ~/baseline.tar.gpg --key ~/owner.key --sha256 <digest>
./python.sh handoff/checkpoint.py status
```

Replace both angle-bracket placeholders first. Restore rejects an existing imported stage directory and a different Git revision. It checks the encrypted file, authenticated decryption, each member, then the full calendar ledger. Reconciliation failures roll back both imported directories. A complete restore should show 6,544 records. Avoid rerunning historical jobs. Verify a fixed reference in both environments before combining any machine-specific timings. For a transport rehearsal using tiny generated files, run `./python.sh handoff/test_checkpoint.py`. This requires GnuPG and uses no market inputs.

## Encrypted in-progress snapshot · notebook 09

The optional snapshot is intended for the same authorised data holder. It is a fixed point in time, never a live sync. Use a private Linux home on an authorised machine. Keep the separate high-entropy key outside Git and the borrowed computer owner's account. A public encrypted download can be retained indefinitely by anyone. Follow the provider and course rules, including any restrictions on a second machine. The original vendor archives, reserved 2023 market data, identities, private correspondence and keys are excluded. When an encrypted snapshot is available, use the commit and branch supplied by the owner.

From Ubuntu after the initial install on a fresh clone, with Git and GnuPG installed:

```bash
cd ~/spx-study
source .venv-pc/bin/activate
git clone --depth 1 --single-branch --branch pc09-20261225 "$(git remote get-url origin)" ~/spx-box
git checkout --detach "$(python -c 'import json,pathlib;print(json.loads((pathlib.Path.home()/"spx-box/snapshot.json").read_text())["revision"])')"
./python.sh handoff/pc09.py ~/spx-box
```

Compare the displayed archive digest with the one on the Mac and type the expected digest. Enter the separate owner key at the hidden prompt. A successful import checks the available records and leaves outstanding dates open. It starts no workers. Keep the local directory off Git and use [the month guide](SPLIT09.md) to allocate only dates still untouched on the Mac. On this restored PC create the job from the restored tables instead of copying Mac inputs again:

```bash
./python.sh handoff/split09.py prepare 202212 202212 ~/job-dec --authorised-local-use
./python.sh handoff/split09.py run ~/job-dec --workers 2 --pilot
```

Do not run the full historical launcher. Keep the same Git revision on both computers for the return. The snapshot cannot replace final validation or the complete end-of-project archive.
