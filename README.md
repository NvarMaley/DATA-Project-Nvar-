# SPX options · Neural pricing, hedging and portfolio risk

[Read the paper (PDF)](report/paper.pdf) · [Download the recorded presentation (MP4, 16 min 32 s, 826 MB)](https://github.com/NvarMaley/DATA-Project-Nvar-/releases/download/ada-2026-video/SPX-Nvar-Maley.mp4) · [Recreate its tables and figures](report/PLAN.md) · [Study guide](notebooks/00_study.ipynb) · [Research protocol](notebooks/00_protocol.ipynb)

## Guiding question

For European SPX options, how does approximating Heston prices with machine learning affect computation time and estimated portfolio risk, and how do pricing errors and hedging losses vary across volatility regimes?

The [CPU benchmark](notebooks/14_validation.ipynb) compares batch sizes and shared inputs. The [day-ten portfolio experiment](notebooks/17_confirmation.ipynb) fixes a single scenario law. The exploratory regime comparisons concern [pricing errors on observed quotes](notebooks/20b_regimes.ipynb) and [hedging losses on simulated paths](notebooks/17b_regimes.ipynb).

## Primary experiment

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

The [fixed evaluation protocol](config/evaluation.json) compares the supervised multilayer perceptron (MLP) with guarded numerical Heston. The null hypothesis is zero change in the 95% Expected Shortfall of daily hedging losses on one short call. A negative difference favours the MLP. Classical Heston is the scalar numerical reference. The 99% estimate checks sensitivity. Repricing a portfolio after ten days at 97.5% measures a separate risk.

For 1,024 mixed contracts, the guarded calculation used 60.31 times the CPU time of the MLP for prices and deltas. At the same parameters the network was less accurate against 2023 SPX midpoints. On 29,603 matched paths its delta reduced simulated ES95 by USD 240.60 per contract. In the exploratory study across 30 additional calibrations, the sign varied at high volatility. The covariance hedge had lower ES95 than the MLP on every selected date. A smaller day-ten risk estimate can reflect an undervalued liability. The studies below distinguish valuation, calibration and trading decisions. They cannot support a single ranking of all methods.

## Start here

**To reproduce the results, run the [quick start](#quick-start-in-a-jupyterlab-terminal) on an untouched checkout before saving any notebook.** Jupyter autosave can change the files that the integrity check verifies. For reading, the notebooks on GitHub already contain the tables and plots.

For a short review, follow [00](notebooks/00_study.ipynb) → [14](notebooks/14_synthetic.ipynb) → [15](notebooks/15_evaluation.ipynb) → [17](notebooks/17_confirmation.ipynb) → [17b](notebooks/17b_regimes.ipynb) → [18c](notebooks/18c_transfer.ipynb) → [22](notebooks/22_audit.ipynb) → [23](notebooks/23_exhibits.ipynb). Start with the accuracy target, then distinguish held-out contract prices from simulated trading losses. Chapter 17b asks how much the hedge result depends on the chosen calibration. The other studies investigate possible explanations or changes to the decision itself.

The original proposal concerned SPY. The main experiment uses European SPX options to separate pricing errors from the early-exercise decision. Chapter 19 retains SPY as a separate application. Active search in chapter 13 targets calibration. Portfolio attribution in chapter 21 covers calibration, premium, hedge and day-ten valuation of the remaining 20-day liability. These analyses have distinct targets and cannot be combined into a single model ranking.

Read 04 before 03 because settlement ambiguity affects the interpretation of the forward panels. In the historical GP plan, the reference to `docs/EXTENSIONS.md` describes an earlier planning document. The operative design and budgets are in the [GP study plan](extensions/plans/12.md).

Open [00 · Study guide and key results](notebooks/00_study.ipynb). Use Python 3.12 and run `./scripts/reproduce.sh` after installing the base requirements. For grading, check out the full 40-character commit identified in the submission email. Start with [25 · Reproduce the SPX study](notebooks/25_reproduction.ipynb) for environment checks and full rebuild commands. The [study scope](SCOPE.md) defines the primary comparison and the [checklist](PROJECT_CHECKLIST.md) distinguishes verified results from outstanding work. The archived [evaluation protocol](config/evaluation.json) governs held-out inference. The original candidate settings in config/acceptance.json remain unchanged so previously recorded computational checks can be verified.

| Question | Evidence |
|---|---|
| Which dates and quotes enter the comparison? | [Protocol](notebooks/00_protocol.ipynb), [calendar](notebooks/01_calendar.ipynb), [cleaning](notebooks/02_quotes.ipynb), [settlement](notebooks/04_settlement.ipynb), [forwards](notebooks/03_forward.ipynb), [implied volatility](notebooks/05_iv.ipynb) |
| Are the numerical benchmarks credible? | [Numerical integration](notebooks/06_heston.ipynb), [finite differences](notebooks/07_pde.ipynb), [Monte Carlo](notebooks/08_mc.ipynb), [daily calibration](notebooks/09_calibration.ipynb) |
| How was the network chosen? | [Synthetic data](notebooks/10_synthetic.ipynb), [network selection](notebooks/11_mlp.ipynb), [validation and timing](notebooks/14_validation.ipynb) |
| Does it meet both accuracy targets? | [Freeze and exposure audit](notebooks/14_freeze.ipynb), [held-out accuracy](notebooks/14_synthetic.ipynb) |
| Does substitution change economic outcomes? | [Validation market fit](notebooks/15_market.ipynb), [hedging](notebooks/16_hedging.ipynb), [repricing risk](notebooks/17_nested.ipynb) |
| What held up after the freeze? | [2023 market evaluation](notebooks/15_evaluation.ipynb), [conditional hedge and static risk](notebooks/17_confirmation.ipynb) |
| Where are errors concentrated? | [Financial restrictions](notebooks/14_validation.ipynb), [lagged market regimes](notebooks/20b_regimes.ipynb), [grouped SHAP](notebooks/21_shapley.ipynb) |
| How were results checked? | [Bias and uncertainty audit](notebooks/22_audit.ipynb), [figures and estimates](notebooks/23_exhibits.ipynb) |

The selected network missed the joint accuracy target on 19,200 held-out synthetic sides. Mean absolute price error was 1.293 points at spot 2,500, above the 1-point threshold. Delta MAE was 0.00604, below 0.01. Its inference advantage depends on workload. These results do not establish equivalence, faster calibration or lower realised risk.

The synthetic test bootstrap resamples all 16 strike and maturity cells of a parameter group together, preserving paired calls and puts. The 600 test groups come from one partition of a shared Latin hypercube design. The intervals describe sensitivity to group composition for this fitted model. They do not capture variability from regenerating the entire design or retraining the network.

The [original scope](SCOPE.md) is a dated part of the [G1 record](evidence/G1/release.json). Its exclusions describe the initial test. The [evaluation protocol](config/evaluation.json) fixes that comparison. The present study includes exploratory analyses with different outcomes and samples. Follow the [checklist](PROJECT_CHECKLIST.md) for current coverage. The dated plans are preserved with their original annotations so the calculations remain verifiable. [Chapter 00](notebooks/00_protocol.ipynb) records which outcomes were visible and how the analyses are separated. The reading order starts with results for review. A fresh reconstruction follows the chronological training, validation and evaluation instructions in chapter 25.

**How to read the study plans.** X03 is a template for the analyses that explicitly invoke it. Each study plan identifies which parts apply. For example, the mixture analysis invokes the gap rule. The chapter 17 controls and chapters 18a–b report pointwise intervals. Chapter 18c also reports pointwise intervals, but adjusts the 144 fixed-date ES95 tests together using Holm’s method. Match observations and disclose exclusions. For market data, compare equal-session and quote-weighted estimates, report annual results and lag-one dependence, and resample paired observations in 2,000 moving-block replicates within each year. Use five-session blocks with ten and twenty as sensitivity checks. Do not bridge gaps in the session calendar. Report short segments and withhold inference when support is insufficient. The plan calls for 95% intervals and raw and Holm-adjusted tests within each endpoint family. For simulations, preserve groups within seeds, rerank each loss tail and check extrapolation. A non-significant difference cannot establish equivalence.

## From prices to risk

For the daily hedge of one short ATM call with a one-basis-point fee, the estimated 95% Expected Shortfall difference between the MLP and optimised Heston was −240.60 USD per contract. The paired 95% interval was −255.82 to −224.78 USD over 29,603 matched paths. For the same 30,000 simulated paths, even the most favourable completion of the missing numerical losses leaves MLP ES95 at least USD 240.88 lower. This empirical bound holds the observed losses fixed. The mean difference depends on exclusions. The experiment conditions on 1 February 2023 parameters and does not establish a reduction in realised losses. The compatible market sample gives an MLP price MAE gap of +0.992 points over 2023 and +1.017 from February through December.

| Study question | Notebook and interpretation |
|---|---|
| How much does a second approximation help? | [12 · Gaussian process regression](notebooks/12_gp.ipynb) evaluates interpolation, Greeks and uncertainty under a smaller training budget. |
| Which search fits Heston best? | [13 · Active calibration](notebooks/13_search.ipynb) compares four strategies on 2020–2022 validation dates. At 100 attempts, exploratory expected improvement beat uniform search but trailed local least squares on classical fit RMSE and distinct-contract MAE. |
| Does the hedge benchmark matter? | [17 · Time steps and covariance](notebooks/17_controls.ipynb) compares three simulation grids and a hedge that responds to variance shocks. |
| Does the ranking persist across calibrations? | [17b · Hedge stability](notebooks/17b_regimes.ipynb) compares 30 fitted laws on 900,000 simulated paths. The price-delta comparison varies by date and benchmark. |
| Can the hedge itself be learned? | [18a · LSTM](notebooks/18a_lstm.ipynb) and [18b · Reinforcement learning](notebooks/18b_policy.ipynb) change the decision rule on common paths. The selected widths differ across training objectives. Only one of three RL tail-policy seeds improves on the guarded hedge. |
| Do learned hedges transfer across fitted laws? | [18c · Joint comparison](notebooks/18c_transfer.ipynb) evaluates nine rules under the 30 laws of chapter 17b. Ten fits per learned policy separate training variability from path variability. The exploratory ES95 comparisons use Holm correction across the four panels. |
| What changes with early exercise? | [19 · American options](notebooks/19_spy.ipynb) measures theoretical exercise regret on SPY. Every evaluation record lies outside the training range in spot. |
| Does projection help in high dimensions? | [20a · Basket](notebooks/20a_basket.ipynb) compares full regression with projected inputs. |
| Do results vary by regime? | [20b · Mixture](notebooks/20b_mixture.ipynb) complements the lagged VIX analysis with volatility states estimated from past observations. |
| Which modules move portfolio risk? | [21 · Portfolio attribution](notebooks/21_modules.ipynb) shows that with model-specific premiums and daily hedging, the ordering of absolute hedge and premium contributions reverses between the call and ladder. |
| How sensitive is calibration? | [Appendix C04](notebooks/C04_sensitivity.ipynb) evaluates 63,184 outcomes over 156 months. Fitting a single maturity band increases errors when pricing across maturities. |
| Does the Heston equation improve prediction? | [Appendix ANN01 · One law](notebooks/ANN01_pinn.ipynb) and [Appendix ANN02 · Thirty laws](notebooks/ANN02_regimes.ipynb) compare neural networks trained with and without a penalty for violating the pricing equation. |

## Exploratory appendices on physics-informed neural networks

The appendices ask whether a network that better satisfies the Heston equation also predicts prices and deltas more accurately. ANN01 fixes one synthetic parameter vector. ANN02 uses the 30 historical coefficient sets from chapter 17b and new synthetic states. Within each experiment, the reference network already includes payoff and spatial boundary penalties. The paired comparison adds the equation penalty at weight one. Both arms have the same number of training updates. Computing derivatives adds work to each update.

Across the 30 laws, the mean interior equation residual RMS fell from 0.5183 to 0.0140. Mean absolute call price error at strike 100 rose from 1.3696 to 1.6462 and delta error rose from 0.12091 to 0.15219. Both errors rose on every date after averaging over three seeds. Shared states and seeds limit inference. These exploratory results concern this loss function and training budget. The pricing MLP and the 2023 evaluation remain fixed. The appendices do not simulate trading losses or enter the hedge ranking.

## Reproduction and resources

See [Data sources and extraction](SOURCES.md) before attempting a raw rebuild. The packaged inputs suffice to run the notebooks in review mode. A fresh SPY reconstruction requires additional downloads. Chapter 15 reads the registered chapter 09 calibration ledger. Recomputing 09 separately does not automatically replace that ledger. Keep each numerical replication separate from the recorded analysis.

### Quick start in a JupyterLab terminal

In the course workspace, use a writable folder under `/files` outside the weekly materials. Start the Python 3.12 application. Use the following commands for the current version. To inspect a specific graded revision, use the full commit identifier in place of `main` in the fetch command.

```sh
git init spx-study
cd spx-study
git remote add origin https://github.com/NvarMaley/DATA-Project-Nvar-.git
git fetch --depth 1 origin main
git checkout --detach FETCH_HEAD
git rev-parse HEAD
python3 -c 'import sys; assert sys.version_info[:2] == (3, 12)'
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
export SPX_PYTHON="$PWD/.venv/bin/python"
./scripts/reproduce.sh
```

The quick checkout includes the reported files. Without the two historical commits, [14A](notebooks/14_freeze.ipynb) checks the snapshot hashes and skips its Git ancestry check. To include that check in the shallow checkout above, run `git fetch --unshallow origin main` and restart the notebook. This may require additional disk space. The optional count of extracted 2023 inputs starts at zero in a fresh checkout. Section C2 of [25](notebooks/25_reproduction.ipynb) reconstructs the 14 files from the included data.

For interactive work, run `python -m ipykernel install --user --name spx-study --display-name "SPX study"` in the activated environment. After the terminal replay, make an interactive copy with `test ! -e interactive && cp -R notebooks interactive` from the project root. This keeps relative links working. Select **SPX study**, open a notebook under `interactive/` and use **Restart Kernel and Run All Cells**. Leave the reconstruction switches off. The scripted review writes copies under `runs/replayed/`. To check the installation, run `python -m pip check`. The scripted review selects its own kernel and does not require interactive registration.

### Workload and dependencies

The default replay checks the packaged evidence and recomputes the analyses in fresh kernels. It uses the saved market fits, synthetic labels, final fitted models and simulated losses. No cloud account, GPU, original provider ZIP or training framework is required. Start in the repository root or its notebooks directory. Keep held-out outcomes out of model selection. The [freeze record](evidence/G1/release.json) predates the reported test scoring. Earlier January 2023 exposure is disclosed separately.

| Task | Recorded workload or planning estimate | Resources and evidence |
|---|---|---|
| Review all 40 notebooks | Allow several minutes after installation. Each chapter runs in a fresh kernel. | Python 3.12 and [base requirements](requirements.txt). Allow about 6 GiB free for a checkout, Git history, environment and replay files. The tracked files occupy about 2.2 GiB. |
| Rebuild quotes, settlement, forwards and implied volatilities | 156 monthly partitions. Allow several additional GiB for extracted files and intermediate tables. | Local CPU, bsdtar and C++17. The observed quote and forward directories occupied about 1.2 GiB and 838 MiB respectively. |
| Recalibrate both numerical engines for 2010–2022 | 581.03 CPU hours across fits, equivalent to about 24 days of serial CPU time. | Mac and Linux CPU workers. Sum the cpu column in [the calibration ledger](evidence/calibration/fits.csv) and divide by 3,600. |
| Rebuild parameter searches | 891,600 charged attempts and 80,244 separate audit evaluations. Search arms alone consumed 321.83 CPU hours. | Python 3.12 and C++17. The [search ledger](extensions/evidence/13/cost.csv) separates search and audit time. The saved replay skips optimisation. |
| Generate development labels and retrain | Labels took about 35 seconds on six Mac processes. Training is a separate 19-trial search in two phases. | C++17 for new labels. Use Linux x86-64 and [training requirements](requirements-training.txt) for new fits. No comparable end-to-end training time was retained. |
| Rebuild 2023 | 88.70 CPU hours across numerical starts. The MLP fitting and scoring pass used about 0.66 CPU hours. | Linux CPU workers. Sum the cpu fields of the starts in the [monthly archives](evidence/market23/archives.json). For the network use mlp_cpu in [the session receipts](evidence/market23/receipts.csv). Transfers and packaging are separate. |
| Hedge and nested risk | The development base hedge ran in under two minutes distributed. Each confirmation experiment uses 120 blocks of 250 scenarios. | Twelve Linux CPU instances for the distributed base hedge, with collection on the Mac. For an estimate on another host, time a first batch of blocks, then scale by the remaining batches at the same concurrency. The base hedge timing excludes nested valuation. |
| Simulation and exposure checks | 120 blocks of 250 paths. The sequential run with per-block checks and backup took about half an hour on macOS. | C++17 for new valuations. The saved replay uses the compact [ledger](extensions/evidence/17/controls.npz). |
| Hedge stability across calibrations | 3,600 blocks of 250 paths, 16.40 summed worker hours before aggregation. | Linux x86-64 CPUs with C++17. The [block register](extensions/evidence/17b/result/blocks.csv) records elapsed seconds per job. Aggregation and paired resampling ran on macOS. |
| Portfolio attribution | 120 blocks of 250 paths, 0.55 summed worker hours before aggregation. Recomputing the parent search is a separate workload. | Linux x86-64 CPUs with C++17. The [block register](extensions/evidence/21/result/blocks.csv) records elapsed seconds per job. The 2,000 resamples ran on macOS. |
| Gaussian processes | About 80 seconds summed over the 28 reported fits, excluding input preparation and review. | Linux CPU, [fit diagnostics](extensions/evidence/12/diagnostics.csv). Six fits did not converge. |
| Learned hedges | About 555 summed job seconds across 30 training and validation jobs. Transfer and evaluation are separate. | Linux CPU, [PyTorch environment](extensions/requirements-18.txt) for training only. |
| SPY exercise | About 8.8 summed job hours for 204 monthly panels, excluding classifier fitting. | Linux CPU with C++17, [classifier environment](extensions/requirements-19.txt) and external sources for a fresh fit. |
| Basket and volatility states | Run the saved comparisons in the notebook review. Time the optional numerical reconstruction separately on the target CPU. | CPU with NumPy and SciPy. The two studies do not require a GPU. |
| Joint transfer | The 35 extra fits used 676 summed job seconds. Transferring 50 models to 30 laws used 3,003 summed worker seconds before bootstrap. | Linux CPU workers, one thread per job. The [comparison](notebooks/18c_transfer.ipynb) uses 10,000 paired replicates per date. |
| C04 appendix | 3,278.13 summed CPU hours for alternative fitting and scoring. The primary rows of the [summary table](extensions/evidence/C04/summary.csv) count each job once. | CPU on macOS and Linux, C++17. The review recomputes paired estimates and block intervals from the monthly tables. |
| Physics-informed pricing | ANN01 used 15 fits and 74.7 CPU minutes. ANN02 used 450 fits and 28.54 CPU hours. These totals exclude label generation and evaluation. | Linux CPU with PyTorch 2.7.1 for training. The [training environment](extensions/requirements-18.txt) and a C++17 compiler are only needed for a numerical rebuild. |

CPU hours sum work over processes. Parallel elapsed time depends on worker count, contention and collection. These timings describe particular runs.

**Nuvolos review.** The course instance uses JupyterLab 4.5.0 with Python 3.12.12. Run `./scripts/reproduce.sh` from the project root after installing the base requirements. The review starts a fresh kernel for each of the 40 notebooks. It checks stored inputs and recomputes the reported tables, including the C04 bootstrap comparisons and both exploratory neural pricing appendices. The PINN notebooks use NumPy for review. ANN01 reconstructs network outputs and derivatives. ANN02 recalculates errors from archived predictions. Section 8 of [ANN02](notebooks/ANN02_regimes.ipynb) also gives the per-law commands to recompute all predictions and derivative diagnostics without training. Full recalibration and training are separate operations.

The [reproduction guide](notebooks/25_reproduction.ipynb) separates replay, selective rebuilds and fresh training. Keep an untouched checkout for verification because some development merges replace their output tables.

Full reconstruction uses a POSIX shell, a filesystem supporting symbolic and hard links, bsdtar with 7z support (libarchive-tools on Linux), and a C++17 compiler. If clang++ is unavailable, set `export CXX=g++` before starting the shell recipes or launching Jupyter. Poppler's pdftoppm is optional for regenerating PNG previews with the final figure script. Recorded figures and the default replay need no external renderer.

## Evidence, attribution and writing

Run `./python.sh scripts/check_delivery.py` to check the manifest, notebook links and saved evidence. The [article](report/paper.pdf) follows the course order. Section 9 of [notebook 23](notebooks/23_exhibits.ipynb) rebuilds the three tables and two figures from the saved numerical evidence. The [exhibit guide](report/PLAN.md) lists the input files and the commands to verify the main exhibits and both supplementary analyses. The main analysis uses a single baseline calibration specification. C04 varies calibration choices separately. It cannot change the primary comparison.

The [19 fitted models](evidence/mlp/checksums.json) are scientific outputs. Each contains the final retained parameters for one trial, the feature transformation, configuration and training history. Notebook 11 uses them to compare validation performance and independently recover the selected trial. They contain no optimiser state for resuming training. The two PINN appendices also retain the selected coefficients and diagnostics for each of their 465 fits. Each fit enters the paired comparison or its controls. These archives allow verification of the predictions and derivatives without fitting new networks.

**Tool disclosure.** OpenAI Codex assisted with planning, implementation, execution, documentation and verification. This includes the archived Monte Carlo checks in `src/spxv2/mc_audit.py`, the launcher `python.sh`, the Python and C++ numerical code, notebook explanations, tests, shell launchers, data processing, synthetic design, cloud job coordination and result aggregation. Codex subagents reviewed dependencies, numerical results, statistical comparisons and reproduction instructions. They are instances of the same tool. Anthropic Claude reviewed selected methodological explanations and suggested the grid, covariance and missing-path checks in chapter 17. The author remains responsible for verifying and explaining the work. OpenAI ChatGPT and Codex also produced the initial English manuscript, LaTeX source and exhibit generator. The [article](report/paper.pdf) includes the declaration in Appendix A.

## SPX market results

[2023 evaluation](notebooks/15_evaluation.ipynb) compares 803,895 matched call or put observations over 249 sessions. January had prior exposure. The 3 January session has no quotes. Each eligible day receives equal weight.

| MLP minus optimised Heston price MAE | Full year, points (95% interval) | February–December, points (95% interval) |
|---|---:|---:|
| Shared parameters | +0.992 [0.909, 1.098] | +1.017 [0.924, 1.129] |
| Separate fits | +0.484 [0.394, 0.597] | +0.519 [0.421, 0.633] |

The 2023 score set contains 823,762 quoted sides. Of these, 823,540 have paired prices and 803,895 also satisfy the compatibility screen. The latter is conditional on the observed quote. This is a comparison on held-out contracts within a session, not a forecast from the preceding close. The shared-parameter daily gap has strong persistence (lag-one correlation 0.856). Increasing the primary block length from five to twenty sessions gives [0.869, 1.190] points for the full year. At forty sessions the exploratory block interval is [0.894, 1.224] and the corresponding Bartlett HAC interval is [0.813, 1.170]. The sign persists, but only about six nominal blocks remain. These intervals do not capture uncertainty over future market regimes.

Both numerical methods had a full-year MAE of 1.710 points. The network's error was 2.702 points at shared parameters and 2.194 after fitting its five inputs. The table uses paired five-session blocks. A usable fit can reach the optimisation budget. The selected MLP fit did so on 27 days and each numerical method on one day. The notebook checks the 221 dates with joint convergence separately. Midpoint agreement and simulated hedge losses answer different questions.

## Conditional hedge result

The [post-freeze simulation](notebooks/17_confirmation.ipynb) uses the first eligible calibration, 1 February 2023. On 29,603 matched paths, the daily net hedging loss ES95 difference was **−USD 240.60** per short call for MLP minus optimised Heston (paired 95% interval −255.82 to −224.78). Optimised Heston rejected deltas near maturity on 397 paths. Their optimised losses are unavailable. The following supplementary check uses classical Heston as a common benchmark on both samples. Guarded Heston falls back to the scalar reference in 567,412 of 900,000 decision states. Agreement there cannot independently validate the two implementations. These are state counts, not distinct solver invocations. Both numerical deltas hold variance fixed. They do not directly minimise tail loss in a discrete hedge with trading costs and residual variance risk.

| Daily net loss difference per short call | Paths | Mean in USD (paired 95% interval) | ES95 difference in USD |
|---|---:|---:|---:|
| MLP minus classical Heston, matched | 29,603 | −0.64 [−4.61, +3.58] | −240.60 |
| MLP minus classical Heston, all paths | 30,000 | +2.33 [−1.68, +6.50] | −240.88 |

Both intervals for the mean include zero. The 397 excluded paths contribute an average MLP minus classical difference of +USD 223.60. The mean changes sign, so a reduction in average loss is unsupported. Each interval uses 2,000 paired resamples within hedge streams. Uncertainty is conditional on the fitted model, scenario and available paths.

A simple change in exposure also moves the tail. Reducing every classical delta by 0.01 lowers net ES95 by USD 134.73 on all 30,000 paths. Increasing it by 0.01 raises ES95 by USD 156.35. These exploratory controls use the same transaction costs. The neural position varies with time and spot. The experiment cannot isolate why the MLP lowers ES95.

**The ranking depends on the hedge.** In the [exploratory controls](notebooks/17_controls.ipynb), changing the grid from 30 to 120 steps while keeping daily trades moves the MLP minus classical ES95 gap by +1.47 USD [−4.03, +6.94] on 29,997 common paths. The absolute ES95 levels rise on the finer grid. In a separate 30-step comparison on 29,998 paths, the MLP reduces ES95 by 240.88 USD relative to the classical price delta. Against a Heston hedge that also accounts for spot–variance covariance, the MLP increases ES95 by **678.75 USD** [635.83, 719.48]. These are marginal paired bootstrap intervals. The projection targets instantaneous variance, so this experiment cannot establish a generally optimal hedge.

The single-date hedge required extrapolation beyond at least one training range for 233,146 of 900,000 decisions (25.9%). The MLP violated delta bounds on 20,255 paths at least once. At the highest strike (105% of initial spot), 8,147 of 30,000 day-ten MLP marks were negative. A lower static loss estimate can reflect underpricing. These risk-neutral simulations cannot establish a trading advantage or lower realised risk across dates.

[Hedge stability across calibrations](notebooks/17b_regimes.ipynb) qualifies the single-date result. With equal date weights, MLP minus optimised Heston net ES95 averages −413.78 USD for prior VIX below 20, −209.44 for 20 to below 30 and +57.53 for 30 or more. The high group's mean changes sign without 2011. The covariance hedge has lower simulated ES95 than the MLP on all 30 four-policy comparisons. The bootstrap intervals condition on ten selected dates per group. These exploratory simulations do not represent historical trades.

[Joint hedge comparison](notebooks/18c_transfer.ipynb) uses 893,727 common paths out of 900,000. Across 30 equally weighted laws the MLP reduces ES95 by USD 188.56 on average versus optimised Heston. Both numerical implementations agree to far below one cent. The covariance hedge has the lowest mean ES95 (USD 4,787.11). Among the trained rules the feedforward ES hedge has the lowest mean, but its difference from LSTM ES is inconclusive. The reward-trained ES hedge changes sign against optimised Heston between the original three and additional seven seeds. These are exploratory comparisons with fixed calibration inputs.

## Local execution

Run these commands from the repository root on macOS or Linux. To work interactively, select the new environment's Python kernel in Jupyter. Each notebook also contains its recorded outputs.

    python3.12 -m venv .venv
    . .venv/bin/activate
    python -m pip install -r requirements.txt
    export SPX_PYTHON="$PWD/.venv/bin/python"
    ./scripts/reproduce.sh

Before executing any notebook the replay checks every file listed in the [evidence manifest](config/evidence_sha256.json) and all local notebook links. Use an untouched checkout for this check. Rebuilt evidence may differ at the byte level, particularly compressed arrays and timings. The replay writes separate notebooks to runs/replayed. The replay reads 213 development batches and 19 fitted models. [Market validation](notebooks/15_market.ipynb) compares common parameters and separate refits on 756 scheduled sessions. Use a C++17 compiler for the numerical tests. Set `export CXX=g++` if clang++ is unavailable. From a shell with the virtual environment activated, run `./python.sh -m unittest discover -s tests`.

### Test environments

Run the core tests with the command above. For the additional review checks, use the base environment with a C++17 compiler.

```sh
for suite in c04 diagnostic17 select17b hedge17b merge17b evaluate18 transfer18c inference18c fd19 gp12 search13 trace_archive game21 rebuild_workspace
do
    ./python.sh -m unittest discover -s extensions/tests -p "test_${suite}.py" || exit 1
done
```

The optional training tests import packages outside the review environment. For `test_policies18.py` and `test_train18c.py` install `extensions/requirements-18.txt`. For `test_learn19.py` install `extensions/requirements-19.txt`. Use separate Python 3.12 environments, set `SPX_PYTHON` to the matching executable and run the relevant test with the same discovery command. OpenAI Codex also assisted with the policy test modules.

For the physics-informed appendices, use the same PyTorch environment as for the policy tests. Run both suites from the repository root.

~~~sh
./python.sh -B -m unittest discover -s extensions/tests -p 'test_pinn_*.py'
./python.sh -B -m unittest discover -s extensions/tests -p 'test_regime_*.py'
~~~

## Full development training

For a fresh fit from archived labels use Python 3.12 on Linux x86-64. Check the development inputs with `./python.sh scripts/retrain.py --check-inputs` in the base environment. Install requirements-training.txt in a separate environment, activate it, update SPX_PYTHON to its interpreter and run `TF_ENABLE_ONEDNN_OPTS=0 KERAS_BACKEND=tensorflow ./python.sh scripts/retrain.py --workers 2`. The model search first compares ten networks. The nine checks depend on the best direct and residual networks. Keep outputs under runs/refit11. Pass --resume only for a stopped run in the same environment. The saved inference route uses NumPy and SciPy. Hardware and math library versions can change low-order digits.

## Reproducing the joint hedge comparison

Run `./python.sh extensions/scripts/rebuild18c.py` in the review environment. This checks the saved weights and their provenance, recomputes the historical control scores and rebuilds all six tables from the [stored bootstrap draws](extensions/evidence/18c/result/complete.json). Read [the design](extensions/plans/18c.md) before interpreting the intervals.

To regenerate the path-level evidence, install [the policy requirements](extensions/requirements-18.txt) in a separate Linux CPU environment. Set `SPX_PYTHON` to that Python executable and run `./python.sh extensions/scripts/rebuild18c.py --full`. It uses the 17b ledgers and the 15 selected models from 18a–b as inputs. It fits the other 35 models and reconstructs 30 loss and fee ledgers, 300,000 date-level resamples and the aggregate results in `runs/rebuild18c`. Allow at least 2 GiB of additional disk space for these outputs. Rerun the same command to resume. The compact checkout stores the resamples and digests of the large loss ledgers. A new fit can differ numerically across processors. Compare the resulting tables and path counts, as elapsed times also change archive hashes.

## Optional hedge development check

With the virtual environment active, run `./python.sh scripts/hedge16.py --count 32`. This small development check fixes the first jointly converged development session, 4 January 2010, and uses its guarded parameters for all methods. The simulated short call has spot and strike 2,500 and 30 calendar days to expiry. Rates of 3% and continuous dividend carry of 1.5% are fixed scenario assumptions. The simulation retains negative Euler variance states for diagnostics and uses their nonnegative part for pricing. At zero variance the residual model uses the deterministic Black–Scholes limit, including midpoint delta at the forward strike. Monitor these states separately because the network was trained on positive initial variances. The pilot checks cash accounting only. Its output is printed to the terminal. The archived 30,000-path ledger below provides the evidence for the reported results.

## Development hedge results

[16 · Matched hedging](notebooks/16_hedging.ipynb) reads the saved USD losses and reconstructs the paired bootstrap. For full development reproduction, use an activated Python 3.12 environment with a C++17 compiler and run the following commands.

    ./python.sh scripts/paths16.py 0 120 --workers 4
    ./python.sh scripts/ledger16.py

The recorded calculation used 120 disjoint blocks of 250 paths on 12 Linux CPU instances. Six had 16 vCPUs each and six had four each. The Mac collected and checked all blocks against regenerated paths. The distributed calculation and collection took under two minutes. A four-worker run can take several minutes. The primary interval applies to simulated paths under the specified calibration. Three guarded evaluations failed and their path identifiers are shown. Raw test data are outside this development analysis.

## Rebuild the grid checks and nested development experiment

Run the following after the base hedge calculation. Rebalancing stays daily as the simulation grid changes. The nested experiment uses independent day-10 states for the short call and the ladder. The saved notebooks read the merged archives. The full rebuild uses 120 blocks per configuration and requires a C++17 compiler.

    ./python.sh scripts/paths16.py 0 120 --grid 60 --workers 4
    ./python.sh scripts/paths16.py 0 120 --grid 120 --workers 4
    ./python.sh scripts/grid16.py
    ./python.sh scripts/risk17.py 0 120 --workers 4
    ./python.sh scripts/merge17.py

## Order of execution

[Chapter 25](notebooks/25_reproduction.ipynb) reads the [replay script](scripts/replay_delivery.py) and prints the complete order, including the grid and covariance checks after the primary hedge comparison. Notebook 04 precedes 03 because the limited settlement match informs contract identifiers. Numbering preserves study identifiers. Only the linked [checklist](PROJECT_CHECKLIST.md) defines the submission.

For a raw-data reproduction start from a fresh working directory. Rebuild quotes in 02, run the settlement check in 04, then run `./python.sh scripts/forward03.py --rebuild`. The panel check must pass before continuing. Run the IV reconstruction in 05. The packaged panels used by 09 are compared with the regenerated panels before the optional recalibration. The historical and held-out routes use separate output directories. Do not overwrite a published result with a new numerical run.
