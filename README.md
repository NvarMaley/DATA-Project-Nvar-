# SPX option hedging and tail losses

**How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?**

We compare classical Heston, optimised numerical Heston and a supervised MLP. The central question is whether pricing and delta errors matter for a hedged portfolio. The primary comparison measures the change in Expected Shortfall of hedging losses at 95%. The 99% estimate checks sensitivity. Ten-day portfolio risk at 97.5% is a separate outcome.

## Start here

Use the **submission** branch. Start with [25 · Reproduce the SPX study](notebooks/25_reproduction.ipynb) for environment checks and full rebuild commands. The [study scope](SCOPE.md) defines the primary comparison and the [checklist](PROJECT_CHECKLIST.md) distinguishes verified results from outstanding work. The archived [evaluation protocol](config/evaluation.json) governs held-out inference. The original candidate settings in config/acceptance.json remain unchanged so previously recorded computational checks can be verified.

| Question | Evidence |
|---|---|
| Which dates and quotes enter the comparison? | [Protocol](notebooks/00_protocol.ipynb), [calendar](notebooks/01_calendar.ipynb), [cleaning](notebooks/02_quotes.ipynb), [settlement](notebooks/04_settlement.ipynb), [forwards](notebooks/03_forward.ipynb), [implied volatility](notebooks/05_iv.ipynb) |
| Are the numerical benchmarks credible? | [Numerical integration](notebooks/06_heston.ipynb), [finite differences](notebooks/07_pde.ipynb), [Monte Carlo](notebooks/08_mc.ipynb), [daily calibration](notebooks/09_calibration.ipynb) |
| How was the network chosen? | [Synthetic data](notebooks/10_synthetic.ipynb), [network selection](notebooks/11_mlp.ipynb), [validation and timing](notebooks/14_validation.ipynb) |
| Does it meet both accuracy targets? | [Freeze and exposure audit](notebooks/14_freeze.ipynb), [held-out accuracy](notebooks/14_synthetic.ipynb) |
| Does substitution change economic outcomes? | [Validation market fit](notebooks/15_market.ipynb), [hedging](notebooks/16_hedging.ipynb), [repricing risk](notebooks/17_nested.ipynb) |
| Where are errors concentrated? | [Financial restrictions](notebooks/14_validation.ipynb), [lagged market regimes](notebooks/20b_regimes.ipynb), [grouped SHAP](notebooks/21_shapley.ipynb) |
| How were results checked? | [Bias and uncertainty audit](notebooks/22_audit.ipynb), [figures and estimates](notebooks/23_exhibits.ipynb) |

The selected network missed the joint accuracy target on 19,200 held-out synthetic sides. Mean absolute price error was 1.293 points at spot 2,500, above the 1-point threshold. Delta MAE was 0.00604, below 0.01. Its inference advantage depends on workload. These results do not establish equivalence, faster calibration or lower realised risk.

## Reproduction

Use Python 3.12. Create a virtual environment, install requirements.txt and select its kernel in Jupyter. Start each notebook from the repository root or its notebooks folder. The default route reads stored development evidence. Use REBUILD in notebook 10 for fresh pricing with a C++17 compiler. The recorded run took about 35 seconds on six Mac processes. Runtime varies by hardware. The G1 record was committed before held-out scoring. Prior January 2023 exposure is disclosed. Do not use held-out results for tuning.

## Evidence and writing

Run `./python.sh scripts/check_delivery.py` to check notebook links and saved development batches. The [article plan](report/PLAN.md) follows the course order. The main analysis uses a single baseline calibration specification. A planned sensitivity study was stopped for runtime reasons. Its partial observations are excluded from the comparisons.

## SPX market results

[2023 evaluation](notebooks/15_evaluation.ipynb) compares 803,895 matched call or put observations over 249 sessions. January had prior exposure. The 3 January session has no quotes. Each eligible day receives equal weight.

| MLP minus optimised Heston price MAE | Full year, points (95% interval) | February–December, points (95% interval) |
|---|---:|---:|
| Shared parameters | +0.992 [0.909, 1.098] | +1.017 [0.924, 1.129] |
| Separate fits | +0.484 [0.394, 0.597] | +0.519 [0.421, 0.633] |

Both numerical methods had a full-year MAE of 1.710 points. The network's error was 2.702 points at shared parameters and 2.194 after fitting its five inputs. The reported intervals use paired five-session blocks. A usable fit can reach the optimisation budget. The selected MLP fit did so on 27 days and each numerical method on one day. The notebook checks the 221 dates with joint convergence separately. Midpoint agreement and simulated hedge losses answer different questions.

## Conditional hedge result

In the [post-freeze simulation](notebooks/17_confirmation.ipynb), replacing optimised Heston with the MLP reduced daily net hedging loss ES95 by USD 240.60 per short call (paired 95% interval for MLP minus optimised Heston −255.82 to −224.78). Mean loss changed by −0.64 USD. The first eligible calibration was 1 February 2023. We used 29,603 matched paths out of 30,000. Optimised Heston rejected deltas on 397 paths near maturity. The full-sample MLP minus classical Heston difference was −240.88 USD. The MLP violated delta bounds on 20,255 paths at least once. These conditional simulations cannot establish a trading advantage or lower risk across all dates. A lower static loss estimate can reflect underpricing. At the highest strike (105% of initial spot), 8,147 of 30,000 MLP marks were negative.

## Local execution

Open SPX.code-workspace in VS Code to work from the project root. For the fast path run the command below after creating the environment. The notebooks also contain their recorded outputs.

Choose Python 3.12 in Jupyter or run from the root on macOS or Linux.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    ./scripts/reproduce.sh

Before executing any notebook the replay checks every file listed in the [evidence manifest](config/evidence_sha256.json) and all local notebook links. Use an untouched checkout for this check. Rebuilt evidence may differ at the byte level, particularly compressed arrays and timings. The replay writes separate notebooks to runs/replayed. The replay reads 213 saved development batches and 19 checkpoints. [Market validation](notebooks/15_market.ipynb) compares common parameters and separate refits on 756 scheduled sessions. Use a C++17 compiler for the numerical tests. Set `export CXX=g++` if clang++ is unavailable. From a shell with the virtual environment activated, run `./python.sh -m unittest discover -s tests`.

## Full development training

For a fresh fit from archived labels use Python 3.12 on Linux x86-64. Check the development inputs with `./python.sh scripts/retrain.py --check-inputs` in the base environment. Install requirements-training.txt, activate the environment and run `TF_ENABLE_ONEDNN_OPTS=0 KERAS_BACKEND=tensorflow ./python.sh scripts/retrain.py --workers 2`. The model search first compares ten networks. The nine checks depend on the best direct and residual networks. Keep outputs under runs/refit11. Pass --resume only for a stopped run in the same environment. The saved inference route uses NumPy and SciPy. Hardware and math library versions can change low-order digits.

## Hedge development check

With the virtual environment active, run `./python.sh scripts/hedge16.py --count 32`. This small development check fixes the first jointly converged development session, 4 January 2010, and uses its guarded parameters for all methods. The simulated short call has spot and strike 2,500 and 30 calendar days to expiry. Rates of 3% and continuous dividend carry of 1.5% are fixed scenario assumptions. The simulation retains negative Euler variance states for diagnostics and uses their nonnegative part for pricing. At zero variance the residual model uses the deterministic Black–Scholes limit, including midpoint delta at the forward strike. Monitor these states separately because the network was trained on positive initial variances. The pilot checks cash accounting only.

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

The default replay is **00, 01, 02, 04, 03, 05, 06, 07, 08, 09, 10, 11, 14 validation, 14 freeze, 14 synthetic, 15 validation, 15 evaluation, 16, 17 development, 17 confirmation, 20b, 21, 22, 23, 25**. Notebook 04 precedes 03 because the limited settlement match informs contract identifiers. Numbering preserves study identifiers. Only the linked [checklist](PROJECT_CHECKLIST.md) defines the submission.

For a raw-data reproduction start from a fresh working directory. Rebuild quotes in 02, run the settlement check in 04, then run `./python.sh scripts/forward03.py --rebuild`. The panel check must pass before continuing. Run the IV reconstruction in 05. The packaged panels used by 09 are compared with the regenerated panels before the optional recalibration. The historical and held-out routes use separate output directories. Do not overwrite a published result with a new numerical run.
