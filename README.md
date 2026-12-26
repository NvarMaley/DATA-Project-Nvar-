# SPX option hedging and tail losses

**How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?**

We compare classical Heston, optimised numerical Heston and a supervised MLP. The central question is whether pricing and delta errors matter for a hedged portfolio. The primary comparison measures the change in Expected Shortfall of hedging losses at 95%. The 99% estimate checks sensitivity. Ten-day portfolio risk at 97.5% is a separate outcome.

## Start here

Use the submission branch for the current study. This is a working submission. The [scope](SCOPE.md) separates the primary question from the exploratory analyses. See the [checklist](PROJECT_CHECKLIST.md) for the evidence currently available. Only completed analyses support scientific claims.

Start with the [protocol](notebooks/00_protocol.ipynb) and the [session inventory](notebooks/01_calendar.ipynb).

1. Open [09 · Calibration](notebooks/09_calibration.ipynb) to reconcile saved baseline fits and matched validation errors. The daily ledgers support offline review. The default route verifies 8,056 receipts in approximately 40 seconds and uses about 225 MiB of cache. For complete recalibration from prepared inputs, use `./python.sh scripts/export09.py --rebuild` with a C++17 compiler. Archived starts used approximately 581 CPU hours in total.
2. Open [10 · Development labels](notebooks/10_synthetic.ipynb) to inspect the saved training and validation outputs.
3. Open [11 · Model comparison](notebooks/11_mlp.ipynb) to review the selection procedure. The 19 saved fits can be replayed without TensorFlow.

The three explanatory analyses cover [financial restrictions](notebooks/14_validation.ipynb), [lagged market regimes](notebooks/20b_regimes.ipynb) and [grouped SHAP](notebooks/21_shapley.ipynb). They use validation evidence. They do not select the network.

## Reproduction

Use Python 3.12. Create a virtual environment, install requirements.txt and select its kernel in Jupyter. Start each notebook from the repository root or its notebooks folder. The default route reads stored development evidence. Use REBUILD in notebook 10 for fresh pricing with a C++17 compiler. The recorded run took about 35 seconds on six Mac processes. Runtime varies by hardware. Keep evaluation data sealed until the experimental design is frozen.

## Evidence and writing

Run `./python.sh scripts/check_delivery.py` to check notebook links and saved development batches. The [article plan](report/PLAN.md) follows the course order. The main analysis uses a single baseline calibration specification. A planned sensitivity study was stopped for runtime reasons. Its partial observations are excluded from the comparisons.

## Local execution

Open SPX.code-workspace in VS Code to work from the project root. For the fast path run the command below after creating the environment. The notebooks also contain their recorded outputs.

Choose Python 3.12 in Jupyter or run from the root on macOS or Linux.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    ./scripts/reproduce.sh

The replay writes separate notebooks to runs/replayed. The replay reads 213 saved development batches and 19 checkpoints. [Market validation](notebooks/15_market.ipynb) compares common parameters and separate refits on 756 scheduled sessions. Use a C++17 compiler for the numerical tests. From a shell with the virtual environment activated, run `./python.sh -m unittest discover -s tests`.

## Full development training

For a fresh fit use Python 3.12 on Linux x86-64 with a C++17 compiler. Install requirements-training.txt, activate the environment and run `TF_ENABLE_ONEDNN_OPTS=0 KERAS_BACKEND=tensorflow ./python.sh scripts/retrain.py --workers 2`. The model search first compares ten networks. The nine checks depend on the best direct and residual networks. Keep outputs under runs/refit11. Pass --resume only for a stopped run in the same environment. The saved inference route uses NumPy and SciPy. Hardware and math library versions can change low-order digits.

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

The default replay is **00, 01, 02, 04, 03, 05, 06, 07, 08, 09, 10, 11, 14, 15, 16, 17, 20b, 21**. Notebook 04 precedes 03 because the limited settlement match informs contract identifiers. Numbering preserves study identifiers. Only the linked [checklist](PROJECT_CHECKLIST.md) defines the submission.

For a raw-data reproduction start from a fresh working directory. Rebuild quotes in 02, run the settlement check in 04, then run `./python.sh scripts/forward03.py --rebuild`. The panel check must pass before continuing. Run the IV reconstruction in 05. The packaged panels used by 09 are compared with the regenerated panels before the optional recalibration. The historical and held-out routes use separate output directories. Do not overwrite a published result with a new numerical run.
