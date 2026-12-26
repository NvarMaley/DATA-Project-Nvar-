# SPX option hedging and tail losses

**How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?**

We compare classical Heston, optimised numerical Heston and a supervised MLP. The central question is whether pricing and delta errors matter for a hedged portfolio. The primary comparison measures the change in Expected Shortfall of hedging losses at 95%. The 99% estimate checks sensitivity. Ten-day portfolio risk at 97.5% is a separate outcome.

## Start here

This is a working submission. See the [checklist](PROJECT_CHECKLIST.md) for the evidence currently available. Only completed analyses support scientific claims.

1. Open [10 · Development labels](notebooks/10_synthetic.ipynb) to inspect the saved training and validation outputs.
2. Open [11 · Model comparison](notebooks/11_mlp.ipynb) to review the selection procedure. Development experiments are in progress.

## Reproduction

Use Python 3.12. Create a virtual environment, install requirements.txt and select its kernel in Jupyter. Start each notebook from the repository root or its notebooks folder. The default route reads stored development evidence. Use REBUILD in notebook 10 for fresh pricing with a C++17 compiler. The recorded run took about 35 seconds on six Mac processes. Runtime varies by hardware. Keep evaluation data sealed until the experimental design is frozen.

## Evidence and writing

Run `./python.sh scripts/check_delivery.py` to check notebook links and saved development batches. The [article plan](report/PLAN.md) follows the course order. The main analysis uses a single baseline calibration specification. A planned sensitivity study was stopped for runtime reasons. Its partial observations are excluded from the comparisons.
