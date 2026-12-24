# Extension procedures

<!-- stage:12,13 -->
### Define the two different function evaluations

For a price emulator, y is V/S or delta at one known state. For parameter search y is the weighted RMSE of an entire surface evaluation. Neither task permits observing the score surface while choosing parameters. For an ARD kernel use d² = sum((xᵢ−x′ᵢ)/ℓᵢ)². The Matérn 5/2 covariance equals amplitude² times (1+√5d+5d²/3)exp(−√5d). Estimate the observation mean and positive scales on training only. Record training groups, actual matrix dimension and whether the kernel shares any cross-output terms. Exact factorisation has cubic runtime and quadratic storage. With two sides and sixteen pairs, a full 1,024-surface covariance on every observation would require 8 GiB just for a single double matrix. Propose one stratified contract per group for the exact comparison, publish the reduced training size and show the full MLP separately. Confirm the comparison design at G07.

Report matched small models at the same number of labelled contracts. For search, compare true loss after the same budget under scalar, optimised and MLP calibration, and separately compare numerical search guidance using the independent reference. A GP trained on objective values is not a fourth replacement for the baseline gradient engine.

<!-- stage:17 -->
### Active learning in a loss tail

Fit a GP to state-level repricing residuals relative to a prespecified inexpensive anchor. Acquire the next conditional valuation by posterior standard deviation times predicted exceedance probability. Retrain at fixed batch counts. Evaluate the frozen predictor across an independent representative scenario pool, not just the states selected by the acquisition rule. A separate two-phase estimator may correct a mean via known inclusion weights. For ES, use a weighted CDF and an independently repriced validation set. Compare tail misclassification, exact calls, acquisition time and error across the complete budget curve. Record any scenario selected more than once.

<!-- stage:18a,18b -->
### Decisions in the simulator

Proposed inputs at time t: log moneyness, remaining time, lagged return, rolling volatility updated through the observed state, previous hedge, cash-to-spot ratio and cost. Do not supply future realised variance, the final label or a future dividend. Hold the position until the next scheduled decision. Proposed position bounds [−1,1] in shares per short option for the base call. For the multi-leg book scale by absolute contract count. Log turnover before and after any position cap. Try the same number of transitions for each policy; propose 10,000, 30,000 and 100,000 training paths and three training seeds, validation on 10,000 distinct paths. Never reuse the reserved 30,000 paths for learning or evaluation-based model selection.

For a tail objective optimise z + mean(max(L−z,0))/(1−α) with α=.95 and a training-only threshold. Provide a mean square terminal-loss ablation. For policy gradient use a bounded transformed Gaussian action and the corresponding change-of-variables correction. Estimate the gradient as the trajectory sum of log-policy gradients multiplied by an action-independent-baseline-adjusted return. Use unit discounting when the terminal loss already includes financing. Set reward to the negative terminal objective once only.

<!-- stage:19 -->
### Independent SPY exercise labels

Proposed finite-difference grids of 100/200/400 nodes and 100/200/400 time levels must include dividend event times. At an ex-dividend jump map S to max(S−D,0) using interpolation and recheck early exercise on the correct side of the event. Define the indifference threshold as max(one tick, absolute continuation change between the two finest grids). Do not train a classifier on the solver's own decision margin. Estimate feature scalers, probability calibration and cost thresholds on past data only. Compare the observed date, dividend vintage, multiplier and raw share basis across provider files. Do not impute future realised cash flows as known.

<!-- stage:20a -->
### Gradients and the ten-stock experiment

Let L be a Cholesky factor of the correlation matrix. For each independent Gaussian vector z compute Xᵢ=Sᵢ exp((r−σᵢ²/2)T + σᵢ√T (Lz)ᵢ). For basket payoff exp(−rT) max(w·X−K,0), the j-th derivative in shock coordinates is exp(−rT) times the ITM indicator times sumᵢ wᵢ Xᵢ σᵢ√T Lᵢⱼ. Disclose the treatment of an exact kink. Proposed training/validation/test sizes are 20,000/5,000/10,000 independent groups. Select the smallest rank whose validation MAE is within one standard error of the best rank. Match the approximation family across original and projected features and compare the discounted expectation to the original simulation. Report the cost of training gradients.

<!-- stage:20b -->
### Interpreting mixtures

Use log VIX available strictly before the option date and the log of the standard deviation of the preceding 21 daily log returns times √252. Require 21 observed returns and independent timestamps. Constrain covariance with diagonal ridge 1e−6 and compare full and diagonal on development. BIC = −2 log likelihood + k log n with k the number of free parameters. Report entropy, convergence and label alignment after refitting. The reference mixture is frozen. Compare a development-only median split, crisis years defined by calendar ex ante and the one-component model. Component weights are retrospective diagnostics unless their publication timing is verified.

<!-- stage:ANN01 -->
### PINN appendix contract

Use a smooth activation such as tanh for second derivatives. For an affine standardisation x*=(x−m)/s divide first derivatives by s and second derivatives by s². Scale mixed derivatives by both respective scales. Convert the price back to its original units before checking terminal and boundary terms. Propose four hidden layers of 128 units. Compare three seeds at the same budget with direct supervision and a data-only ablation. Start with separate 4,096 interior, 1,024 boundary and 1,024 terminal points per proposed pilot batch, profile memory, and justify any revision before the freeze. The PDE residual is assessed on unseen points, with independent terminal, boundary and finite-difference errors. Retain the scientific appendix even if no sensitivity improves.
