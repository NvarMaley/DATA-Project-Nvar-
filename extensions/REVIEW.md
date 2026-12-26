# Evidence review and use in the study

Five notebooks from the extension evidence snapshot `807db41` passed clean replay in independently created kernels. The checkout was restricted to committed dependencies. The Git object checks and execution covered all 32 code cells. The table gives wall seconds, including kernel overhead, for a single pass while the machines were shared. These are replay times. Training and numerical reconstruction are separate operations.

| Notebook | Cells | Apple silicon, Python 3.12.6 | Linux x86-64, Python 3.12.3 | Interpretation |
|---|---:|---:|---:|---|
| [12](notebooks/12_gp.ipynb) | 7 | 6.24 | 10.04 | Additional interpolation and uncertainty benchmark |
| [18a](notebooks/18a_lstm.ipynb) | 7 | 1.41 | 1.73 | Secondary evidence on learning the hedge directly |
| [18b](notebooks/18b_policy.ipynb) | 7 | 1.50 | 1.80 | Policy training stability and adverse control |
| [20a](notebooks/20a_basket.ipynb) | 5 | 1.18 | 1.47 | Separate synthetic example, low priority for the paper |
| [20b](notebooks/20b_regimes.ipynb) | 6 | 1.35 | 1.64 | Conditional market error diagnostic |

## Decisions after two independent checks

- [x] 12A–12E · Training and evaluation groups, analytical derivatives, posterior variance, receipts, coverage and failure flags checked. Of 28 optimiser runs, 22 converged. With 1,024 training pairs the constant-mean Matérn model gives price MAE 4.387 on each side. The full network gives 1.265 for calls and 1.337 for puts. Its data budget and validation selection differ. Use this as a scale comparison only.
- [x] H05–H08 · Check causal states, trading cash flows, score gradients, 30 training receipts, 90 validation checkpoints, all 1.2 million reinforcement learning reward records and 15 final policies. The three-way mask retains 29,603 of 30,000 paths. On the single February calibration, LSTM trained for ES lowers average ES95 by about USD 608 per contract versus guarded delta. The MSE ablation improves further. Reinforcement learning is less stable. The intervals condition on the trained models. Policy comparisons do not isolate a pricing-engine substitution.
- [x] E04–E05 · Check gradients, spectral bootstrap, validation rule, 111 fits, complete-rank invariance and two matched contrasts. Compression to six directions is attractive relative to random projection but loses accuracy versus the full regression. Negative predictions limit use in pricing.
- [x] E06–E07 · Check 3,522 lagged rows, covariance positivity, posterior reconstruction and paired masks. The full four-component mixture minimises development BIC. Sparse groups and changing support preclude a monotone volatility claim. Block inference excludes short runs. The simulated portfolio has only one anchor date.

The original submission and G1 decisions remain unchanged. These studies were designed after the evaluation was visible. No Nuvolos execution is claimed. OpenAI Codex assisted with implementation, review and documentation. The report, disclosure, presentation and final selection belong to the author.
