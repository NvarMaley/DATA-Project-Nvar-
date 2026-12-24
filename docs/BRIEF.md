# Research scope and source crosswalk

B = SPX discussion brief. P = submitted proposal dated 9 November 2026. U = author request. C = binding course rules. The proposal starts with SPY. The later brief places SPX first. Retain the SPY exercise study separately. Record the formal response privately and resolve changes before starting. The author includes the stress studies and PINN appendix. The course does not require each extension. A failed independence test blocks Shapley attribution.

| ID | Source | Requirement | Evidence owners |
|---|---|---|---|
| BR01 | B, P, U | Financial errors and tail risk | 00_protocol, 15_market, 16_hedging, 17_nested, 21_shapley, 22_audit |
| BR02 | B, U | European SPX 2010–2023 | 01_calendar |
| BR03 | B | Chronological development, validation and test | 01_calendar, 03_forward, 14_freeze, 15_market |
| BR04 | B | Labelled SPX versus SPXW overlap | 04_settlement |
| BR05 | B, P | SPY history and dividends | 19_spy |
| BR06 | B | VIX and term-specific GSW curve | 02_quotes, 03_forward, 20b_regimes |
| BR07 | B | Python, DuckDB and eligibility | 02_quotes |
| BR08 | B | Black–Scholes inversion and smiles | 05_iv |
| BR09 | B | Five-dimensional calibration | 09_calibration, 15_market |
| BR10 | U | Scalar Heston, optimised Heston and MLP | 06_heston, 09_calibration, 11_mlp, 14_synthetic, 15_market, 16_hedging, 17_nested |
| BR11 | B, P | Independent finite differences | 07_pde |
| BR12 | B, P | Variance-reduced Monte Carlo | 08_mc |
| BR13 | B, P | Synthetic Heston training data | 10_synthetic |
| BR14 | B | MLP and spot derivatives | 11_mlp |
| BR15 | B, P | GP prediction intervals and derivatives | 12_gp, 13_search |
| BR16 | B, P | Active calibration search | 13_search |
| BR17 | B, P | Active tail scenario selection | 17_nested |
| BR18 | B, P, U | Self-financing hedges and costs | 16_hedging |
| BR19 | B, P | Nested revaluation and Expected Shortfall | 17_nested |
| BR20 | B, P | LSTM hedge | 18a_lstm |
| BR21 | B, P | Policy-gradient hedge | 18b_policy |
| BR22 | B, P, U | PINN scientific appendix | ANN01_pinn, 24_paper |
| BR23 | B, P | American theoretical exercise | 19_spy |
| BR24 | B, P | Ten-asset active subspaces | 20a_basket |
| BR25 | B, P | Gaussian mixture regimes | 20b_regimes |
| BR26 | B, P | Conditional four-module Shapley | 21_shapley |
| BR27 | B, U | Matched errors, speed and uncertainty | 14_synthetic, 22_audit |
| BR28 | C | Publicly verifiable delivery and disclosure | 24_paper, 25_reproduction, 26_delivery |

## Study question and the source of an extension

The brief asks about Expected Shortfall, cost, price and delta. The three matched implementations follow the author’s decision. Standard PDE, variance-reduced Monte Carlo and Black–Scholes are independent verification and interpretation tools. The supervised direct and residual MLP compete using development-only learning and validation-only selection. The LSTM and a policy-gradient agent are independent hedgers. A PINN is a required author-requested experiment in the scientific appendix. A basket, exercise classifier and regime model address different failure modes. They cannot establish the SPX result by pooling outcomes. The three primary engines, acquisition and attribution all need measured costs.
