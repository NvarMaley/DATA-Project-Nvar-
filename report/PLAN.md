# Machine Learning Approximations of the Heston Model for SPX Options: Pricing Accuracy, Computational Efficiency and Hedging Risk

[Read the article](paper.pdf) · [References](studies.bib) · [Run the notebook checks](../notebooks/23_exhibits.ipynb)

## Guiding question

For European SPX options, how does approximating Heston prices with machine learning affect computation time and estimated portfolio risk, and how do pricing errors and hedging losses vary across volatility regimes?

## Primary experiment

How much does replacing numerical Heston pricing with a faster neural network change delta-hedging losses and Expected Shortfall for European SPX options?

The [original protocol](../config/evaluation.json) fixes the network and the main hedge comparison. Its null hypothesis is a zero change in 95% Expected Shortfall on the matched daily short-call strategy. Lower marks in the separate day-ten exercise do not establish a safer hedge. The studies of alternative policies and 30 additional fitted laws are exploratory.

## Trace a result

The [generator](make_exhibits.py) creates LaTeX tables and vector drawings from the study records. It imports the same fractional-tail estimator used for the hedge audit. No submission figure is a screenshot.

| Paper | Inputs relative to the repository root | Rebuilt file |
|---|---|---|
| Table 1 · CPU ratios | [Timing experiment](../evidence/time14.json) | [timing.tex](exhibits/timing.tex) |
| Table 2 · Same-day SPX pricing | [Session summaries](../evidence/market23/summary.csv) and [block comparisons](../evidence/market23/contrasts.csv) | [market.tex](exhibits/market.tex) |
| Table 3 · Short-call losses | [Confirmation ledger](../evidence/confirmation/hedge16.npz) and [tail estimator](../src/spxv2/hedge_review.py) | [hedge.tex](exhibits/hedge.tex) |
| Figure 1 · 30 fitted Heston laws | [Date-level contrasts](../extensions/evidence/17b/result/contrasts.csv) | [regimes.tex](exhibits/regimes.tex) |
| Figure 2 · Nine hedge rules | [Policy comparisons](../extensions/evidence/18c/result/contrasts.csv) | [policies.tex](exhibits/policies.tex) |
| Appendix B · Eight charts | [Chart generator](make_appendix.py) | [charts.tex](charts.tex) |
| Appendix C · Table 4 | [Comparison generator](make_comparison.py) using the timing, market and confirmation records above and [extension results](../extensions/evidence/) | Table 4 in the [PDF](paper.pdf), verified by [checksum](checksums.json) |

The [study guide](../notebooks/00_study.ipynb) links to individual calculations. [Notebook 25](../notebooks/25_reproduction.ipynb) separates replay from fresh estimation. The [data inventory](../SOURCES.md) documents external sources. In the paper, “guarded” and the notebooks’ “optimised” refer to the same numerical implementation.

## Verify without TeX

From the repository root, with the [base Python environment](../requirements.txt) active, regenerate the five main exhibits and eight appendix charts in a separate directory and check the comparison table against the archived results. This takes seconds and needs neither retraining nor a data download.

```sh
./python.sh report/make_exhibits.py --out runs/article
diff -ru report/exhibits runs/article
./python.sh report/make_appendix.py > runs/charts.tex
diff -u report/charts.tex runs/charts.tex
./python.sh report/make_comparison.py --check
```

Both diff commands should print nothing. Section 9 of notebook 23 repeats the first comparison in temporary storage. The final command regenerates Table 4 and compares its SHA-256 digest with the one recorded for the table used in Appendix C. To inspect the generated table, run `./python.sh report/make_comparison.py` without the flag.

## Reading the article

The [English PDF](paper.pdf) uses the SIAM journal article style. Pages 1–10 present the study. Page 11 contains the tool declaration and references. Appendices B and C on pages 12–14 show the additional charts and the comparison by task. The [checksums](checksums.json) identify the PDF and its generated tables and figures. The [course requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf) specify the format and the accompanying code.
