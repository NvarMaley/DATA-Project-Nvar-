# Machine Learning Approximations of the Heston Model for SPX Options: Pricing Accuracy, Computational Efficiency and Hedging Risk

[Read the article](paper.pdf) · [LaTeX manuscript](paper.tex) · [References](studies.bib) · [Run the notebook checks](../notebooks/23_exhibits.ipynb)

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
| Appendix C · Table 4 | [Comparison generator](make_comparison.py) using the timing, market and confirmation records above and [extension results](../extensions/evidence/) | Embedded in [paper.tex](paper.tex) |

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

No differences are expected. Section 9 of notebook 23 performs the same verification in temporary storage for the five main exhibits during the standard replay. Check both appendices separately as shown above. To regenerate Table 4, run `./python.sh report/make_comparison.py`. Its output is the marked block in Appendix C of `paper.tex`, including both comment lines.

## Typeset the paper

The published PDF can be read without installing TeX. For an independent build use the [SIAM journal article distribution](https://epubs.siam.org/journal-authors), release [251216](https://epubs.siam.org/pb-assets/macros/standard/siamart_251216.zip). Keep the complete unmodified distribution together, as specified in the class header. The class and BibTeX style are external typesetting dependencies. The repository contains the manuscript, bibliography, generated inputs and PDF.

For Overleaf, open a new project containing the distribution and add `paper.tex`, `charts.tex`, `studies.bib` and the `exhibits` subdirectory. Select `paper.tex` as the main document and pdfLaTeX as the compiler. Use the supplied generated inputs. Overleaf does not need to execute the Python analysis.

For a local build, set `SIAM_DIR` to the absolute path of the extracted distribution containing `siamart251216.cls` and `siamplain.bst`. Use a TeX Live installation with latexmk, pdfLaTeX, BibTeX, the class dependencies, amsfonts, booktabs and microtype. From the repository root run

```sh
mkdir -p runs/article-build
cp report/paper.tex report/studies.bib runs/article-build/
./python.sh report/make_exhibits.py --out runs/article-build/exhibits
./python.sh report/make_appendix.py > runs/article-build/charts.tex
(
  cd runs/article-build
  export TEXINPUTS=".:${SIAM_DIR}//:" BSTINPUTS=".:${SIAM_DIR}//:"
  latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
)
```

The rebuilt PDF appears in `runs/article-build`. TeX versions, installed fonts and creation timestamps can affect PDF bytes. Compare the exhibit sources and the printed numbers. The [course requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf) govern the article format and tool declaration. Appendix A identifies the generative tools used for the study and the manuscript.
