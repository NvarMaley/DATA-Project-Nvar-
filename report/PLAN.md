# SPX option pricing, calibration and hedging risk

[SIAM journal template](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd) · [Course requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf)

Target approximately ten pages, at least eight excluding references. Record the generating script, input hash and output path for every exhibit in the exhibits register.

1. Abstract
2. Introduction
3. The research question and the relevant literature
4. The methodology applied
5. The data set: its source, and how it was cleaned
6. The implementation
7. Results
8. Conclusion
9. Appendix: declaration of tools used
10. Scientific appendix: Heston PINN (ANN01). Include terminal and boundary conditions, loss components, training diagnostics, independent price and delta errors, and computational cost.

## Tools register for section 9

- OpenAI ChatGPT / Codex assisted with scope review, checklist reconciliation, project scaffolding and preparation tests. Record subsequent uses and author verification before submission.
- Document any reused code, adaptation, licence and source link at the point of use and in the appendix. Maintain the activity log throughout the project.


## Editorial plan and original contribution

| Section | What the reader should be able to verify |
|---|---|
| 1–2 | One question and a measured primary effect with its units. Avoid promising a speedup. |
| 3 | Distinguish emulator accuracy from risk propagation. Tie all five hypotheses to identified baselines and papers. |
| 4 | State the model, objective, independent solvers, matched changes of method, risk law and statistical units. |
| 5 | Show providers, legal access, pair expansion, joins, settlement, filters, sample gaps and exposures. |
| 6 | Name computing device, precision, training cost, numerical fallback, solver budget and clean-run procedure. |
| 7 | Show the three methods on identical keys first. Display speed, price, delta, calibration, failures and dollar ES. Estimate attribution only if all interfaces are separable. Report negative findings. |
| 8 | Answer the precise question, list evidence supporting each clause and identify the limits of simulation and temporal claims. |
| 9 | Declare every AI use, borrowed code, licence and external source. |
| 10 | Provide separate PINN figures and both successful and unsuccessful boundary and residual diagnostics. |

## Suggested 15-minute recording

0–1 min: identity and research question. 1–3: market coverage, selection, settlement and prior exposure. 3–6: three methods and controls. 6–10: matched price, time and hedge evidence. 10–12: tail risk, interactions and scientific appendix. 12–14: sensitivity and limitations. 14–15: conclusion, personal contribution and demonstration of one reproducible output. Record after the audited results are available. Verify sharing anonymously and retain the private author review.

### Independent review usage

The author requested paired independent review after each new stage. OpenAI Codex was used in separate read-only sessions to critique timing, calendar integrity, financial conventions, paired data checks and regression tests. See docs/REVIEWS.md. Claude Code was invoked for a calendar review but failed to authenticate. It supplied no evaluation. Revisit this disclosure for every subsequent stage. Never publish private reviewer transcripts or access credentials.


**Anthropic Claude Desktop.** Used in an incognito text chat to critique public code excerpts for strike precision, quote controls, zero-rate units and the maturity dependence of Svensson discounting. The earlier command-line attempt failed separately. OpenAI Codex implemented the fixes, notebook explanations, numeric cross-checks and automated regressions. The student must personally review these contributions before submission.
