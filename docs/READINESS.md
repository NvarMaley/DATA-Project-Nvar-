# Launch decision • 24 December 2026

**Author direction received: implement the full comparison.** No calendar deadline changes the study size. Development requires separate access approval. The signed test freeze has not occurred.

## 1. What the author confirmed

The author reports that approval was obtained orally. This resolves the question of what the author recalls. Record this as oral approval, not a verified email. The [official rule](https://unil-ada.github.io/materials/project/project-requirements.pdf) §3.3 specifies a reply email and §3.4 covers the start of the project. If the reply already exists keep it private. Otherwise request a written confirmation that the scope is covered. No correspondence is sent by the notebooks.

The author instructed the assistant to apply the recommended choices. G07 now records the full 2010–2023 SPX period with both implementations of numerical Heston and the supervised MLP, an American SPY extension, all other agreed experiments and the PINN in the additional appendix. No monthly subsampling or silent removal of a difficult experiment. The central paper should focus on price, calibration, hedge losses and tail risk. The linked notebooks carry the full methods and supporting diagnostics.

## 2. Adopted statistical choices for G07

Use these research choices as the planning baseline. Operational settings may be revised on development with a documented reason. Evaluation remains closed. No unverified margin is approved for equivalence.

| Decision | Recommended primary choice | Why and when to withhold the claim |
|---|---|---|
| Comparators | Independent scalar Heston as accuracy control, optimised Heston as operational baseline, validation-selected MLP as candidate. Pair the three methods on the same economic keys, parameters or estimation budgets and path IDs. | A vectorised numerical improvement measures implementation cost. Surrogate error is a separate question. Any failed method stays in the failure ledger. |
| H1 • approximation | Confirm jointly only if the upper one-sided 95% limits for the two synthetic means are below 1 index point and 0.01 delta. Resample by surface, restrict this endpoint to the main reserved groups. | A precise mean can hide unacceptable tail errors. Report stress and violations separately. Treat the absolute criteria as accuracy targets, not trading-profit claims. |
| H2 • speed | Primary batch 1,024 heterogeneous prices, full CPU cost, paired rotations. Report 20 measured rotations after five warmups. Require the lower 95% paired speed-ratio bound above one to claim a speedup for this workload. | The economic conclusion uses end-to-end setup, generation, training, calibration and risk costs. No inference from the fastest isolated timing. |
| H3 • market | Primary: paired MAE difference in SPX index points after separate same-session fits on fit-only keys. Equal weight to each eligible day. Fixed-parameter comparison and previous-session transfer are separate secondary analyses. | Use the full 2023 population as requested. Show January and February–December separately. Previously accessed or unverified periods remain descriptive. Do not assert out-of-time forecasting from contemporaneous spot, rates or quote-derived carry. |
| H4 • primary economic endpoint | Net terminal USD ES95 difference, MLP minus optimised Heston, common premium, daily trades and 1 bp. Also include the two other pairwise contrasts. Keep the numerical engines separate. | Same shocks, same scenario law, same ledger. Positive means worse losses. Do not apply an absolute value before calculating tail risk. No inference about real hedge returns from Q paths. |
| H5 • risk attribution | At ten days analyse ES97.5, with 16 switches per reference, both numerical references and a standalone inner-noise check. Report only if all switches are independently meaningful. | A risk switch at expiry can become a no-op. Pricing attribution also disappears when premium is held fixed. Distinguish that hedge control from the attribution experiment. |
| Significance | Treat H4 as the main inferential family. For H3 and H4 report three paired differences each, two-sided 95% intervals and Holm within each family at 5%. H1 is conjunctive. H2 is a performance benchmark. H5 is a decomposition. Treat all other comparisons as exploratory. | Document every setting tested. Without an author-approved economic margin, restrict claims to magnitudes and intervals. Never select a margin from observed score gaps. |
| Dependence | Use 2,000 matched resamples, five-session blocks, ten and twenty for sensitivity. Break at calendar gaps. Group synthetic inference by surface, policies by full trajectory and risk by matched scenario with inner replications. | Re-rank each method within every ES resample. A paired ES gap differs from the ES of paired loss gaps. Include short-segment and low effective sample warnings. |
| Data | Start with the proposed dates, bid, relative spread, K/S, maturity and forward filters. Run settlement before parity. Report coverage before and after every rule by session and regime. Start with all eligible fit sides, no surface-size cap. | Carry cannot consume score quotes. Do not condition calibration on future scoring success. Share no fitted normalisation across dates. |
| Compute | Preserve full paired measurements for scalar, optimised and neural. Permit deterministic streaming and precisely identical state reuse. Price sensitivities, inner budgets, policy training and notebook reconstruction explicitly. | Pilot reductions apply to feasibility only. A pilot is never substituted for the full comparison. |

## 3. First development pilot for G08

No pilot is launched by this document. No existing partial fit or model is an accepted result. Use the approved development sample only after G0. Obtain a workspace quota before committing to a scientific launch.

1. Capture the authorised runtime limit, CPU quota, memory ceiling, filesystem quota and scratch allowance. Verify the free disk of the actual compute volume. Use separate evidence for local and provided workspaces.
2. Compute a calendar and volume distribution on the authorised development set only. Choose *matched* small, medium and large dates near the 10th, 50th and 90th percentiles of fit count, including a difficult-market check. Keep all eligible contracts of each selected date. Profile the three engines with the same starts and the same true call accounting. Retain numerical failures and solver warnings.
3. Profile a small chunk of hedge states and an independent nested pilot. Estimate block processing through all portfolio legs, coalition reuse, solver starts, synthetic labels, policies, supplements and multiple reproduction passes. Never silently replace nested MC with direct valuation.
4. Record elapsed time by method and task. Test restart, partition size and peak memory with a constrained batch. Budget every experiment on the authorised machine. Keep the full calendar and all three methods.
5. There is no time-based veto or automatic scope reduction. Check measured memory, available storage, correctness and restartability. Keep the delivery obligations in the course register.

### Quantities that can be budgeted without running a model

- 3,487 possible observed sessions × three methods × three starts × 100 actual evaluations = 3,138,300 surface evaluations at the base ceiling, before additional controls. A surface call evaluates many quotes.
- 30,000 outer states × 4,096 inner paths = 122,880,000 conditional paths per position per replication. A dense 31-date grid for spot and variance alone would need about 56.8 GiB in float64. Use streaming for the current state and independent batch statistics instead. Retain path identifiers and a regeneration policy.
- Keep 30,000 outer states for the stated full budget. If a smaller pilot uses 256 outer states with 256 inner paths, it contains 65,536 paths. Its 97.5% tail has only 6.4 effective observations. This is an accounting check, not a reliable tail estimate.

## 4. Signing record

G07 records the author instruction dated 24 December 2026. Revisions need a dated reason. G08 records physical fit and reproducibility. The author reports oral approval. Written proof remains a separate item. T01 still requires an independent signed release to evaluate the reserved population.

## Recheck on the intended workspace

Run ./python.sh scripts/capacity.py on the intended machine. This checks arithmetic and local disk space. It cannot establish the actual workspace quota or provide authorisation.


### Commands and handoff

Use ./python.sh scripts/stream_check.py for the invented-ID restart test, ./python.sh tests/test_comparison.py for risk signs, replay, rejection and adjustment checks, then ./python.sh scripts/replay.py 00_protocol. These commands have no permission to run the production pipeline. The first scientific task after project authorisation is the development-only acquisition and calendar reader. Before executing a scientific pricing pilot validate D01 through D15 and independent numerical references. Keep settlement ahead of implied carry. Do not run the test population after a structural check.
