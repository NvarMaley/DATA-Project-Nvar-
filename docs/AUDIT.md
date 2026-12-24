# Design audit • 24 December 2026

**Release classification: preparation.** This review concerns the English research design, examples and linked contracts. Calendar counts and budget projections are proposed reconciliation targets. No scientific pass or independent financial conclusion follows from the structural tests.

## What the review changed

| Finding | Correction and inspection point | Remaining evidence |
|---|---|---|
| A single notebook containing the entire implementation would violate the course's organisation rule | Keep 31 stages. Expose each calculation and decision in the stage and import shared implementations from src. P01–P06 | Implement data work and models, run and interpret each stage |
| A first forward could be built on an unidentified settlement key | Run 02 → 04 → 03 → 05. Preserve date-based proxies and root uncertainty separately | Provider join and cross-file quarantine on development |
| A scoring quote could alter feature construction | Hash complete keys before estimating carry. Change a held-out input in 03 and compare fit results | Entire market-transform perturbation and role stability, including failures |
| A clean score surface might hide illiquid or failed observations | Add first-reason and overlapping flags, explicit missing-day statuses, coverage and screen sensitivities | Production monthly DuckDB ingestion, global deduplication and provider reconciliation |
| A day with many strikes may dominate | Separate equal-date and pooled means. A simple 2.50 versus 1.75 example in 15 shows why the distinction matters | Paired block results with preserved calendar gaps |
| The risk statistic can be computed on the wrong tail | Demonstrate why ES(candidate) minus ES(reference) differs from ES(candidate minus reference) in 17. Use fractional tail mass. | Reconcile reference repricing, simulation errors, transitions and realised cash ledgers |
| Conditional evidence may be overstated | Reveal January exposure, settlement checks and access history. Reclassify unverified tests. | Private access review and operative protection of raw test files |
| The reference may share its own errors with the network | Keep the PDE and MC independent, compare fixed parameters and refits, trace stricter numerical settings into cash | Full solver implementation, numerical convergence and failure evidence |
| A network with low price error can have a bad hedge | Include the normalisation derivative, price and independent delta targets, common paths and explicit cost | Independent validation and matched policy evaluation |
| Calibration, scenario selection and exercise labels answer different questions | Three GP ledgers, settlement-specific populations, training-only exercise labels and separate SPY embargo | Validate budgets, theoretical labels, dividend timing and support |
| A Shapley switch may be non-identifiable | Require both numerical references, 16 masks each, 24 orders, a toy interaction and an independence stop | Test all interfaces on pilot scenarios before G1 |
| The original proposal and the discussion brief have different primary underlyings | Distinguish SPY extension, SPX study and separate PINN appendix | Obtain private evidence of the approved scope |
| A local dry run might be mistaken for a full reproduction | Explicit preparation-only metadata and receipts, separate scientific pass, no retained source outputs | Fresh clone, licensed reconstruction, clean environment, observed duration, PDF and video |

## Verification commands and what they demonstrate

From the project root use one Python environment. No quote licence is required for the checks below.

    ./python.sh -m spxv2.plan_check
    ./python.sh tests/test_plan.py
    ./python.sh tests/test_quotes.py
    ./python.sh tests/test_examples.py
    ./python.sh tests/test_contracts.py
    ./python.sh tests/test_setup.py

The plan checker verifies all 123 unique identifiers, ownership of 101 stage tasks and 22 cross-cutting controls, the three primary methods, 28 scope mappings, PINN and phase ordering. The mutation test removes evidence from temporary copies. The quote tests use invented rows and parity pairs. The additional tests check temporal overlap, matched populations, financial units, local links and tail ranks. Check the preparation run list under the ignored runs directory. The course slide catalogue contains 14 PDF hashes. Access to those files is for private study only.

## Preparation evidence collected locally

The review used the English contracts and the existing local interpreter. setup_check validated nine non-empty input paths by metadata only. The 31 notebooks were executed independently with nbclient. All 31 receipts explicitly state that no scientific result was produced. Twenty checks passed: 11 quote validations, 4 risk and evidence checks and 5 documentation and chronology tests. The mutation suite also rejected all five temporary changes. No private licence approval, workspace access or empirical population is inferred from these checks.

## What is still missing for a scientific release

1. Dated approval, author confirmation, information-set decision and resource feasibility (G06–G08).
2. Clean environment validation, rights-confirmed acquisition and production access separation. The metadata boolean and negative-control examples are checks, not filesystem protection.
3. A full vendor parser, rate and carry source adapters, source-to-figure lineage, signed statistical and numerical freeze and the independent executables for the substantive research stages. A stage with signed requirements is not a trained model.
4. Actual uncertainty estimates, implementation audit, regenerated exhibits, finished SIAM paper in English, disclosure, recording and clean public reproduction at the submission commit.

**First authorised step.** Rehearse 00_protocol from the root. Confirm the sign-off and choices and profile the authorised development stage only after the preparation gate. Keep reserved test access closed. Never fabricate a result to close a checklist task.
