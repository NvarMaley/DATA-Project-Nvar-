# Decisions and access ledger

This is a preparation record. The decisions in config/comparisons.json are adopted. Computation settings remain provisional until the pilot and G1. CD means a course obligation, U an author instruction, and P a proposed procedure.

| Decision | Evidence or current rule | Decision required |
|---|---|---|
| Individual sign-off · CD | Author reports oral approval. Record this as an oral confirmation. | G06. Resolve the written evidence under §3.3 privately. |
| Period · U | All 168 months, January 2010 through December 2023. No quota on eligible contracts in the primary analysis. | Retain each missing session and document every inconsistency. |
| Methods · U | Classical scalar Heston, optimised numerical Heston and a supervised MLP throughout. Same financial model for both numerical methods. | Three independent ledgers. GP and active learning are complementary. Keep the policy studies, all stress tests, and an actual PINN in the scientific appendix. |
| Exposure · U/P | January 2023 already examined. Prior inventories include auxiliary dates and partition summaries. Synthetic inputs and path studies have previous exposure. Preliminary work on 2010–2022, partial calibrations and training was interrupted. | G07. Enter confirmed dates of access, including exposure to filenames versus labels. Uncertain access makes the affected result exploratory. Preserve exposure even after changing seeds. |
| Interpretation · U | Adopted H4, daily 1 bp ES95, full 2023 with an exposed January. No equivalence claim. | Lock tolerances before scoring. |
| Resources · CD | Keep licensed inputs isolated and process nested paths in blocks. No time-based scope cuts. | G08 needs peak measurements, disk and quota on the intended workspace. |
| Scope and evidence · U | English paper with core comparison and implications, detailed notebooks, PINN scientific appendix and mandatory declarations. | Keep full extensions. If resources are insufficient record the unresolved conflict and seek a decision before changing a method or budget. |
| Transfer rights · CD | Authorised SPX data reside outside Git. A labelled independent sample validates a limited period only. | Verify licences and acquisition builders for every member. Keep a private evidence reference, not the emails or third-party archives. |
| Submission · CD | The exact commit is the graded work. | G3 requires a verified article, clean reproduction, identity and presentation. Author controls communication and consent. |

## Pilot and resource sheet

This sheet is for planning only. On the authorised workspace record free and peak disk, scratch file peaks, CPUs and memory ceiling in GiB. Estimate each full task by summing eligible stratum counts times per-unit median wall times with a separately measured upper bound, then add one-off costs, diagnostics, restart allowance, full nested benchmark, 32 coalitions, appendix and clean reproduction. Use development sessions near the 10th/50th/90th percentiles of fit size, identical inputs and three prices per method on a separate inexpensive warmup before timing the real workload. Keep the entire market cohort in the final run.

| Workstream | Denominator expected before exclusions | Measurement still needed |
|---|---|---|
| Vendor staging | 15,556,477 pairs, up to 31,112,954 sides | Peak monthly storage and global key scan |
| Session fit | Up to 3,487 dates × 3 engines × 3 starts × 100 charged model calls = 3,138,300 surfaces | Real calls and contracts per evaluation, including failures |
| Supervision | 130,048 sides and at least 19 trials | Label time, checkpoint retention and training time |
| Hedge | 900,000 pre-expiry states before any reuse per engine in the base portfolio | Scalar price and delta throughput, paths, ledger partitions |
| Nested risk | 30,000 × 4,096 = 122,880,000 inner paths per position and replication | Time steps, independent replicates, acquisition, common draws and scenario reuse |
| Learning extensions | GPs, PINN, LSTM, policy gradients, American exercise, basket and mixture | Per-seed costs, memory, validation and independent replay |
| Reporting | 31 sources, executable exhibits, paper and presentation | Compile, record, inspect and reproduce exact SHA |

A failed capacity test requires an explicit scope decision. The author must choose any change before protected access. No early filter or smaller year set is authorised by this sheet.

## Signing the technical choices

Use one entry for every decision in runs/<run>/decisions with fields owner, timestamp, task, supporting evidence, proposal, alternative, reason, cost, prior access and changed hypotheses. Predeclare any equivalence margin in price units and USD separately. Approve development resources before pilots. Freeze scientific choices and code only after the independent validation review. These two decisions are different. Avoid opening the test while a pilot fixes implementation errors.


## Author update and recommended controls

On 24 December 2026 the author reported that approval had been given orally. The date of the conversation itself remains unspecified. See [launch recommendations](READINESS.md) for the statistical hierarchy and the capacity rule. A private confirmation draft is available locally. No notification has been sent.

### G07 decision • Author instruction, 24 December 2026

The owner requested application of the recommended primary comparison and full panel. Use [READINESS.md](READINESS.md) and config/comparisons.json as the decision record. Retain all 31 stages and separate development from confirmation. Deadline sensitivity was removed from the scientific gate. Resource limits, formal course obligations and test independence still apply.


### G08 local rehearsal

A deterministic local I/O rehearsal processed 122,880,000 invented integer identifiers twice, once in groups of 256 outer states and again in groups of 127. Both produced the same SHA-256. A modified completed checkpoint was rejected, an incomplete temporary partition was rebuilt and a valid completed one was left untouched. The maximum raw block was 8 MiB. This tests the streaming design only. Simulated spot and variance, Monte Carlo convergence, economic loss and workspace peak allocation remain unmeasured. See scripts/stream_check.py. The local preparation commands open no option observations. A complete reader still requires independent access controls.

### Author decision • Preparation priorities

The author requests proceeding on reported oral approval and deferring further capacity assessment. Continue development preparation without waiting for these items. G06, V02 and G08 remain unverified for formal reporting. Retain the entire scope, ordinary runtime safety checks and all reserved-data restrictions. This decision supersedes earlier scheduling instructions only.
