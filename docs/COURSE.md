# Course alignment and release review

<!-- stage:00,24,25,26 -->
## Binding rules and evidence

Read the [Autumn 2026 project requirements](https://unil-ada.github.io/materials/project/project-requirements.pdf). The lecture filenames carry the 2025 year. Use them as subject material. The dated project rules govern delivery.

| Clauses | Evidence in this project | Open decision |
|---|---|---|
| 1–3 | Individual work, question, source data, method, ≤200-word proposal, private email sign-off | The proposal was dated 9 November. Verify the actual email approving scope before undertaking the project. |
| 4.1–4.6 | Public GitHub, SIAM article PDF, data or lawful access, generating code and an approximately 15-minute recorded presentation | Compare the compiled article against the nine exact headings below. Target ten pages with at least eight excluding references. |
| 4.7–4.12 | Separate notebooks per stage, fresh execution, common Python package, dependencies and reconstructed exhibits | Maintain one authoritative implementation. Display equations, examples, inputs, computations, failures and interpretation in the owning notebook. Never include unrelated files. |
| 4.13–4.16 | GitHub profile displays the registered full name. Public repository must stay accessible. Data licence exceptions need acquisition code, instructions and rights. | Check links without credentials. A private archive on one laptop cannot satisfy the acquisition requirement by itself. |
| 4.17–4.20 | One notification email to the teaching assistant. Include the repository URL and the full 40-character SHA. | Subject: ADA 2026 submission — Lastname Firstname. Use the actual registered name. Verify the recipient in §9. Deadline 27 December 2026, 23:59 Zurich. Preserve access and history until grading is complete. |
| 4.21–4.26 | Scope must fit the provided workspace. Report estimates of time and resources in README. | If a result cannot be reproduced there, supply the actual generating code, saved output and hardware record under §4.25. Confirm the core project still fits the provided resources. |
| 5–6 | Declare each AI tool and purpose. Identify reused course materials at use. Attribute borrowed code in place and in the appendix with source and applicable licence. | OpenAI Codex assisted with project review, translations, research planning, notebook code and demonstration tests. The student must verify and be able to explain each part. Add all other actual tools. |
| 7–8 | Demonstrate course learning, complexity and originality. Negative findings are acceptable. | Keep every unfavourable result. Author consent to publication by the course is separate from repository access. |

**Required English order.** Abstract → Introduction → The research question and the relevant literature → The methodology applied → The data set: its source, and how it was cleaned → The implementation → Results → Conclusion → Appendix: declaration of tools used. Add the scientific PINN appendix following the declaration. Check [the official SIAM template](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd) and visually verify compiled figures.

**Attribution.** Reference material includes the student's proposal, discussion brief, private bias notice and source inventory. Keep private documents off GitHub. Credit the Heston characteristic function, Black–Scholes, ADI, MC variance reduction, GP acquisition, ES, deep hedging and Shapley from verified original publications before submission. When adapting code include the specific source URL, permission, changes and location. An algorithm description alone does not give permission to reuse external code.

<!-- stage:00,22,24 -->
## What the lecture PDFs contribute

Pages refer to the local Advanced Data Analytics lecture PDF pages in the Desktop course folder. The table separates the taught concept from the added finance design. Use the annotated course notes as reading aids and credit actual course code where imported. The independent risk design and the paper requirements must be justified separately.

| Lecture | Where the idea is used | Evidence the author must be able to explain |
|---|---|---|
| 1a and 1b | 00, 25 | Workspace, task boundaries, clean installation, individual responsibility and project scope |
| 3a and 3b | 01–05, 25 | Python modules, package paths, independent stages, data types, branching and Git |
| 4 pp. 18–29, 49, 80–88 | 09, 11, 15 | Loss, OLS baseline, fit versus validation versus test, generalisation and learning curves |
| 6 pp. 111–129 | 19 | Classification, boosting and asymmetric misclassification loss. GP classification is a separate extension. |
| 7 pp. 48–54, 65–78, 83–95, 100–108 | 11 | Architecture, differentiable layers, gradient example, regularisation, overfitting and held-out model choice |
| 8 pp. 3–9, 20–22, 42–50 | 11, 18a | Keras, LSTM cell, state reset and temporal masking. The self-financing hedge objective is a project contribution. |
| 9 pp. 11–12 | 07, ANN01 | PDE loss, boundary and payoff. Extend the Black–Scholes example to two factors. Demonstrate the mixed term rather than presenting it as copied course material. |
| 10 pp. 32, 60–63 | 12, 13 | GP posterior, Heston grid exercise, interpolation and extrapolation. Disclose which grid settings match the lecture. |
| 11 pp. 16–28 | 13, 17, 20a | Active sampling, cost of labels, averaged gradient outer products and out-of-sample rank selection |
| 12 pp. 41–43, 77 | 20b | Mixture likelihood, BIC, fitted labels and soft membership without look-ahead |
| 13 pp. 39–46 | 18b | State, action, policy, reward and gradient. Check the episode manually before evaluating the learned policy. |
| 14 pp. 10–16 | 00, 22–26 | Literature, reproducibility, negative results, transparent charts and oral explanation |

**Inventory integrity.** Fourteen distinct slide PDFs were identified. Lecture 5 is absent from the named set. Do not infer its content from its number. Record the exact file and SHA in the private source inventory. Course notes do not establish sign-off, real quote quality, licence permission or a successful replication.


## Local slide inventory

The identifying hashes below correspond to the teaching PDFs. The distribution of slides is subject to course rights. Page numbers refer to PDF pages in the local copy.

| Lecture | PDF pages | SHA-256 |
|---|---:|---|
| 3a | 74 | e3d6862e28b2704458ca0cb389780b1d6daa4be01c347ff0458f9e170e834c06 |
| 3b | 8 | bc71516075825acbc0f394f133b56832e0b8b54ddea0c8a64f25444450331925 |
| 4 | 93 | 90fd23c79e84c62c0c539743771582c43eccab49a4b22ade9eef08514f3d00e7 |
| 10 | 85 | b74fb64eefc529945c284bc2e9057b2234f7d59dbfcc2e3313d6333642949e1d |
| 11 | 54 | 76315677bb171a63c21ca5e4b700662bfe4a367f2cc53d2f371f14903cae5573 |
| 12 | 121 | 3060c49bfc3f5199e9bac7ed6206a43f009f8359298876df62a7d0ca5daddfed |
| 13 | 56 | 2cd63b8c781d15abe8d3faa4c8b26c6dd876ddcf02c4c1ab954c2032ba9063ec |
| 14 | 17 | 5537fd41af43306ead05e3c607c4ac0992172488da80a2879ad4e40f858cc468 |
| 1a | 50 | ae747e62dfc72038c33188d29087198f3c922221af46c471a024950129124579 |
| 1b | 14 | 927073fd763acbb78f554e87025c62acd5c491cd68153f0f90baf591c6cf051f |
| 6 | 129 | d956001f80582eb105f1b64adeaf2b0e74ca3b3693d6f44872cf6a175edeb089 |
| 7 | 113 | 76f42d257f65b1422ba1f713948ed28d1cd36370431d6faf70ce4cda34cd5f88 |
| 8 | 75 | a96b936770b78a43d98d64e8b15e52c02cb277898b89e8f7e1b8e5857d124790 |
| 9 | 13 | 72b71d0dddd312a39ad16cf45981f4efbd50f9947cc4281d21cf7ebbde478f19 |
