# Phase 4 freeze protocol

This document freezes the Phase 4 evaluation protocol **before** any evaluation seed is scored.
Hyperparameters, DSL generators, and success criteria stay fixed after results are seen.

## Frozen artifacts

- Parent branch: `cursor/phase3-multi-dsl-benchmark-d68f`
- Dataset hash: `4e7e9da4a009a3345498b907d7963dc6d1561e63ba974d37ffa8f831398ec7b1`
- Benchmark config: `configs/benchmark_v2_full.yaml`
- Budgets: `configs/budgets.yaml` (`candidate_evaluations: 2000`)
- Guidance weights: `configs/guidance.yaml` (development seeds 100–104 only)
- Phase 4 protocol: `configs/phase4_full.yaml`
- `v1/` remains untouched

The evaluation git commit is the commit that lands this freeze. `outputs/phase4_full/metadata.json` records that hash, the config hash, Python and dependency versions, and hardware.

## Scale

- 5 DSL families × 20 evaluation seeds × 100 tasks = **10,000** standard IID instances
- Depths 1–8, four support / validation / ID / OOD examples
- `max_program_length: 8` so depth-8 programs are reachable
- Candidate budget **2,000** from the frozen budget file

A development-seed timing probe is used only to confirm that 2,000 fits the VM. Accuracy on evaluation seeds is not inspected to choose the budget.

## Arms and ablations

Primary arms: A0–A8. A4 is the support-conditioned neural baseline. A8 is a task-id memorization diagnostic and is reported separately.

Controlled sub-ablations:

- A2: support-consistent only vs independently validated macros
- A3: no dedup vs syntactic vs behavioral probe
- A6: none (A5) vs random synthetic vs library-generated vs difficulty-controlled

## Condition slices

The 10,000-task hash covers `standard_iid`. The other six structural conditions are generated with the Phase 3 generators at 8 tasks per DSL per evaluation seed (800 tasks per condition). Condition task ids are rewritten to include the condition name so they cannot collide with the frozen IID ids.

## Budget curves

- A0 and A1: accuracy at 200 / 500 / 1,000 / 2,000 is recovered from the 2,000-budget traces, because those arms do not grow a library and stop at the first support solution.
- A2, A3, A5, A6, A7: re-run at 200 / 500 / 1,000 on frozen evaluation seeds 0–3, because library growth depends on the budget.

## Pre-registered hypotheses

| ID | Claim | Primary contrast |
|---|---|---|
| H1 | Partial-credit search outperforms BFS | A1 vs A0 ID exact |
| H2 | Verified compression improves performance beyond partial-credit search | A2 vs A1 ID exact |
| H3 | Deduplication improves compute efficiency without reducing accuracy | A3 vs A2 candidate evaluations and ID exact |
| H4 | Neural guidance improves the best symbolic system | A5 vs A3 ID exact |
| H5 | Daydreaming improves real-task performance | A6 vs A5 ID exact |
| H6 | Learned abstraction discovery outperforms fixed macro compression | A7 vs A3 ID exact |

## Verdict rule

A comparison uses seed-grouped paired differences, 95% paired bootstrap CIs, Holm-Bonferroni correction across the six primary tests, and Cohen's \(d_z\).

- **Supported:** Holm \(p < 0.05\) and the 95% CI lies entirely on the hypothesized side of zero.
- **Failed:** Holm \(p < 0.05\) and the 95% CI lies entirely on the opposite side of zero.
- **Inconclusive:** the CI includes zero, or the absolute difference is smaller than the CI half-width.

A difference smaller than measurement uncertainty is never reported as a demonstrated improvement.

H3 is supported only if candidate evaluations fall with a CI excluding zero **and** ID exact accuracy is not significantly worse.

## Meaningful margin

Question 11 treats a hybrid gain as meaningful only if A6 exceeds A3 by at least **2.0 percentage points** of ID exact accuracy **and** the 95% CI excludes zero.
