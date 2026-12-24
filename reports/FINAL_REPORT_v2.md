# Neuro-Symbolic Ablation v2.0 — Phase 4 final report

**Status:** frozen full evaluation.  
**Evaluation code commit:** `066860f53f5b0320d3faf226737061a354808a5b`  
**Dataset hash:** `4e7e9da4a009a3345498b907d7963dc6d1561e63ba974d37ffa8f831398ec7b1`  
**Config hash:** `f20275d0fed01e7d433685be21d12bf958933d19ce19544392cbd0786872c294`  
**Protocol:** [`docs/PHASE4-FREEZE.md`](../docs/PHASE4-FREEZE.md), [`configs/phase4_full.yaml`](../configs/phase4_full.yaml)

This report scores the pre-registered hypotheses only after the evaluation finished. Differences smaller than the paired 95% CI are treated as inconclusive. `v1/` was not modified.

## 1. Frozen protocol

| Item | Value |
|---|---|
| Tasks | 10,000 standard IID instances (5 DSLs × 20 seeds × 100 tasks) |
| Depths | 1–8 |
| Candidate budget | 2,000 |
| Max program length | 8 |
| Seeds | 0–19 |
| Neural epochs | 8 |
| Guidance weights | frozen from development seeds 100–104 |
| Python | 3.12.3 |
| Hardware | 4 CPU cores, 16.8 GB RAM, no GPU |
| Dependencies | numpy 2.5.5, torch 2.16.0, PyYAML 6.0.1, pytest 9.2.0, psutil 7.2.2, matplotlib 3.11.2 |

A development-seed timing probe confirmed that the frozen 2,000-eval budget was feasible. One evaluation seed × 5 DSLs × 9 arms then completed in about 5 minutes with 4 workers. The full run, including ablations, six extra condition slices, and budget-curve reruns, kept that budget.

Condition slices use 8 tasks per DSL per seed (800 tasks per non-IID condition). They are separate from the 10,000-task hash.

Machine-readable outputs: [`outputs/phase4_full/`](../outputs/phase4_full/).

## 2. Primary arm results

Seed-grouped means over 20 evaluation seeds. ID/OOD exact accuracy is the fraction of tasks whose selected program, or neural prediction, matches every held-out example.

| Arm | Role | ID exact | 95% CI | OOD exact | 95% CI | Mean candidate evals |
|---|---|---:|---|---:|---|---:|
| A0 | BFS exact match | 36.26% | [35.79, 36.74] | 32.31% | [31.90, 32.73] | 1302.8 |
| A1 | Partial-credit best-first | 54.21% | [53.40, 55.01] | 46.75% | [45.99, 47.52] | 905.4 |
| A2 | A1 + verified pair macros | 53.69% | [52.84, 54.54] | 46.61% | [45.87, 47.42] | 913.0 |
| A3 | A2 + behavioral dedup | 59.73% | [59.02, 60.40] | 50.81% | [50.09, 51.48] | 789.1 |
| A4 | Support-conditioned transducer | 0.03% | [0.00, 0.06] | 0.00% | [0.00, 0.00] | 0 |
| A5 | A3 + neural guidance | 59.58% | [58.95, 60.19] | 50.61% | [49.83, 51.37] | 791.2 |
| A6 | A5 + library daydreaming | 59.56% | [58.83, 60.25] | 50.61% | [49.82, 51.41] | 792.4 |
| A7 | A3 search + learned abstractions | 59.23% | [58.52, 59.93] | 50.39% | [49.64, 51.08] | 798.0 |
| A8 | Task-id memorization diagnostic | 0.88% | [0.71, 1.04] | 0.26% | [0.17, 0.35] | 0 |

A4 is the few-shot neural baseline. A8 is reported separately and is not a generalization baseline.

![Accuracy by arm](figures/01_accuracy_by_arm.png)

## 3. Primary paired comparisons

Paired differences are computed on identical task instances and grouped by seed. CIs are 95% paired bootstraps. Holm-Bonferroni correction is applied across the six primary ID tests.

| Comparison | Mean diff | SD | 95% CI | Cohen's dz | p | Holm p |
|---|---:|---:|---|---:|---:|---:|
| A1 vs A0 | +0.1795 | 0.0235 | [0.1697, 0.1893] | 7.643 | 0.0005 | 0.0030 |
| A2 vs A1 | −0.0052 | 0.0072 | [−0.0083, −0.0022] | −0.721 | 0.0005 | 0.0030 |
| A3 vs A2 | +0.0604 | 0.0165 | [0.0534, 0.0676] | 3.655 | 0.0005 | 0.0030 |
| A5 vs A3 | −0.0015 | 0.0088 | [−0.0051, 0.0024] | −0.170 | 0.3970 | 0.7940 |
| A6 vs A5 | −0.0002 | 0.0077 | [−0.0034, 0.0031] | −0.026 | 0.9150 | 0.9150 |
| A7 vs A3 | −0.0050 | 0.0075 | [−0.0081, −0.0018] | −0.667 | 0.0010 | 0.0030 |

![Paired differences](figures/08_paired_differences_ci.png)

Additional contrasts, Holm-corrected within this secondary family:

| Comparison | Mean ID diff | 95% CI | Holm p |
|---|---:|---|---:|
| A4 vs A3 | −0.5970 | [−0.6039, −0.5902] | 0.0020 |
| A4 vs A0 | −0.3623 | [−0.3669, −0.3576] | 0.0020 |
| A6 vs A3 | −0.0017 | [−0.0043, 0.0011] | 0.2320 |
| A7 vs A2 | +0.0554 | [0.0482, 0.0625] | 0.0020 |

A7 beats A2, but A7 does not beat A3. The A7–A2 gap is the deduplication and search-stack difference, not evidence that learned abstractions beat verified pair macros on the same search stack.

## 4. Hypothesis verdicts

| ID | Claim | Verdict | Evidence |
|---|---|---|---|
| H1 | Partial-credit search outperforms BFS | **Supported** | A1 − A0 = +17.95 pp ID, CI entirely above 0, Holm p = 0.003 |
| H2 | Verified compression improves on partial-credit search | **Failed** | A2 − A1 = −0.52 pp ID, CI entirely below 0, Holm p = 0.003 |
| H3 | Deduplication improves compute efficiency without reducing accuracy | **Supported** | A3 − A2 candidate evals = −123.9, CI [−131.5, −115.4]; ID accuracy rose by 6.04 pp |
| H4 | Neural guidance improves the best symbolic system | **Inconclusive** | A5 − A3 = −0.15 pp, CI [−0.51, 0.24] includes 0 |
| H5 | Daydreaming improves real-task performance | **Inconclusive** | A6 − A5 = −0.02 pp, CI [−0.34, 0.31] includes 0 |
| H6 | Learned abstractions outperform fixed macro compression | **Failed** | A7 − A3 = −0.50 pp, CI entirely below 0, Holm p = 0.003 |

H3 used the pre-registered efficiency rule: candidate evaluations must fall with a CI excluding zero, and ID accuracy must not be significantly worse. Both conditions held. Behavioral dedup also raised accuracy; that accuracy gain is reported, but the hypothesis itself was about efficiency.

## 5. Breakdowns

### Depth

ID exact accuracy falls sharply after depth 3 for BFS. Partial credit and dedup recover part of the deeper slice, and still leave most depth-7/8 tasks unsolved.

| Depth | A0 | A1 | A3 | A6 |
|---|---:|---:|---:|---:|
| 1 | 99.1% | 99.1% | 98.3% | 98.3% |
| 2 | 94.5% | 91.5% | 90.0% | 89.7% |
| 3 | 58.6% | 77.6% | 79.5% | 79.2% |
| 4 | 8.6% | 47.8% | 59.4% | 57.9% |
| 5 | 5.1% | 38.4% | 46.5% | 46.6% |
| 6 | 5.8% | 29.4% | 37.9% | 38.0% |
| 7 | 5.2% | 23.2% | 32.1% | 32.5% |
| 8 | 3.6% | 18.5% | 26.7% | 27.1% |

![Accuracy by depth](figures/02_accuracy_by_depth.png)

### DSL family

| DSL | A0 ID | A1 ID | A3 ID | A3 OOD |
|---|---:|---:|---:|---:|
| lists | 34.4% | 62.7% | 66.9% | 67.4% |
| arithmetic | 33.0% | 41.5% | 38.2% | 38.8% |
| strings | 40.0% | 61.1% | 66.6% | 38.0% |
| grids | 39.2% | 67.0% | 80.8% | 62.9% |
| fsm | 34.7% | 38.7% | 46.1% | 47.0% |

The aggregate A3 gain is not uniform. On arithmetic, A3 ID accuracy (38.2%) is below A1 (41.5%). Grids show the largest A3 gain. Strings keep a large ID–OOD gap.

![Accuracy by DSL](figures/03_accuracy_by_dsl.png)

### Structural conditions

Non-IID slices have 800 tasks each. `standard_iid` is the 10,000-task primary set.

| Condition | A1 ID | A2 ID | A3 ID | A6 ID | A7 ID |
|---|---:|---:|---:|---:|---:|
| standard_iid | 54.2% | 53.7% | 59.7% | 59.6% | 59.2% |
| unseen_compositions | 51.7% | 51.7% | 56.0% | 56.1% | 56.3% |
| no_idioms | 52.1% | 52.1% | 58.9% | 58.4% | 58.9% |
| high_idiom_reuse | 53.6% | 53.6% | 59.1% | 58.5% | 59.3% |
| longer_inputs | 55.1% | 55.1% | 62.0% | 61.5% | 62.0% |
| larger_values | 52.4% | 52.4% | 57.1% | 56.1% | 57.1% |
| cross_dsl | 53.0% | 53.0% | 61.0% | 60.4% | 60.9% |

On both `no_idioms` and `high_idiom_reuse`, A2 matches A1 exactly at the reported precision. Compression did not help when idioms were absent, and it also did not help when idioms were enriched. A3 remains above A1 in every condition. `unseen_compositions` is the weakest A3 slice (56.0% ID, 44.4% OOD).

![Accuracy by condition](figures/04_accuracy_by_condition.png)

## 6. Ablations

### A2 validation

| Variant | ID exact | OOD exact | Mean candidate evals |
|---|---:|---:|---:|
| Support-consistent only | 53.63% | 46.61% | 914.7 |
| Independently validated | 53.69% | 46.61% | 913.0 |

The 0.06 pp ID difference is smaller than the seed-level uncertainty. Independent validation did not produce a detectable accuracy change on this benchmark.

### A3 deduplication

| Variant | ID exact | OOD exact | Mean candidate evals | Mean duplicates removed |
|---|---:|---:|---:|---:|
| None | 53.69% | 46.61% | 913.0 | 0.0 |
| Syntactic | 53.71% | 46.62% | 911.9 | 2.7 |
| Behavioral probe | 59.73% | 50.81% | 789.1 | 663.9 |

Syntactic dedup barely fires. Behavioral dedup is the component that changes both compute and accuracy.

### A6 daydreaming controls

| Control | ID exact | OOD exact |
|---|---:|---:|
| none (A5) | 59.58% | 50.61% |
| random synthetic | 59.51% | 50.60% |
| library-generated (A6) | 59.56% | 50.61% |
| difficulty-controlled | 59.78% | 50.91% |

All four real-task rates sit inside a 0.3 pp band. Difficulty-controlled daydreaming is the highest point estimate, and that gap versus A5 is still far below the pre-registered 2 pp meaningful margin and was not a primary confirmatory test.

Guide next-symbol accuracy on verified support samples averaged 27.2% after real-task updates and 19.5% after library daydream updates. Daydreaming did not improve the recorded neural probe.

![Daydreaming controls](figures/07_daydreaming_before_after.png)

## 7. Compute

| Arm | Candidate evals | Wall ms | CPU ms | Peak RSS | Primitive ops | Neural evals |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 13,028,462 | 769,411 | 741,809 | 779 MB | 52,113,848 | 0 |
| A1 | 9,054,010 | 1,116,833 | 1,088,442 | 788 MB | 36,216,040 | 0 |
| A2 | 9,130,195 | 1,074,744 | 1,045,853 | 789 MB | 38,621,088 | 0 |
| A3 | 7,891,459 | 1,454,709 | 1,426,259 | 795 MB | 33,934,392 | 0 |
| A4 | 0 | 3,673,621 | 3,640,026 | 980 MB | 0 | 80,000 |
| A5 | 7,911,704 | 2,433,307 | 2,397,522 | 1,065 MB | 34,089,448 | 7,911,704 |
| A6 | 7,923,559 | 2,343,767 | 2,316,623 | 1,061 MB | 34,076,616 | 7,923,559 |
| A7 | 7,979,563 | 1,415,016 | 1,384,884 | 1,060 MB | 36,314,300 | 0 |
| A8 | 0 | 1,722,516 | 1,698,287 | 1,059 MB | 0 | 120,000 |

Wall and CPU times are sums over seed×DSL slices, not elapsed cluster time. A3 uses fewer candidate evaluations and primitive ops than A1/A2, and more wall time because behavioral probes execute programs. A5/A6 add neural scoring on every expansion and roughly double A3 wall time without an accuracy gain.

Accuracy versus budget, ID exact:

| Budget | A0 | A1 | A3 (seeds 0–3) |
|---|---:|---:|---:|
| 200 | 24.58% | 35.80% | 40.1% |
| 500 | 29.38% | 43.84% | 50.2% |
| 1,000 | 31.88% | 49.39% | 55.3% |
| 2,000 | 36.26% | 54.21% | 60.6% |

A0/A1 curves use trace truncation on all 10,000 tasks. Library arms were re-run at 200/500/1,000 on seeds 0–3, so their 2,000-budget point is the seeds 0–3 subset (A3 60.6%), not the full-set 59.73%.

![Accuracy vs compute](figures/05_accuracy_vs_compute.png)

Verified libraries grew over waves. Mean macro counts at wave 3: A2 3.45, A3 4.10, A7 6.63. Growth did not produce an A2 gain over A1.

![Library growth](figures/06_macro_library_growth.png)

## 8. Twelve required questions

1. **Does partial-credit search outperform BFS?**  
   Yes. A1 ID 54.21% vs A0 36.26% (+17.95 pp, CI [16.97, 18.93]). OOD shows the same direction (+14.44 pp).

2. **Does compression improve performance beyond partial-credit search?**  
   No. A2 is 0.52 pp worse than A1 on ID exact, and the CI excludes zero.

3. **Does compression still help when recurring idioms are absent?**  
   No. On `no_idioms`, A1 and A2 both score 52.1% ID. On `high_idiom_reuse`, both score 53.6%.

4. **Does deduplication improve compute efficiency?**  
   Yes, for behavioral dedup. Mean candidate evaluations fall from 913.0 to 789.1 (paired difference −123.9, CI [−131.5, −115.4]). Syntactic dedup does not.

5. **Can a proper neural few-shot model generalize to unseen tasks?**  
   Not in this frozen setup. A4 scores 0.03% ID and 0.00% OOD. That is a genuine support-conditioned transducer, not the v1 task-id model.

6. **Does neural guidance improve the best symbolic system?**  
   No demonstrated improvement. A5 − A3 = −0.15 pp, CI includes 0. Guidance also adds about 7.9 million neural evaluations and more wall time.

7. **Does daydreaming improve real-task performance?**  
   No demonstrated improvement. A6 − A5 = −0.02 pp, CI includes 0. The three synthetic controls are likewise indistinguishable from A5 at this sample size.

8. **Does learned abstraction discovery outperform fixed macro compression?**  
   Not against the best symbolic stack. A7 is 0.50 pp below A3. A7 is above A2, but A2 is not the strongest symbolic control.

9. **Which components improve OOD generalization?**  
   Partial credit (A1 vs A0, +14.44 pp) and behavioral dedup (A3 vs A2, +4.20 pp, Holm p = 0.003). Compression, guidance, daydreaming, and learned abstractions do not show an OOD gain over their immediate controls.

10. **What is the compute cost of each improvement?**  
    A1 reduces mean candidate evals versus A0 (905 vs 1,303) and raises wall time. A3 reduces candidate evals versus A2 and raises wall time because of behavioral probes. A5/A6 keep A3's candidate-eval count and add neural evaluations plus roughly 0.9–1.0 s extra wall time per slice-sum accounting. A4 spends the most CPU/wall time of the neural arms and solves almost nothing.

11. **Does the hybrid architecture outperform optimized symbolic search by a meaningful margin?**  
    No. A6 − A3 = −0.17 pp, CI [−0.43, 0.11]. The pre-registered meaningful margin was +2.0 pp with a CI excluding zero.

12. **Which components should be removed?**  
    Remove neural guidance, daydreaming, and the current A4 transducer from the production search stack. Do not keep pair-macro compression as an accuracy component. Learned abstractions can stay only as an experimental miner; they did not beat A3. Keep partial-credit search and behavioral deduplication.

## 9. Engineering decision table

| Component | Decision | Notes |
|---|---|---|
| A0 BFS exact match | Keep as baseline | Weak on depth ≥ 4; still the uninformed reference. |
| Partial-credit best-first | **Keep** | Only large, uniform accuracy gain. Helps every DSL, with smaller gains on arithmetic and fsm. |
| Verified pair macros | **Remove** as an accuracy feature | Failed H2 overall. No gain on `no_idioms` or `high_idiom_reuse`. Library still grows. |
| Independent macro validation | Keep if macros are kept | Support-only vs validated differed by 0.06 pp, within noise. Validation remains the safer default. |
| Syntactic dedup | **Remove** | Removes ~2.7 duplicates per task and does not change accuracy. |
| Behavioral dedup | **Keep** | Efficiency and accuracy gains. Costs extra wall time. Arithmetic is the exception: A3 ID 38.2% < A1 41.5%. |
| A4 support-conditioned transducer | **Redesign** | Implementation is a real few-shot model and still scores ~0%. Not usable as a solver. |
| Neural guidance | **Remove** | No accuracy gain; large neural-eval cost. |
| Daydreaming | **Remove** | Four controls match A5. Guide probe accuracy fell after library daydreams. |
| Learned abstractions | **Redesign** | More library growth than pair macros, but A7 < A3. |
| A8 task-id diagnostic | Keep as diagnostic only | 0.88% ID. Not a few-shot baseline. |
| Dual budget accounting | **Keep** | Candidate evals and wall time disagree: A3 is cheaper in evals and more expensive in wall time than A2. |

## 10. Negative and null results

- Macro compression failed to beat partial credit.
- Neural few-shot transduction failed to solve held-out tasks.
- Guidance and daydreaming produced null real-task effects.
- Learned abstractions failed to beat A3.
- The hybrid A6 system did not beat optimized symbolic A3.
- Depth 7–8 remains mostly unsolved even for A3 (32.1% and 26.7% ID).
- Strings OOD remains far below strings ID.

These outcomes are part of the result, not omitted pilots.

## 11. Reproducibility

```bash
python scripts/verify_phase3_benchmark.py
python scripts/run_phase4_full.py --workers 4
python reports/plots.py
pytest -v
```

Checkpoints live under `outputs/phase4_full/checkpoints/` and are omitted from git. Slim gzipped records, `statistics.json`, `metadata.json`, and the figures are the durable artifacts.
