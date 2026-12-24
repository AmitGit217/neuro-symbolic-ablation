# Neuro-Symbolic Ablation

Controlled experiments on whether neural guidance, synthetic daydreaming, partial-credit search, library compression, and learned abstractions improve compositional program discovery.

**Complexity is not evidence of intelligence.** Every added component has to earn its place in a matched ablation.

This repository contains:

1. **v1.0**, preserved unchanged under [`v1/`](v1/). Audit: [`docs/AUDIT-v1.md`](docs/AUDIT-v1.md).
2. **v2.0**, a frozen five-DSL benchmark and the Phase 4 nine-arm evaluation.

Start here for the verified v2.0 record:

- [`docs/AUDIT-v1.md`](docs/AUDIT-v1.md) — what v1.0 actually ran
- [`docs/BENCHMARK-v2-DISTRIBUTIONS.md`](docs/BENCHMARK-v2-DISTRIBUTIONS.md) — frozen 10,000-task distributions
- [`docs/PHASE4-FREEZE.md`](docs/PHASE4-FREEZE.md) — pre-registered Phase 4 protocol
- [`reports/FINAL_REPORT_v2.md`](reports/FINAL_REPORT_v2.md) — full evaluation, statistics, and hypothesis verdicts

## v1.0 historical record (corrected)

The original experiment lives in [`v1/experiment.py`](v1/experiment.py). Raw numbers live in [`v1/results.json`](v1/results.json). A full code-and-methodology audit is in [`docs/AUDIT-v1.md`](docs/AUDIT-v1.md).

### What v1.0 actually ran

| Arm | What the original README claimed | What `run_seed()` executed |
|---|---|---|
| 1 | Support-conditioned GRU transducer that reads 4 training examples | `run_arm1()` → `TaskNet` with **task-id embeddings**. Inference received a task id and a query. Support pairs were not model inputs. |
| 1r | Replay control of that transducer | Same `TaskNet`, with replay of earlier waves' train pairs |
| 2 | Uninformed BFS, exact match | `search_bfs` on the 4 train examples |
| 3 | Best-first partial credit + library compression | Second definition of `search_best_first` (child-scored partial credit minus a depth penalty) |
| 4 | Arm 3 + neural guide trained on previously solved tasks | Same search + `Guide`, trained on programs that only fitted the 4 train examples |
| 5 | Arm 4 + daydreaming | Arm 4 plus synthetic programs sampled from the library |

A `Transducer` class that *does* consume support pairs is defined in `v1/experiment.py`. `main()`, `run_seed()`, and `run_arm1()` never call it.

`search_best_first()` is defined twice in `v1/experiment.py`. Python keeps the second definition. The first is dead code.

### How to read the v1.0 0% neural number

v1.0 Arm 1 scored **0.0%** held-out task success on evaluation seeds 0–4. That arm was a **task-id memorization diagnostic**. It is **not** a support-conditioned few-shot neural transducer, and the 0% figure is **not** evidence against few-shot neural learning.

v1.0 also treated any program that fitted the four train examples as eligible for library compression and guide training. Those programs were not checked on independent validation examples.

v1.0 headline numbers (mean over seeds 0–4), copied from `v1/results.json` for the historical record:

| Arm | Overall ID solve | Notes |
|---|---:|---|
| 1. TaskNet memorization diagnostic | 0.0% | Task-id model; not few-shot transduction |
| 2. BFS exact match | 55.8% | Uninformed symbolic baseline |
| 3. Partial credit + library | 80.6% | Mixes partial credit and compression |
| 4. + neural guide | 81.4% | Guide trained on unverified train-fit programs |
| 5. + daydreaming | 81.1% | Same caveat as arm 4 |

Partial credit vs compression was separated only in a post-hoc diagnostic (79.2% partial credit alone vs 80.6% with compression). See `v1/results.json` and the original figures under `v1/`.

## v2.0 research question

> Can a system combining neural learning and symbolic search discover programs more accurately, generalize better, or use less computation than optimized symbolic search alone?

Pre-registered hypotheses H1–H6 are listed in the v2.0 specification. A hypothesis may fail. Interpretations stay fixed after results are seen.

### v2.0 arms

| Arm | Configuration | Purpose |
|---|---|---|
| A0 | BFS, exact-match | Symbolic baseline |
| A1 | Best-first, partial credit | Partial-credit contribution |
| A2 | A1 + verified macro compression | Compression contribution |
| A3 | A2 + search-state deduplication | Deduplication contribution |
| A4 | Support-conditioned neural transducer | Few-shot neural baseline |
| A5 | A3 + neural guidance | Guidance contribution |
| A6 | A5 + daydreaming | Daydreaming contribution |
| A7 | A3 search + learned abstractions | Abstraction contribution; independent of A2 pair macros |
| A8 | Task-id neural model | Memorization diagnostic only |

A8 is reported separately. It is not a few-shot generalization baseline.

## Phase 4 verified results

Frozen evaluation: 10,000 standard IID tasks, 20 seeds, candidate budget 2,000. Full write-up: [`reports/FINAL_REPORT_v2.md`](reports/FINAL_REPORT_v2.md).

| Arm | ID exact | OOD exact | Mean candidate evals |
|---|---:|---:|---:|
| A0 BFS | 36.26% | 32.31% | 1302.8 |
| A1 partial credit | 54.21% | 46.75% | 905.4 |
| A2 verified macros | 53.69% | 46.61% | 913.0 |
| A3 macros + behavioral dedup | 59.73% | 50.81% | 789.1 |
| A4 neural transducer | 0.03% | 0.00% | 0 |
| A5 A3 + guidance | 59.58% | 50.61% | 791.2 |
| A6 A5 + daydreaming | 59.56% | 50.61% | 792.4 |
| A7 learned abstractions | 59.23% | 50.39% | 798.0 |
| A8 memorization diagnostic | 0.88% | 0.26% | 0 |

| Hypothesis | Verdict |
|---|---|
| H1 partial credit beats BFS | Supported |
| H2 compression beats partial credit | Failed |
| H3 behavioral dedup improves efficiency | Supported |
| H4 neural guidance improves A3 | Inconclusive |
| H5 daydreaming improves real tasks | Inconclusive |
| H6 learned abstractions beat fixed macros | Failed |

The hybrid A6 system did not beat optimized symbolic A3 by the pre-registered 2 pp margin.

![ID and OOD accuracy by arm](reports/figures/01_accuracy_by_arm.png)

![Paired differences with 95% CIs](reports/figures/08_paired_differences_ci.png)

Reproduce the frozen evaluation:

```bash
python scripts/run_phase4_full.py --workers 4
python reports/plots.py
```

## Phase 3 layout

```text
benchmark/dsl/                 shared DSL interface and five families
benchmark/generators/          depth 1–8 generators and condition samplers
benchmark/splits/              four task splits plus condition tags
benchmark/dataset_builder.py   5 DSLs × 20 seeds × 100 tasks = 10,000 eval instances
configs/benchmark_v2_full.yaml frozen Phase 3 scale
scripts/verify_phase3_benchmark.py
docs/BENCHMARK-v2-DISTRIBUTIONS.md
```

Verify the frozen 10,000-task evaluation set:

```bash
python scripts/verify_phase3_benchmark.py
```

## Phase 2 layout

```text
arms/                    A0–A8 arm entry points
experiments/runner.py    unified runner, identical tasks/budgets, labeled pilot
neural/guidance.py       A5 score_expansion guide with anti-leakage training
neural/daydreaming.py    A6 synthetic tasks and four controls
neural/abstraction_model.py
                         A7 frequent variable-length abstraction mining
evaluation/statistics.py paired bootstrap, Holm correction, Cohen's dz
reports/generate_report.py
outputs/phase2_pilot/    PILOT — NOT FINAL BENCHMARK
```

Tune guidance weights on development seeds 100–104, then run the pilot:

```bash
python scripts/run_phase2_pilot.py
```

## Phase 1 layout

```text
configs/                 frozen YAML schema, budgets, per-arm configs
benchmark/               DSL, interpreter, deterministic generator, four data splits
search/                  single BFS, single best-first, dedup, JSON traces
library/                 verified macros, validation toggle, versioned hashes
neural/transducer.py     support-conditioned A4 (no task-id at inference)
neural/arm_08_memorization_control.py
                         A8 TaskNet diagnostic
evaluation/              common evaluator, metrics, resources, leakage guard, metadata
tests/                   pytest suite for Phase 1 acceptance criteria
scripts/smoke_phase1.py  tiny end-to-end smoke for A0–A4 and A8
v1/                      untouched v1.0 snapshot
docs/AUDIT-v1.md         Phase 0 audit
```

### Four logically separated data splits

| Split | Role |
|---|---|
| A. Meta-training tasks | Train A4 (and later A5). Disjoint task ids from development and evaluation. |
| B. Development tasks | Seeds 100–104. Hyperparameter and partial-credit weight selection only. |
| C. Independent validation examples | Separate from the 4 support examples and from final ID/OOD tests. A candidate must pass support **and** validation before it may enter the macro library. |
| D. Final evaluation examples | ID and OOD tests. Search, training, macro extraction, and daydreaming never read them. |

Final ID and OOD examples are evaluation-only.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Tests

```bash
pytest -v
```

## Phase 1 smoke check

Runs A0, A1, A2, A3, A4, and A8 on a tiny development seed and writes traces under `outputs/smoke/`:

```bash
python scripts/smoke_phase1.py
```

## Reproduce v1.0

```bash
cd v1
pip install -r requirements.txt
python experiment.py
```

## License

MIT License. Copyright (c) 2026 Amit Bar Gil. See [LICENSE](LICENSE).
