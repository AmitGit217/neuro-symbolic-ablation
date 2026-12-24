# Phase 2 controlled ablation (PILOT — NOT FINAL BENCHMARK)

**Status:** PILOT — NOT FINAL BENCHMARK. These numbers are a small end-to-end pilot on the original list DSL. They are not the Phase 4 10,000-task benchmark.

## Protocol

- Label: `PILOT — NOT FINAL BENCHMARK`
- Evaluation seeds: [0, 1, 2, 3, 4]
- Tasks per seed: 32
- Candidate-evaluation budget: 400
- Development seeds used for tuning: [100, 101, 102, 103, 104]
- Frozen guidance weights: `{'partial_credit': 1.0, 'complexity': 0.2, 'guidance': 0.4}`

## Arm metrics

| Arm | Role | ID exact | OOD exact | Support exact | Mean candidate evals |
|---|---|---:|---:|---:|---:|
| A0 | symbolic baseline | 51.2% | 50.6% | 53.8% | 229.8 |
| A1 | partial credit | 78.8% | 78.1% | 81.9% | 136.0 |
| A2 | verified macros | 78.1% | 77.5% | 81.2% | 137.5 |
| A3 | macros + dedup | 81.2% | 80.6% | 85.6% | 121.0 |
| A4 | neural baseline | 0.0% | 0.0% | 0.0% | 0.0 |
| A5 | A3 + guidance | 80.0% | 79.4% | 83.8% | 121.5 |
| A6 | A5 + daydreaming | 81.9% | 81.2% | 85.6% | 121.5 |
| A7 | learned abstractions | 80.6% | 80.0% | 84.4% | 120.7 |
| A8 | memorization diagnostic | 0.0% | 0.0% | 0.0% | 0.0 |

## Primary paired comparisons (ID exact, seed-grouped)

| Comparison | Mean diff | SD | 95% CI | Cohen's dz | p | Holm p |
|---|---:|---:|---|---:|---:|---:|
| A1 vs A0 | 0.275 | 0.068 | [0.225, 0.325] | 4.059 | 0.0010 | 0.0060 |
| A2 vs A1 | -0.006 | 0.014 | [-0.019, 0.000] | -0.447 | 0.6560 | 1.0000 |
| A3 vs A2 | 0.031 | 0.038 | [0.006, 0.062] | 0.816 | 0.0240 | 0.0960 |
| A5 vs A3 | -0.013 | 0.017 | [-0.025, 0.000] | -0.730 | 0.1380 | 0.4140 |
| A6 vs A5 | 0.019 | 0.017 | [0.006, 0.031] | 1.095 | 0.0180 | 0.0900 |
| A7 vs A3 | -0.006 | 0.034 | [-0.037, 0.019] | -0.183 | 0.8420 | 1.0000 |

## Dual budget accounting

| Arm | Candidate evals | Wall ms | CPU ms | Peak RSS bytes | Primitive ops | Neural evals |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 36766 | 665.0 | 664.9 | 813027328 | 147064 | 0 |
| A1 | 21759 | 1049.3 | 1049.3 | 825311232 | 87036 | 0 |
| A2 | 21996 | 1130.5 | 1130.3 | 837734400 | 89800 | 0 |
| A3 | 19366 | 1623.1 | 1622.8 | 850935808 | 79136 | 0 |
| A4 | 0 | 21117.6 | 46761.8 | 876023808 | 0 | 1280 |
| A5 | 19446 | 4851.3 | 7446.1 | 889421824 | 78768 | 19446 |
| A6 | 19446 | 5158.3 | 9213.7 | 903188480 | 79472 | 19446 |
| A7 | 19316 | 1339.7 | 1342.0 | 916176896 | 83288 | 0 |
| A8 | 0 | 3271.8 | 13066.2 | 919527424 | 0 | 1920 |

## Validation and deduplication ablations

- `A2_support_only`: ID exact 78.1%, OOD exact 77.5%
- `A2_validated`: ID exact 78.1%, OOD exact 77.5%
- `A3_dedup_none`: ID exact 78.1%, OOD exact 77.5%
- `A3_dedup_syntactic`: ID exact 78.1%, OOD exact 77.5%
- `A3_dedup_behavioral`: ID exact 81.2%, OOD exact 80.6%

## A6 daydreaming controls

- `A5_no_daydream`: ID exact 80.0%, OOD exact 79.4%
- `A6_random`: ID exact 81.9%, OOD exact 81.2%
- `A6_library`: ID exact 81.9%, OOD exact 81.2%
- `A6_difficulty_controlled`: ID exact 81.2%, OOD exact 80.6%

## Notes

- A4 is the support-conditioned neural baseline.
- A8 is a task-id memorization diagnostic and is not a few-shot baseline.
- A7 discovers variable-length abstractions and does not reuse A2 pair macros.
- Guidance weights were tuned on development seeds only and then frozen.
- PILOT — NOT FINAL BENCHMARK.
