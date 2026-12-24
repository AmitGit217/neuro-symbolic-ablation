# BENCHMARK v2 distributions (Phase 3, frozen)

This document records the verified Phase 3 multi-DSL benchmark.
Phase 4 results are in [`reports/FINAL_REPORT_v2.md`](../reports/FINAL_REPORT_v2.md).

- Dataset hash: `4e7e9da4a009a3345498b907d7963dc6d1561e63ba974d37ffa8f831398ec7b1`
- Evaluation tasks: **10000**
- DSL families: lists, arithmetic, strings, grids, fsm
- Evaluation seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
- Tasks per DSL per evaluation seed: 100

## Split sizes

- Meta-train: 240
- Development (seeds 100–104): 400
- Independent validation: 240
- Evaluation: 10000

## Evaluation counts by DSL

| DSL | Tasks |
|---|---:|
| arithmetic | 2000 |
| fsm | 2000 |
| grids | 2000 |
| lists | 2000 |
| strings | 2000 |

## Evaluation counts by depth

| Depth | Tasks |
|---|---:|
| 1 | 1300 |
| 2 | 1300 |
| 3 | 1300 |
| 4 | 1300 |
| 5 | 1200 |
| 6 | 1200 |
| 7 | 1200 |
| 8 | 1200 |

## Evaluation counts by seed

| Seed | Tasks |
|---|---:|
| 0 | 500 |
| 1 | 500 |
| 2 | 500 |
| 3 | 500 |
| 4 | 500 |
| 5 | 500 |
| 6 | 500 |
| 7 | 500 |
| 8 | 500 |
| 9 | 500 |
| 10 | 500 |
| 11 | 500 |
| 12 | 500 |
| 13 | 500 |
| 14 | 500 |
| 15 | 500 |
| 16 | 500 |
| 17 | 500 |
| 18 | 500 |
| 19 | 500 |

## Condition slices

The 10,000 evaluation tasks use `standard_iid`. Additional condition
generators are verified on deterministic slices and tagged explicitly.

### `cross_dsl`

- Tasks: 40
- By DSL: {'arithmetic': 8, 'fsm': 8, 'grids': 8, 'lists': 8, 'strings': 8}
- By depth: {'1': 5, '2': 5, '3': 5, '4': 5, '5': 5, '6': 5, '7': 5, '8': 5}
- Idiom rate by DSL: {'arithmetic': 0.125, 'fsm': 0.125, 'grids': 0.125, 'lists': 0.25, 'strings': 0.0}

### `high_idiom_reuse`

- Tasks: 40
- By DSL: {'arithmetic': 8, 'fsm': 8, 'grids': 8, 'lists': 8, 'strings': 8}
- By depth: {'1': 5, '2': 5, '3': 5, '4': 5, '5': 5, '6': 5, '7': 5, '8': 5}
- Idiom rate by DSL: {'arithmetic': 0.875, 'fsm': 0.875, 'grids': 0.875, 'lists': 0.875, 'strings': 0.875}

### `larger_values`

- Tasks: 40
- By DSL: {'arithmetic': 8, 'fsm': 8, 'grids': 8, 'lists': 8, 'strings': 8}
- By depth: {'1': 5, '2': 5, '3': 5, '4': 5, '5': 5, '6': 5, '7': 5, '8': 5}
- Idiom rate by DSL: {'arithmetic': 0.0, 'fsm': 0.125, 'grids': 0.0, 'lists': 0.0, 'strings': 0.0}

### `longer_inputs`

- Tasks: 40
- By DSL: {'arithmetic': 8, 'fsm': 8, 'grids': 8, 'lists': 8, 'strings': 8}
- By depth: {'1': 5, '2': 5, '3': 5, '4': 5, '5': 5, '6': 5, '7': 5, '8': 5}
- Idiom rate by DSL: {'arithmetic': 0.125, 'fsm': 0.0, 'grids': 0.125, 'lists': 0.0, 'strings': 0.0}

### `no_idioms`

- Tasks: 40
- By DSL: {'arithmetic': 8, 'fsm': 8, 'grids': 8, 'lists': 8, 'strings': 8}
- By depth: {'1': 5, '2': 5, '3': 5, '4': 5, '5': 5, '6': 5, '7': 5, '8': 5}
- Idiom rate by DSL: {'arithmetic': 0.0, 'fsm': 0.125, 'grids': 0.0, 'lists': 0.125, 'strings': 0.0}

### `unseen_compositions`

- Tasks: 40
- By DSL: {'arithmetic': 8, 'fsm': 8, 'grids': 8, 'lists': 8, 'strings': 8}
- By depth: {'2': 10, '3': 5, '4': 5, '5': 5, '6': 5, '7': 5, '8': 5}
- Idiom rate by DSL: {'arithmetic': 0.125, 'fsm': 0.125, 'grids': 0.0, 'lists': 0.125, 'strings': 0.0}

## Leakage

Task ids and example inputs are disjoint across meta-train, development,
independent validation, and evaluation, for every DSL family.
Unseen-composition bigram overlap with meta-train: 0.

## Idiom rates on standard IID evaluation

- `arithmetic`: 0.053
- `fsm`: 0.120
- `grids`: 0.067
- `lists`: 0.102
- `strings`: 0.072
