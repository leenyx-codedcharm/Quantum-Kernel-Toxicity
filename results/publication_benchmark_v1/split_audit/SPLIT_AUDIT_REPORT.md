# Scaffold Split Audit - hERG-Karim

Generated: 2026-12-13T06:45:56.372316+00:00

## Anchor

- Curated dataset: `data/processed/herg_karim.csv`
  SHA-256 `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` (10824 rows).
- Frozen splits: `data/splits/herg_karim_scaffold.json`
  SHA-256 `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3`.

Split indices are **positional** indices into the curated CSV in the documented sort order. They are valid only against this dataset hash; the dataset and the splits must always be used together.

## Partition audit

| Split | Train | Val | Test | Total | Train pos frac | Test pos frac | Row overlap | Identity leak | Parent leak | Scaffold leak | Leak free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| scaffold_r0 | 7790 | 869 | 2165 | 10824 | 0.4956 | 0.4808 | 0 | 0 | 0 | 0 | True |
| scaffold_r1 | 7791 | 867 | 2166 | 10824 | 0.4889 | 0.4945 | 0 | 0 | 0 | 0 | True |
| scaffold_r2 | 7792 | 867 | 2165 | 10824 | 0.4895 | 0.5118 | 0 | 0 | 0 | 0 | True |
| scaffold_r3 | 7790 | 869 | 2165 | 10824 | 0.4991 | 0.4591 | 0 | 0 | 0 | 0 | True |
| scaffold_r4 | 7756 | 863 | 2205 | 10824 | 0.4804 | 0.5224 | 0 | 0 | 0 | 0 | True |

**Identity leak** counts full InChIKeys shared between the test set and the train or validation set. **Parent leak** counts InChIKey first blocks (connectivity only, stereochemistry-insensitive). **Scaffold leak** counts shared Bemis-Murcko scaffold groups, with acyclic molecules treated as singleton groups exactly as the split builder does.

## Novelty of the test partitions

Predeclared novelty bins against the corresponding training set (Tanimoto nearest-neighbour distance):

| Split | Familiar (0.0-0.4) | Intermediate (0.4-0.6) | Novel (0.6-1.0) | Mean novelty |
|---|---:|---:|---:|---:|
| scaffold_r0 | 1408 | 454 | 303 | 0.3592 |
| scaffold_r1 | 1411 | 457 | 298 | 0.3622 |
| scaffold_r2 | 1375 | 441 | 349 | 0.3683 |
| scaffold_r3 | 1407 | 414 | 344 | 0.3646 |
| scaffold_r4 | 1404 | 448 | 353 | 0.3681 |

## Independence of the five partitions

**The five frozen partitions r0-r4 are five different experimental split definitions over the same 10,824 molecules, not five independent datasets.** Their test sets overlap heavily:

| Pair | Shared test molecules | Test Jaccard | Train Jaccard |
|---|---:|---:|---:|
| scaffold_r0 vs scaffold_r1 | 450 | 0.1159 | 0.5640 |
| scaffold_r0 vs scaffold_r2 | 481 | 0.1250 | 0.5719 |
| scaffold_r0 vs scaffold_r3 | 442 | 0.1137 | 0.5646 |
| scaffold_r0 vs scaffold_r4 | 480 | 0.1234 | 0.5654 |
| scaffold_r1 vs scaffold_r2 | 402 | 0.1023 | 0.5533 |
| scaffold_r1 vs scaffold_r3 | 430 | 0.1102 | 0.5584 |
| scaffold_r1 vs scaffold_r4 | 460 | 0.1176 | 0.5563 |
| scaffold_r2 vs scaffold_r3 | 433 | 0.1111 | 0.5693 |
| scaffold_r2 vs scaffold_r4 | 449 | 0.1145 | 0.5617 |
| scaffold_r3 vs scaffold_r4 | 442 | 0.1125 | 0.5649 |

Mean test-set Jaccard across the ten pairs: **0.1146** (max 0.1250).

Consequences, applied throughout this benchmark:

1. Per-split results are reported individually; the across-split spread is a **partition-stability** measure, not an independent-replicate standard error.
2. Paired model comparisons are performed on **molecule-level paired predictions within a single partition**, which is the only pairing that is statistically valid here.
3. No claim of five independent replications is made.

## Distinction from inner cross-validation

Five-fold `StratifiedGroupKFold` inside a training partition is an **internal model-selection procedure** used to choose hyperparameters. It is a different object from the frozen r0-r4 partitions and the two are never conflated: the inner CV never sees validation or test labels, and the frozen partitions are never used for hyperparameter selection.
