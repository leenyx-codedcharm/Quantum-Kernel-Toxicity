# Dataset, Feature, and Existing Benchmark Audit

Audit date: 2026-12-07  
Repository branch inspected: `stage-2-herg-ltn-reconstruction`  
Python: 3.11.9; active audit environment RDKit runtime: 2026.09.1

This is a read-only inventory. Canonical processed datasets, frozen splits,
existing predictions, and model artifacts were not modified. The audit used
the current `.venv-rdkit2026` environment and inspected existing artifacts;
historical manifests retain the versions under which those artifacts were
originally generated.

## 1. Dataset inventory

### Canonical TDC datasets

| Dataset | Raw rows (negative / positive) | Curated rows (negative / positive) | Raw SMILES missing / exact duplicates | Curated missing SMILES / duplicate parents | Murcko scaffolds / acyclic rows | Clusters |
|---|---:|---:|---:|---:|---:|---:|
| hERG | 655 (204 / 451) | 553 (182 / 371) | 0 / 7 | 0 / 0 | 364 / 17 | 298 |
| hERG_Karim | 13,445 (6,727 / 6,718) | 10,824 (5,482 / 5,342) | 0 / 0 | 0 / 0 | 5,784 / 17 | 2,006 |
| DILI | 475 (239 / 236) | 474 (238 / 236) | 0 / 0 | 0 / 0 | 309 / 35 | 339 |

Raw TDC files use `Drug_ID`, `Drug` (SMILES), and `Y`; curated files use
`orig_id`, `smiles`, `inchikey`, `parent_key`, `scaffold`, `label`, and
`acyclic`. The source and processed files are present for all three datasets.
The existing read-only audit, [scripts/04_audit.py](../../scripts/04_audit.py),
passed: it checked source manifests, curation accounting, structures, the five
frozen splits, and cluster assignment coverage.

Curation logs record:

| Dataset | Same-parent merge groups | Logged merged source rows | Conflicting-label groups dropped | Logged conflict rows |
|---|---:|---:|---:|---:|
| hERG | 72 | 146 | 14 | 28 |
| hERG_Karim | 2,020 | 4,439 | 83 | 202 |
| DILI | 1 | 2 | 0 | 0 |

Processed canonical datasets have no repeated `parent_key` values. Blank
Murcko scaffolds correspond to acyclic molecules, not missing structures.
The hERG raw table has 39 repeated `Drug_ID` values; these are source-record
duplicates and should not be equated with the seven exact repeated SMILES.

### Frozen split structure and novelty distribution

Each canonical dataset has `scaffold_r0` through `scaffold_r4`, with
`train`, `val`, `test`, and positional `test_novelty` arrays. Split indices
refer to the unchanged processed CSV row positions. The measured partition
sizes are:

| Dataset | Split | Train | Validation | Test |
|---|---|---:|---:|---:|
| hERG | r0 | 397 | 45 | 111 |
| hERG | r1 | 393 | 49 | 111 |
| hERG | r2 | 396 | 45 | 112 |
| hERG | r3 | 397 | 45 | 111 |
| hERG | r4 | 397 | 45 | 111 |
| hERG_Karim | r0 | 7,790 | 869 | 2,165 |
| hERG_Karim | r1 | 7,791 | 867 | 2,166 |
| hERG_Karim | r2 | 7,792 | 867 | 2,165 |
| hERG_Karim | r3 | 7,790 | 869 | 2,165 |
| hERG_Karim | r4 | 7,756 | 863 | 2,205 |
| DILI | r0-r4 (each) | 341 | 38 | 95 |

Novelty boundaries are fixed by [configs/data.yaml](../../configs/data.yaml):
familiar `[0.0, 0.4]`, intermediate `(0.4, 0.6]`, novel `(0.6, 1.0]`.
Counts below are `n (positive / negative)` using the corresponding
`test_novelty` positions and processed labels.

| Dataset / split | Familiar | Intermediate | Novel |
|---|---:|---:|---:|
| hERG r0 | 21 (19 / 2) | 22 (15 / 7) | 68 (38 / 30) |
| hERG r1 | 27 (23 / 4) | 21 (16 / 5) | 63 (29 / 34) |
| hERG r2 | 26 (20 / 6) | 21 (12 / 9) | 65 (32 / 33) |
| hERG r3 | 25 (22 / 3) | 28 (20 / 8) | 58 (34 / 24) |
| hERG r4 | 37 (34 / 3) | 19 (13 / 6) | 55 (35 / 20) |
| hERG_Karim r0 | 1,416 (710 / 706) | 458 (236 / 222) | 291 (95 / 196) |
| hERG_Karim r1 | 1,416 (756 / 660) | 459 (229 / 230) | 291 (86 / 205) |
| hERG_Karim r2 | 1,386 (800 / 586) | 435 (189 / 246) | 344 (119 / 225) |
| hERG_Karim r3 | 1,411 (685 / 726) | 418 (209 / 209) | 336 (100 / 236) |
| hERG_Karim r4 | 1,409 (765 / 644) | 448 (220 / 228) | 348 (167 / 181) |
| DILI r0 | 3 (3 / 0) | 18 (7 / 11) | 74 (23 / 51) |
| DILI r1 | 9 (6 / 3) | 21 (10 / 11) | 65 (29 / 36) |
| DILI r2 | 11 (6 / 5) | 22 (16 / 6) | 62 (36 / 26) |
| DILI r3 | 5 (2 / 3) | 17 (5 / 12) | 73 (22 / 51) |
| DILI r4 | 5 (3 / 2) | 19 (11 / 8) | 71 (35 / 36) |

Most hERG and DILI novelty bins are too small or class-skewed for stable
stratified performance claims. For hERG_Karim, bins have materially better
class support; report counts and uncertainty for every bin regardless.

### DILIrank 2.0

Files exist locally under `data/raw/`. The FDA-original table has 1,336 rows:
982 rows have binary labels (414 negative, 568 positive), while 354 have
missing/ambiguous `Y`. The mapped `dilirank2.csv` has 886 rows (350 negative,
536 positive), all with nonblank SMILES and no invalid structures in the
read-only parse. Project standardization yields 861 distinct parent keys,
25 duplicate-parent groups, and two parent groups with conflicting labels.
No DILIrank split or cluster assignment is present. The additional 96-row
difference between the binary-labelled original rows and mapped model-ready
rows is not fully reconciled in this audit; do not assume all omitted rows
were ambiguous.

## 2. Molecular feature inventory

| Representation | Existing files / coverage | Dimensions and missingness | Method and fit status |
|---|---|---|---|
| ECFP4 / Morgan | `data/processed/features/hERG_Karim/ecfp4_2048.npz`; all 10,824 curated molecules | 2,048 bits, `uint8`; no missing values; ordered `mol_ids` array | Radius 2, chirality enabled, RDKit Morgan generator. Generated molecule-wise; no fitted preprocessing. |
| RDKit 2D descriptors | `data/processed/features/hERG_Karim/rdkit_descriptors.csv`; all 10,824 | 14 columns, no missing/non-finite values | Fixed descriptors listed in `feature_manifest.json` (molecular weight, logP, TPSA, counts, charge, etc.); no fitted preprocessing. |
| Combined structural input | Produced by the baseline runner from ECFP4 + the 14 descriptors | 2,062 input columns before model-specific use | Existing Random Forest and LightGBM runs evaluate it. Tree models do not fit scaling; this is not a learned transformation. |
| MACCS | No MACCS feature file or generation implementation found in the inspected source/config/results | Not available | Would need a new, separately named feature output and documented generation method. |
| xTB electronic descriptors | `results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_coverage_5splits_1024/qm_descriptors.csv` | 9,736 unique molecule IDs, 11 scientific numeric descriptor columns plus metadata; successful rows have no missing/non-finite numeric values | GFN2-xTB 6.8.0, RDKit ETKDGv3. The manifest requested 9,780 structures, recorded 9,736 successful/cached and 44 failures, and status `failed`; runtime was 11,478.7 seconds. This is partial coverage, not a complete classical feature matrix. |
| Chemprop / MolFormer input tables | `chemprop_input.csv`, `molformer_input.csv` in the hERG_Karim feature directory | Input tables exist; they are not saved learned embeddings or trained model results | Do not count these input exports as trained Chemprop/MolFormer models. |

The feature and baseline manifests were generated under Python 3.11.9,
NumPy 1.26.4, pandas 2.2.3, and RDKit 2022.09.5. The currently verified
environment is Python 3.11.9, NumPy 2.4.6, pandas 3.1.0, and RDKit
2026.9.1. Existing matrices and metrics were not regenerated; this software
version mismatch must be accounted for when reproducing or extending them.

Existing tree baselines use precomputed features and do not fit a scaler,
imputer, or PCA. The Tanimoto SVM uses binary fingerprints and a
training-only out-of-fold margin calibration procedure. Existing quantum
pilot/QRC code includes train-fitted scaling/PCA for its own matched-input
experiments; that does not establish a classical model benchmark for every
representation.

## 3. Existing model inventory

The reusable classical implementation is
[src/qktox/baselines.py](../../src/qktox/baselines.py), configured by
[configs/classical_baselines.yaml](../../configs/classical_baselines.yaml)
and launched by
[scripts/08_train_classical_baselines.py](../../scripts/08_train_classical_baselines.py).
It implements and has run:

| Model family | Implemented as standalone baseline | Trained on five hERG_Karim splits | Saved molecule predictions and metrics |
|---|---:|---:|---:|
| Random Forest | Yes | Yes; descriptors, fingerprints, combined | Yes |
| LightGBM | Yes | Yes; descriptors, fingerprints, combined | Yes |
| Tanimoto-SVM | Yes | Yes; fingerprints | Yes |
| Logistic Regression | No standalone raw-feature baseline found | No | No |
| Extra Trees | No | No | No |
| RBF-SVM | No standalone raw-feature baseline found; RBF readouts occur in exploratory QRC code | No practical raw-feature suite | No practical raw-feature suite |
| MLP | No standalone implementation found | No | No |
| Class-prior control | No | No | No |
| Chemprop | No trained model found; package not installed in the verified environment | No | No |

Logistic Regression also appears as the Tanimoto-SVM probability calibrator
and in exploratory reservoir/readout code. It should not be classified as an
independently benchmarked raw-feature Logistic Regression model. Experimental
QRC, quantum-kernel, and QM-hybrid results exist, but those are not substitutes
for the missing practical classical model families.

The saved full five-repeat evaluation contains seven model/representation
combinations and validation-selected settings. From
`results/reports/herg_karim/complete_metric_comparison.csv`, the strongest
historical AUROC is Random Forest + combined input: mean 0.8759, descriptive
95% t interval 0.8599–0.8918; its positive-class F1 mean is 0.7833 (interval
0.7560–0.8105). Tanimoto-SVM has AUROC 0.8605 (0.8460–0.8750); LightGBM
combined has AUROC 0.8616 (0.8442–0.8790). These are existing results, not
newly rerun estimates. The five repeated scaffold test sets share molecules;
the intervals are descriptive and are not superiority tests.

The existing baseline runner selects candidate settings by validation AUROC
and thresholds by validation balanced accuracy. The repository-wide protocol
also calls for scaffold-grouped CV on training data, while the detailed
baseline configuration selects using the provided validation partition.
This discrepancy must be resolved explicitly before any new test-set results
are generated.

## 4. Prediction-file inventory

There are 84 CSV artifacts under `results/` matching the project prediction
schema (`mol_id,y_true,p_pred`) outside report aggregates:

- 42 under `results/herg_karim/` (five-repeat and pilot classical predictions).
- 36 under quantum-benchmark results.
- 6 under quantum-fidelity results.

All 84 lack a `smiles` column. Across 99,374 rows, the audit found no duplicate
IDs within prediction files, unresolved IDs against the canonical processed
tables, or `y_true` disagreements with the label at the row encoded by
`mol_id`. The IDs therefore support a deterministic traceable join to the
processed table, but those historical prediction files themselves are not
self-contained with respect to molecular structures. The aggregate
`results/reports/herg_karim/advanced_analysis_inputs.csv` is not a single
prediction file and contains repeated molecule IDs across model/split rows.

Existing metric tables and figures include
`results/classical_baselines/herg_karim/full/aggregate_results.csv`,
`per_split_results.csv`, `tuning_trials.csv`, and
`results/reports/herg_karim/complete_metric_comparison.csv`,
`per_split_metrics.csv`, confusion matrices, and visualizations. They are
historical outputs and will remain untouched.

## 5. SMILES integrity

Canonical processed datasets have one row per `parent_key`; their `smiles`
values are nonmissing and unique in the current tables. For all 84
machine-readable prediction files, `mol_id` mapped to the intended processed
row and `y_true` matched that row's `label`. No prediction file included
SMILES, so there were no embedded prediction SMILES to compare or incorrect
SMILES joins to identify. Future outputs should join structures by parsed
dataset key and row index, never by row order after a sort, and should include
`mol_id` and `smiles`.

No reusable generic reporting join was found in the inspected source.
`feature_generation.py` creates stable IDs and maintains molecule metadata;
it can inform a future join but does not itself provide the requested
general-purpose prediction-table enrichment utility.

## 6. External dataset availability and overlap

### Files actually present

- **DILIrank 2.0:** mapped local files in `data/raw/`, as described above.
- **Karim External Test-1:** `experiments/herg_ltn_replication/data/external/external_test_set_pos.csv`; 44 rows, 30 positive and 14 negative, with SMILES.
- **hERG-70:** `experiments/herg_ltn_replication/data/external/eval_set_herg_70.csv`; 473 rows, with SMILES and pIC50. Applying the strict paper-style rule `pIC50 > 5` gives 229 positive and 244 negative. There are 35 records exactly at pIC50=5. Existing supplied Morgan/CDK labels use `pIC50 >= 5`, giving 264 positives; this boundary discrepancy must be handled before any external model scoring.
- **hERG-LTN / UniHerg processed table:** local `final-herg.csv`, `final-herg-split.csv`, and `unigherg_db_reconstructed.csv` are present under `experiments/herg_ltn_replication/data/`. The reconstructed table has 20,409 rows (9,826 blockers, 10,583 non-blockers). Its source audit says per-row source attribution and raw IC50 measurements are unavailable; its supplied split is 80/20, not the paper's stated 90/10. It is a reconstruction of processed tables, not a raw-source rebuild.
- **Arab development set and Arab 0.6/0.7 external sets:** no corresponding files were found in the repository. Do not equate the local hERG-70 table with Arab's 0.7 set without source-level verification.

The official [Zenodo record 8359714](https://zenodo.org/records/8359714)
was checked after the local inventory. It is version 5, marked open access
under CC-BY-4.0, and lists `dataset.rar` at 739,019 bytes (plus a 1.8 MB
source-composition image). The record describes separate development,
≤0.6-similarity external, and ≤0.7-similarity external files for each ion
channel, with pIC50 labels. The archive was not downloaded, so actual hERG row
counts, label mapping, and overlap remain unverified and require the approved
download before use.

Direct RDKit Murcko scaffold counts from the external-table SMILES, without
applying project standardization, are: UniHerg reconstruction 8,990 nonempty
scaffolds / 36 acyclic rows; DILIrank2 587 / 59; External Test-1 39 / 3; and
hERG-70 325 / 9. None has a corresponding cluster-assignment file. UniHerg
has supplied train/test and CV-fold fields, which are not scaffold clusters.

The external hERG files above are sourced from the local hERG-LTN artifact
collection. The available local data-card inventory records repository,
commit, file names, Google Drive IDs, and displayed sizes, but not a licence.
Licensing/redistribution terms remain unverified. No external files were
downloaded during this audit.

### Parent-key overlap

Using the project's `standardise` function and first InChIKey block, current
local-data overlap counts are:

| Dataset pair | Shared unique parent keys |
|---|---:|
| hERG / hERG_Karim | 413 |
| hERG / DILI | 92 |
| hERG_Karim / DILI | 104 |

External overlap with local processed datasets (unique matching parent keys;
record counts can be higher because of multiple source rows per parent):

| External set | Records | Unique external parent keys | hERG_Karim overlap keys / matching records | Clean records by hERG_Karim parent key |
|---|---:|---:|---:|---:|
| Karim External Test-1 | 44 | 43 | 41 / 42 | 2 |
| hERG-70 | 473 | 462 | 218 / 221 | 252 |
| DILIrank 2.0 | 886 | 861 | 205 / 215 | 671 |

These are identity-overlap counts, not clean-set performance results. They
show that the 44-row External Test-1 has only two records with parent keys
not found in local hERG_Karim, making any overlap-free estimate very
uncertain. Standardization also reveals duplicate-parent and label-conflict
groups: External Test-1 has one duplicate group and no conflicting group;
hERG-70 has 11 duplicate groups and one conflicting group under the strict
`pIC50 > 5` rule; DILIrank has 25 duplicate groups and two conflicting groups.
Any external clean-set definition and conflict handling must be fixed before
scoring.

Existing hERG-LTN identity audits separately compare its external sets with
the 20,409-row reconstructed UniHerg table. For parent-key matches, those
artifacts record 66 matched pairs for External Test-1 and 441 for hERG-70;
these are not the same comparison as overlap against the local hERG_Karim
training dataset.

## 7. Methodological risks and gaps

1. Existing classical evaluation covers only hERG_Karim and three model
   families. Logistic Regression, Extra Trees, standalone RBF-SVM, MLP,
   class-prior control, MACCS, and practical xTB-augmented models have no
   verified results.
2. The detailed baseline uses validation AUROC for tuning, while the
   registered protocol also specifies grouped CV on training data. Resolve
   this before any expanded final-test evaluation.
3. Historical ECFP4/descriptors were generated with RDKit 2022.09.5; the
   active environment is 2026.9.1. Do not silently mix regenerated and saved
   matrices.
4. The 14 RDKit descriptors are not scaled or imputed in the existing tree
   baselines. This is not necessarily a problem for trees, but new
   scale-sensitive models require train-only preprocessing and coverage
   checks.
5. The xTB coverage run took over three hours, failed 44 of 9,780 requested
   calculations, and is not full-dataset coverage. A new full calculation
   would require a runtime estimate and explicit approval.
6. Every existing prediction artifact lacks SMILES. Future output generation
   needs an identity-safe join and schema tests.
7. hERG-70 has a 35-record threshold-boundary discrepancy (`>` versus `>=`)
   between the paper-style rule and supplied feature labels.
8. External hERG test collections have substantial parent-key overlap with
   local hERG_Karim. The 44-record set leaves only two non-overlapping
   records; hERG-70 leaves 252 records before resolving duplicate/conflicting
   parents.
9. External artifact licences are not recorded in the local data card.
   Verify before redistribution or downloading further copies.
10. DILIrank's mapped file has duplicate/conflicting standardized parent
    groups and no frozen external split; it must stay external and its
    handling must be predeclared.
11. Small hERG and DILI novelty bins lack adequate class counts for many
    repeats; avoid unsupported per-bin conclusions.

## 8. Recommended experiment order

1. Preserve current checksums and add identity/SMILES traceability to new
   outputs only; do not edit processed inputs or existing predictions.
2. Record an explicit protocol amendment resolving grouped-CV versus
   validation-partition selection, equal tuning budgets, model grids,
   representation scope, and thresholds before expanding the benchmark.
3. Establish version-consistent, separately written feature artifacts for
   ECFP4, RDKit descriptors, and MACCS. Validate IDs, dimensions, and
   train-only transformations; do not overwrite the existing feature files.
4. Benchmark the additional practical classical families on hERG_Karim
   first, using locked configurations and the five existing splits. Include
   the three already evaluated families as references and save predictions,
   sidecars, metrics, and figures in the new paper-replication output tree.
5. Extend to hERG and DILI only with explicit small-sample handling and
   pooled-repeat uncertainty. Do not claim stable novelty-bin performance
   where either class has inadequate support.
6. For external validation, first resolve the hERG-70 cutoff, duplicate and
   conflict treatment, licences, and overlap rules. Score frozen models
   without external retuning and report both original and overlap-clean
   results with sample/class counts.
7. Consider xTB only as a separate optional track after coverage, failures,
   runtime, and molecule-ID alignment are accepted; do not infer general
   utility from the current partial feature cohort.

## Audit commands

```powershell
.\.venv-rdkit2026\Scripts\python.exe scripts\04_audit.py
.\.venv-rdkit2026\Scripts\python.exe -m pytest -q
```

Validation performed for this audit: `scripts/04_audit.py` passed for all
three configured datasets, frozen splits, and cluster assignments;
`python -m pytest -q` completed with 64 passed, 2 skipped, and 0 failed
(exit code 0).

No model was trained, no dataset downloaded, and no existing source, feature,
split, prediction, or report file was modified during this audit.
