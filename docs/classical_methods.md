# Classical machine learning methods and results

## The nine model families

All nine are implemented in the tiered benchmark driver
`scripts/30_run_classical_tiered.py`, with the reusable logic in
`src/qktox/classical_benchmark.py` and `src/qktox/classical_v2.py`.

| Model | Family | Why it is here |
|---|---|---|
| **Random Forest** | Bagged decision trees | The strongest classical baseline in this project and the locked selection. |
| **Extra Trees** | Extremely randomised trees | A close cousin of Random Forest with additional split randomness; tests whether the extra variance helps. |
| **LightGBM** | Gradient-boosted trees | Leaf-wise boosting, typically faster and stronger on tabular data than scikit-learn's Gradient Boosting. |
| **Gradient Boosting** | Boosted decision trees | The scikit-learn reference implementation of boosting. |
| **Logistic Regression** | Linear, L1/L2/elastic-net | The interpretable reference point. It is also the closest classical analogue of a VQC's linear readout, which makes it the right control for the quantum arm. |
| **RBF-SVM** | Kernel, Gaussian | The standard strong kernel baseline. **Never run** — deprioritised for compute reasons (see [what has not been evaluated](#what-has-not-been-evaluated)). |
| **Tanimoto-SVM** | Kernel, molecular similarity | The chemically appropriate kernel: the Tanimoto coefficient on Morgan fingerprints. |
| **MLP** | Feed-forward neural network | The neural-network control, showing what a flexible non-linear model buys on this data. |
| **Class-prior control** | None | Predicts the training prevalence for every molecule. It is the floor: AUROC 0.5000, F1 0.0000. Any model that cannot beat it has learned nothing. |

---

## The results

### Table A — best candidate per model, with the split named

Each row is the best candidate for that model family **on one frozen split**,
averaged over the 5 inner scaffold-grouped folds of that split's training
partition. The split is named because it matters: these are not means across the
five splits.

| Model | Representation | Split | Candidate | Positive F1 | AUROC |
|---|---|---|---:|---:|---:|
| `random_forest` | `ecfp4_rdkit_2d_14` | `scaffold_r1` | 9 | 0.7590 | 0.8565 |
| `extra_trees` | `ecfp4_rdkit_2d_14` | `scaffold_r1` | 5 | 0.7504 | 0.8481 |
| `lightgbm` | `ecfp4_rdkit_2d_14` | `scaffold_r2` | 11 | 0.7539 | 0.8466 |
| `tanimoto_svm` | `ecfp4_2048` | `scaffold_r0` | 9 | 0.7544 | 0.8364 |
| `gradient_boosting` | `ecfp4_rdkit_2d_14` | `scaffold_r1` | 4 | 0.7204 | 0.8190 |
| `mlp` | `ecfp4_rdkit_2d_14` | `scaffold_r3` | 5 | 0.7319 | 0.8054 |
| `logistic_regression` | `ecfp4_rdkit_2d_14` | `scaffold_r3` | 3 | 0.7232 | 0.7960 |

> **Important caveat on Gradient Boosting.** Its candidate 4 carries
> `selected_by_cv = False` on **every** split. Its figures are a
> best-by-AUROC exploration, not a CV-locked selection. The other six families
> do have a CV-selected candidate on the split shown.

Source: `results/publication_benchmark_v1/RESUME_PROGRESS_REPORT.md` §"Model
ranking (best candidate per model)" and the per-tier reports under
`results/publication_benchmark_v1/classical/tiers/`.

### Table B — pooled over all five partitions

Only the three families that completed every candidate at every fold on all
five partitions can be pooled.

| Model | Representation | Partitions | Mean F1 | Mean AUROC | AUROC spread |
|---|---|---:|---:|---:|---:|
| `random_forest` | `ecfp4_rdkit_2d_14` | 5 | 0.7560 | 0.8511 | 0.0115 |
| `lightgbm` | `ecfp4_rdkit_2d_14` | 5 | 0.7550 | 0.8449 | 0.0043 |
| `extra_trees` | `ecfp4_rdkit_2d_14` | 5 | 0.7487 | 0.8409 | 0.0126 |
| `class_prior` | none | 5 | 0.0000 | 0.5000 | 0.0000 |

Source: `results/publication_benchmark_v1/RESUME_PROGRESS_REPORT.md` §"Pooled
over the partitions that completed".

### The two figures are different measurements

Table A and Table B answer different questions. Table A is the *ceiling* for a
model family: the best single partition, which flatters the model. Table B is
the *typical* performance across all five partitions, which is the honest
headline for a benchmark. A model family that appears only in Table A has not
been demonstrated to work consistently across scaffold assignments.

### The earlier Random Forest figure

The earlier reported Random Forest result of **0.7630 ± 0.0158** (positive F1)
is a *different* measurement and should not be confused with either table
above. It is the tier-1 candidate 0 result on `scaffold_r0` specifically:

| Configuration | F1 | AUROC |
|---|---|---|
| `random_forest`, candidate 0, `scaffold_r0` — `class_weight: null, min_samples_leaf: 1, n_estimators: 300` | 0.7630 ± 0.0158 | 0.8500 ± 0.0103 |

Source: `results/publication_benchmark_v1/classical/tiers/tier1_trees/BENCHMARK_TABLE.md`
row 5. The ± value is the spread across the 5 inner folds of that one split.

### The locked model selection

Before any test label was read, the model selection was recorded in
`results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json`:

| Field | Value |
|---|---|
| Status | `locked` |
| Selected model | `random_forest` |
| Representation | `ecfp4_rdkit_2d_14` |
| Candidate index | 9 |
| Mean inner-CV AUROC | 0.8507946837032598 |
| Std across partitions | 0.004317079233766115 |
| Partitions | 5 (`scaffold_r0` … `scaffold_r4`) |
| Eligible candidates | 37 |
| Registered primary metric | AUROC |
| Decision threshold | 0.50, fixed, not tuned on test data |
| Runner-up | `random_forest` candidate 5, mean inner-CV AUROC 0.8504926520920696 |

Selection rule, quoted from the lock file: *"The (model, representation,
candidate) with the highest mean inner-cross-validation AUROC across all five
frozen partitions. Ties are broken by the lower candidate index. Only candidates
with a complete five-fold inner cross-validation on every partition are
eligible."*

The decision threshold is fixed at 0.50 for the primary comparison. A separate
training-side out-of-fold threshold analysis is reported as an exploratory
secondary analysis and does not alter the locked threshold.

---

## Why different benchmark procedures are not directly comparable

This project contains several benchmark procedures that produced numbers that
look similar but are **not** the same measurement. Comparing them directly
would be an error.

| Procedure | Population | Metric definition | Where it is used |
|---|---|---|---|
| **Grouped inner CV** | The training partition of one split, split again into 5 scaffold-grouped folds. | Mean ± std over folds, threshold 0.50. | Model selection, hyperparameter tuning, threshold locking, and the tables above. |
| **Fixed-threshold F1 replay** | The same inner CV, replayed for a specific set of completed candidates. | Mean F1 over folds at threshold 0.50. | `scripts/25_calculate_grouped_cv_f1.py`, `scripts/26_analyze_grouped_cv_f1.py`. |
| **OOF threshold analysis** | The out-of-fold predictions of the training partition. | F1 as a function of the threshold; the threshold that maximises F1. | Threshold locking, reported separately from the locked 0.50. |
| **Locked test evaluation** | The frozen test partition of one split. | Metrics on the test molecules only, after the lock exists. | `scripts/24_evaluate_locked_classical_models.py`. |
| **Legacy baseline run** | A different protocol with its own tuning budget and threshold rule. | The figures in `results/herg_karim/`. | Historical reference only. |
| **Matched 512/869 control** | The 512-molecule training cohort and 869-molecule validation cohort of the QERE-hERG experiment. | Metrics at a fixed or locked threshold on that exact pair. | The classical control for the VQC — see [quantum_methods.md](quantum_methods.md). |

Concretely, the following comparisons are **invalid**:

- Comparing a grouped-CV AUROC against a test-partition AUROC.
- Comparing the 5,342-molecule-scale legacy baseline against a 512-molecule
  matched control, as though they were the same experiment.
- Comparing the VQC's 869-molecule validation F1 against the published
  7,790-molecule five-fold Random Forest benchmark.

---

## What has not been evaluated

This is the honest scope statement, and it matters for how the results above
should be read.

### Not all candidate configurations were run

The candidate budget is **12 per (model, representation, split)**. Each tier
ran a subset of that grid, and several groups are incomplete:

| Tier | Families | Coverage | Status |
|---|---|---|---|
| `tier1_trees` | Random Forest, Extra Trees, LightGBM | 925 candidate-fold evaluations; 20 of 20 model/representation/split groups complete at five folds | **Completed** |
| `tier2_fast` | Logistic Regression, Gradient Boosting, MLP | 768 evaluations; **18 of 20** groups complete | **Partial** — Gradient Boosting is missing candidates 8 and 10 (the 600-tree variants) |
| `tier3_kernels` | Tanimoto-SVM | 325 evaluations; 10 of 10 groups complete | **Partial** — **RBF-SVM was deprioritised and never ran** |
| `tier4_ablation` | class_prior, LightGBM, Random Forest | 245 evaluations; **`scaffold_r0` only** | **Partial** — no Extra Trees, MLP, Gradient Boosting or SVM |

### Not all seven representations were evaluated

The planned grid is eight model families × seven representations × five
partitions. The representation ablation was only run on `scaffold_r0` and only
for three families. `ecfp4_maccs_167` and `qm_7` have no complete evaluation.

### The Tier 4 ablation is not a complete feature ablation

The Tier 4 stage covered `scaffold_r0` with `class_prior`, `lightgbm` and
`random_forest` over the representations `ecfp4_2048`, `rdkit_2d_14`, `qm_7` and
`ecfp4_rdkit14_qm7`. It is **not** a complete ablation over all five
partitions, all eight families or all seven representations, and it should not
be labelled as one.

### No test-partition evaluation has been reported

The selection lock exists and is written, but the frozen test partitions have
not been evaluated and reported in this repository. Every classical number
above is a **training-partition** measurement.

### Secondary datasets

The `herg` and `dili` secondary benchmarks are not complete.

---

## The measured classical control for the quantum arm

The QERE-hERG fast-improvement experiment compares the VQC against classical
models trained on **exactly the same 512 training molecules** and evaluated on
**exactly the same 869 validation molecules**. This is the only valid
classical comparator for the VQC numbers.

| Model | Representation | Features | F1 | AUROC | Precision | Recall | MCC |
|---|---|---:|---:|---:|---:|---:|---:|
| `random_forest` | `ecfp4_2048` | 2,048 | 0.6766 | 0.7459 | 0.6829 | 0.6705 | 0.3511 |
| `lightgbm` | `ecfp4_2048` | 2,048 | 0.6837 | 0.7429 | 0.7000 | 0.6682 | 0.3747 |
| `logistic_regression` | `anova_8d` | 8 | 0.6805 | 0.7228 | 0.6884 | 0.6727 | 0.3604 |
| `gradient_boosting` | `anova_8d` | 8 | 0.6442 | 0.7208 | 0.6595 | 0.6295 | 0.2964 |
| `random_forest` | `anova_8d` | 8 | 0.6606 | 0.7168 | 0.6599 | 0.6614 | 0.3117 |
| `gradient_boosting` | `ecfp4_2048` | 2,048 | 0.6525 | 0.6977 | 0.6438 | 0.6614 | 0.2863 |
| `logistic_regression` | `ecfp4_2048` | 2,048 | 0.6543 | 0.6966 | 0.6682 | 0.6409 | 0.3147 |
| `lightgbm` | `anova_8d` | 8 | 0.6327 | 0.6788 | 0.6454 | 0.6205 | 0.2709 |

On the identical eight-dimensional representation that the VQC receives, the
best classical model (`logistic_regression`) reaches AUROC 0.7228 and F1
0.6805. The best VQC reaches AUROC 0.6999 — **0.0323 behind**.

Source: `experiments/qere_herg/qml_fast_improvement_v1/VQC_CLASSICAL_COMPARISON.csv`.

---

## Per-axis informativeness

One measured finding worth recording, because it saves compute elsewhere:
`class_weight` is near-redundant for Random Forest and Extra Trees, and
`min_samples_leaf` is the dominant axis for those families. `n_estimators`
saturates at 300 — going to 500 or 700 buys little.

Separately, for Logistic Regression the liblinear L1 tolerance matters in the
opposite direction to intuition: `tol=1e-2` is 13–27× faster **and** gives a
better AUROC than the default `1e-4`, because the tight tolerance
over-converges.

---

Related: [research_overview.md](research_overview.md) ·
[feature_engineering.md](feature_engineering.md) ·
[quantum_methods.md](quantum_methods.md) ·
[evaluation_and_metrics.md](evaluation_and_metrics.md) ·
[benchmark_protocol.md](benchmark_protocol.md)
