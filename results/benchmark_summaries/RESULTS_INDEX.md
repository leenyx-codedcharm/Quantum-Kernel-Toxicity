# Results index

Every row points at the artefact the numbers came from. **Original experiment
outputs are never overwritten** — a corrected run goes to a new directory, and
the superseded one is moved to an `archive_<reason>_<date>/` subdirectory.

**Status vocabulary**

| Status | Meaning |
|---|---|
| `completed` | The planned design ran to completion as specified. |
| `exploratory` | Ran, but the design was not pre-registered or was a pilot. Results must not be used for selection. |
| `partial` | Some of the planned grid is missing. The numbers describe only the completed part. |
| `not run` | Designed or registered but never executed. |

---

## 1 — Classical benchmark

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Tier 1 — trees | 2026-12 | Random Forest, Extra Trees, LightGBM; `ecfp4_rdkit_2d_14`; 12 candidates each; 5 scaffold-grouped inner folds | 7,790 | 869 | `scaffold_r0`–`r4` | fixed folds | RF 0.7560 F1 / 0.8511 AUROC (pooled); LGBM 0.7550 / 0.8449; ET 0.7487 / 0.8409 | `completed` | `results/publication_benchmark_v1/classical/tiers/tier1_trees/` |
| Tier 2 — fast models | 2026-12 | Logistic Regression, Gradient Boosting, MLP; **18 of 20** groups complete; Gradient Boosting missing candidates 8 and 10 | 7,790 | 869 | `scaffold_r0`–`r4` | fixed folds | LR 0.7232 F1 / 0.7960 AUROC (r3); MLP 0.7319 / 0.8054 (r3); GB 0.7204 / 0.8190 (r1) | `partial` | `results/publication_benchmark_v1/classical/tiers/tier2_fast/` |
| Tier 3 — kernels | 2026-12 | Tanimoto-SVM; 10 of 10 groups complete; **RBF-SVM deprioritised and never ran** | 7,790 | 869 | `scaffold_r0`–`r4` | fixed folds | Tanimoto-SVM 0.7544 F1 / 0.8364 AUROC (r0) | `partial` | `results/publication_benchmark_v1/classical/tiers/tier3_kernels/` |
| Tier 4 — ablation | 2026-12 | `class_prior`, LightGBM, Random Forest over 4 representations; **`scaffold_r0` only** | 7,790 | 869 | `scaffold_r0` | fixed folds | Hybrid `ecfp4_rdkit14_qm7` wins: RF 0.8503 AUROC / 0.7657 F1; LGBM 0.8429 / 0.7631 | `partial` | `results/publication_benchmark_v1/classical/tiers/tier4_ablation/` |
| Model-selection lock | 2026-12 | RF / `ecfp4_rdkit_2d_14` / candidate 9; 37 eligible candidates; threshold fixed at 0.50 | — | — | all five | — | mean inner-CV AUROC 0.8507947, std 0.0043171 | `completed` | `results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json` |
| Class-prior control | 2026-12 | Predicts the training prevalence; no features | 7,790 | 869 | all five | — | AUROC 0.5000, F1 0.0000 | `completed` | `results/publication_benchmark_v1/classical/tiers/` |
| Grouped-CV F1 replay | 2026-12 | The same 5 grouped folds, replayed at a fixed 0.5 threshold; descriptive only | 7,790 | 869 | all five | fixed folds | precision, recall, positive F1, macro F1, balanced accuracy, MCC per fold | `completed` | `results/publication_benchmark_v1/classical/` |
| **Test-partition evaluation** | — | The lock exists and is written | — | — | — | — | — | `not run` | — |

> The per-split and pooled classical figures are **different measurements**.
> See [classical_methods.md](../../docs/classical_methods.md#the-two-figures-are-different-measurements).

---

## 2 — Classical feature ablation

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Representation ablation | 2026-12 | 4 representations × {class_prior, lightgbm, random_forest} | 7,790 | 869 | `scaffold_r0` | fixed folds | `ecfp4_rdkit14_qm7` 0.8503 AUROC > `ecfp4_2048` 0.8351 > `rdkit_2d_14` 0.7892 > `qm_7` 0.6620 | `partial` | `results/publication_benchmark_v1/classical/tiers/tier4_ablation/` |
| QM-only representation | 2026-12 | The 7 GFN2-xTB descriptors alone | 7,790 | 869 | `scaffold_r0` | fixed folds | LGBM 0.6557, RF 0.6620 AUROC — complements rather than replaces | `partial` | same |

> This covers `scaffold_r0` and three families only. It is **not** a complete
> ablation and must not be labelled as one.

---

## 3 — VQC experiments

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Quantum VQC benchmark | — | The publication-benchmark VQC stage | — | — | — | — | Not produced; the stage reports `experiment not run` | `not run` | `results/publication_benchmark_v1/quantum_vqc/QUANTUM_VQC_SUMMARY.csv` |
| Encoding comparison | 2026-12 | `angle` vs `sequential` vs `projected` vs `multi_projected` | 512 | 869 | QERE-hERG cohort | 20261201–02 | The summation encoding collapses 2,048 bits into 8 angles; Tanimoto correlation 0.043 vs 0.918 | `completed` | `results/publication_benchmark_v1/quantum_vqc/encoding_comparison/` |
| Readout evaluation | 2026-12 | `sigmoid` vs `overlap` at lr = 0.1; separate stage directory | 512 | 869 | QERE-hERG cohort | 20261201–02 | `sigmoid` 0.7021 F1 / 0.6952 AUROC; `overlap` 0.6823 / 0.6622 — **reverses** the earlier ranking | `completed` | `results/publication_benchmark_v1/quantum_vqc/readout_eval/` |
| VQC screen | 2026-12 | The base-rate-collapse screen | 512 | 869 | QERE-hERG cohort | 20261201–02 | Loss floored at ln(2) = 0.6931 for every lr and qubit count | `completed` | `results/publication_benchmark_v1/quantum_vqc/screen/` |
| **Fast improvement** | 2026-12 | 4 qubits, 2 layers, 1 re-upload, `multi_projected` ×4, `anova_8d`, PauliZ sigmoid, Adam lr 0.1, 60 epochs, patience 12 | **512** | **869** | QERE-hERG cohort | **20261202** | **F1 0.7063, AUROC 0.6905** (best AUROC 0.6999 at seed 20261201) | `completed` | `experiments/qere_herg/qml_fast_improvement_v1/VQC_IMPROVEMENT_REPORT.md` |
| Loss comparison | 2026-12 | `weighted_bce` vs `bce` vs `focal` | 512 | 869 | QERE-hERG cohort | 20261201–02 | 0.6863 / 0.6862 / 0.6841 F1 — the margin is within noise | `completed` | `experiments/qere_herg/qml_fast_improvement_v1/VQC_LOSS_COMPARISON.csv` |
| Re-upload comparison | 2026-12 | 1 vs 2 encoding blocks | 512 | 869 | QERE-hERG cohort | 20261201–02 | 1 block 0.6942 F1 / 0.6783 AUROC; 2 blocks 0.6783 / 0.6629 — **did not help** | `completed` | `experiments/qere_herg/qml_fast_improvement_v1/VQC_IMPROVEMENT_REPORT.md` §8 |
| Five-scaffold VQC confirmation | — | The best VQC across all five frozen splits | — | — | — | — | — | `not run` | — |

---

## 4 — Perturbation

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Perturbation benchmark | 2026-12 | 4 qubits, 2 layers, `multi_projected` ×4, `anova_8d`; scales 0.01–0.4; noise p 0.001–0.1; 3 channels; 3 readout errors; 6 replicates | 384 per fold | inner fold | `scaffold_r0` train only | 42 | Input perturbation 0.013562 mean absolute probability change vs parameter 0.000736 — **18.4×** | `completed` | `results/publication_benchmark_v1/perturbation/` |
| Perturbation-aware training | 2026-12 | 4 regimes × 2 seeds; consistency weight 1.0 | 512 | 869 | QERE-hERG cohort | 20261201–02 | `none` 0.6862 F1 / 0.6615 AUROC; `parameter` 0.6741 / 0.6159; `input` 0.6435 / 0.5078; `aware` 0.6348 / 0.5228 — **all below baseline** | `completed` | `experiments/qere_herg/qml_fast_improvement_v1/VQC_PERTURBATION_RESULTS.csv` |

Three superseded states are archived rather than deleted:
`archive_unmatched_noise_baseline_20261214/`,
`archive_projected_collapse_20261213/`,
`archive_nan_ablation_20261213/`.

---

## 5 — Quantum fidelity kernel

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Quantum kernel benchmark | 2026-12 | 5 feature maps; 4 qubits; 3 splits; 5 folds; SVM on the precomputed Gram matrix; hand-rolled grouped Platt calibration | 409–411 per fold | 101–103 per fold | `scaffold_r0`–`r2` | fixed folds | `classical_rbf` 0.7143 AUROC / 0.6246 F1; `classical_tanimoto` 0.7142 / 0.6243; **`quantum_fidelity` 0.4906 / 0.2551** | `completed` | `results/publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_SUMMARY.csv` |
| Kernel diagnostics | 2026-12 | The signal diagnostic for each feature map | — | — | `scaffold_r0` | fixed | Identifies the defective summation encoding and the complex-dtype truncation | `completed` | `results/publication_benchmark_v1/quantum_kernel/diagnostics/` |

Two archives: `archive_realcast_bug_20261213/` (the complex-dtype
truncation, max absolute kernel difference 0.896) and
`archive_summation_encoding_20261213/` (the collapsed encoding).

---

## 6 — Quantum–classical ensemble

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Ensemble benchmark | 2026-12 | {lightgbm, random_forest} × {qksvm, vqc} × {equal_weight, weighted_average, regularised_stacking, residual_correction}; plus single-member baselines | 7,790 | 869 | `scaffold_r0` | fixed folds | The ensemble AUROC is **below** its best single member (e.g. lightgbm+qksvm 0.2635 vs lightgbm 0.5000) | `completed` | `results/publication_benchmark_v1/ensembles/ensemble_summary.csv` |

> The quantum–classical ensemble track **did not improve** on the classical
> member. It is reported as measured.

---

## 7 — Learning curves

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Learning-curve screen | 2026-12 | lightgbm; training-set sizes 256 and 512; full metric bundle per size | subset | inner fold | `scaffold_r0` | 7 | Accuracy, precision, recall, F1, macro F1, balanced accuracy, MCC, AUROC, AUPRC, Brier, log loss | `completed` | `results/publication_benchmark_v1/learning_curves/learning_curve_summary.csv` |

---

## 8 — External overlap audit

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| External overlap audit | 2026-12 | 553 external hERG molecules against the benchmark; overlap at four identity levels | — | 553 | all five | — | 52.98 % exact, 74.68 % parent-or-better, 87.34 % any-identity, 12.66 % no match; **82 label conflicts** (16.98 %) | `completed` | `results/publication_benchmark_v1/external_validation/EXTERNAL_OVERLAP_SUMMARY.json` |
| External validation report | 2026-12 | The stratified-by-overlap external evaluation | — | 553 | all five | — | Reported **only** stratified by overlap level | `completed` | `results/publication_benchmark_v1/external_validation/EXTERNAL_VALIDATION_REPORT.md` |

---

## 9 — Statistical evaluation

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| Paired comparisons | 2026-12 | DeLong's test on paired ROC curves; paired bootstrap; scaffold-grouped bootstrap | — | — | all five | — | Mean difference, difference std, confidence interval, p-value, group-aware p-value | `completed` | `results/publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` |
| Partition stability | 2026-12 | How much performance moves when the scaffold assignment changes | — | — | all five | — | Per-metric spread across the five partitions | `completed` | `results/publication_benchmark_v1/statistics/PARTITION_STABILITY.csv` |
| Optimism estimate | 2026-12 | Inner-CV optimism against the outer validation | — | — | all five | — | Optimism per model family | `completed` | `results/publication_benchmark_v1/statistics/MODEL_SELECTION_OPTIMISM.csv` |
| Split audit | 2026-12 | Verifies that each split exactly partitions the curated rows without canonical-structure overlap | — | — | all five | — | Per-split counts and overlap checks | `completed` | `results/publication_benchmark_v1/split_audit/` |
| Dataset provenance audit | 2026-12 | The IC50 rule, the label carry-through, the duplicate levels, the conflicts | — | — | — | — | The 10 µM rule is recorded as **unverifiable** | `completed` | `results/publication_benchmark_v1/curation/DATASET_PROVENANCE_REPORT.md` |

---

## 10 — QM hybrid and QM-QRC

| Experiment | Date | Configuration | Train | Validation | Split | Seed | Metrics | Status | Source |
|---|---|---|---:|---:|---|---|---|---|---|
| GFN2-xTB feasibility pilot | 2026-11 | 32 training molecules; 1 ETKDGv3 conformer; GFN2-xTB `--opt normal` | 32 | — | `scaffold_r0` train only | 20261120 | Total energy, HOMO, LUMO, gap, dipole, polarizability | `exploratory` | `results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_pilot_32/` |
| QM descriptor coverage | 2026-11 | 9,780 unique molecules across all five splits; nested prefixes of 64/128/256/512/1,024 | up to 1,024 | full val | all five | 20261120 | Coverage record; no metrics | `completed` (coverage only) | `results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_coverage_5splits_1024/` |
| QM-QRC structural pilot | 2026-11 | 4-qubit reservoir at depths 2/4/6; 15 features per step; fixed random reservoir | 64 | 128 | `scaffold_r0` (subset of the frozen partitions) | 20261119 | Descriptive ablation | `exploratory` | `results/quantum_benchmarks/herg_karim/pennylane_research/` |
| Qiskit ↔ PennyLane parity | 2026-11 | The PennyLane reservoir validated against the Qiskit implementation | — | — | — | — | Max absolute error **8.88e-16** at depths 2, 4 and 6; tolerance 1e-8 | `completed` | `results/quantum_benchmarks/herg_karim/pennylane_research/qrc_parity/parity_report.json` |
| QM hybrid track | 2026-12 | Batched execution and gradient validation, learning-curve screen, test evaluation | — | — | — | — | See the track directory | `partial` | `scripts/qm_hybrid/`, `results/targeted_classical_optimization_v1/` |

---

## 11 — The QERE-hERG fast-improvement deliverables

`experiments/qere_herg/qml_fast_improvement_v1/` holds the matched
classical controls, the threshold analysis, the training history and the run
manifest alongside the report. The matched 512/869 classical controls:

| Model | Representation | Features | F1 | AUROC |
|---|---|---:|---:|---:|
| `logistic_regression` | `anova_8d` | 8 | 0.6805 | **0.7228** |
| `lightgbm` | `ecfp4_2048` | 2,048 | 0.6837 | 0.7429 |
| `random_forest` | `ecfp4_2048` | 2,048 | 0.6766 | 0.7459 |
| `gradient_boosting` | `anova_8d` | 8 | 0.6442 | 0.7208 |
| `random_forest` | `anova_8d` | 8 | 0.6606 | 0.7168 |
| `gradient_boosting` | `ecfp4_2048` | 2,048 | 0.6525 | 0.6977 |
| `logistic_regression` | `ecfp4_2048` | 2,048 | 0.6543 | 0.6966 |
| `lightgbm` | `anova_8d` | 8 | 0.6327 | 0.6788 |

Source: `experiments/qere_herg/qml_fast_improvement_v1/VQC_CLASSICAL_COMPARISON.csv`.

---

## 12 — The hERG-LTN replication track

A **separate workstream**. Its results are never mixed into the hERG-Karim
results. See `docs/HERG_LTN_BENCHMARK_AUDIT.md`,
`docs/HERG_LTN_DATA_AUDIT.md` and `docs/HERG_LTN_DATA_RECONSTRUCTION.md`.

---

## How to read a row

| Column | Meaning |
|---|---|
| **Train** / **Validation** | The molecule counts for the populations the metrics were computed on. |
| **Split** | Which frozen scaffold partition, or the named cohort. |
| **Seed** | The random seed, where the experiment has one. `fixed folds` means the fold construction is deterministic and there is no free seed. |
| **Metrics** | The headline numbers. Always read the scope note attached to the row. |
| **Status** | `completed`, `exploratory`, `partial` or `not run`. |
| **Source** | The file the numbers came from. |

---

Related: [`../README.md`](../README.md) ·
[../../docs/results_summary.md](../../docs/results_summary.md) ·
[../../docs/limitations.md](../../docs/limitations.md) ·
[../../docs/benchmark_protocol.md](../../docs/benchmark_protocol.md)
