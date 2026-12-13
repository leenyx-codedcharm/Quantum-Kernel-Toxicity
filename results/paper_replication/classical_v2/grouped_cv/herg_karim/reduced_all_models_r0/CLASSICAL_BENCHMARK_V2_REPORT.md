# Classical Benchmark V2 — hERG_Karim

## Status

- Run status: `paused`.
- Completed candidate-fold evaluations: 124.
- Selected-model OOF rows: 194750.
- Frozen training partitions only: scaffold_r0.
- No frozen validation- or test-partition labels are read by this runner.

## Method

This independent pipeline uses cached structural features and saved QM descriptors; it does not regenerate molecular features or modify the prior grouped-CV artifacts. Labels are parsed only for row positions in each frozen split's `train` partition using a selective CSV row filter. Five-fold `StratifiedGroupKFold` keeps scaffold groups intact. Every imputer and scaler is fitted inside the current fold's training data. The fixed primary classification threshold is 0.5.

The included representation schemas are ECFP4-2048, the cached 14-descriptor RDKit subset, MACCS-167, ECFP4+RDKit14, ECFP4+MACCS, seven cached QM descriptors, and ECFP4+RDKit14+QM7. QM-representation folds are limited to molecules with complete cached QM descriptors; missing QM rows are not regenerated. Feature-source and package provenance are recorded in `run_manifest.json`.

GradientBoosting early stopping, when enabled, uses an inner scaffold-grouped holdout drawn only from the outer training fold. RBF- and Tanimoto-SVM probabilities are fit by the estimator's internal calibration using the outer training fold only.

## Evaluation and interpretation

Per-candidate, per-fold metrics use validation molecules from the frozen training partition and include AUROC, AUPRC, accuracy, precision, recall, positive-class F1, macro F1, balanced accuracy, MCC, Brier score, log loss, and confusion counts. Candidate selection is by mean grouped-CV AUROC only; no held-out test results are used. Means and sample standard deviations across five folds are reported, not confidence intervals. The selected-candidate OOF scores are subject to model-selection optimism because the same grouped folds select configurations and summarize them.

An OOF threshold maximizing balanced accuracy is reported separately as exploratory training-side analysis; it is not used for candidate selection or represented as a frozen validation-selected threshold. 15 fold-level equal-probability ensemble evaluations were saved. The equal-weight ECFP4 ensemble is also exploratory because its base candidates were selected using the same training-side folds. No stacking result is claimed.

## Complete candidate configurations

| Split | Model | Representation | Candidate | AUROC (mean ± SD) | F1 (mean ± SD) |
|---|---|---|---:|---:|---:|
| scaffold_r0 | random_forest | ecfp4_rdkit_2d_14 | 0 | 0.8500 ± 0.0103 | 0.7630 ± 0.0158 |
| scaffold_r0 | random_forest | ecfp4_2048 | 0 | 0.8347 ± 0.0078 | 0.7493 ± 0.0108 |
| scaffold_r0 | extra_trees | ecfp4_2048 | 0 | 0.8332 ± 0.0049 | 0.7473 ± 0.0122 |
| scaffold_r0 | random_forest | maccs_167 | 0 | 0.8268 ± 0.0081 | 0.7461 ± 0.0122 |
| scaffold_r0 | extra_trees | maccs_167 | 0 | 0.8192 ± 0.0083 | 0.7493 ± 0.0106 |
| scaffold_r0 | lightgbm | maccs_167 | 0 | 0.8130 ± 0.0070 | 0.7264 ± 0.0095 |
| scaffold_r0 | lightgbm | ecfp4_2048 | 0 | 0.8116 ± 0.0075 | 0.7259 ± 0.0124 |
| scaffold_r0 | random_forest | rdkit_2d_14 | 0 | 0.7889 ± 0.0190 | 0.6967 ± 0.0266 |
| scaffold_r0 | mlp | ecfp4_2048 | 0 | 0.7860 ± 0.0110 | 0.7088 ± 0.0163 |
| scaffold_r0 | mlp | maccs_167 | 0 | 0.7853 ± 0.0109 | 0.7139 ± 0.0165 |
| scaffold_r0 | extra_trees | rdkit_2d_14 | 0 | 0.7851 ± 0.0173 | 0.6946 ± 0.0210 |
| scaffold_r0 | gradient_boosting | maccs_167 | 0 | 0.7776 ± 0.0104 | 0.6943 ± 0.0153 |
| scaffold_r0 | lightgbm | rdkit_2d_14 | 0 | 0.7717 ± 0.0242 | 0.6811 ± 0.0281 |
| scaffold_r0 | gradient_boosting | ecfp4_2048 | 0 | 0.7658 ± 0.0149 | 0.6761 ± 0.0172 |
| scaffold_r0 | mlp | rdkit_2d_14 | 0 | 0.7585 ± 0.0166 | 0.6741 ± 0.0261 |
| scaffold_r0 | gradient_boosting | rdkit_2d_14 | 0 | 0.7564 ± 0.0191 | 0.6602 ± 0.0305 |
| scaffold_r0 | logistic_regression | maccs_167 | 0 | 0.7506 ± 0.0042 | 0.6734 ± 0.0188 |
| scaffold_r0 | rbf_svm | maccs_167 | 0 | 0.7505 ± 0.0119 | 0.6530 ± 0.0241 |
| scaffold_r0 | logistic_regression | ecfp4_rdkit_2d_14 | 0 | 0.7465 ± 0.0161 | 0.6766 ± 0.0173 |
| scaffold_r0 | rbf_svm | rdkit_2d_14 | 0 | 0.7420 ± 0.0135 | 0.6637 ± 0.0271 |
| scaffold_r0 | logistic_regression | ecfp4_2048 | 0 | 0.7357 ± 0.0189 | 0.6725 ± 0.0194 |
| scaffold_r0 | tanimoto_svm | ecfp4_2048 | 0 | 0.7292 ± 0.0193 | 0.6511 ± 0.0282 |
| scaffold_r0 | logistic_regression | rdkit_2d_14 | 0 | 0.7275 ± 0.0141 | 0.6596 ± 0.0204 |
| scaffold_r0 | rbf_svm | ecfp4_2048 | 0 | 0.7242 ± 0.0203 | 0.6233 ± 0.0345 |
| scaffold_r0 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |

## Saved outputs

- `candidate_fold_metrics.csv`: candidate/fold metrics at threshold 0.5.
- `candidate_summary.csv`: means and standard deviations across folds.
- `selected_oof_predictions.csv`: selected configurations' molecule-level OOF predictions (`mol_id`, `smiles`, `y_true`, `p_pred`).
- `ensemble_oof_predictions.csv` and `ensemble_fold_metrics.csv`: equal-weight ECFP4 ensemble outputs when available.
- `oof_threshold_analysis.csv`: exploratory threshold selection from training-side OOF only.
- `run_manifest.json`: inputs, feature provenance, package versions, progress, and scope.
- `CV_AUROC_COMPARISON.png`: selected-model AUROC summary, if completed candidates exist.

Incomplete candidate groups are not marked selected. No frozen validation or test performance is reported in this phase.
