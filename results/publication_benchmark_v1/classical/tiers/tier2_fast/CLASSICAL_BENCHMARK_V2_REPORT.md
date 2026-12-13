# Classical Benchmark V2 — hERG_Karim

## Status

- Run status: `merged`.
- Completed candidate-fold evaluations: 768.
- Status counts: `{}`.
- Fold completion: reported during run.
- Selected-model OOF rows: 101177.
- Frozen training partitions only: scaffold_r0, scaffold_r1, scaffold_r2, scaffold_r3, scaffold_r4.
- No frozen validation- or test-partition labels are read by this runner.

## Method

This independent pipeline uses cached structural features and saved QM descriptors; it does not regenerate molecular features or modify the prior grouped-CV artifacts. Labels are parsed only for row positions in each frozen split's `train` partition using a selective CSV row filter. Five-fold `StratifiedGroupKFold` keeps scaffold groups intact. Every imputer and scaler is fitted inside the current fold's training data. The fixed primary classification threshold is 0.5.

The included representation schemas are ECFP4-2048, the cached 14-descriptor RDKit subset, MACCS-167, ECFP4+RDKit14, ECFP4+MACCS, seven cached QM descriptors, and ECFP4+RDKit14+QM7. QM-representation folds are limited to molecules with complete cached QM descriptors; missing QM rows are not regenerated. Feature-source and package provenance are recorded in `run_manifest.json`.

GradientBoosting early stopping, when enabled, uses an inner scaffold-grouped holdout drawn only from the outer training fold. RBF- and Tanimoto-SVM probabilities are fit by the estimator's internal calibration using the outer training fold only.

## Evaluation and interpretation

Per-candidate, per-fold metrics use validation molecules from the frozen training partition and include AUROC, AUPRC, accuracy, precision, recall, positive-class F1, macro F1, balanced accuracy, MCC, Brier score, log loss, and confusion counts. Candidate selection is by mean grouped-CV AUROC only; no held-out test results are used. Means and sample standard deviations across five folds are reported, not confidence intervals. The selected-candidate OOF scores are subject to model-selection optimism because the same grouped folds select configurations and summarize them.

An OOF threshold maximizing balanced accuracy is reported separately as exploratory training-side analysis; it is not used for candidate selection or represented as a frozen validation-selected threshold. No ensemble could be formed because fewer than two complete selected ECFP4 model families were available. The equal-weight ECFP4 ensemble is also exploratory because its base candidates were selected using the same training-side folds. No stacking result is claimed.

## Complete candidate configurations

| Split | Model | Representation | Candidate | AUROC (mean ± SD) | F1 (mean ± SD) |
|---|---|---|---:|---:|---:|
| scaffold_r0 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7826 ± 0.0078 | 0.7049 ± 0.0127 |
| scaffold_r0 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r1 | mlp | ecfp4_rdkit_2d_14 | 3 | 0.8023 ± 0.0230 | 0.7182 ± 0.0187 |
| scaffold_r1 | logistic_regression | ecfp4_rdkit_2d_14 | 2 | 0.7893 ± 0.0171 | 0.7103 ± 0.0187 |
| scaffold_r1 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r2 | mlp | ecfp4_rdkit_2d_14 | 4 | 0.8021 ± 0.0114 | 0.7106 ± 0.0181 |
| scaffold_r2 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7877 ± 0.0111 | 0.7021 ± 0.0107 |
| scaffold_r2 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r3 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7960 ± 0.0120 | 0.7232 ± 0.0134 |
| scaffold_r3 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r4 | mlp | ecfp4_rdkit_2d_14 | 0 | 0.7982 ± 0.0171 | 0.7133 ± 0.0288 |
| scaffold_r4 | logistic_regression | ecfp4_rdkit_2d_14 | 3 | 0.7880 ± 0.0154 | 0.7078 ± 0.0219 |
| scaffold_r4 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |

## Saved outputs

- `candidate_fold_metrics.csv`: candidate/fold metrics at threshold 0.5.
- `candidate_summary.csv`: means and standard deviations across folds.
- `selected_oof_predictions.csv`: selected configurations' molecule-level OOF predictions (`mol_id`, `smiles`, `y_true`, `p_pred`).
- `ensemble_oof_predictions.csv` and `ensemble_fold_metrics.csv`: equal-weight ECFP4 ensemble outputs when available.
- `oof_threshold_analysis.csv`: exploratory threshold selection from training-side OOF only.
- `run_manifest.json`: inputs, feature provenance, package versions, progress, and scope.
- `CV_AUROC_COMPARISON.png`: selected-model AUROC summary, if completed candidates exist.

Incomplete candidate groups are not marked selected. No frozen validation or test performance is reported in this phase.
