# Classical Benchmark V2 — hERG_Karim

## Status

- Run status: `completed`.
- Completed candidate-fold evaluations: 40.
- Selected-model OOF rows: 9216.
- Frozen training partitions only: scaffold_r0.
- No frozen validation- or test-partition labels are read by this runner.

## Method

This independent pipeline uses cached structural features and saved QM descriptors; it does not regenerate molecular features or modify the prior grouped-CV artifacts. Labels are parsed only for row positions in each frozen split's `train` partition using a selective CSV row filter. Five-fold `StratifiedGroupKFold` keeps scaffold groups intact. Every imputer and scaler is fitted inside the current fold's training data. The fixed primary classification threshold is 0.5.

The included representation schemas are ECFP4-2048, the cached 14-descriptor RDKit subset, MACCS-167, ECFP4+RDKit14, ECFP4+MACCS, seven cached QM descriptors, and ECFP4+RDKit14+QM7. QM-representation folds are limited to molecules with complete cached QM descriptors; missing QM rows are not regenerated. Feature-source and package provenance are recorded in `run_manifest.json`.

GradientBoosting early stopping, when enabled, uses an inner scaffold-grouped holdout drawn only from the outer training fold. RBF- and Tanimoto-SVM probabilities are fit by the estimator's internal calibration using the outer training fold only.

## Evaluation and interpretation

Per-candidate, per-fold metrics use validation molecules from the frozen training partition and include AUROC, AUPRC, accuracy, precision, recall, positive-class F1, macro F1, balanced accuracy, MCC, Brier score, log loss, and confusion counts. Candidate selection is by mean grouped-CV AUROC only; no held-out test results are used. Means and sample standard deviations across five folds are reported, not confidence intervals. The selected-candidate OOF scores are subject to model-selection optimism because the same grouped folds select configurations and summarize them.

An OOF threshold maximizing balanced accuracy is reported separately as exploratory training-side analysis; it is not used for candidate selection or represented as a frozen validation-selected threshold. 5 fold-level equal-probability ensemble evaluations were saved. The equal-weight ECFP4 ensemble is also exploratory because its base candidates were selected using the same training-side folds. No stacking result is claimed.

## Complete candidate configurations

| Split | Model | Representation | Candidate | AUROC (mean ± SD) | F1 (mean ± SD) |
|---|---|---|---:|---:|---:|
| scaffold_r0 | random_forest | ecfp4_2048 | 0 | 0.7487 ± 0.0344 | 0.6259 ± 0.0589 |
| scaffold_r0 | extra_trees | ecfp4_2048 | 0 | 0.7422 ± 0.0349 | 0.6124 ± 0.0502 |
| scaffold_r0 | lightgbm | ecfp4_2048 | 0 | 0.7367 ± 0.0280 | 0.6295 ± 0.0433 |
| scaffold_r0 | logistic_regression | ecfp4_2048 | 0 | 0.7342 ± 0.0336 | 0.6527 ± 0.0396 |
| scaffold_r0 | tanimoto_svm | ecfp4_2048 | 0 | 0.7293 ± 0.0412 | 0.6378 ± 0.0617 |
| scaffold_r0 | mlp | ecfp4_2048 | 0 | 0.7129 ± 0.0390 | 0.6093 ± 0.0330 |
| scaffold_r0 | gradient_boosting | ecfp4_2048 | 0 | 0.7063 ± 0.0322 | 0.5887 ± 0.0564 |
| scaffold_r0 | rbf_svm | ecfp4_2048 | 0 | 0.6766 ± 0.0598 | 0.5710 ± 0.0512 |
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
