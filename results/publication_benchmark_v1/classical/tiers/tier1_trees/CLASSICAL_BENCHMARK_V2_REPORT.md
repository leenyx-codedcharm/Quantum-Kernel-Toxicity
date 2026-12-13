# Classical Benchmark V2 — hERG_Karim

## Status

- Run status: `completed`.
- Completed candidate-fold evaluations: 900.
- Status counts: `{"completed": 900}`.
- Fold completion: 97.3%.
- Selected-model OOF rows: 155676.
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
| scaffold_r0 | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8517 ± 0.0085 | 0.7633 ± 0.0150 |
| scaffold_r0 | extra_trees | ecfp4_rdkit_2d_14 | 4 | 0.8434 ± 0.0047 | 0.7595 ± 0.0102 |
| scaffold_r0 | lightgbm | ecfp4_rdkit_2d_14 | 11 | 0.8423 ± 0.0078 | 0.7579 ± 0.0125 |
| scaffold_r0 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r1 | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8565 ± 0.0174 | 0.7590 ± 0.0190 |
| scaffold_r1 | extra_trees | ecfp4_rdkit_2d_14 | 5 | 0.8481 ± 0.0157 | 0.7504 ± 0.0238 |
| scaffold_r1 | lightgbm | ecfp4_rdkit_2d_14 | 2 | 0.8465 ± 0.0162 | 0.7527 ± 0.0148 |
| scaffold_r1 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r2 | lightgbm | ecfp4_rdkit_2d_14 | 11 | 0.8466 ± 0.0124 | 0.7539 ± 0.0151 |
| scaffold_r2 | random_forest | ecfp4_rdkit_2d_14 | 8 | 0.8450 ± 0.0081 | 0.7485 ± 0.0066 |
| scaffold_r2 | extra_trees | ecfp4_rdkit_2d_14 | 4 | 0.8355 ± 0.0069 | 0.7383 ± 0.0115 |
| scaffold_r2 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r3 | random_forest | ecfp4_rdkit_2d_14 | 9 | 0.8494 ± 0.0157 | 0.7589 ± 0.0206 |
| scaffold_r3 | lightgbm | ecfp4_rdkit_2d_14 | 10 | 0.8443 ± 0.0160 | 0.7605 ± 0.0178 |
| scaffold_r3 | extra_trees | ecfp4_rdkit_2d_14 | 9 | 0.8374 ± 0.0158 | 0.7523 ± 0.0214 |
| scaffold_r3 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r4 | random_forest | ecfp4_rdkit_2d_14 | 4 | 0.8527 ± 0.0122 | 0.7502 ± 0.0207 |
| scaffold_r4 | lightgbm | ecfp4_rdkit_2d_14 | 3 | 0.8448 ± 0.0175 | 0.7500 ± 0.0235 |
| scaffold_r4 | extra_trees | ecfp4_rdkit_2d_14 | 9 | 0.8400 ± 0.0139 | 0.7432 ± 0.0205 |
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
