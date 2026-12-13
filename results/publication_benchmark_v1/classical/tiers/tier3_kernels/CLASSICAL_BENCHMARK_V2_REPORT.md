# Classical Benchmark V2 — hERG_Karim

## Status

- Run status: `merged`.
- Completed candidate-fold evaluations: 325.
- Status counts: `{}`.
- Fold completion: reported during run.
- Selected-model OOF rows: 77838.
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
| scaffold_r0 | tanimoto_svm | ecfp4_2048 | 9 | 0.8364 ± 0.0099 | 0.7544 ± 0.0061 |
| scaffold_r0 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r1 | tanimoto_svm | ecfp4_2048 | 8 | 0.8356 ± 0.0165 | 0.7441 ± 0.0159 |
| scaffold_r1 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r2 | tanimoto_svm | ecfp4_2048 | 8 | 0.8283 ± 0.0085 | 0.7421 ± 0.0087 |
| scaffold_r2 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r3 | tanimoto_svm | ecfp4_2048 | 9 | 0.8324 ± 0.0131 | 0.7501 ± 0.0159 |
| scaffold_r3 | class_prior | none | 0 | 0.5000 ± 0.0000 | 0.0000 ± 0.0000 |
| scaffold_r4 | tanimoto_svm | ecfp4_2048 | 10 | 0.8295 ± 0.0144 | 0.7363 ± 0.0191 |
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
