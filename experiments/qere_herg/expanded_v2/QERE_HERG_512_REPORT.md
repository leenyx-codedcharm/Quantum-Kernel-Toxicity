# QERE-hERG 512-Molecule Expanded Experiment

## Status

- Training molecules: 512
- Validation molecules: 869
- Frozen split: scaffold_r0
- Test data: not loaded
- Fixed threshold: 0.50
- Quantum seeds: 20261201, 20261202, 20261203
- Optimizer: Adam
- Runtime: 498.3 seconds
- Failed configurations: 0
- Timed-out configurations: 0

## Summary

- Best Positive F1: lightgbm / ecfp4_rdkit_2d_14: 0.7177
- Best AUROC: lightgbm / ecfp4_rdkit_2d_14: 0.7880
- Best MCC: lightgbm / ecfp4_rdkit_2d_14: 0.4316

## Existing comparisons

- 256-molecule QERE smoke best Positive F1: 0.6825
- 256-molecule QERE smoke best AUROC: 0.7165
- Classical RF benchmark F1: 0.7630 ± 0.0158
- Classical RF benchmark AUROC: 0.8500 ± 0.0103

Differences in training size and evaluation procedure must be considered when comparing these results.

## Artifacts

- `expanded_v2_predictions.csv`
- `expanded_v2_fold_metrics.csv`
- `expanded_v2_model_summary.csv`
- `expanded_v2_training_history.csv`
- `expanded_v2_manifest.json`
- `expanded_v2_runtime_report.json`
