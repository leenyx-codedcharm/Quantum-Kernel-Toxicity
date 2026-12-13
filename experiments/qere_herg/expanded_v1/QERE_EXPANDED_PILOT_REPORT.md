# QERE-hERG Expanded Pilot

## Status

- Fixed threshold: 0.50.
- Scaffold: `scaffold_r0`.
- Smoke cohort: 256 training molecules.
- Validation partition: 869 frozen molecules.
- Test labels/features: not loaded.
- Smoke elapsed seconds: 107.7.
- Completed configurations: 8.
- Failed configurations: 0.
- Skipped configurations: 0.

## Results

The 256-molecule smoke output is in `expanded_fold_metrics.csv`.
Actual molecule-level probabilities are in `expanded_validation_predictions.csv`.

| Model | Projection | Positive F1 | Macro F1 | Precision | Recall | Accuracy | MCC | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM ANOVA4 | combined ECFP4+RDKit ANOVA 4D | 0.6636 | 0.6628 | 0.6705 | 0.6568 | 0.6628 | 0.3258 | 0.7165 | 0.7242 |
| Q4 re-upload ANOVA4 | combined ECFP4+RDKit ANOVA 4D | 0.6792 | 0.6431 | 0.6286 | 0.7386 | 0.6467 | 0.2965 | 0.7019 | 0.6956 |
| Q2 ANOVA4 | combined ECFP4+RDKit ANOVA 4D | 0.6825 | 0.5702 | 0.5701 | 0.8500 | 0.5995 | 0.2239 | 0.6892 | 0.6856 |
| Random Forest ANOVA4 | combined ECFP4+RDKit ANOVA 4D | 0.6529 | 0.6525 | 0.6605 | 0.6455 | 0.6525 | 0.3051 | 0.7038 | 0.7093 |
| LightGBM PCA4 | combined ECFP4+RDKit PCA 4D | 0.5659 | 0.5828 | 0.5990 | 0.5364 | 0.5834 | 0.1688 | 0.6129 | 0.6482 |
| Random Forest PCA4 | combined ECFP4+RDKit PCA 4D | 0.5441 | 0.5703 | 0.5904 | 0.5045 | 0.5719 | 0.1469 | 0.6120 | 0.6533 |
| Q4 re-upload PCA4 | combined ECFP4+RDKit PCA 4D | 0.5813 | 0.5174 | 0.5257 | 0.6500 | 0.5259 | 0.0502 | 0.5430 | 0.5802 |
| Q2 PCA4 | combined ECFP4+RDKit PCA 4D | 0.6059 | 0.4156 | 0.4902 | 0.7932 | 0.4776 | -0.0688 | 0.4787 | 0.4904 |

## Remaining scope

No 512-, 1024-, or full-cohort runs were started automatically.
