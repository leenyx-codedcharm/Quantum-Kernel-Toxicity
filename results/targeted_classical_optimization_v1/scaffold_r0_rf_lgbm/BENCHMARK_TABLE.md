# Targeted Classical Benchmark Table

## Status

Partial, resumable run. Every listed candidate has complete five-fold scaffold CV results. No validation or test partition was used.

| Rank | Model | Candidate | Parameters | Accuracy | Precision | Recall | Pos. F1 | Macro F1 | Balanced acc. | MCC | AUROC | AUPRC | Fit s |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -- | class_prior | 0 | `{}` | 0.5044 +/- 0.0002 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.3353 +/- 0.0001 | 0.5000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.4956 +/- 0.0002 | 0.0000 +/- 0.0000 |
| 1 | random_forest | 5 | `{"class_weight": "balanced", "min_samples_leaf": 1, "n_estimators": 500}` | 0.7738 +/- 0.0146 | 0.7923 +/- 0.0206 | 0.7374 +/- 0.0220 | 0.7636 +/- 0.0157 | 0.7733 +/- 0.0146 | 0.7735 +/- 0.0146 | 0.5489 +/- 0.0294 | 0.8514 +/- 0.0087 | 0.8547 +/- 0.0119 | 27.6071 +/- 2.3560 |
| 2 | random_forest | 8 | `{"class_weight": null, "min_samples_leaf": 1, "n_estimators": 700}` | 0.7769 +/- 0.0112 | 0.8008 +/- 0.0152 | 0.7325 +/- 0.0244 | 0.7648 +/- 0.0141 | 0.7762 +/- 0.0114 | 0.7765 +/- 0.0113 | 0.5557 +/- 0.0221 | 0.8507 +/- 0.0091 | 0.8543 +/- 0.0114 | 34.3244 +/- 1.5457 |
| 3 | random_forest | 1 | `{"class_weight": "balanced", "min_samples_leaf": 1, "n_estimators": 300}` | 0.7733 +/- 0.0132 | 0.7917 +/- 0.0202 | 0.7371 +/- 0.0228 | 0.7631 +/- 0.0143 | 0.7728 +/- 0.0132 | 0.7730 +/- 0.0131 | 0.5479 +/- 0.0265 | 0.8505 +/- 0.0088 | 0.8534 +/- 0.0121 | 14.5452 +/- 0.4009 |
| 4 | random_forest | 4 | `{"class_weight": null, "min_samples_leaf": 1, "n_estimators": 500}` | 0.7743 +/- 0.0103 | 0.7972 +/- 0.0138 | 0.7309 +/- 0.0245 | 0.7624 +/- 0.0135 | 0.7737 +/- 0.0106 | 0.7739 +/- 0.0104 | 0.5504 +/- 0.0202 | 0.8504 +/- 0.0091 | 0.8541 +/- 0.0114 | 32.4895 +/- 1.4745 |
| 5 | random_forest | 0 | `{"class_weight": null, "min_samples_leaf": 1, "n_estimators": 300}` | 0.7742 +/- 0.0133 | 0.7951 +/- 0.0157 | 0.7337 +/- 0.0241 | 0.7630 +/- 0.0158 | 0.7736 +/- 0.0134 | 0.7738 +/- 0.0133 | 0.5499 +/- 0.0262 | 0.8500 +/- 0.0103 | 0.8537 +/- 0.0122 | 14.3106 +/- 1.3835 |
| 6 | random_forest | 2 | `{"class_weight": null, "min_samples_leaf": 4, "n_estimators": 300}` | 0.7540 +/- 0.0135 | 0.7907 +/- 0.0196 | 0.6856 +/- 0.0191 | 0.7342 +/- 0.0149 | 0.7526 +/- 0.0135 | 0.7534 +/- 0.0135 | 0.5121 +/- 0.0276 | 0.8378 +/- 0.0117 | 0.8411 +/- 0.0149 | 11.9581 +/- 0.2413 |
| 7 | random_forest | 6 | `{"class_weight": null, "min_samples_leaf": 4, "n_estimators": 500}` | 0.7537 +/- 0.0165 | 0.7917 +/- 0.0218 | 0.6830 +/- 0.0242 | 0.7331 +/- 0.0191 | 0.7521 +/- 0.0167 | 0.7530 +/- 0.0166 | 0.5117 +/- 0.0335 | 0.8375 +/- 0.0127 | 0.8410 +/- 0.0162 | 20.5777 +/- 0.7205 |
| 8 | random_forest | 7 | `{"class_weight": "balanced", "min_samples_leaf": 4, "n_estimators": 500}` | 0.7530 +/- 0.0120 | 0.7879 +/- 0.0172 | 0.6869 +/- 0.0190 | 0.7338 +/- 0.0136 | 0.7517 +/- 0.0120 | 0.7524 +/- 0.0120 | 0.5098 +/- 0.0243 | 0.8365 +/- 0.0119 | 0.8403 +/- 0.0156 | 20.6183 +/- 1.0031 |
| 9 | random_forest | 3 | `{"class_weight": "balanced", "min_samples_leaf": 4, "n_estimators": 300}` | 0.7508 +/- 0.0126 | 0.7841 +/- 0.0177 | 0.6866 +/- 0.0202 | 0.7320 +/- 0.0145 | 0.7495 +/- 0.0127 | 0.7503 +/- 0.0126 | 0.5051 +/- 0.0256 | 0.8360 +/- 0.0121 | 0.8399 +/- 0.0155 | 12.3782 +/- 0.9890 |

## Interpretation

- Candidate ranking is exploratory and uses mean training-partition AUROC.
- Metrics use a fixed threshold of 0.50.
- This table is not a final test-evaluation table.
