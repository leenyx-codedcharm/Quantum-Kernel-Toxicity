# QERE-hERG Pilot Report

## Scope and safeguards

- This report documents a smoke/timing pilot on the locked `herg_karim/scaffold_r0` subset: 64 training and 128 validation molecules.
- Test labels, test predictions, and test metrics were not loaded or generated.
- Fingerprints were reused from the legacy cache; no fingerprints were regenerated.
- The split, processed table, existing benchmark outputs, and existing predictions were not modified.
- These single-seed validation metrics are descriptive only. They are not a five-split benchmark, do not establish superiority, and were not used to select a final architecture.

## Input and feature audit

- Processed dataset SHA-256: `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c`.
- Frozen split SHA-256: `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3`.
- Existing grouped-CV rows: 14; completed model families: logistic_regression.
- The existing grouped-CV process was left untouched. Its manifest indicates a stale `running` state; no restart was attempted.
- The pilot feature cache has 14 descriptors from RDKit 2022.09.5. The current grouped-CV cache has 217 descriptors from RDKit 2026.09.1; results using those different descriptor schemas must not be pooled as a matched comparison.

## Pilot models

- Classical matched-input models: 48 fitted model/projection pairs plus one class-prior control.
- Trainable PennyLane VQC cases: 5.
- PennyLane fidelity-kernel cases: 4.
- All classical, VQC, and kernel fits used training labels only. Validation labels were used to report validation metrics and choose the balanced-accuracy threshold.
- Positive-class F1 is reported at the fixed 0.5 threshold. The registered project-wide primary metric remains AUROC; this pilot does not amend that protocol.

## Descriptive validation metric table

| Family | Candidate | AUROC | Positive F1 (0.5) |
|---|---|---:|---:|
| Classical | logistic_regression / ecfp4_2048__pca__4d | 0.5063 | 0.3023 |
| Classical | rbf_svm / ecfp4_2048__pca__4d | 0.5488 | 0.6310 |
| Classical | random_forest / ecfp4_2048__pca__4d | 0.5166 | 0.3774 |
| Classical | mlp / ecfp4_2048__pca__4d | 0.5768 | 0.3095 |
| Classical | logistic_regression / ecfp4_2048__pca__8d | 0.4918 | 0.4286 |
| Classical | rbf_svm / ecfp4_2048__pca__8d | 0.4584 | 0.2941 |
| Classical | random_forest / ecfp4_2048__pca__8d | 0.4286 | 0.4160 |
| Classical | mlp / ecfp4_2048__pca__8d | 0.4510 | 0.3617 |
| Classical | logistic_regression / ecfp4_2048__anova__4d | 0.6326 | 0.5841 |
| Classical | rbf_svm / ecfp4_2048__anova__4d | 0.5995 | 0.5789 |
| Classical | random_forest / ecfp4_2048__anova__4d | 0.6339 | 0.5841 |
| Classical | mlp / ecfp4_2048__anova__4d | 0.6297 | 0.5841 |
| Classical | logistic_regression / ecfp4_2048__anova__8d | 0.6470 | 0.6195 |
| Classical | rbf_svm / ecfp4_2048__anova__8d | 0.5905 | 0.6154 |
| Classical | random_forest / ecfp4_2048__anova__8d | 0.6340 | 0.6140 |
| Classical | mlp / ecfp4_2048__anova__8d | 0.5753 | 0.4808 |
| Classical | logistic_regression / rdkit_2d_14__pca__4d | 0.5957 | 0.5517 |
| Classical | rbf_svm / rdkit_2d_14__pca__4d | 0.6662 | 0.6107 |
| Classical | random_forest / rdkit_2d_14__pca__4d | 0.5908 | 0.5802 |
| Classical | mlp / rdkit_2d_14__pca__4d | 0.6345 | 0.6277 |
| Classical | logistic_regression / rdkit_2d_14__pca__8d | 0.5549 | 0.4587 |
| Classical | rbf_svm / rdkit_2d_14__pca__8d | 0.5947 | 0.5484 |
| Classical | random_forest / rdkit_2d_14__pca__8d | 0.5321 | 0.4404 |
| Classical | mlp / rdkit_2d_14__pca__8d | 0.5704 | 0.5254 |
| Classical | logistic_regression / rdkit_2d_14__anova__4d | 0.5791 | 0.4779 |
| Classical | rbf_svm / rdkit_2d_14__anova__4d | 0.5095 | 0.5161 |
| Classical | random_forest / rdkit_2d_14__anova__4d | 0.5459 | 0.4833 |
| Classical | mlp / rdkit_2d_14__anova__4d | 0.5169 | 0.4878 |
| Classical | logistic_regression / rdkit_2d_14__anova__8d | 0.5812 | 0.4673 |
| Classical | rbf_svm / rdkit_2d_14__anova__8d | 0.5470 | 0.4921 |
| Classical | random_forest / rdkit_2d_14__anova__8d | 0.5188 | 0.4961 |
| Classical | mlp / rdkit_2d_14__anova__8d | 0.4832 | 0.4844 |
| Classical | logistic_regression / ecfp4_rdkit_2d_14__pca__4d | 0.5441 | 0.3736 |
| Classical | rbf_svm / ecfp4_rdkit_2d_14__pca__4d | 0.5217 | 0.6310 |
| Classical | random_forest / ecfp4_rdkit_2d_14__pca__4d | 0.5171 | 0.4960 |
| Classical | mlp / ecfp4_rdkit_2d_14__pca__4d | 0.5313 | 0.4874 |
| Classical | logistic_regression / ecfp4_rdkit_2d_14__pca__8d | 0.5419 | 0.4231 |
| Classical | rbf_svm / ecfp4_rdkit_2d_14__pca__8d | 0.5069 | 0.3168 |
| Classical | random_forest / ecfp4_rdkit_2d_14__pca__8d | 0.5402 | 0.5714 |
| Classical | mlp / ecfp4_rdkit_2d_14__pca__8d | 0.4844 | 0.3000 |
| Classical | logistic_regression / ecfp4_rdkit_2d_14__anova__4d | 0.6326 | 0.5841 |
| Classical | rbf_svm / ecfp4_rdkit_2d_14__anova__4d | 0.5995 | 0.5789 |
| Classical | random_forest / ecfp4_rdkit_2d_14__anova__4d | 0.6339 | 0.5841 |
| Classical | mlp / ecfp4_rdkit_2d_14__anova__4d | 0.6297 | 0.5841 |
| Classical | logistic_regression / ecfp4_rdkit_2d_14__anova__8d | 0.6389 | 0.6140 |
| Classical | rbf_svm / ecfp4_rdkit_2d_14__anova__8d | 0.6350 | 0.6016 |
| Classical | random_forest / ecfp4_rdkit_2d_14__anova__8d | 0.6379 | 0.6016 |
| Classical | mlp / ecfp4_rdkit_2d_14__anova__8d | 0.5782 | 0.4685 |
| Classical | class_prior / none | 0.5000 | 0.6310 |
| Trainable VQC | Q2_combined_pca_4d / ecfp4_rdkit_2d_14__pca__4d | 0.5262 | 0.5802 |
| Trainable VQC | Q4_combined_pca_4d / ecfp4_rdkit_2d_14__pca__4d | 0.5746 | 0.4615 |
| Trainable VQC | Q4_combined_anova_4d / ecfp4_rdkit_2d_14__anova__4d | 0.5894 | 0.4082 |
| Trainable VQC | Q7_combined_pca_8d / ecfp4_rdkit_2d_14__pca__8d | 0.5586 | 0.3958 |
| Trainable VQC | Q7_combined_anova_8d / ecfp4_rdkit_2d_14__anova__8d | 0.6455 | 0.5417 |
| Fidelity kernel | combined_pca_4d / ecfp4_rdkit_2d_14__pca__4d | 0.5166 | 0.5077 |
| Fidelity kernel | combined_anova_4d / ecfp4_rdkit_2d_14__anova__4d | 0.6010 | 0.5739 |
| Fidelity kernel | combined_pca_8d / ecfp4_rdkit_2d_14__pca__8d | 0.5140 | 0.5147 |
| Fidelity kernel | combined_anova_8d / ecfp4_rdkit_2d_14__anova__8d | 0.5601 | 0.5484 |

![Descriptive validation metric comparison](pilot_validation_comparison_final.png)

The figure is a validation-only descriptive view. It must not be interpreted as a final model ranking or evidence of quantum advantage.

## Runtime environment and warnings

- RDKit environment: Python 3.11.9, RDKit 2026.09.1, NumPy 2.4.6, pandas 3.1.0, scikit-learn 1.9.1, PyYAML 6.0.3; `pip check` passed.
- PennyLane environment: Python 3.11.9, PennyLane 0.45.1, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1. No packages were installed or upgraded.
- ANOVA selection emitted expected constant-feature/invalid-F-score warnings for zero-variance fingerprint bits in the 64-molecule training sample. No validation or test values were used to resolve them.
- scikit-learn 1.9.1 warned that `SVC(probability=True)` is deprecated for a future release; it still completed using training-only internal calibration in this pilot.
- Several MLP fits reached the configured 500-iteration limit without convergence. Those outputs remain smoke results, not tuned references.

## Incomplete work and risks

- The full five-scaffold, full-training grouped-CV candidate matrix is not complete.
- The current new grouped-CV run contains only Logistic Regression and class-prior candidates on `scaffold_r0`; no definitive best practical classical reference has been established.
- The QERE pilot uses 64 training molecules, one seed, and two fixed epochs. It is not a full optimization or robustness study.
- No quantum architecture was selected from validation or historical test results.
- No test-set evaluation was run; therefore no test confidence intervals or statistical comparisons are available.
- xTB coverage and external validation were outside this smoke stage.
- Runtime and fixed-configuration details are recorded in the accompanying `phase_a_audit_final.json` and pilot run manifests.

## Next research steps

1. Confirm the full classical grouped-CV process status and complete its training-only five-fold runs without overwriting existing result files.
2. Estimate and authorize runtime for multi-seed QERE training on all five frozen scaffold splits.
3. Pre-register model families, candidate budgets, matched input definitions, and any F1-primary amendment before using the held-out test partition.
4. Create an immutable model/threshold selection lock before test prediction or test-label access.
