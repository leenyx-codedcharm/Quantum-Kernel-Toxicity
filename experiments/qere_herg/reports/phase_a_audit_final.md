# QERE-hERG Phase A: Repository and Benchmark Audit

This is a read-only audit. No test labels, test metrics, or test predictions were read.

## Existing classical benchmark

- Historical completed benchmark: 180 tuning rows, 35 validation-selected rows, five frozen repeats.
- Its recorded RDKit version is 2022.09.5.
- Validation-only selected AUROC means by model are listed below; these historical results are not a substitute for matched training-only grouped CV.

| Model | Mean selected validation AUROC |
|---|---:|
| random_forest_combined | 0.8508 |
| lightgbm_combined | 0.8481 |
| tanimoto_svm_fingerprints | 0.8376 |
| random_forest_fingerprints | 0.8321 |
| lightgbm_fingerprints | 0.8256 |
| random_forest_descriptors | 0.7851 |
| lightgbm_descriptors | 0.7697 |

## Current training-only grouped CV

- Current CV inputs contain 14 completed trial rows and 70 fold-score rows, all on `scaffold_r0`.
- Completed model families are limited to Logistic Regression and the class-prior control; the current broad best-classical candidate is therefore not established.
- The 12-candidate Logistic Regression + ECFP4 run on `scaffold_r0` records 1.44 hours of model fit time.
- A separate F1 replay reports its reduced-scope OOF results; it is not a final test benchmark.

## Existing quantum work

- PennyLane 0.45.1 VQC lock: `validation_locked_test_not_evaluated`, 64 training and 128 validation molecules.
- Existing QM-hybrid validation screen: validation_learning_curve_screen_completed, train sizes [64, 128, 256, 512, 1024], 20 records.
- These pilot runs do not constitute a matched five-scaffold QERE comparison.

## Feature provenance and alignment

- Exact locked pilot inputs align to 64 train and 128 validation molecule IDs.
- The legacy feature cache contains 14 RDKit descriptors (RDKit 2022.09.5).
- The newer grouped-CV cache uses 217 RDKit descriptors generated with RDKit 2026.09.1. These feature protocols are not interchangeable.
- The audit uses the exact locked pilot IDs and does not load test labels.
- Cached all-row feature arrays and structural metadata are opened for row alignment; test feature values are not selected for fitting or evaluation.

## Safe next steps

- Build and execute only a small, resumable train/validation smoke pilot using `default.qubit`; do not open test labels.
- Use the same locked training and validation IDs for classical and quantum pilot inputs.
- Before any held-out test evaluation, finish baseline selection, record the QERE selection lock, and add the user-specified primary F1 protocol before accessing test labels.
- Estimate full grouped-CV runtime before extending beyond the pilot.

Input checksums and machine-readable details are in `phase_a_audit_final.json`.
