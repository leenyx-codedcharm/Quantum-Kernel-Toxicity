# QM-QRC Structural Pilot

One matched, sampled holdout from `herg_karim/scaffold_r0` (64 train, 128 validation, 128 test molecules).
This is a pilot result, not a five-repeat benchmark or evidence of quantum advantage.
Readouts were selected by validation AUROC and thresholds by validation balanced accuracy.
**Exploratory only:** test metrics were generated before the QM-QRC method was recorded in
`paper/protocol.md`; they are post hoc and must not guide future model selection. The run
also emitted LinearSVC convergence and SVC probability deprecation warnings.

| Model | AUROC | AUPRC | Positive F1 | MCC |
|---|---:|---:|---:|---:|
| Fixed Fidelity Kernel | 0.5704 | 0.4499 | 0.4082 | 0.0411 |
| Tanimoto-SVM | 0.6590 | 0.5752 | 0.5225 | 0.1693 |
| Trainable Fidelity Kernel | 0.5495 | 0.4347 | 0.1311 | -0.0327 |
| VQC COBYLA | 0.4598 | 0.3769 | 0.3889 | -0.0511 |
| VQC SPSA | 0.5110 | 0.4139 | 0.5315 | 0.0734 |
| quantum_2_layers_linear_svm | 0.5469 | 0.4801 | 0.4483 | 0.0113 |
| quantum_4_layers_linear_svm | 0.5043 | 0.3806 | 0.3689 | -0.0544 |
| quantum_6_layers_ridge | 0.5332 | 0.4260 | 0.1333 | -0.0121 |
| classical_2_layers_logistic_regression | 0.6122 | 0.4994 | 0.5512 | 0.1693 |
| classical_4_layers_logistic_regression | 0.6076 | 0.4926 | 0.5000 | 0.1606 |
| classical_6_layers_logistic_regression | 0.6084 | 0.4945 | 0.5574 | 0.1966 |
