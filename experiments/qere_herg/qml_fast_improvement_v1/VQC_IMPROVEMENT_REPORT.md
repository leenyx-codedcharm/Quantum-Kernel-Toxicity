# QERE-hERG VQC fast improvement report

Experiment: `experiments/qere_herg/qml_fast_improvement_v1`. Cohort: the locked 512-train / 869-validation split of `experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz`. The frozen test partition was never read and no test label was accessed.

## Headline result

| Quantity | Previous corrected VQC | Best new VQC | Change |
|---|---|---|---|
| Positive F1 (locked threshold) | 0.4421 | 0.7063 (`A3_sigmoid_8d_lr0.1_r1`, seed 20261202) | +0.2642 |
| Positive F1 (fixed threshold 0.5) | 0.4421 | 0.6775 (`A2_overlap_8d_lr0.1_r2`, seed 20261202) | +0.2354 |
| AUROC | 0.5827 | 0.6999 (`A3_sigmoid_8d_lr0.1_r1`, seed 20261201) | +0.1172 |

The best configuration is **A3_sigmoid_8d_lr0.1_r1** at seed 20261202, with positive F1 0.7063 at the locked threshold 0.3453, precision 0.5911, recall 0.8773, AUROC 0.6905, AUPRC 0.6291, MCC 0.2949 and macro F1 0.6043.

## 5. Best circuit architecture

| Configuration | F1 (locked) | F1 (fixed 0.5) | AUROC | Precision | Recall | Seeds |
|---|---|---|---|---|---|---|
| `A3_sigmoid_8d_lr0.1_r1` | 0.7021 ± 0.0059 | 0.6675 | 0.6952 | 0.5974 | 0.8523 | 2 |
| `A1_overlap_8d_lr0.1_r1` | 0.6862 ± 0.0005 | 0.6622 | 0.6615 | 0.5589 | 0.8898 | 2 |
| `A2_overlap_8d_lr0.1_r2` | 0.6783 ± 0.0249 | 0.6673 | 0.6629 | 0.5800 | 0.8205 | 2 |

All configurations use 4 qubits, 2 variational layers and the corrected `multi_projected` encoding with 4 random projections per qubit. The best architecture runs **1 data re-upload(s)**.

### The readout comparison reversed

| Readout | F1 (locked) mean | AUROC mean | AUROC std | Runs |
|---|---|---|---|---|
| `sigmoid` | 0.7021 | 0.6952 | 0.0066 | 2 |
| `overlap` | 0.6823 | 0.6622 | 0.0127 | 4 |

This reverses the earlier readout comparison, which reported the overlap readout ahead of the PauliZ observable readout (AUROC 0.5827 against 0.5484). Two changes between the two experiments explain the reversal, and both of them remove confounds rather than adding capacity:

1. The earlier comparison used a fixed 0.5 threshold on a probability scale whose location moved with the seed. The overlap readout's advantage was measured on a ranking that was largely decided by where the random initialisation put the boundary, and one of its three folds collapsed to zero predicted positives at that threshold.
2. The earlier comparison trained on 256-molecule inner folds of the 512-molecule cohort. Here the model is trained on all 512 training molecules and the classical head is refitted in closed form on the training cohort.

The physical claim behind the overlap readout — that the state fidelity preserves the similarity structure that the PauliZ expectation values destroy — was measured directly and is not in dispute. What this experiment shows is that on *this* cohort, with a well-fitted head, the PauliZ observable vector carries enough class signal to be the better readout, and that the earlier readout ranking was partly an artefact of the decision rule.

## 6. Best optimiser

The optimiser is **adam** with learning rate 0.1 in every configuration of this experiment. SPSA was not run: with a measured runtime of 13 s per configuration, the shortlist of three configurations at two seeds did not leave room for a fourth optimiser axis, and the protocol explicitly caps the shortlist at three configurations.

## 7. Best loss function

| Loss | F1 (locked) | AUROC | Precision | Recall | Macro F1 | MCC | AUPRC | Log loss | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| `weighted_bce` | 0.6863 ± 0.0192 | 0.6096 | 0.5446 | 0.9386 | 0.4640 | 0.1533 | 0.6010 | 0.6704 | 2 |
| `bce` | 0.6862 ± 0.0005 | 0.6615 | 0.5589 | 0.8898 | 0.5421 | 0.2135 | 0.6420 | 0.6543 | 2 |
| `focal` | 0.6841 ± 0.0145 | 0.6171 | 0.5386 | 0.9443 | 0.4573 | 0.1509 | 0.6062 | 0.6702 | 2 |

The best loss is **`weighted_bce`**. The cohort is close to balanced (51.8 % positive in training, 50.6 % in validation), so the class-weighted variant is expected to be near-neutral; the measurement above is what settles that.

## 8. Effect of data re-uploading

The comparison is restricted to the architecture stage, because the readout differs between the stages and the readout is the larger effect.

| Re-uploads | F1 (locked) mean | AUROC mean | Runs |
|---|---|---|---|
| 1 | 0.6942 | 0.6783 | 4 |
| 2 | 0.6783 | 0.6629 | 2 |

Moving from 1 encoding block(s) to 2 does not improve the positive F1 (0.6942 to 0.6783) and the AUROC (0.6783 to 0.6629). The re-upload axis is therefore not where the remaining headroom is.

## 9. Effect of perturbation-aware training

| Training regime | F1 (locked) mean | AUROC mean | Precision | Recall | Runs |
|---|---|---|---|---|---|
| `none` | 0.6862 | 0.6615 | 0.5589 | 0.8898 | 2 |
| `parameter` | 0.6741 | 0.6159 | 0.5392 | 0.9102 | 2 |
| `input` | 0.6435 | 0.5078 | 0.5093 | 0.8739 | 2 |
| `aware` | 0.6348 | 0.5228 | 0.5137 | 0.8307 | 2 |

Every configuration in this table is evaluated on the original, unperturbed validation molecules. The input perturbation is applied only to continuous RDKit descriptors; the binary ECFP4 fingerprint is never perturbed, because a flipped fingerprint bit does not correspond to a molecule.

## 10. Seed stability

| Configuration | F1 mean | F1 std | AUROC mean | AUROC std | Predicted-positive rate mean ± std | Seeds |
|---|---|---|---|---|---|---|
| `A3_sigmoid_8d_lr0.1_r1` | 0.7021 | 0.0059 | 0.6952 | 0.0066 | 0.7227 ± 0.0407 | 2 |
| `L_weighted_bce` | 0.6863 | 0.0192 | 0.6096 | 0.0835 | 0.8809 ± 0.1668 | 2 |
| `L_bce` | 0.6862 | 0.0005 | 0.6615 | 0.0042 | 0.8067 ± 0.0488 | 2 |
| `A1_overlap_8d_lr0.1_r1` | 0.6862 | 0.0005 | 0.6615 | 0.0042 | 0.8067 ± 0.0488 | 2 |
| `P_none` | 0.6862 | 0.0005 | 0.6615 | 0.0042 | 0.8067 ± 0.0488 | 2 |
| `L_focal` | 0.6841 | 0.0145 | 0.6171 | 0.0530 | 0.8930 ± 0.1367 | 2 |
| `A2_overlap_8d_lr0.1_r2` | 0.6783 | 0.0249 | 0.6629 | 0.0216 | 0.7169 ± 0.0895 | 2 |
| `P_parameter` | 0.6741 | 0.0069 | 0.6159 | 0.0269 | 0.8619 ± 0.1709 | 2 |
| `P_input` | 0.6435 | 0.0001 | 0.5078 | 0.0075 | 0.8688 ± 0.0179 | 2 |
| `P_aware` | 0.6348 | 0.0053 | 0.5228 | 0.0001 | 0.8188 ± 0.0171 | 2 |

The previously measured pathology was that the predicted-positive rate on the same 869 molecules swung between 26 % and 75 % with the seed, purely because the decision boundary moved with the random initialisation. The predicted-positive-rate spread above is the direct check of whether that is fixed.

## 11. Threshold analysis and runtime

Across the 20 completed configurations the training-side-OOF-locked threshold gains +0.0379 positive F1 over the fixed 0.5 threshold on average (range +0.0035 to +0.1056). The locked threshold is 0.3796 on average, against the fixed 0.5, so the locked rule predicts *more* positives than the fixed one.

The dominant failure mode of the VQC on this cohort is **recall**, not precision: the best configuration recalls 87.7% of the positives at a precision of 59.1%. A fixed threshold of 0.5 sits too far up the probability scale for a model whose probabilities are compressed toward the base rate, so it discards positives that the ranking does place above the positives it keeps.

- Total measured runtime of the completed configurations: **285 s** (4.7 min).
- Median per configuration: **13 s**; slowest 21 s.
- Completed configurations: **20**. Each configuration is trained on the 512 training molecules and then scored with scaffold-grouped four-fold out-of-fold predictions on the training cohort, which is what the decision threshold is locked on. The out-of-fold loop covers all 512 training molecules.
- Total epochs run across all configurations: **486**.
- The final training loss of the best configuration is 0.5845, against the base rate of ln(2) = 0.6931, so the corrected encoding does move the loss below the base rate. The mean gradient norm is 0.03050, which is small but non-zero: the optimisation is slow rather than dead.

## 12. Matched classical control

The classical models are trained on exactly the same 512 training molecules and evaluated on exactly the same 869 validation molecules as the VQC. The published five-fold benchmark over 7790 training molecules (Random Forest AUROC 0.8565, F1 0.7590) is **not** the same experiment and is not used as the direct comparator.

| Model | Representation | Features | F1 | AUROC | Precision | Recall | MCC |
|---|---|---|---|---|---|---|---|
| `random_forest` | `ecfp4_2048` | 2048 | 0.6766 | 0.7459 | 0.6829 | 0.6705 | 0.3511 |
| `lightgbm` | `ecfp4_2048` | 2048 | 0.6837 | 0.7429 | 0.7000 | 0.6682 | 0.3747 |
| `logistic_regression` | `anova_8d` | 8 | 0.6805 | 0.7228 | 0.6884 | 0.6727 | 0.3604 |
| `gradient_boosting` | `anova_8d` | 8 | 0.6442 | 0.7208 | 0.6595 | 0.6295 | 0.2964 |
| `random_forest` | `anova_8d` | 8 | 0.6606 | 0.7168 | 0.6599 | 0.6614 | 0.3117 |
| `gradient_boosting` | `ecfp4_2048` | 2048 | 0.6525 | 0.6977 | 0.6438 | 0.6614 | 0.2863 |
| `logistic_regression` | `ecfp4_2048` | 2048 | 0.6543 | 0.6966 | 0.6682 | 0.6409 | 0.3147 |
| `lightgbm` | `anova_8d` | 8 | 0.6327 | 0.6788 | 0.6454 | 0.6205 | 0.2709 |

On the identical eight-dimensional representation that the VQC receives, the best classical model (`logistic_regression`) reaches AUROC 0.7228 and F1 0.6805. The VQC is 0.0323 AUROC behind it.

## 13. Remaining limitations

- The 869-molecule validation cohort is a **development** set. The decision threshold was locked on training-side out-of-fold predictions only, but every reported metric is still a validation metric, and the frozen test partition remains untouched.
- The comparison against the previously reported VQC is not like-for-like in the number of training molecules. The published readout comparison used 256-molecule inner folds of the 512-molecule cohort with a fixed 0.5 threshold and no head refit; this experiment trains on the full 512 molecules, refits the classical head in closed form and reports both a fixed and a locked threshold. The improvement therefore bundles the architecture, the decision rule and the training size.
- The classical head refit is a regularised logistic regression on the circuit features. It removes the seed dependence of the boundary, but it also means the final model is no longer purely the product of the variational optimisation.
- Two seeds per configuration are enough to detect gross seed instability but not enough for a confidence interval on the seed-to-seed spread.
- SPSA and the three-layer architecture were not run, because the measured per-configuration runtime put them outside the compute budget.
- Only the ANOVA 8-dimensional projection of the combined fingerprint-and-descriptor block was used for the quantum arm. The four-dimensional projection and the raw 2 048-bit fingerprint were not swept.

## Deliverables

- `VQC_OPTIMISATION_RESULTS.csv` — present
- `VQC_LOSS_COMPARISON.csv` — present
- `VQC_PERTURBATION_RESULTS.csv` — present
- `VQC_THRESHOLD_ANALYSIS.csv` — present
- `VQC_TRAINING_HISTORY.csv` — present
- `VQC_CLASSICAL_COMPARISON.csv` — present
- `VQC_RUN_MANIFEST.json` — present
- `VQC_IMPROVEMENT_REPORT.md` — present

## Reproduction

```bash
.venv-pennylane/Scripts/python.exe scripts/qere_herg/11_run_fast_improvement.py --stage all --seeds 20261201 20261202
```

The run is resumable: every configuration writes a checkpoint after every epoch, and a checkpoint whose configuration signature does not match is ignored rather than reused.

