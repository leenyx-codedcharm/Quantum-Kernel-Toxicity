# SMILES-BERT classical and quantum comparison, full cohort

Generated 2026-12-16T17:32:12.844349+00:00.

Cohort: `full` - 7790 training molecules (3861 blockers, 3929 non-blockers) and 869 validation molecules (440 blockers, 429 non-blockers). The validation partition is the frozen `scaffold_r0` validation split, the same 869 molecules the pilot scored, so the two cohorts differ only in how many molecules were used to fit.

## The answer

**On the full cohort, a quantum circuit on the reduced SMILES-BERT matrix did not beat the classical models on that identical matrix, under either readout.**

The circuit was given `smiles_bert_anova_4d`, `smiles_bert_anova_8d`. On those matrices the best classical AUROC was 0.7248, and the best quantum AUROC on the same matrix was 0.6893 with the pre-selected `overlap` readout and 0.7052 with the `sigmoid` readout. Across all 48 paired comparisons (24 `overlap`, 24 `sigmoid`), DeLong's test at alpha 0.05 favoured the classical model in 34 and the quantum model in 0.

The classical arm's best AUROC on *any* reduced matrix was 0.7692, which is higher than the matched figure because it includes reduced matrices no circuit was run on. That number is not part of the paired comparison, and the circuit was not given the chance to match it.

## What was held identical between the two arms

Both arms consume the same frozen encoder output, the same pooled embedding, the same training-only projection and the same molecule IDs. The circuit receives the reduced matrix multiplied by one global scalar fitted on the training rows, which is a bijection:

- `smiles_bert_anova_4d` (4 features): angle factor 0.37300114, maximum deviation from a single scalar 5.551e-17, reduced checksum `7641f46b64541a55`, angle checksum `85bf14b81dbeeebe`.
- `smiles_bert_anova_8d` (8 features): angle factor 0.37300114, maximum deviation from a single scalar 5.551e-17, reduced checksum `b5c6607cce1ea323`, angle checksum `ad1bb63d117576e7`.

The classical arm on the reduced matrices receives exactly those reduced matrices and nothing else, so the matched comparison gives the classical model no feature the circuit does not have.

## The classical arm

| representation | features | model | AUROC | AUPRC | F1 | MCC |
|---|---:|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | 4 | mlp | 0.7106 | 0.7085 | 0.6382 | 0.2998 |
| `smiles_bert_anova_4d` | 4 | logistic_regression | 0.7033 | 0.7013 | 0.6379 | 0.2657 |
| `smiles_bert_anova_4d` | 4 | lightgbm | 0.6994 | 0.6930 | 0.6470 | 0.2841 |
| `smiles_bert_anova_4d` | 4 | random_forest | 0.6933 | 0.6744 | 0.6275 | 0.2569 |
| `smiles_bert_anova_8d` | 8 | mlp | 0.7248 | 0.7156 | 0.6492 | 0.3230 |
| `smiles_bert_anova_8d` | 8 | random_forest | 0.7224 | 0.7196 | 0.6448 | 0.3037 |
| `smiles_bert_anova_8d` | 8 | lightgbm | 0.7190 | 0.7204 | 0.6386 | 0.2897 |
| `smiles_bert_anova_8d` | 8 | logistic_regression | 0.7021 | 0.6975 | 0.6438 | 0.2843 |
| `smiles_bert_cls_768d` | 768 | lightgbm | 0.8013 | 0.8067 | 0.7292 | 0.4619 |
| `smiles_bert_cls_768d` | 768 | random_forest | 0.7889 | 0.7969 | 0.6943 | 0.4081 |
| `smiles_bert_cls_768d` | 768 | mlp | 0.7883 | 0.7774 | 0.7114 | 0.4153 |
| `smiles_bert_cls_768d` | 768 | logistic_regression | 0.7605 | 0.7540 | 0.7082 | 0.3860 |
| `smiles_bert_pca_16d` | 16 | mlp | 0.7692 | 0.7621 | 0.6908 | 0.3910 |
| `smiles_bert_pca_16d` | 16 | lightgbm | 0.7661 | 0.7611 | 0.6967 | 0.3950 |
| `smiles_bert_pca_16d` | 16 | random_forest | 0.7658 | 0.7598 | 0.6860 | 0.3793 |
| `smiles_bert_pca_16d` | 16 | logistic_regression | 0.7370 | 0.7389 | 0.6988 | 0.3807 |
| `smiles_bert_pca_4d` | 4 | mlp | 0.7200 | 0.7100 | 0.6551 | 0.3146 |
| `smiles_bert_pca_4d` | 4 | lightgbm | 0.7149 | 0.6993 | 0.6481 | 0.3008 |
| `smiles_bert_pca_4d` | 4 | logistic_regression | 0.7032 | 0.6964 | 0.6274 | 0.2740 |
| `smiles_bert_pca_4d` | 4 | random_forest | 0.6984 | 0.6890 | 0.6550 | 0.3195 |
| `smiles_bert_pca_8d` | 8 | mlp | 0.7417 | 0.7287 | 0.6775 | 0.3632 |
| `smiles_bert_pca_8d` | 8 | random_forest | 0.7375 | 0.7328 | 0.6866 | 0.3743 |
| `smiles_bert_pca_8d` | 8 | lightgbm | 0.7303 | 0.7260 | 0.6796 | 0.3532 |
| `smiles_bert_pca_8d` | 8 | logistic_regression | 0.7249 | 0.7124 | 0.6726 | 0.3277 |

The full 768-dimensional embedding peaks at AUROC 0.8013 (lightgbm). The reduced matrices peak at AUROC 0.7692 (`smiles_bert_pca_16d`, mlp), which is a matrix the quantum arm was not run on.

## The quantum arm

### `overlap` readout

4 qubits, 2 layers, `multi_projected` encoding with 4 projections per qubit, adam at learning rate 0.1, 40 epochs, patience 12, device `default.qubit`, 3-fold scaffold-grouped out-of-fold split.

| representation | seed | epochs | best epoch | final loss | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | 20261201 | 19 | 7 | 0.6942 | 0.6511 | 0.6152 | 0.6780 | 0.1147 |
| `smiles_bert_anova_4d` | 20261202 | 40 | 39 | 0.6633 | 0.6893 | 0.6843 | 0.6488 | 0.2771 |
| `smiles_bert_anova_4d` | 20261203 | 20 | 8 | 0.6931 | 0.6748 | 0.6648 | 0.2721 | 0.1513 |
| `smiles_bert_anova_8d` | 20261201 | 19 | 7 | 0.6935 | 0.5799 | 0.5712 | 0.6744 | 0.0727 |
| `smiles_bert_anova_8d` | 20261202 | 19 | 7 | 0.6903 | 0.6009 | 0.5882 | 0.1377 | 0.0635 |
| `smiles_bert_anova_8d` | 20261203 | 19 | 7 | 0.6930 | 0.6009 | 0.5885 | 0.6709 | 0.0824 |

0 of 6 runs were budget-limited (best epoch equal to the last epoch completed). Wall time: 64.4s of fitting and 153.3s of out-of-fold refitting.

No run here was cut off by the epoch budget, so none of these scores is a lower bound caused by the stopping rule.

### `sigmoid` readout

4 qubits, 2 layers, `multi_projected` encoding with 4 projections per qubit, adam at learning rate 0.1, 40 epochs, patience 12, device `default.qubit`, 3-fold scaffold-grouped out-of-fold split.

| representation | seed | epochs | best epoch | final loss | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | 20261201 | 40 | 36 | 0.6528 | 0.6949 | 0.6951 | 0.6399 | 0.2774 |
| `smiles_bert_anova_4d` | 20261202 | 40 | 40 | 0.6508 | 0.7027 | 0.6979 | 0.6296 | 0.2639 |
| `smiles_bert_anova_4d` | 20261203 | 40 | 38 | 0.6499 | 0.7052 | 0.7005 | 0.6246 | 0.2621 |
| `smiles_bert_anova_8d` | 20261201 | 40 | 39 | 0.6543 | 0.6850 | 0.6678 | 0.6301 | 0.2712 |
| `smiles_bert_anova_8d` | 20261202 | 40 | 40 | 0.6570 | 0.6712 | 0.6648 | 0.6150 | 0.2220 |
| `smiles_bert_anova_8d` | 20261203 | 29 | 17 | 0.6563 | 0.6761 | 0.6582 | 0.6333 | 0.2588 |

2 of 6 runs were budget-limited (best epoch equal to the last epoch completed). Wall time: 96.1s of fitting and 202.6s of out-of-fold refitting.

The 2 budget-limited runs are a lower bound on what those seeds would have reached: the loss had not stopped improving when the epoch budget ran out, so their scores are conservative for the circuit rather than favourable to it.

## The matched comparison

Classical and quantum on the identical reduced matrix, the same molecules, the same training rows and the same threshold policy. A difference here is attributable to the circuit and to nothing else.

### `overlap`

| representation | classical model | classical AUROC | quantum AUROC | difference | DeLong p |
|---|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.6511 | +0.0483 | 1.28e-03 |
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.6893 | +0.0102 | 4.10e-01 |
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.6748 | +0.0246 | 6.37e-02 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.6511 | +0.0522 | 8.96e-06 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.6893 | +0.0140 | 4.14e-02 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.6748 | +0.0285 | 1.75e-03 |
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.6511 | +0.0595 | 5.97e-07 |
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.6893 | +0.0214 | 1.77e-02 |
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.6748 | +0.0358 | 3.14e-04 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.6511 | +0.0422 | 9.62e-03 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.6893 | +0.0040 | 7.82e-01 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.6748 | +0.0185 | 2.08e-01 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.5799 | +0.1391 | 7.72e-13 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.6009 | +0.1181 | 1.60e-09 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.6009 | +0.1181 | 7.22e-11 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.5799 | +0.1221 | 1.41e-11 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.6009 | +0.1011 | 5.63e-09 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.6009 | +0.1012 | 6.59e-10 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.5799 | +0.1449 | 5.89e-16 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.6009 | +0.1239 | 7.10e-12 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.6009 | +0.1239 | 3.87e-14 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.5799 | +0.1425 | 2.71e-14 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.6009 | +0.1215 | 1.55e-10 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.6009 | +0.1215 | 3.04e-12 |

At alpha 0.05: 20 classical-favouring, 0 quantum-favouring, 4 inconclusive of 24. On positive F1 the scaffold-grouped paired bootstrap is significant in 8 of 24, and favours the quantum arm in 0 of those.

### `sigmoid`

| representation | classical model | classical AUROC | quantum AUROC | difference | DeLong p |
|---|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.6949 | +0.0045 | 6.75e-01 |
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.7027 | -0.0033 | 7.53e-01 |
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.7052 | -0.0058 | 5.69e-01 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.6949 | +0.0084 | 3.12e-02 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.7027 | +0.0006 | 7.91e-01 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.7052 | -0.0019 | 4.52e-01 |
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.6949 | +0.0158 | 4.94e-03 |
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.7027 | +0.0079 | 7.23e-02 |
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.7052 | +0.0054 | 1.87e-01 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.6949 | -0.0016 | 9.07e-01 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.7027 | -0.0094 | 4.70e-01 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.7052 | -0.0119 | 3.49e-01 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.6850 | +0.0340 | 7.13e-03 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.6712 | +0.0478 | 2.29e-04 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.6761 | +0.0429 | 1.11e-03 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.6850 | +0.0171 | 4.00e-02 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.6712 | +0.0308 | 9.81e-04 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.6761 | +0.0259 | 4.58e-03 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.6850 | +0.0399 | 6.01e-05 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.6712 | +0.0536 | 5.67e-07 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.6761 | +0.0487 | 4.44e-06 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.6850 | +0.0375 | 1.67e-03 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.6712 | +0.0512 | 4.21e-05 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.6761 | +0.0463 | 2.03e-04 |

At alpha 0.05: 14 classical-favouring, 0 quantum-favouring, 10 inconclusive of 24. On positive F1 the scaffold-grouped paired bootstrap is significant in 3 of 24, and favours the quantum arm in 0 of those.

## Statistical power, stated plainly

- overlap: 4 of 24 paired AUROC comparisons are inconclusive at alpha 0.05. An inconclusive DeLong result is not evidence that the two models are equal; it is a statement that this validation set cannot separate them.
- sigmoid: 10 of 24 paired AUROC comparisons are inconclusive at alpha 0.05. An inconclusive DeLong result is not evidence that the two models are equal; it is a statement that this validation set cannot separate them.

- Three quantum seeds per representation quantify the circuit's own run-to-run spread. They are not independent replicates of the experiment: every seed sees the same training molecules, the same embedding and the same projection, so the across-seed standard deviation understates the uncertainty of the result.

## Does the embedding beat the fingerprint on the full cohort?

| model | ECFP4+RDKit AUROC | SMILES-BERT AUROC | difference | DeLong p |
|---|---:|---:|---:|---:|
| logistic_regression | 0.7524 | 0.7605 | -0.0081 | 6.72e-01 |
| random_forest | 0.8516 | 0.7889 | +0.0627 | 1.30e-07 |
| lightgbm | 0.8624 | 0.8013 | +0.0611 | 2.34e-07 |
| mlp | 0.8104 | 0.7883 | +0.0221 | 1.64e-01 |

The fingerprint is significantly better for 2 of 4 models and the embedding for 0. This is a matched comparison: identical molecules, identical model definitions, identical folds and identical threshold policy, so the representation is the only difference.

## The compute budget and what it bought

The pilot's 24 quantum runs were reviewed before anything was launched. Of those, 12 were budget-limited, and the review ranked the configurations on pooled training-side out-of-fold AUROC rather than on validation.

Selected: representations anova_4d, anova_8d, readouts overlap, sigmoid, seeds 20261201, 20261202, 20261203, epochs 40 (unchanged from the pilot). The estimated cost measured on the real full-cohort matrices was 14.3 minutes against a 120-minute budget.

- The epoch budget is left at 40. It is not increased: the pilot's inner folds chose a best epoch with a median of 8 to 22, so a longer budget would mostly buy epochs that the patience counter already rejects. Raising it would also make the full-cohort numbers incomparable with the pilot's.
- Both readouts are run rather than one. The pilot found that the better readout reversed between the fingerprint input and this SMILES-BERT input, and the readout choice was not pre-registered. Dropping either one now would settle a question the evidence has not settled.
- The two ANOVA representations are selected because they rank first and second on training-side out-of-fold AUROC for the sigmoid readout and first and third for overlap, and because the pilot's degenerate runs (MCC exactly 0) were all on anova_4d with the overlap readout, which is exactly the failure the full cohort needs to test rather than avoid.
- The PCA representations are not run at full scale. They rank below both ANOVA representations on training-side evidence for both readouts, and the deliverable is a comparison of the strongest justified configuration, not a re-run of the pilot grid.
- Three seeds are kept, matching the pilot, so the across-seed spread is measured rather than assumed. The measured cost above shows this fits inside the compute budget.

## The feature space

The projections were fitted on training rows only, and the two-dimensional pictures were fitted on training rows only as well.

| projection | dimension | fitted on | training-fold CV AUROC |
|---|---:|---|---:|
| `pca_4d` | 4 | training rows only | 0.6573 |
| `pca_8d` | 8 | training rows only | 0.6705 |
| `anova_4d` | 4 | training rows only | 0.6627 |
| `anova_8d` | 8 | training rows only | 0.6691 |
| `pca_16d` | 16 | training rows only | 0.6809 |

t-SNE and UMAP are visualisation tools. A picture that looks separated does not show that a model generalises, and a picture that looks mixed does not show that it cannot. No model, pooling method or projection was selected on the basis of these plots, and no test data was used to make them. Figures: `SMILES_BERT_FEATURE_SPACE_TSNE_full.png`, `SMILES_BERT_FEATURE_SPACE_UMAP_full.png`, `SMILES_BERT_REDUCED_PCA_4D_TSNE_full.png`, `SMILES_BERT_REDUCED_PCA_8D_TSNE_full.png`.

## Limitations

1. **The quantum arm ran a deliberately narrow selection.** 2 of the pilot's four representations were run at this scale, chosen on training-side evidence. The PCA representations have no full-cohort quantum measurement, so the pilot's PCA numbers are the only ones available for them.
2. **Stopping is governed by patience on the training loss.** The circuit is fitted with no evaluation set, so the patience counter never sees a held-out score. That is the correct choice for a leakage-free run, and it also means the stopping point says nothing about generalisation.
3. **Three seeds are not independent replicates.** Every seed sees the same training molecules, the same embedding and the same projection, so the across-seed spread understates the uncertainty.
4. **The result is specific to this circuit on this input.** It does not show that quantum machine learning cannot help on hERG, and it does not show that it can.
5. **The frozen encoder was not pretrained on hERG.** ChemBERTa was pretrained on ZINC with a masked-language-model objective.
6. **The test partition was never loaded.** Every number here is a validation number.

## Deliverables

- `SMILES_BERT_CLASSICAL_RESULTS_full.csv`
- `SMILES_BERT_QUANTUM_RESULTS_full.csv`
- `SMILES_BERT_QUANTUM_RESULTS_full_sigmoid.csv`
- `SMILES_BERT_MATCHED_COMPARISON_full.csv`
- `SMILES_BERT_MATCHED_COMPARISON_full_sigmoid.csv`
- `SMILES_BERT_STATISTICAL_COMPARISON_full.csv`
- `SMILES_BERT_TRAINING_HISTORY_full.csv`
- `SMILES_BERT_TRAINING_HISTORY_full_sigmoid.csv`
- `SMILES_BERT_RUN_MANIFEST_full.json`
- `SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json`
- `SMILES_BERT_FEATURE_ANALYSIS_full.json`

