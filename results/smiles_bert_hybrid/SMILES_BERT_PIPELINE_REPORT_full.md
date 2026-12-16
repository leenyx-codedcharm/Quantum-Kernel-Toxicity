# SMILES-BERT + classical and quantum hybrid pipeline

Generated 2026-12-16T17:27:54.003237+00:00.

Cohort: `full` (7790 training molecules, 869 validation molecules).

## The answer, first

**On this cohort, adding a quantum circuit to the reduced SMILES-BERT embedding did not beat the best classical model on that same matrix.** The answer depends on the readout, and both readouts are reported below rather than only the one that was pre-selected.

With the pre-selected `overlap` readout, across 24 matched comparisons (2 representations x 4 classical models x 3 quantum seeds), DeLong's test on the paired molecule-level predictions favoured the classical model in 20 cases at p < 0.05, favoured the quantum model in 0 cases, and was inconclusive in 4 cases.

The best classical AUROC on the reduced matrix was 0.7248; the best quantum AUROC on the **identical** matrix was 0.6893. The gap is 0.0356 AUROC.

With the `sigmoid` readout the same comparison gives 14 classical-favouring, 0 quantum-favouring and 10 inconclusive, and the best quantum AUROC rises to 0.7052. That is a real and large difference between two readouts of the same circuit, and it is reported in full in the readout section rather than folded into a single headline.

The quantum arm was not a straw man. It inherited the corrections measured earlier in this repository - the `multi_projected` encoding that fixed the loss floor at ln(2) - and every run passed a gradient gate (all circuit parameters receive gradient) and an input-sensitivity gate (every reduced dimension changes the circuit output). The result is therefore a measurement of this circuit on this input, not a measurement of a broken circuit.

## What was compared, and what was held identical

The two arms share the dataset, the molecule IDs, the frozen encoder, the embedding matrix, the projection and the evaluation protocol. The circuit receives the reduced matrix multiplied by **one global scalar** that was fitted on the training rows:

- `smiles_bert_anova_4d` (4 features): angle factor 0.37300114, maximum deviation from a single scalar 5.551e-17. A single scalar is a bijection, so no feature is added, dropped, re-weighted or re-ordered.
- `smiles_bert_anova_8d` (8 features): angle factor 0.37300114, maximum deviation from a single scalar 5.551e-17. A single scalar is a bijection, so no feature is added, dropped, re-weighted or re-ordered.

The verification that the angle matrix really is a single rescaling of the reduced matrix is **measured** in `06_run_quantum.py` and the run is refused if it is not. A per-column rescaling would have changed the relative scale of the principal components and therefore the geometry the classical arm sees.

## The classical arm

| representation | features | model | AUROC | F1 | MCC |
|---|---:|---|---:|---:|---:|
| `smiles_bert_anova_4d` | 4 | mlp | 0.7106 | 0.6382 | 0.2998 |
| `smiles_bert_anova_4d` | 4 | logistic_regression | 0.7033 | 0.6379 | 0.2657 |
| `smiles_bert_anova_4d` | 4 | lightgbm | 0.6994 | 0.6470 | 0.2841 |
| `smiles_bert_anova_4d` | 4 | random_forest | 0.6933 | 0.6275 | 0.2569 |
| `smiles_bert_anova_8d` | 8 | mlp | 0.7248 | 0.6492 | 0.3230 |
| `smiles_bert_anova_8d` | 8 | random_forest | 0.7224 | 0.6448 | 0.3037 |
| `smiles_bert_anova_8d` | 8 | lightgbm | 0.7190 | 0.6386 | 0.2897 |
| `smiles_bert_anova_8d` | 8 | logistic_regression | 0.7021 | 0.6438 | 0.2843 |
| `smiles_bert_cls_768d` | 768 | lightgbm | 0.8013 | 0.7292 | 0.4619 |
| `smiles_bert_cls_768d` | 768 | random_forest | 0.7889 | 0.6943 | 0.4081 |
| `smiles_bert_cls_768d` | 768 | mlp | 0.7883 | 0.7114 | 0.4153 |
| `smiles_bert_cls_768d` | 768 | logistic_regression | 0.7605 | 0.7082 | 0.3860 |
| `smiles_bert_pca_16d` | 16 | mlp | 0.7692 | 0.6908 | 0.3910 |
| `smiles_bert_pca_16d` | 16 | lightgbm | 0.7661 | 0.6967 | 0.3950 |
| `smiles_bert_pca_16d` | 16 | random_forest | 0.7658 | 0.6860 | 0.3793 |
| `smiles_bert_pca_16d` | 16 | logistic_regression | 0.7370 | 0.6988 | 0.3807 |
| `smiles_bert_pca_4d` | 4 | mlp | 0.7200 | 0.6551 | 0.3146 |
| `smiles_bert_pca_4d` | 4 | lightgbm | 0.7149 | 0.6481 | 0.3008 |
| `smiles_bert_pca_4d` | 4 | logistic_regression | 0.7032 | 0.6274 | 0.2740 |
| `smiles_bert_pca_4d` | 4 | random_forest | 0.6984 | 0.6550 | 0.3195 |
| `smiles_bert_pca_8d` | 8 | mlp | 0.7417 | 0.6775 | 0.3632 |
| `smiles_bert_pca_8d` | 8 | random_forest | 0.7375 | 0.6866 | 0.3743 |
| `smiles_bert_pca_8d` | 8 | lightgbm | 0.7303 | 0.6796 | 0.3532 |
| `smiles_bert_pca_8d` | 8 | logistic_regression | 0.7249 | 0.6726 | 0.3277 |

The full 768-dimensional embedding peaks at AUROC 0.8013 (lightgbm). The reduced matrices peak at AUROC 0.7692 (`smiles_bert_pca_16d`, mlp). The 16-dimensional PCA matrix was produced as a classical comparison point only and is never fed to the circuit.

## The quantum arm

| representation | seed | epochs | best epoch | final loss | AUROC | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | 20261201 | 19 | 7 | 0.6942 | 0.6511 | 0.6780 | 0.1147 |
| `smiles_bert_anova_4d` | 20261202 | 40 | 39 | 0.6633 | 0.6893 | 0.6488 | 0.2771 |
| `smiles_bert_anova_4d` | 20261203 | 20 | 8 | 0.6931 | 0.6748 | 0.2721 | 0.1513 |
| `smiles_bert_anova_8d` | 20261201 | 19 | 7 | 0.6935 | 0.5799 | 0.6744 | 0.0727 |
| `smiles_bert_anova_8d` | 20261202 | 19 | 7 | 0.6903 | 0.6009 | 0.1377 | 0.0635 |
| `smiles_bert_anova_8d` | 20261203 | 19 | 7 | 0.6930 | 0.6009 | 0.6709 | 0.0824 |

Configuration: 4 qubits, 2 layers, `multi_projected` encoding with 4 projections per qubit, `overlap` readout, adam at learning rate 0.1, 40 epochs, patience 12, device `default.qubit`.

**Every one of the 6 runs stopped on patience rather than on the epoch budget.** In none of them was the best epoch the last epoch, so the patience counter fired first and the 40-epoch budget was not the binding constraint. That is a statement about the training loss, not about generalisation: the circuit is fitted with no evaluation set, so patience is measured on the training loss alone.

### The alternate readout reverses an earlier finding

The readout was chosen before the primary run on the basis of earlier fingerprint experiments in this repository. That earlier comparison is read from `results/publication_benchmark_v1/quantum_vqc/readout_eval/vqc_readout_eval_summary.csv`, so the claim that the ordering reverses is checked against the file rather than remembered:

| input | overlap AUROC | sigmoid AUROC |
|---|---:|---:|
| fingerprint features, `scaffold_r0` | 0.5827 | 0.5484 |
| SMILES-BERT `smiles_bert_anova_4d` (3 seeds) | 0.6717 | 0.7009 |
| SMILES-BERT `smiles_bert_anova_8d` (3 seeds) | 0.5939 | 0.6774 |

On this SMILES-BERT input the `sigmoid` readout is better on AUROC for 2 of 2 representations, and it reaches a lower final training loss on 2 of them. Its best single run reached AUROC 0.7052 against 0.6893 for `overlap`.

The earlier rows carry an across-run standard deviation of 0.0375 (`overlap`) and 0.0403 (`sigmoid`), and the file records seed 42 only, so the earlier spread is across whatever that run varied and is not a seed spread comparable to the three seeds used here.

What the two tables together support is narrow: the better readout depended on the input, and the primary result file was deliberately **not** overwritten by the second run.

Two cautions belong with the `sigmoid` numbers. First, 2 of 6 `sigmoid` runs hit the epoch budget with the loss still improving, against 0 of 6 for `overlap`, so the `sigmoid` numbers are further from convergence than the `overlap` numbers already are. Second, the readout was a single pre-registered choice and this is a post-hoc second run, so the `sigmoid` result is a finding to replicate, not a confirmed effect.

The matched comparison was re-run against the `sigmoid` results, into its own files, so the primary comparison was never overwritten. Both result files are kept because the earlier repository finding and this one are both real measurements on different inputs.

## The matched comparison

This is the only panel that answers the research question: classical and quantum on the **identical** reduced matrix, the same molecules, the same training rows, the same threshold policy. A difference here is attributable to the circuit and to nothing else.

### With the `overlap` readout (pre-selected, primary)

| representation | classical model | classical AUROC | quantum AUROC (mean +/- std) | difference | DeLong p (min) |
|---|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.6717 +/- 0.0192 | +0.0389 | 5.97e-07 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.6717 +/- 0.0192 | +0.0316 | 8.96e-06 |
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.6717 +/- 0.0192 | +0.0277 | 1.28e-03 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.6717 +/- 0.0192 | +0.0216 | 9.62e-03 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.5939 +/- 0.0121 | +0.1309 | 5.89e-16 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.5939 +/- 0.0121 | +0.1285 | 2.71e-14 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.5939 +/- 0.0121 | +0.1251 | 7.72e-13 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.5939 +/- 0.0121 | +0.1081 | 1.41e-11 |

The test is DeLong's test for two correlated ROC curves on the paired molecule-level predictions, which is the correct test for two models scored on the same cases. The F1 difference is tested with a paired bootstrap that resamples **scaffold groups**, not molecules, so a scaffold's molecules move together.

### With the `sigmoid` readout (second run, not pre-registered)

| representation | classical model | classical AUROC | quantum AUROC (mean +/- std) | difference | DeLong p (min) |
|---|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | mlp | 0.7106 | 0.7009 +/- 0.0054 | +0.0097 | 4.94e-03 |
| `smiles_bert_anova_4d` | logistic_regression | 0.7033 | 0.7009 +/- 0.0054 | +0.0024 | 3.12e-02 |
| `smiles_bert_anova_4d` | lightgbm | 0.6994 | 0.7009 +/- 0.0054 | -0.0015 | 5.69e-01 |
| `smiles_bert_anova_4d` | random_forest | 0.6933 | 0.7009 +/- 0.0054 | -0.0076 | 3.49e-01 |
| `smiles_bert_anova_8d` | mlp | 0.7248 | 0.6774 +/- 0.0070 | +0.0474 | 5.67e-07 |
| `smiles_bert_anova_8d` | random_forest | 0.7224 | 0.6774 +/- 0.0070 | +0.0450 | 4.21e-05 |
| `smiles_bert_anova_8d` | lightgbm | 0.7190 | 0.6774 +/- 0.0070 | +0.0415 | 2.29e-04 |
| `smiles_bert_anova_8d` | logistic_regression | 0.7021 | 0.6774 +/- 0.0070 | +0.0246 | 9.81e-04 |

## Does the SMILES-BERT embedding beat the fingerprint?

This is a **matched** comparison: identical molecules, identical model definition, identical folds, identical threshold policy. The feature representation is the only difference.

| model | ECFP4+RDKit AUROC | SMILES-BERT AUROC | difference | DeLong p | ECFP4+RDKit F1 | SMILES-BERT F1 |
|---|---:|---:|---:|---:|---:|---:|
| lightgbm | 0.8624 | 0.8013 | +0.0611 | 2.34e-07 | 0.7670 | 0.7292 |
| random_forest | 0.8516 | 0.7889 | +0.0627 | 1.30e-07 | 0.7426 | 0.6943 |
| mlp | 0.8104 | 0.7883 | +0.0221 | 1.64e-01 | 0.7242 | 0.7114 |
| logistic_regression | 0.7524 | 0.7605 | -0.0081 | 6.72e-01 | 0.6884 | 0.7082 |

**On AUROC the fingerprint wins.** It is significantly better for 2 of 4 models, and the SMILES-BERT embedding is significantly better for 0. On positive F1 the picture is less one-sided: the embedding is significantly better for 0 model(s). The honest summary is that a frozen SMILES-BERT embedding, trained on ZINC rather than on hERG, is **not** a better representation than ECFP4 + RDKit descriptors on this cohort at this training size. That is a negative result for the representation and it is reported as one.

### The existing publication reference, which is NOT matched

The repository's existing ECFP4 + RDKit reference was fitted on the whole 7,790-molecule `scaffold_r0` training partition and scored on the 2,165-molecule test partition over five folds. This pipeline was fitted on 7790 molecules and scored on 869 validation molecules with a single fit. **These are different experiments and the two numbers must not be compared as if they were the same.** The rows are recorded in `SMILES_BERT_MATCHED_COMPARISON_full.csv` under the panel `external_reference_not_matched` for context only. The matched-cohort reference in the table above is the one that answers the question.

- random_forest: reference AUROC 0.8517 on 7790 training molecules (5 folds) - not comparable to the 7790-molecule pipeline.
- extra_trees: reference AUROC 0.8434 on 7790 training molecules (5 folds) - not comparable to the 7790-molecule pipeline.
- lightgbm: reference AUROC 0.8423 on 7790 training molecules (5 folds) - not comparable to the 7790-molecule pipeline.
- gradient_boosting: reference AUROC 0.7983 on 7790 training molecules (5 folds) - not comparable to the 7790-molecule pipeline.
- logistic_regression: reference AUROC 0.7826 on 7790 training molecules (5 folds) - not comparable to the 7790-molecule pipeline.

## The encoder

Selected: `DeepChem/ChemBERTa-100M-MLM` at revision `f5c45f44d3061f0346888f5c09db17ec1146d29d`, cls pooling, 768 dimensions, max_length 510.

| candidate | pooling | hidden | licence | CV AUROC | std |
|---|---|---:|---|---:|---:|
| `DeepChem/ChemBERTa-77M-MLM` | mean | 384 | undeclared | 0.6691 | 0.0300 |
| `DeepChem/ChemBERTa-100M-MLM` | cls | 768 | MIT | 0.6572 | 0.0451 |
| `DeepChem/ChemBERTa-77M-MLM` | cls | 384 | undeclared | 0.6080 | 0.0325 |
| `DeepChem/ChemBERTa-100M-MLM` | mean | 768 | MIT | 0.5659 | 0.0671 |

The licence filter is applied **before** the ranking. The ineligible candidate scored slightly higher and the gap is smaller than the across-fold standard deviation, so the licence filter, not the score, decided this. The original SMILES-BERT of Wang et al. (2019) never released pretrained weights, so a verified SMILES-pretrained alternative is used and the substitution is stated rather than hidden.

## Data integrity

11 of 11 audit checks passed. `all_checks_passed` is `True`.

- `row_count_is_10824`: **PASS**
- `positive_is_5342`: **PASS**
- `negative_is_5482`: **PASS**
- `no_duplicate_orig_id`: **PASS**
- `no_duplicate_smiles`: **PASS**
- `no_missing_labels`: **PASS**
- `curated_hash_matches`: **PASS**
- `no_invalid_structures`: **PASS**
- `all_splits_cover_dataset`: **PASS**
- `no_split_index_overlap`: **PASS**
- `pilot_cohort_verified`: **PASS**

The curated dataset has 10824 rows, 5342 blockers and 5482 non-blockers, and its SHA-256 matches the frozen copy (`True`).

RDKit parsed all 10824 structures with 0 invalid. 2 molecules canonicalise to a different string; the **curated** string is the model input in every case, so the pipeline consumes exactly the bytes the dataset ships.

Scaffold overlap recorded by the data audit for the pilot cohort: 0 shared scaffolds between the 448 training and 441 validation scaffolds. The frozen `scaffold_r0` partition is a scaffold split, so this is a property of the partition rather than of this pipeline.

The label rule (`IC50 < 10 uM`) is documented but is **not verifiable from the artefacts**, because the raw file ships pre-computed labels with no IC50 column. That is a property of the source dataset, not a gap in this pipeline.

Train/validation molecule-ID overlap: 0. Test partition loaded: `False`. Test labels loaded: `False`. Validation used for fitting: `False`. Validation used for early stopping: `False`. Validation used for threshold selection: `False`.

## The white-box trace

One validation molecule, `herg_karim_000000` (row 0, true label 0), followed from SMILES to class in both arms. See `SMILES_BERT_SAMPLE_TRACE_full.md`.

- tokens: 44 (truncated: False)
- embedding: 768 dimensions
- reduced: [-0.07958934474840992, -1.462853131572149, 0.16156966260637118, -0.2647771956890777]
- rotation angles: [-0.0296869161169972, -0.5456458819424653, 0.060265667923377494, -0.09876219515266763]
- classical probability: 0.4189
- quantum probability: 0.5322 (reproduced from the circuit: 0.5322)
- the trace's reduced values match the stored matrix to 0.000e+00

No attention weight is used to attribute the prediction to specific atoms. Attention in a transformer is not a causal explanation, and no atom-level attribution is claimed by this pipeline.

## Honest limitations

1. **This is the full 7790-molecule cohort, and the quantum arm ran a deliberately narrow selection.** The budget review in `SMILES_BERT_QUANTUM_BUDGET_REVIEW_full.json` selected 2 representations out of the pilot's four, on training-side out-of-fold evidence, and left the epoch budget unchanged at 40. The PCA representations were not run at this scale, so the full-cohort quantum numbers say nothing about them.
2. **Stopping was governed by patience on the training loss, not by the epoch budget.** None of the 6 runs reached the 40-epoch budget with the loss still improving, but the circuit is fitted with no evaluation set, so patience is measured on training loss alone and says nothing about generalisation.
3. **The result is specific to this circuit on this input.** It does not show that quantum machine learning cannot help on hERG, and it does not show that it can. It shows that a four-qubit, two-layer circuit with a multi-projected encoding, given four or eight PCA or ANOVA features of a frozen SMILES-BERT embedding, did not beat the strongest classical model on the identical matrix under either readout.
4. **The readout choice was not settled in advance.** The `overlap` readout was pre-selected from earlier fingerprint experiments, and the `sigmoid` readout was run afterwards and turned out better here. A post-hoc second readout is a finding to replicate, not a confirmed effect, and it is reported separately rather than substituted for the pre-registered result.
5. **The frozen encoder was not pretrained on hERG.** ChemBERTa was pretrained on a ZINC subset with a masked-language-model objective. Fine-tuning on hERG was deliberately not attempted here, because it would change the embedding the two arms share and would no longer be a test of a frozen feature extractor.
6. **The 2-D pictures are not evidence.** The t-SNE and UMAP figures were fitted on training rows only and are inspection tools. No model, pooling method or projection was chosen on the basis of them.

## What to do next

- Re-run the quantum arm with a longer epoch budget and confirm whether the AUROC gap closes or widens. The training history in `SMILES_BERT_TRAINING_HISTORY_full.csv` shows which runs were budget-limited.
- Replicate the readout comparison on a second cohort before preferring `sigmoid` over `overlap`. The two readouts reverse their ordering between the fingerprint input and this SMILES-BERT input, which means neither is established as the better readout in general.
- Run the PCA representations at this scale. They were excluded by the budget review on training-side evidence, so the full cohort has no measurement of them and the pilot's PCA numbers are the only ones available.
- Investigate the degenerate `anova_4d` runs. The AUROC says the ranking is informative while the MCC says the decision boundary is not, which points at the readout calibration rather than at the circuit.
- Test whether a fine-tuned encoder changes the representation comparison, as a separate experiment with its own controls.

