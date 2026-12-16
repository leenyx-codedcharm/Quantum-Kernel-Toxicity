# SMILES-BERT + classical and quantum hybrid pipeline

Generated 2026-12-16T14:18:24.206039+00:00.

Cohort: `pilot` (512 training molecules, 869 validation molecules).

## The answer, first

**On this cohort, adding a quantum circuit to the reduced SMILES-BERT embedding did not beat the best classical model on that same matrix.** The answer depends on the readout, and both readouts are reported below rather than only the one that was pre-selected.

With the pre-selected `overlap` readout, across 48 matched comparisons (4 representations x 4 classical models x 3 quantum seeds), DeLong's test on the paired molecule-level predictions favoured the classical model in 33 cases at p < 0.05, favoured the quantum model in 0 cases, and was inconclusive in 15 cases.

The best classical AUROC on the reduced matrix was 0.7158; the best quantum AUROC on the **identical** matrix was 0.6387. The gap is 0.0771 AUROC.

With the `sigmoid` readout the same comparison gives 13 classical-favouring, 9 quantum-favouring and 26 inconclusive, and the best quantum AUROC rises to 0.7035. That is a real and large difference between two readouts of the same circuit, and it is reported in full in the readout section rather than folded into a single headline.

**The 9 `sigmoid` rows that favour the quantum arm are all against ['lightgbm', 'random_forest'].** The strongest classical model on each representation (logistic_regression, mlp) is never significantly beaten: of those 4 rows the classical AUROC is the higher of the two in 3, and the only small p-values among them (1.52e-04 at smallest) point the other way, in favour of the classical model. The honest reading is that the circuit can beat the weaker classical models on these four-to-eight-feature matrices, and that it does not beat the best one.

The quantum arm was not a straw man. It inherited the corrections measured earlier in this repository - the `multi_projected` encoding that fixed the loss floor at ln(2) - and every run passed a gradient gate (all circuit parameters receive gradient) and an input-sensitivity gate (every reduced dimension changes the circuit output). The result is therefore a measurement of this circuit on this input, not a measurement of a broken circuit.

## What was compared, and what was held identical

The two arms share the dataset, the molecule IDs, the frozen encoder, the embedding matrix, the projection and the evaluation protocol. The circuit receives the reduced matrix multiplied by **one global scalar** that was fitted on the training rows:

- `smiles_bert_pca_4d` (4 features): angle factor 0.05696551, maximum deviation from a single scalar 6.939e-18. A single scalar is a bijection, so no feature is added, dropped, re-weighted or re-ordered.
- `smiles_bert_pca_8d` (8 features): angle factor 0.05696551, maximum deviation from a single scalar 6.939e-18. A single scalar is a bijection, so no feature is added, dropped, re-weighted or re-ordered.
- `smiles_bert_anova_4d` (4 features): angle factor 0.44393221, maximum deviation from a single scalar 5.551e-17. A single scalar is a bijection, so no feature is added, dropped, re-weighted or re-ordered.
- `smiles_bert_anova_8d` (8 features): angle factor 0.44393221, maximum deviation from a single scalar 5.551e-17. A single scalar is a bijection, so no feature is added, dropped, re-weighted or re-ordered.

The verification that the angle matrix really is a single rescaling of the reduced matrix is **measured** in `06_run_quantum.py` and the run is refused if it is not. A per-column rescaling would have changed the relative scale of the principal components and therefore the geometry the classical arm sees.

## The classical arm

| representation | features | model | AUROC | F1 | MCC |
|---|---:|---|---:|---:|---:|
| `smiles_bert_anova_4d` | 4 | logistic_regression | 0.6937 | 0.6387 | 0.2656 |
| `smiles_bert_anova_4d` | 4 | mlp | 0.6933 | 0.6423 | 0.2796 |
| `smiles_bert_anova_4d` | 4 | random_forest | 0.6386 | 0.6138 | 0.2150 |
| `smiles_bert_anova_4d` | 4 | lightgbm | 0.6156 | 0.5867 | 0.1434 |
| `smiles_bert_anova_8d` | 8 | mlp | 0.7063 | 0.6282 | 0.2916 |
| `smiles_bert_anova_8d` | 8 | logistic_regression | 0.6963 | 0.6289 | 0.2616 |
| `smiles_bert_anova_8d` | 8 | random_forest | 0.6710 | 0.6127 | 0.2415 |
| `smiles_bert_anova_8d` | 8 | lightgbm | 0.6393 | 0.5930 | 0.1950 |
| `smiles_bert_cls_768d` | 768 | random_forest | 0.7267 | 0.6604 | 0.3361 |
| `smiles_bert_cls_768d` | 768 | lightgbm | 0.7102 | 0.6534 | 0.3197 |
| `smiles_bert_cls_768d` | 768 | mlp | 0.6961 | 0.6410 | 0.2919 |
| `smiles_bert_cls_768d` | 768 | logistic_regression | 0.6685 | 0.6235 | 0.2647 |
| `smiles_bert_pca_16d` | 16 | logistic_regression | 0.7264 | 0.6824 | 0.3485 |
| `smiles_bert_pca_16d` | 16 | random_forest | 0.7228 | 0.6606 | 0.3117 |
| `smiles_bert_pca_16d` | 16 | mlp | 0.7152 | 0.6725 | 0.3164 |
| `smiles_bert_pca_16d` | 16 | lightgbm | 0.6785 | 0.6274 | 0.2426 |
| `smiles_bert_pca_4d` | 4 | logistic_regression | 0.7017 | 0.6344 | 0.2707 |
| `smiles_bert_pca_4d` | 4 | mlp | 0.6691 | 0.6333 | 0.2402 |
| `smiles_bert_pca_4d` | 4 | random_forest | 0.6537 | 0.6283 | 0.2568 |
| `smiles_bert_pca_4d` | 4 | lightgbm | 0.6372 | 0.6099 | 0.1987 |
| `smiles_bert_pca_8d` | 8 | mlp | 0.7158 | 0.6727 | 0.3371 |
| `smiles_bert_pca_8d` | 8 | logistic_regression | 0.7091 | 0.6382 | 0.2800 |
| `smiles_bert_pca_8d` | 8 | random_forest | 0.6958 | 0.6342 | 0.2929 |
| `smiles_bert_pca_8d` | 8 | lightgbm | 0.6701 | 0.6103 | 0.2152 |

The full 768-dimensional embedding peaks at AUROC 0.7267 (random_forest). The reduced matrices peak at AUROC 0.7264 (`smiles_bert_pca_16d`, logistic_regression). The 16-dimensional PCA matrix was produced as a classical comparison point only and is never fed to the circuit.

## The quantum arm

| representation | seed | epochs | best epoch | final loss | AUROC | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | 20261201 | 19 | 7 | 0.6927 | 0.6216 | 0.6723 | 0.0000 |
| `smiles_bert_anova_4d` | 20261202 | 20 | 8 | 0.6926 | 0.6027 | 0.6723 | 0.0000 |
| `smiles_bert_anova_4d` | 20261203 | 19 | 7 | 0.6929 | 0.6245 | 0.6723 | 0.0000 |
| `smiles_bert_anova_8d` | 20261201 | 40 | 40 | 0.6487 | 0.6316 | 0.5993 | 0.2566 |
| `smiles_bert_anova_8d` | 20261202 | 40 | 40 | 0.6638 | 0.6323 | 0.6057 | 0.1756 |
| `smiles_bert_anova_8d` | 20261203 | 40 | 38 | 0.6571 | 0.6241 | 0.5881 | 0.1882 |
| `smiles_bert_pca_4d` | 20261201 | 26 | 14 | 0.6895 | 0.5417 | 0.5428 | 0.0535 |
| `smiles_bert_pca_4d` | 20261202 | 40 | 40 | 0.6726 | 0.6387 | 0.6307 | 0.1667 |
| `smiles_bert_pca_4d` | 20261203 | 40 | 40 | 0.6754 | 0.6139 | 0.6284 | 0.1109 |
| `smiles_bert_pca_8d` | 20261201 | 19 | 7 | 0.6924 | 0.6262 | 0.6805 | 0.1867 |
| `smiles_bert_pca_8d` | 20261202 | 19 | 7 | 0.6929 | 0.5701 | 0.4794 | 0.1741 |
| `smiles_bert_pca_8d` | 20261203 | 20 | 8 | 0.6929 | 0.6302 | 0.6523 | 0.1919 |

Configuration: 4 qubits, 2 layers, `multi_projected` encoding with 4 projections per qubit, `overlap` readout, adam at learning rate 0.1, 40 epochs, patience 12, device `default.qubit`.

**The training budget was not generous enough to be sure the circuits had converged.** In 4 of 12 runs the best epoch was the last epoch, which means the loss was still improving when the budget ran out. The quantum numbers here are therefore a lower bound on what this circuit could reach with a longer budget, not a converged result. This is stated rather than buried, and it is the first thing a longer run should revisit.

**3 run(s) produced a degenerate classifier** (MCC exactly 0), all of them on `smiles_bert_anova_4d`. Their positive F1 of 0.672269 equals the base-rate F1 of 0.672269 that a predict-everything-positive model would score on this validation set, and the predictions confirm it: every one of those 3 run(s) predicted class 1 for all 869 validation molecules. The AUROC of about 0.6162 shows the ranking was not random, so the failure is in the calibration of the readout, not in the circuit's ability to order the molecules. A threshold of 0.50 is the fixed primary policy and it was not moved to hide this.

### The alternate readout reverses an earlier finding

The readout was chosen before the primary run on the basis of earlier fingerprint experiments in this repository. That earlier comparison is read from `results/publication_benchmark_v1/quantum_vqc/readout_eval/vqc_readout_eval_summary.csv`, so the claim that the ordering reverses is checked against the file rather than remembered:

| input | overlap AUROC | sigmoid AUROC |
|---|---:|---:|
| fingerprint features, `scaffold_r0` | 0.5827 | 0.5484 |
| SMILES-BERT `smiles_bert_anova_4d` (3 seeds) | 0.6162 | 0.6964 |
| SMILES-BERT `smiles_bert_anova_8d` (3 seeds) | 0.6293 | 0.6709 |
| SMILES-BERT `smiles_bert_pca_4d` (3 seeds) | 0.5981 | 0.6621 |
| SMILES-BERT `smiles_bert_pca_8d` (3 seeds) | 0.6088 | 0.6526 |

On this SMILES-BERT input the `sigmoid` readout is better on AUROC for 4 of 4 representations, and it reaches a lower final training loss on 4 of them. Its best single run reached AUROC 0.7035 against 0.6387 for `overlap`.

The earlier rows carry an across-run standard deviation of 0.0375 (`overlap`) and 0.0403 (`sigmoid`), and the file records seed 42 only, so the earlier spread is across whatever that run varied and is not a seed spread comparable to the three seeds used here.

What the two tables together support is narrow: the better readout depended on the input, and the primary result file was deliberately **not** overwritten by the second run.

Two cautions belong with the `sigmoid` numbers. First, 8 of 12 `sigmoid` runs hit the epoch budget with the loss still improving, against 4 of 12 for `overlap`, so the `sigmoid` numbers are further from convergence than the `overlap` numbers already are. Second, the readout was a single pre-registered choice and this is a post-hoc second run, so the `sigmoid` result is a finding to replicate, not a confirmed effect.

The matched comparison was re-run against the `sigmoid` results, into its own files, so the primary comparison was never overwritten. Both result files are kept because the earlier repository finding and this one are both real measurements on different inputs.

## The matched comparison

This is the only panel that answers the research question: classical and quantum on the **identical** reduced matrix, the same molecules, the same training rows, the same threshold policy. A difference here is attributable to the circuit and to nothing else.

### With the `overlap` readout (pre-selected, primary)

| representation | classical model | classical AUROC | quantum AUROC (mean +/- std) | difference | DeLong p (min) |
|---|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | logistic_regression | 0.6937 | 0.6162 +/- 0.0118 | +0.0774 | 1.49e-06 |
| `smiles_bert_anova_4d` | mlp | 0.6933 | 0.6162 +/- 0.0118 | +0.0771 | 3.67e-06 |
| `smiles_bert_anova_4d` | random_forest | 0.6386 | 0.6162 +/- 0.0118 | +0.0224 | 1.14e-01 |
| `smiles_bert_anova_4d` | lightgbm | 0.6156 | 0.6162 +/- 0.0118 | -0.0007 | 5.76e-01 |
| `smiles_bert_anova_8d` | mlp | 0.7063 | 0.6293 +/- 0.0045 | +0.0769 | 1.11e-06 |
| `smiles_bert_anova_8d` | logistic_regression | 0.6963 | 0.6293 +/- 0.0045 | +0.0670 | 2.72e-05 |
| `smiles_bert_anova_8d` | random_forest | 0.6710 | 0.6293 +/- 0.0045 | +0.0417 | 1.30e-02 |
| `smiles_bert_anova_8d` | lightgbm | 0.6393 | 0.6293 +/- 0.0045 | +0.0100 | 4.47e-01 |
| `smiles_bert_pca_4d` | logistic_regression | 0.7017 | 0.5981 +/- 0.0504 | +0.1036 | 4.41e-12 |
| `smiles_bert_pca_4d` | mlp | 0.6691 | 0.5981 +/- 0.0504 | +0.0710 | 1.69e-07 |
| `smiles_bert_pca_4d` | random_forest | 0.6537 | 0.5981 +/- 0.0504 | +0.0556 | 1.82e-06 |
| `smiles_bert_pca_4d` | lightgbm | 0.6372 | 0.5981 +/- 0.0504 | +0.0391 | 6.59e-05 |
| `smiles_bert_pca_8d` | mlp | 0.7158 | 0.6088 +/- 0.0336 | +0.1070 | 5.73e-11 |
| `smiles_bert_pca_8d` | logistic_regression | 0.7091 | 0.6088 +/- 0.0336 | +0.1003 | 8.70e-11 |
| `smiles_bert_pca_8d` | random_forest | 0.6958 | 0.6088 +/- 0.0336 | +0.0869 | 1.97e-08 |
| `smiles_bert_pca_8d` | lightgbm | 0.6701 | 0.6088 +/- 0.0336 | +0.0613 | 1.47e-05 |

The test is DeLong's test for two correlated ROC curves on the paired molecule-level predictions, which is the correct test for two models scored on the same cases. The F1 difference is tested with a paired bootstrap that resamples **scaffold groups**, not molecules, so a scaffold's molecules move together.

The 3 row(s) where the quantum AUROC was higher are all against `['lightgbm']` and none of them is significant (smallest DeLong p 0.680). They are reported because they are in the data, not because they support a conclusion.

### With the `sigmoid` readout (second run, not pre-registered)

| representation | classical model | classical AUROC | quantum AUROC (mean +/- std) | difference | DeLong p (min) |
|---|---|---:|---:|---:|---:|
| `smiles_bert_anova_4d` | logistic_regression | 0.6937 | 0.6964 +/- 0.0062 | -0.0028 | 1.04e-01 |
| `smiles_bert_anova_4d` | mlp | 0.6933 | 0.6964 +/- 0.0062 | -0.0031 | 1.06e-01 |
| `smiles_bert_anova_4d` | random_forest | 0.6386 | 0.6964 +/- 0.0062 | -0.0578 | 3.96e-06 |
| `smiles_bert_anova_4d` | lightgbm | 0.6156 | 0.6964 +/- 0.0062 | -0.0809 | 1.14e-07 |
| `smiles_bert_anova_8d` | mlp | 0.7063 | 0.6709 +/- 0.0165 | +0.0354 | 1.52e-04 |
| `smiles_bert_anova_8d` | logistic_regression | 0.6963 | 0.6709 +/- 0.0165 | +0.0254 | 1.59e-03 |
| `smiles_bert_anova_8d` | random_forest | 0.6710 | 0.6709 +/- 0.0165 | +0.0001 | 2.62e-01 |
| `smiles_bert_anova_8d` | lightgbm | 0.6393 | 0.6709 +/- 0.0165 | -0.0316 | 8.61e-03 |
| `smiles_bert_pca_4d` | logistic_regression | 0.7017 | 0.6621 +/- 0.0163 | +0.0396 | 1.43e-03 |
| `smiles_bert_pca_4d` | mlp | 0.6691 | 0.6621 +/- 0.0163 | +0.0070 | 4.21e-01 |
| `smiles_bert_pca_4d` | random_forest | 0.6537 | 0.6621 +/- 0.0163 | -0.0084 | 1.17e-01 |
| `smiles_bert_pca_4d` | lightgbm | 0.6372 | 0.6621 +/- 0.0163 | -0.0250 | 2.16e-02 |
| `smiles_bert_pca_8d` | mlp | 0.7158 | 0.6526 +/- 0.0222 | +0.0632 | 5.81e-07 |
| `smiles_bert_pca_8d` | logistic_regression | 0.7091 | 0.6526 +/- 0.0222 | +0.0565 | 2.53e-06 |
| `smiles_bert_pca_8d` | random_forest | 0.6958 | 0.6526 +/- 0.0222 | +0.0432 | 3.40e-04 |
| `smiles_bert_pca_8d` | lightgbm | 0.6701 | 0.6526 +/- 0.0222 | +0.0175 | 3.93e-02 |

9 row(s) significantly favour the quantum arm, against ['lightgbm', 'random_forest']. The table above is sorted by classical AUROC within each representation, so the first row of each block is the strongest classical model on that matrix; the quantum arm does not significantly beat any of those rows.

This is the honest form of the result. The circuit is competitive with the weaker classical models on a four-to-eight feature matrix and it does not beat the stronger ones, and whether even that much is true depends on a readout choice that was not pre-registered.

## Does the SMILES-BERT embedding beat the fingerprint?

This is a **matched** comparison: identical molecules, identical model definition, identical folds, identical threshold policy. The feature representation is the only difference.

| model | ECFP4+RDKit AUROC | SMILES-BERT AUROC | difference | DeLong p | ECFP4+RDKit F1 | SMILES-BERT F1 |
|---|---:|---:|---:|---:|---:|---:|
| lightgbm | 0.7880 | 0.7102 | +0.0778 | 5.77e-06 | 0.7177 | 0.6534 |
| random_forest | 0.7817 | 0.7267 | +0.0550 | 2.36e-04 | 0.6956 | 0.6604 |
| logistic_regression | 0.7076 | 0.6685 | +0.0391 | 6.68e-02 | 0.6758 | 0.6235 |
| mlp | 0.6980 | 0.6961 | +0.0019 | 9.22e-01 | 0.5495 | 0.6410 |

**On AUROC the fingerprint wins.** It is significantly better for 2 of 4 models, and the SMILES-BERT embedding is significantly better for 0. On positive F1 the picture is less one-sided: the embedding is significantly better for 1 model(s). The honest summary is that a frozen SMILES-BERT embedding, trained on ZINC rather than on hERG, is **not** a better representation than ECFP4 + RDKit descriptors on this cohort at this training size. That is a negative result for the representation and it is reported as one.

### The existing publication reference, which is NOT matched

The repository's existing ECFP4 + RDKit reference was fitted on the whole 7,790-molecule `scaffold_r0` training partition and scored on the 2,165-molecule test partition over five folds. This pipeline was fitted on 512 molecules and scored on 869 validation molecules with a single fit. **These are different experiments and the two numbers must not be compared as if they were the same.** The rows are recorded in `SMILES_BERT_MATCHED_COMPARISON.csv` under the panel `external_reference_not_matched` for context only. The matched-cohort reference in the table above is the one that answers the question.

- random_forest: reference AUROC 0.8517 on 7790 training molecules (5 folds) - not comparable to the 512-molecule pipeline.
- extra_trees: reference AUROC 0.8434 on 7790 training molecules (5 folds) - not comparable to the 512-molecule pipeline.
- lightgbm: reference AUROC 0.8423 on 7790 training molecules (5 folds) - not comparable to the 512-molecule pipeline.
- gradient_boosting: reference AUROC 0.7983 on 7790 training molecules (5 folds) - not comparable to the 512-molecule pipeline.
- logistic_regression: reference AUROC 0.7826 on 7790 training molecules (5 folds) - not comparable to the 512-molecule pipeline.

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

Pilot scaffold overlap: 0 shared scaffolds between the 448 training and 441 validation scaffolds.

The label rule (`IC50 < 10 uM`) is documented but is **not verifiable from the artefacts**, because the raw file ships pre-computed labels with no IC50 column. That is a property of the source dataset, not a gap in this pipeline.

Train/validation molecule-ID overlap: 0. Test partition loaded: `False`. Test labels loaded: `False`. Validation used for fitting: `False`. Validation used for early stopping: `False`. Validation used for threshold selection: `False`.

## The white-box trace

One validation molecule, `herg_karim_000000` (row 0, true label 0), followed from SMILES to class in both arms. See `SMILES_BERT_SAMPLE_TRACE.md`.

- tokens: 44 (truncated: False)
- embedding: 768 dimensions
- reduced: [-3.6665402255104294, -8.612862255281483, 8.775096484900052, 3.847931332159207]
- rotation angles: [-0.20886634093599438, -0.49063610750266473, 0.4998778634444759, 0.21919937818469565]
- classical probability: 0.5813
- quantum probability: 0.4951 (reproduced from the circuit: 0.4951)
- the trace's reduced values match the stored matrix to 1.776e-15

No attention weight is used to attribute the prediction to specific atoms. Attention in a transformer is not a causal explanation, and no atom-level attribution is claimed by this pipeline.

## Honest limitations

1. **This is a 512-molecule pilot, not the full benchmark.** The existing ECFP4 + RDKit reference uses 7,790 training molecules. A 512-molecule model and a 7,790-molecule model are different experiments. The matched-cohort reference exists precisely so that the comparison in this report is like-for-like.
2. **The circuits did not all converge.** In 4 of 12 runs the loss was still improving when the epoch budget ran out. A longer budget is the first thing to try.
3. **The result is specific to this circuit on this input.** It does not show that quantum machine learning cannot help on hERG, and it does not show that it can. It shows that a four-qubit, two-layer circuit with a multi-projected encoding, given four or eight PCA or ANOVA features of a frozen SMILES-BERT embedding, did not beat the strongest classical model on the identical matrix under either readout.
4. **The readout choice was not settled in advance.** The `overlap` readout was pre-selected from earlier fingerprint experiments, and the `sigmoid` readout was run afterwards and turned out better here. A post-hoc second readout is a finding to replicate, not a confirmed effect, and it is reported separately rather than substituted for the pre-registered result.
5. **The frozen encoder was not pretrained on hERG.** ChemBERTa was pretrained on a ZINC subset with a masked-language-model objective. Fine-tuning on hERG was deliberately not attempted here, because it would change the embedding the two arms share and would no longer be a test of a frozen feature extractor.
6. **The 2-D pictures are not evidence.** The t-SNE and UMAP figures were fitted on training rows only and are inspection tools. No model, pooling method or projection was chosen on the basis of them.

## What to do next

- Re-run the quantum arm with a longer epoch budget and confirm whether the AUROC gap closes or widens. The training history in `SMILES_BERT_TRAINING_HISTORY.csv` shows which runs were budget-limited.
- Replicate the readout comparison on a second cohort before preferring `sigmoid` over `overlap`. The two readouts reverse their ordering between the fingerprint input and this SMILES-BERT input, which means neither is established as the better readout in general.
- Scale to the full 7,790-molecule `scaffold_r0` training partition and repeat the matched comparison. The 512-molecule pilot cannot settle a question about a 10,824-molecule dataset.
- Investigate the degenerate `anova_4d` runs. The AUROC says the ranking is informative while the MCC says the decision boundary is not, which points at the readout calibration rather than at the circuit.
- Test whether a fine-tuned encoder changes the representation comparison, as a separate experiment with its own controls.

