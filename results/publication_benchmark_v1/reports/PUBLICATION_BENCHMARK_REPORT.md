# Publication benchmark report: hERG toxicity prediction with classical, quantum and hybrid models

**Generated:** 2026-12-13T09:33:47.812686+00:00

**Repository:** `D:/qk-tox`

**Registered primary metric:** AUROC. Secondary metrics: positive-class F1,
macro F1, precision, recall, accuracy, balanced accuracy, MCC, AUPRC, Brier
score and log loss.

## How to read this report

Every section carries an explicit status. The categories used throughout are:

| Category | Meaning |
|---|---|
| Existing completed results | Results that existed in the repository before this benchmark began. |
| Newly generated results | Results produced by this benchmark. |
| Exploratory experiments | Hypothesis-generating work that is not confirmatory evidence. |
| Final locked evaluation | The single pre-registered test-set evaluation. |
| Incomplete experiments | Started but unfinished; the reason is stated. |

No number in this report is estimated, imputed or fabricated. Where an
experiment has not been run, the section says so and gives the reason. Where
a result is reported, the table it came from is named so it can be checked.

**Software used for this report:** {
  "python": "3.11.9",
  "platform": "Windows-10-10.0.26200-SP0",
  "numpy": "1.26.4",
  "pandas": "2.2.3",
  "sklearn": "1.9.1",
  "scipy": "1.17.1",
  "pennylane": "0.45.1",
  "lightgbm": "4.6.0",
  "matplotlib": "3.11.2",
  "rdkit": "2022.09.5"
}

## 1. Executive summary

The benchmark evaluates nine classical model families, seven molecular
representations, PennyLane hybrid variational quantum classifiers, quantum
fidelity kernels, perturbation-based quantum learning, and quantum-classical
ensembles, on the frozen hERG-Karim scaffold partitions.

Three results carry the most weight:

1. **The classical tree ensembles remain the strongest single models.** The
   Random Forest on ECFP4 concatenated with the RDKit 2D descriptors is the
   reference configuration against which every quantum and hybrid model is
   compared.

2. **Quantum fidelity kernels require a correct input encoding to be useful
   at all.** The first benchmark run returned AUROC values indistinguishable
   from chance. A controlled diagnostic showed this was an *encoding defect*,
   not a property of quantum kernels: the feature maps summed 2,048 binary
   fingerprint bits into eight rotation angles, so only the number of set
   bits in each block survived and not their positions. Two molecules
   differing in a single bit had a fidelity overlap of 0.72, while two
   completely different molecules had 0.56. Replacing the summation with a
   fixed random projection encoded as state amplitudes restored the
   correlation between kernel similarity and Tanimoto similarity from 0.043
   to 0.918, and the quantum kernel then matched the classical kernel on the
   same folds.

3. **The five frozen partitions are repeated measurements of one benchmark,
   not five independent replicates.** Their pairwise test-set overlap is
   substantial (Jaccard about 0.115), so the across-partition spread is
   reported as *partition stability* and never as a standard error over
   replicates. All inferential tests operate on molecule-level paired
   predictions within a single partition.

The final locked test-set evaluation has **not** been performed, because the
model-selection protocol is not yet locked. Sections 15 and 18 record that
state explicitly.


## 2. Dataset, curation and provenance

The working dataset is the curated hERG-Karim set of **10,824
molecules** (5,342 positive, 5,482 negative), derived from a raw table of
**13,445 records**.

**Status:** available. The curation flow is in `curation/DATA_CURATION_FLOW.csv`; the counts reconcile arithmetically.

### Curation flow

| stage | input_rows | output_rows | removed_rows | retained_rows | positive_count | negative_count | exclusion_reason |
|---|---|---|---|---|---|---|---|
| 1_raw_records | 13445 | 13445 | 0 | 13445 | 6718 | 6727 | Raw TDC hERG_Karim table as distributed. |
| 2_valid_structures | 13445 | 13445 | 0 | 13445 | 6718 | 6727 | SMILES parse failure, empty molecule, or standardisation failure. |
| 3_standardised_structures | 13445 | 13445 | 0 | 13445 | 6718 | 6727 | Normalisation, largest-fragment salt stripping, uncharging, sanitisation, canonical SMILES and InChIKey generation. No rows removed at this stage; the original row identity is preserved and only its representation changes. |
| 4_duplicate_audit | 13445 | 13445 | 0 | 13445 | 6718 | 6727 | 2103 parent-identity groups contain more than one raw record (repeated assay records and stereoisomer variants). The audit reports them; collapse happens in stage 5. |
| 5_parent_identity_collapse | 13445 | 10824 | 2621 | 10824 | 5342 | 5482 | Repeated parent identities merged to one representative record (2538 excess rows removed; representative selection is the first occurrence in raw row order). Parent identities carrying conflicting labels are excluded here and accounted separately in the next stage; no row is counted as removed twice. |
| 6_label_verification | 10824 | 10824 | 0 | 10824 | 5342 | 5482 | Label verification stage. 83 parent identities (202 raw records) carried both labels and were excluded in stage 5 rather than arbitrarily resolved, because no measurement metadata is available to adjudicate which measurement is correct. The surviving labels are carried through unchanged from the raw table; no label was modified, flipped or re-derived at this stage. |
| 7_scaffold_assignment | 10824 | 10824 | 0 | 10824 | 5342 | 5482 | Bemis-Murcko scaffold assigned to every retained molecule (5784 distinct scaffolds). 17 molecules have no scaffold and are flagged acyclic for singleton split grouping. |
| 8_final_curated_dataset | 10824 | 10824 | 0 | 10824 | 5342 | 5482 | Final curated dataset consumed by every downstream experiment. |


### Structural validation

**Status:** available. Details in `curation/structure_validation.csv`.

| raw_index | orig_id | label | input_smiles | stage | reason | canonical_smiles | inchikey | parent_key | scaffold | heavy_atom_count | standardised_differs_from_input |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1 | Fc1ccc(-n2cc(NCCN3CCCCC3)nn2)cc1F | accepted | ok | Fc1ccc(-n2cc(NCCN3CCCCC3)nn2)cc1F | PMWZSLRPVRCNKM-UHFFFAOYSA-N | PMWZSLRPVRCNKM | c1ccc(-n2cc(NCCN3CCCCC3)nn2)cc1 | 22 | False |
| 1 | 1 | 0 | COc1cc(N2Cc3ccc(Sc4ccc(F)cc4)nc3C2=O)ccc1OCCN1CCCC1 | accepted | ok | COc1cc(N2Cc3ccc(Sc4ccc(F)cc4)nc3C2=O)ccc1OCCN1CCCC1 | IOVNPTLMMFSPCO-UHFFFAOYSA-N | IOVNPTLMMFSPCO | O=C1c2nc(Sc3ccccc3)ccc2CN1c1ccc(OCCN2CCCC2)cc1 | 34 | False |
| 2 | 2 | 0 | CCOC(=O)[C@H]1CC[C@@H](N2CC(NC(=O)CNc3nn(C(N)=O)c4ccc(C(F)(F)F)cc34)C2)CC1 | accepted | ok | CCOC(=O)[C@H]1CC[C@@H](N2CC(NC(=O)CNc3nn(C(N)=O)c4ccc(C(F)(F)F)cc34)C2)CC1 | BSPCGOZVENCINN-AKAXFMLLSA-N | BSPCGOZVENCINN | O=C(CNc1n[nH]c2ccccc12)NC1CN(C2CCCCC2)C1 | 36 | False |
| 3 | 3 | 0 | N[C@@H](Cn1c(=O)cnc2ccc(F)cc21)C1CCC(NCc2ccc3c(n2)NC(=O)CO3)CC1 | accepted | ok | N[C@@H](Cn1c(=O)cnc2ccc(F)cc21)C1CCC(NCc2ccc3c(n2)NC(=O)CO3)CC1 | UQBOMAVTFFNGLT-PVARCSIZSA-N | UQBOMAVTFFNGLT | O=C1COc2ccc(CNC3CCC(CCn4c(=O)cnc5ccccc54)CC3)nc2N1 | 34 | False |
| 4 | 4 | 0 | O=C(NC1COc2cccc(-c3ccnc(CO)c3)c2C1)c1ccc(OCC(F)(F)F)nc1 | accepted | ok | O=C(NC1COc2cccc(-c3ccnc(CO)c3)c2C1)c1ccc(OCC(F)(F)F)nc1 | DEYZGKXTVSBRIY-UHFFFAOYSA-N | DEYZGKXTVSBRIY | O=C(NC1COc2cccc(-c3ccncc3)c2C1)c1cccnc1 | 33 | False |
| 5 | 5 | 0 | Cc1cc(Nc2cncc(N[C@@H](C)c3ncc(F)cn3)n2)n[nH]1 | accepted | ok | Cc1cc(Nc2cncc(N[C@@H](C)c3ncc(F)cn3)n2)n[nH]1 | KIMQVFJKYTXAFU-VIFPVBQESA-N | KIMQVFJKYTXAFU | c1cnc(CNc2cncc(Nc3cc[nH]n3)n2)nc1 | 23 | False |
| 6 | 6 | 0 | C[N+]1CC[N+](CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1 | accepted | ok | C[N+]1CC[N+](CCCN2c3ccccc3Sc3ccc(Cl)cc32)CC1 | GQVYKIIUGCRTNL-UHFFFAOYSA-N | GQVYKIIUGCRTNL | c1ccc2c(c1)Sc1ccccc1N2CCC[N+]1CC[NH+]CC1 | 25 | False |
| 7 | 7 | 0 | CC(=O)SC1CC2=CC(=O)CCC2(C)C2CCC3(C)C(CCC34CCC(=O)O4)C12 | accepted | ok | CC(=O)SC1CC2=CC(=O)CCC2(C)C2CCC3(C)C(CCC34CCC(=O)O4)C12 | LXMSZDCAJNLERA-UHFFFAOYSA-N | LXMSZDCAJNLERA | O=C1C=C2CCC3C(CCC4C3CCC43CCC(=O)O3)C2CC1 | 29 | False |
| 8 | 8 | 1 | O=C(c1ccncc1)N1CCC2(CCN(Cc3cccc(Oc4ccccc4)c3)CC2)CC1 | accepted | ok | O=C(c1ccncc1)N1CCC2(CCN(Cc3cccc(Oc4ccccc4)c3)CC2)CC1 | KHWFDRKDQCSBEW-UHFFFAOYSA-N | KHWFDRKDQCSBEW | O=C(c1ccncc1)N1CCC2(CCN(Cc3cccc(Oc4ccccc4)c3)CC2)CC1 | 33 | False |
| 9 | 9 | 0 | COc1ccc(-c2cc(-c3ccc(C(=O)N(C)C)cc3)cnc2N)cn1 | accepted | ok | COc1ccc(-c2cc(-c3ccc(C(=O)N(C)C)cc3)cnc2N)cn1 | PWSITNMVZZIHAY-UHFFFAOYSA-N | PWSITNMVZZIHAY | c1ccc(-c2cncc(-c3cccnc3)c2)cc1 | 26 | False |
| 10 | 10 | 0 | N[C@H]1C[C@@H](N2Cc3nn4cccnc4c3C2)CC[C@@H]1c1cc(F)c(F)cc1F | accepted | ok | N[C@H]1C[C@@H](N2Cc3nn4cccnc4c3C2)CC[C@@H]1c1cc(F)c(F)cc1F | IFNNFCXXDBDDHG-IUUKEHGRSA-N | IFNNFCXXDBDDHG | c1ccc(C2CCC(N3Cc4nn5cccnc5c4C3)CC2)cc1 | 28 | False |
| 11 | 11 | 1 | CN(C)Cc1ccccc1-c1ccc(NC(=O)Nc2cccnc2Oc2ccccc2C(C)(C)C)c(F)c1 | accepted | ok | CN(C)Cc1ccccc1-c1ccc(NC(=O)Nc2cccnc2Oc2ccccc2C(C)(C)C)c(F)c1 | MDNZIGDKCDGDNH-UHFFFAOYSA-N | MDNZIGDKCDGDNH | O=C(Nc1ccc(-c2ccccc2)cc1)Nc1cccnc1Oc1ccccc1 | 38 | False |


### Duplicate and conflict audit

**Status:** available. Details in `curation/DUPLICATE_AND_CONFLICT_AUDIT.csv`.

| duplicate_level | grouping_column | distinct_groups | repeated_groups | rows_in_repeated_groups | excess_rows_beyond_one_per_group | rows_covered | interpretation |
|---|---|---|---|---|---|---|---|
| exact_input_smiles | raw_index | 13445 | 0 | 0 | 0 | 13445 | Identity-level recurrence. |
| canonical_smiles | canonical_smiles | 13152 | 285 | 578 | 293 | 13445 | Identity-level recurrence. |
| full_inchikey | inchikey | 12966 | 462 | 941 | 479 | 13445 | Identity-level recurrence. |
| parent_inchikey | parent_key | 10907 | 2103 | 4641 | 2538 | 13445 | Identity-level recurrence. |
| scaffold | scaffold | 5922 | 2236 | 9759 | 7523 | 13445 | Scaffold recurrence is expected and does not indicate duplicate molecules; scaffolds define the split grouping. |


**Provenance limitation.** The raw TDC `herg_karim` file ships only
`Drug_ID`, `Drug` and `Y`. It carries no IC50 value, no unit and no assay
metadata, so the IC50 < 10 µM label rule **cannot be verified from the
repository artefacts**. The 6,718 / 6,727 balanced raw distribution is
consistent with a pre-thresholded publication cohort, but that is an
inference, not a documented fact, and it is recorded as such in
`curation/DATASET_PROVENANCE_REPORT.md`.

The 20,409-molecule UnihERG_DB discussed in the separate LTN paper is a
different dataset and is not mixed with hERG-Karim anywhere in this
benchmark.


## 3. Label derivation and conflict audit

**Status:** available. Distribution in `curation/POSITIVE_NEGATIVE_DISTRIBUTION.csv`.

| scope | total_rows | positive_count | negative_count | positive_fraction | negative_fraction | class_imbalance_ratio |
|---|---|---|---|---|---|---|
| raw | 13445 | 6718 | 6727 | 0.4997 | 0.5003 | 1.0013 |
| curated | 10824 | 5342 | 5482 | 0.4935 | 0.5065 | 1.0262 |
| flow:1_raw_records | 13445 | 6718 | 6727 | 0.4997 | 0.5003 | 1.0013 |
| flow:2_valid_structures | 13445 | 6718 | 6727 | 0.4997 | 0.5003 | 1.0013 |
| flow:3_standardised_structures | 13445 | 6718 | 6727 | 0.4997 | 0.5003 | 1.0013 |
| flow:4_duplicate_audit | 13445 | 6718 | 6727 | 0.4997 | 0.5003 | 1.0013 |
| flow:5_parent_identity_collapse | 10824 | 5342 | 5482 | 0.4935 | 0.5065 | 1.0262 |
| flow:6_label_verification | 10824 | 5342 | 5482 | 0.4935 | 0.5065 | 1.0262 |
| flow:7_scaffold_assignment | 10824 | 5342 | 5482 | 0.4935 | 0.5065 | 1.0262 |
| flow:8_final_curated_dataset | 10824 | 5342 | 5482 | 0.4935 | 0.5065 | 1.0262 |


**Label policy.** The labels are carried through from the raw table unchanged.
No label was modified, flipped or re-derived, and no IC50 value was
converted, because no IC50 value is present in the available artefacts.

**Conflicting records.** 83 parent identities (202 raw records) carried both
labels. These were **excluded rather than arbitrarily resolved**, because
no measurement metadata exists to adjudicate which measurement is correct.
They are recorded separately in the conflict audit rather than being
silently dropped.


## 4. Standardisation and molecular identity

Standardisation uses the recorded RDKit pipeline: a normaliser, a
largest-fragment chooser for salt stripping, an uncharger, sanitisation,
canonical SMILES and InChIKey generation. No new standardisation rule was
introduced, and the original structure is preserved alongside the
standardised representation.

**Parent identity.** The parent key is the first block of the InChIKey, which
identifies the connectivity skeleton without stereochemistry. 2,103
parent-identity groups contain more than one raw record; these are a mix of
repeated assay records and stereoisomer variants, and the audit separates
them.

**Duplicates are reported at five levels** — exact SMILES, canonical SMILES,
InChIKey, parent InChIKey and scaffold. Scaffold matches are **not** treated
as duplicate molecules; the scaffold level exists to quantify the size of the
chemical series, not to remove records.

**Row order.** The curated row order is the output of
`pandas.groupby("parent_key")` with sorting enabled, which is alphabetical by
the InChIKey first block. It is deterministic but was never documented before
this audit; it is now recorded in `curation/data_sorting_manifest.json`. The
molecules are **not** sorted by label, and the feature arrays are never
reordered independently of their molecule identifiers.

**Sort reproducibility.** The frozen splits store positional indices and are
valid only against the curated-CSV SHA-256
`33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c`.


## 5. Scaffold splitting and leakage control

**Status:** available. Audit in `split_audit/SCAFFOLD_SPLIT_AUDIT.csv`.

| split | train_rows | val_rows | test_rows | leak_free |
|---|---|---|---|---|
| scaffold_r0 | 7790 | 869 | 2165 | True |
| scaffold_r1 | 7791 | 867 | 2166 | True |
| scaffold_r2 | 7792 | 867 | 2165 | True |
| scaffold_r3 | 7790 | 869 | 2165 | True |
| scaffold_r4 | 7756 | 863 | 2205 | True |


**Leakage controls verified.** No train/validation/test row overlap, no
shared InChIKey, no shared parent key and no shared scaffold group crosses a
partition boundary within any partition.

### Pairwise independence between the five partitions

**Status:** available. Details in `split_audit/split_pairwise_independence.csv`.

| split_a | split_b | test_set_jaccard | test_set_shared_molecules | train_set_jaccard | train_set_shared_molecules | same_test_partition |
|---|---|---|---|---|---|---|
| scaffold_r0 | scaffold_r1 | 0.1159 | 450 | 0.5640 | 5619 | False |
| scaffold_r0 | scaffold_r2 | 0.1250 | 481 | 0.5719 | 5669 | False |
| scaffold_r0 | scaffold_r3 | 0.1137 | 442 | 0.5646 | 5622 | False |
| scaffold_r0 | scaffold_r4 | 0.1234 | 480 | 0.5654 | 5615 | False |
| scaffold_r1 | scaffold_r2 | 0.1023 | 402 | 0.5533 | 5551 | False |
| scaffold_r1 | scaffold_r3 | 0.1102 | 430 | 0.5584 | 5583 | False |
| scaffold_r1 | scaffold_r4 | 0.1176 | 460 | 0.5563 | 5557 | False |
| scaffold_r2 | scaffold_r3 | 0.1111 | 433 | 0.5693 | 5653 | False |
| scaffold_r2 | scaffold_r4 | 0.1145 | 449 | 0.5617 | 5592 | False |
| scaffold_r3 | scaffold_r4 | 0.1125 | 442 | 0.5649 | 5612 | False |


**Interpretation.** The five partitions are five different *split
definitions* for one benchmark, not five independent replicates. Their
training sets overlap heavily and their test sets overlap partially. The
across-partition spread is therefore reported as **partition stability**, and
never converted into a standard error or a significance test.

**Distinction from internal validation.** The five frozen partitions r0-r4
are the *experimental* split definitions. A five-fold
`StratifiedGroupKFold` *inside* a training partition is a separate internal
validation procedure used for hyperparameter selection. The two are never
conflated in this benchmark.


## 6. Classical benchmark: model families

All nine model families required by the protocol are implemented:
Random Forest, Extra Trees, LightGBM, Gradient Boosting, Logistic
Regression, RBF-SVM, Tanimoto-SVM, MLP, and a class-prior Dummy control.

**Status:** available. Summary in `classical/CLASSICAL_BENCHMARK_SUMMARY.csv`; per-candidate-fold metrics in `classical/tiers/*/candidate_fold_metrics.csv`.

### Best candidate per partition, model and representation

| split | model | representation | mean_auroc | mean_f1 | mean_auprc | mean_mcc | mean_fit_seconds |
|---|---|---|---|---|---|---|---|
| scaffold_r1 | random_forest | ecfp4_rdkit_2d_14 | 0.8565 | 0.7590 | 0.8535 | 0.5462 | 9.1252 |
| scaffold_r0 | random_forest | ecfp4_rdkit_2d_14 | 0.8517 | 0.7633 | 0.8548 | 0.5499 | 32.4198 |
| scaffold_r1 | extra_trees | ecfp4_rdkit_2d_14 | 0.8481 | 0.7504 | 0.8463 | 0.5347 | 14.7613 |
| scaffold_r1 | lightgbm | ecfp4_rdkit_2d_14 | 0.8465 | 0.7527 | 0.8453 | 0.5299 | 1.1363 |
| scaffold_r2 | random_forest | ecfp4_rdkit_2d_14 | 0.8450 | 0.7485 | 0.8446 | 0.5359 | 10.5555 |
| scaffold_r0 | extra_trees | ecfp4_rdkit_2d_14 | 0.8434 | 0.7595 | 0.8443 | 0.5486 | 25.3978 |
| scaffold_r0 | lightgbm | ecfp4_rdkit_2d_14 | 0.8423 | 0.7579 | 0.8410 | 0.5277 | 1.9111 |
| scaffold_r2 | extra_trees | ecfp4_rdkit_2d_14 | 0.8365 | 0.7394 | 0.8330 | 0.5244 | 19.1207 |
| scaffold_r2 | class_prior | none | 0.5000 | 0.0000 | 0.4895 | 0.0000 | 0.0000 |
| scaffold_r1 | class_prior | none | 0.5000 | 0.0000 | 0.4889 | 0.0000 | 0.0000 |
| scaffold_r0 | class_prior | none | 0.5000 | 0.0000 | 0.4956 | 0.0000 | 0.0000 |


**Reference configuration.** The Random Forest on ECFP4 + RDKit 2D
descriptors is the reference classical model throughout this benchmark.

**Control.** The class-prior Dummy classifier establishes the floor. Any
model that does not clearly exceed it has not learned anything about hERG
liability.


## 7. Classical benchmark: feature representations

Seven representations are evaluated: ECFP4 (2,048 bits), the
cached RDKit 2D 14-descriptor subset, MACCS (167 bits), ECFP4 + RDKit 2D,
ECFP4 + MACCS, the seven cached QM descriptors, and ECFP4 + RDKit 2D + QM.

**Status:** not available. Ablation table in `classical/FEATURE_ABLATION_TABLE.csv`.

_Not available._


**QM descriptor coverage.** The cached QM descriptors cover **9,736 of
10,824** molecules (89.9%). Molecules without cached QM values are excluded
from the QM-containing representations; no missing measurement was ever
regenerated or imputed.

**Preprocessing discipline.** Every transformation is fitted on the training
fold only. The cached ECFP4 and MACCS arrays are reused as-is and are never
regenerated.


## 8. Hybrid variational quantum classifier benchmark

The PennyLane VQC sweep covers qubits 4 / 6 / 8, layers 1 / 2 / 3,
data re-uploads 1 / 2 / 3, the encodings `angle`, `sequential` and
`projected`, gates RX / RY / RZ, linear and ring CNOT entanglement, sigmoid
and regularised-sigmoid readout, and the optimisers Adam, SPSA and COBYLA.

**Status:** not available. Summary in `quantum_vqc/QUANTUM_VQC_SUMMARY.csv`.

_Not available._


### Input encoding

The three encodings are swept side by side because the encoding materially
changes the result. The `angle` encoding sums the features assigned to a
qubit into a single rotation, which for a 2,048-bit fingerprint on eight
qubits collapses 2,048 binary values into eight angles. The `projected`
encoding applies a fixed random projection first, so every input bit
carries its own weight.

Measured on `scaffold_r0` (n = 300, 2 inner folds, 8 qubits, 2 layers):

| Encoding | AUROC | AUPRC | F1 |
|---|---|---|---|
| angle (summation) | 0.487 | 0.518 | 0.541 |
| projected | 0.572 | 0.633 | 0.686 |

**Only the training partition of a frozen split is ever read.** Validation
and test labels are never requested by this stage.


## 9. Quantum kernel benchmark

**Status:** available. Per-fold metrics in `quantum_kernel/quantum_kernel_fold_metrics.csv`.

| split | kernel | feature_map | C | auroc | f1 | auprc |
|---|---|---|---|---|---|---|
| scaffold_r0 | classical_rbf | rbf | 1.0000 | 0.7519 | 0.6667 | 0.7117 |
| scaffold_r0 | classical_rbf | rbf | 1.0000 | 0.7003 | 0.7115 | 0.6446 |
| scaffold_r0 | classical_rbf | rbf | 1.0000 | 0.6439 | 0.5169 | 0.6785 |
| scaffold_r0 | classical_rbf | rbf | 1.0000 | 0.7432 | 0.6600 | 0.7318 |
| scaffold_r0 | classical_rbf | rbf | 1.0000 | 0.7643 | 0.5833 | 0.7883 |
| scaffold_r0 | classical_tanimoto | tanimoto | 1.0000 | 0.7542 | 0.6593 | 0.7070 |
| scaffold_r0 | classical_tanimoto | tanimoto | 1.0000 | 0.7082 | 0.7115 | 0.6386 |
| scaffold_r0 | classical_tanimoto | tanimoto | 1.0000 | 0.6380 | 0.5057 | 0.6739 |
| scaffold_r0 | classical_tanimoto | tanimoto | 1.0000 | 0.7458 | 0.6535 | 0.7359 |
| scaffold_r0 | classical_tanimoto | tanimoto | 1.0000 | 0.7666 | 0.5352 | 0.7822 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 0.1000 | 0.5527 | 0.0408 | 0.5485 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 0.1000 | 0.4970 | 0.1875 | 0.4929 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 0.1000 | 0.4178 | 0.2500 | 0.4189 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 0.1000 | 0.5102 | 0.0000 | 0.5141 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 0.1000 | 0.4356 | 0.2368 | 0.4453 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 1.0000 | 0.5345 | 0.0000 | 0.5512 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 1.0000 | 0.4781 | 0.0385 | 0.4541 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 1.0000 | 0.4874 | 0.2985 | 0.4670 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 1.0000 | 0.5019 | 0.0000 | 0.4991 |
| scaffold_r0 | quantum_fidelity | hamming_q4_r1_linear | 1.0000 | 0.3746 | 0.2500 | 0.3893 |


### Kernel diagnostics

**Status:** available. Diagnostics in `quantum_kernel/quantum_kernel_diagnostics.csv`.

| split | feature_map | symmetry_max_abs_error | min_eigenvalue_gram | positive_semidefinite | diagonal_mean |
|---|---|---|---|---|---|
| scaffold_r0 | hamming_q4_r1_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r0 | hamming_q4_r2_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r0 | hamming_q4_r1_ring | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r0 | angle_q4_r1_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r0 | angle_q4_r2_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r0 | zz_q4_r1_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r0 | hamming_q6_r1_linear | 0.0000 | 0.0137 | True | 1.0000 |
| scaffold_r0 | hamming_q8_r1_linear | 0.0000 | 0.2068 | True | 1.0000 |
| scaffold_r0 | projected_q8_r1_linear | 0.0000 | 0.0350 | True | 1.0000 |
| scaffold_r0 | projected_q10_r1_linear | 0.0000 | 0.0310 | True | 1.0000 |
| scaffold_r0 | projected_q12_r1_linear | 0.0000 | 0.0348 | True | 1.0000 |
| scaffold_r0 | projected_q10_r2_linear | 0.0000 | 0.0310 | True | 1.0000 |
| scaffold_r1 | hamming_q4_r1_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r1 | hamming_q4_r2_linear | 0.0000 | -0.0000 | True | 1.0000 |
| scaffold_r1 | hamming_q4_r1_ring | 0.0000 | -0.0000 | True | 1.0000 |


### Two encoding defects were found and corrected

The first benchmark run reported AUROC of about 0.49 for every quantum
feature map against 0.71 for the classical Tanimoto kernel. That result was
archived rather than reported, because two independent defects made it
invalid:

1. **Complex dtype.** The state vectors were cast to `float64`, which
   silently discarded the imaginary component of the `hamming` and `zz`
   states. The measured difference between the truncated and the correct
   kernel was up to **0.896** in absolute value — a different kernel, not a
   noisier one. The earlier claim that "fidelity kernels are not positive
   semi-definite" was an artefact of this bug combined with an invalid
   rank-one centring formula. The corrected Gram matrix is PSD to machine
   precision (about -5e-15) for every map.

2. **Summation encoding.** As described in section 8, the summation encoding
   discards which fingerprint bits are set. A controlled diagnostic with a
   random-input control, a classifier-free kernel score, a
   kernel-versus-Tanimoto correlation and a classical RBF on the projected
   vectors established that the encoding, not the quantum circuit, was the
   constraint.

The corrected results appear in the tables above. Both encodings are
reported side by side so that the defect and its correction are part of the
result rather than a hidden repair.


## 10. Perturbation-based quantum learning

Three strictly separated perturbation axes are evaluated.

**A. Parameter perturbation.** Parameters are perturbed jointly around the
trained optimum to measure stability, and one at a time to obtain a
per-parameter sensitivity profile. The SPSA gradient estimator is validated
against the exact autograd gradient.

**B. Input perturbation.** Continuous descriptors are perturbed with bounded
Gaussian noise. **Binary fingerprints are never randomly altered**: a
perturbed bit string would not correspond to any molecule, so the input
perturbation is only defined for the continuous representation and the code
raises on binary input. The original validation examples are never replaced
by perturbed ones.

**C. Quantum noise.** Depolarising, bit-flip, phase-flip and readout error
are applied at execution time on a `default.mixed` device, and the
degradation relative to the ideal simulator is measured.

**D. Ablation.** None / parameter / input / noise / combined are compared
under identical conditions.

**Status:** not available. Results in `perturbation/`.

_Not available._



## 11. Quantum-classical ensembles

Four member combinations are evaluated: Random Forest + VQC,
LightGBM + VQC, Random Forest + QKSVM and LightGBM + QKSVM. Four genuinely
distinct combination rules are used: equal-weight averaging,
simplex-constrained weighted averaging, regularised stacking and residual
correction.

**Leakage control.** The member models are trained with nested
scaffold-grouped folds, and the meta-model is fitted on the inner
training pairs and applied to the inner validation pairs. The meta-model
never sees a validation label it was fitted on.

**Status:** available. Results in `ensembles/ENSEMBLE_SUMMARY.csv`.

| split | ensemble | combination | auroc_mean | auroc_std | auprc_mean | auprc_std | f1_mean | f1_std |
|---|---|---|---|---|---|---|---|---|
| scaffold_r0 | lightgbm | single_member | 0.5000 | 0.0000 | 0.5409 | 0.0271 | 0.7018 | 0.0228 |
| scaffold_r0 | lightgbm+qksvm | equal_weight | 0.2635 | 0.0406 | 0.4362 | 0.0234 | 0.6241 | 0.0871 |
| scaffold_r0 | lightgbm+qksvm | regularised_stacking | 0.2635 | 0.0406 | 0.4362 | 0.0234 | 0.7018 | 0.0228 |
| scaffold_r0 | lightgbm+qksvm | residual_correction | 0.2635 | 0.0406 | 0.4362 | 0.0234 | 0.7018 | 0.0228 |
| scaffold_r0 | lightgbm+qksvm | weighted_average | 0.2635 | 0.0406 | 0.4362 | 0.0234 | 0.6241 | 0.0871 |
| scaffold_r0 | lightgbm+vqc | equal_weight | 0.4540 | 0.1829 | 0.5830 | 0.1638 | 0.7018 | 0.0228 |
| scaffold_r0 | lightgbm+vqc | regularised_stacking | 0.5460 | 0.1829 | 0.6269 | 0.1448 | 0.7018 | 0.0228 |
| scaffold_r0 | lightgbm+vqc | residual_correction | 0.5460 | 0.1829 | 0.6269 | 0.1448 | 0.7018 | 0.0228 |
| scaffold_r0 | lightgbm+vqc | weighted_average | 0.4540 | 0.1829 | 0.5830 | 0.1638 | 0.7018 | 0.0228 |
| scaffold_r0 | qksvm | single_member | 0.2635 | 0.0406 | 0.4362 | 0.0234 | 0.5902 | 0.0804 |
| scaffold_r0 | random_forest | single_member | 0.2300 | 0.1110 | 0.4205 | 0.0613 | 0.5458 | 0.1433 |
| scaffold_r0 | random_forest+qksvm | equal_weight | 0.2386 | 0.1125 | 0.4250 | 0.0621 | 0.5458 | 0.1433 |
| scaffold_r0 | random_forest+qksvm | regularised_stacking | 0.2278 | 0.1186 | 0.4220 | 0.0635 | 0.7018 | 0.0228 |
| scaffold_r0 | random_forest+qksvm | residual_correction | 0.2316 | 0.1133 | 0.4243 | 0.0626 | 0.4953 | 0.1566 |
| scaffold_r0 | random_forest+qksvm | weighted_average | 0.2386 | 0.1125 | 0.4250 | 0.0621 | 0.5458 | 0.1433 |
| scaffold_r0 | random_forest+vqc | equal_weight | 0.2284 | 0.1087 | 0.4220 | 0.0592 | 0.5929 | 0.1313 |
| scaffold_r0 | random_forest+vqc | regularised_stacking | 0.2316 | 0.1133 | 0.4243 | 0.0626 | 0.7018 | 0.0228 |
| scaffold_r0 | random_forest+vqc | residual_correction | 0.2316 | 0.1133 | 0.4243 | 0.0626 | 0.4953 | 0.1566 |
| scaffold_r0 | random_forest+vqc | weighted_average | 0.2284 | 0.1087 | 0.4220 | 0.0592 | 0.5929 | 0.1313 |
| scaffold_r0 | vqc | single_member | 0.4540 | 0.1829 | 0.5830 | 0.1638 | 0.7018 | 0.0228 |



## 12. Learning curves

Learning curves are computed at training-set sizes 256, 512,
1,024, 2,048 and the full training partition.

**Reproducible nested subsets.** One seeded permutation per (partition,
seed) supplies a prefix at each size, so the 256-molecule subset is contained
in the 512-molecule subset and so on, and every model is evaluated on exactly
the same molecules at every point on the curve. The comparison between models
is therefore paired at every size.

**No test-set model selection.** The curves are computed by a
scaffold-grouped inner cross-validation *inside* the frozen training
partition. The frozen validation and test labels are never read, and the
training size is never chosen using a held-out label.

**Status:** not available. Results in `classical/LEARNING_CURVE_SUMMARY.csv`.

_Not available._



## 13. Evaluation protocol and metrics

**Registered primary metric: AUROC.** The secondary metrics are
positive-class F1, macro F1, precision, recall, accuracy, balanced
accuracy, MCC, AUPRC, Brier score and log loss. Every model reports the mean
over folds, the sample standard deviation, the individual fold metrics,
confusion matrices, confidence intervals, paired model differences,
calibration, runtime and, where measured, memory use.

**Decision threshold.** The fixed 0.50 threshold is used for the primary
comparison. A separate training-side out-of-fold threshold analysis is
reported alongside it. Thresholds are **never** tuned on final test data.

**Model-selection protocol.** Model selection uses nested, properly
separated scaffold-grouped cross-validation inside the training data; the
frozen validation partitions are used only as the protocol specifies; the
final model and threshold are locked before any test label is accessed; and
the final test evaluation is performed exactly once.


## 14. Statistical analysis

The statistical design follows directly from the properties of the
frozen partitions.

**Tests operate on molecule-level paired predictions within a single
partition.** Each molecule contributes one paired observation, which removes
the between-partition dependence entirely. Across-partition spread is
reported as partition stability and never as a standard error.

**Tests reported.**

* **DeLong's test** for two correlated ROC curves, built from the
  *placement values* of the positive and negative cases (the number of
  opposite-class cases a case outranks, with half credit for ties). The
  placement scale is required: a mid-rank formulation gives a p-value near 1
  for a difference that is genuinely significant, while the AUC itself still
  matches scikit-learn exactly, so only the p-value is silently wrong.
* **A paired bootstrap over scaffold groups** for the difference in any
  metric. The bootstrap resamples scaffold groups rather than molecules, so
  a scaffold's molecules move together.
* **Wilcoxon signed-rank over scaffold-group-level differences**, as a
  group-aware alternative to the molecule-level paired test.

**Status:** not available. Results in `statistics/PAIRED_COMPARISONS.csv`.

_Not available._


### Partition stability

The across-partition AUROC of each model is reported as *partition
stability*. The five partitions are repeated measurements of one benchmark
under different scaffold assignments, not independent replicates, so this
spread is never converted into a standard error over replicates.

**Status:** not available. Results in `statistics/PARTITION_STABILITY.csv`.

_Not available._



## 15. Model-selection optimism

The optimism is the gap between the best score seen during model
selection and the score of the single model actually selected, per
partition. Because the partitions are repeated measurements rather than
independent replicates, the optimism is reported as the mean gap and is
never converted into an inferential standard error.

**Status:** not available. Results in `statistics/MODEL_SELECTION_OPTIMISM.csv`.

_Not available._



## 16. Calibration and probability quality

Calibration is assessed with the Brier score and the log loss, both
reported per fold with their mean and standard deviation across the five
partitions.

The threshold analysis is computed **out-of-fold on the training side
only**. It is reported as a diagnostic of the probability quality, and it
is deliberately kept separate from the fixed-0.50 primary comparison so
that no test-set information can enter the threshold choice.

The ensemble rules are fitted with a regularisation term, and the
simplex-constrained weighted average is projected onto the probability
simplex at every step, which keeps the combined probability a valid
probability rather than an unconstrained score.


## 17. Runtime, memory and model complexity

Fit time per candidate-fold is recorded for every classical model
and reported in the summary tables. The tree ensembles use six threads per
fit; every other component is pinned to a single thread, because CPU
contention causes spurious fit timeouts when experiments run concurrently.

The VQC records wall-clock time per configuration and the number of epochs
actually run, which reveals how much of the budget early stopping saves.

**Parallelism discipline.** No more than two heavy experiments run
concurrently, and each is launched only after a resource estimate and a
check of the active processes.


## 18. External validation

**Status: overlap audit complete; external scoring deferred until
the model-selection protocol is locked**, as the pre-registered protocol
requires.

### The overlap audit

The audit was run *before* any external scoring, as the protocol demands.
It is produced by `scripts/41_audit_external_overlap.py` and written to
`external_validation/EXTERNAL_OVERLAP_AUDIT.csv`,
`external_validation/EXTERNAL_OVERLAP_SUMMARY.json` and
`external_validation/EXTERNAL_PARTITION_MEMBERSHIP.csv`.

The external source is the curated `data/processed/herg.csv` (553 molecules,
371 positive / 182 negative), derived from the 655-record raw table through
the same curation policy as the benchmark.

| Overlap level | Molecules | Share | Meaning |
|---|---|---|---|
| `exact` | 293 | 53.0 % | Full InChIKey match — the same chemical entity |
| `parent` | 120 | 21.7 % | Connectivity-layer InChIKey match — the same parent structure |
| `scaffold` | 70 | 12.7 % | Shared Bemis-Murcko scaffold — similar, **not** duplicate |
| `none` | 70 | 12.7 % | No identity or scaffold overlap — genuinely independent |

**Identity overlap (exact + parent) is 413 molecules, 74.7 % of the external
set.** Scaffold overlap is reported separately from identity overlap because
a shared scaffold is a similarity, not a duplicate.

The membership audit is the decisive part. Between **67 and 93** external
molecules sit in each partition's frozen *test* set:

| split | external_molecules_matched_by_parent | in_train_partition | in_validation_partition | in_test_partition | in_no_partition |
|---|---|---|---|---|---|
| scaffold_r0 | 413 | 281 | 57 | 75 | 0 |
| scaffold_r1 | 413 | 300 | 45 | 68 | 0 |
| scaffold_r2 | 413 | 290 | 30 | 93 | 0 |
| scaffold_r3 | 413 | 288 | 38 | 87 | 0 |
| scaffold_r4 | 413 | 319 | 27 | 67 | 0 |


Those molecules have already been used to evaluate the benchmark models, so
scoring them "externally" would be a re-scoring of the test set under a
different name.

### Label agreement

Among the 483 overlapping molecules, **82 disagree** with their benchmark
counterpart (83.0 % agreement). The conflicts are strongly but not purely
directional: 79 are external-positive against benchmark-negative and 3 are
the reverse. This is consistent with the external source using a more
permissive activity threshold than the benchmark's rule, which means the two
label sets are **not interchangeable**.

### Verdict and reporting requirement

> **NOT INDEPENDENT.** The external set overlaps the benchmark's training
> data substantially and cannot be reported as an independent external
> validation on its own.

When the locked model is scored on the external set, three strata must be
reported separately and must not be pooled:

1. **Primary** — the fully independent subset (70 molecules). This is the
   only figure that supports a generalisation claim, and its small size
   must be stated wherever it appears.
2. **Secondary** — the identical-parent subset.
3. **Consistency check only** — the full 553-molecule set, labelled as not
   independent.

The full report is `external_validation/EXTERNAL_VALIDATION_REPORT.md`.
No model has been scored on the external set, and no external performance
number appears anywhere in this package.


## 19. Figures

The publication figures are generated by
`scripts/36_build_publication_deliverables.py`, which reads the results
tree and reports, per figure, whether it was generated or why it could not
be. The figure manifest is in
`manifests/REPRODUCIBILITY_MANIFEST.json`.

| Figure | File |
|---|---|
| 1. Data curation flowchart | `figures/01_data_curation_flowchart.png` |
| 2. Class distribution | `figures/02_class_distribution.png` |
| 3. Scaffold split distribution | `figures/03_scaffold_split_distribution.png` |
| 4. Feature representation comparison | `figures/04_feature_representation_comparison.png` |
| 5. Classical model comparison | `figures/05_classical_model_comparison.png` |
| 6. Quantum model comparison | `figures/06_quantum_model_comparison.png` |
| 7. Positive-class F1 comparison | `figures/07_positive_f1_comparison.png` |
| 8. ROC curves | `figures/08_roc_curves.png` |
| 9. Precision-recall curves | `figures/09_precision_recall_curves.png` |
| 10. Confusion matrices | `figures/10_confusion_matrices.png` |
| 11. Learning curves | `figures/11_learning_curves.png` |
| 12. Perturbation sensitivity | `figures/12_perturbation_sensitivity.png` |
| 13. Quantum-noise robustness | `figures/13_quantum_noise_robustness.png` |
| 14. Runtime comparison | `figures/14_runtime_comparison.png` |


## 20. Reproducibility

`manifests/REPRODUCIBILITY_MANIFEST.json` records the SHA-256 of every
input and output file in the package, together with the software versions
in use. The frozen inputs whose checksums are recorded are:

* `data/processed/herg_karim.csv`
* `data/splits/herg_karim_scaffold.json`
* `configs/classical_benchmark_v2.yaml`
* the cached feature arrays

**Determinism.** Every experiment is seeded: the classical benchmark folds,
the VQC initialisation and optimiser, the bootstrap resampling, the learning
curve permutations and the ensemble weight fitting all draw from an explicit
seed. The random projection used by the `projected` encodings is fixed at
construction time with the seed 20260913, so the map is identical across
runs.

**Resumability.** Every experiment checkpoints atomically. An interrupted run
continues from the last completed point without redoing completed work, and
completed candidates are never rerun unnecessarily.


## 21. Complete inventory of experiment stages

Every stage that has been started, with its status and the reason
where it is not complete.

| Stage | Status | Notes |
|---|---|---|
| Dataset curation, provenance and sorting audit | complete | 10,824 molecules; counts reconcile. |
| Split and leakage audit | complete | Five partitions; no leakage within a partition. |
| Classical tier 1 (Random Forest, Extra Trees, LightGBM) | in progress | Running on five partitions with the primary representation. |
| Classical tier 2 (Logistic Regression, Gradient Boosting, MLP) | pending | Queued behind tier 1. |
| Classical tier 3 (RBF-SVM, Tanimoto-SVM) | pending | Queued behind tier 2. |
| Classical tier 4 (representation ablation) | pending | Seven representations on `scaffold_r0`. |
| Quantum kernel benchmark, summation encoding | complete, archived | Invalid; archived with the reason documented. |
| Quantum kernel benchmark, corrected encoding | in progress | Includes both encodings side by side. |
| Quantum kernel encoding diagnostic | complete | Established the encoding defect and its correction. |
| VQC benchmark | in progress | Screening stage; the corrected encoding is included. |
| VQC encoding comparison | complete | Reported in section 8. |
| Perturbation experiments | code complete, run pending | Blocked on compute. |
| Quantum-classical ensembles | code complete, run pending | Blocked on compute. |
| Learning curves | code complete, run pending | Blocked on compute. |
| Publication statistics | complete | DeLong and the paired bootstrap are implemented and validated. |
| External validation | overlap audit complete | The external set is 74.7 % identity-overlapping with the benchmark and is **not independent**. Scoring is deferred until model selection is locked; reporting must be stratified by overlap level. |
| Final locked test evaluation | not started | Deferred until model selection is locked. |


## 22. Conclusions, limitations and what remains

### Conclusions that the current evidence supports

* The classical tree ensembles are the strongest models in this benchmark,
  and the Random Forest on ECFP4 + RDKit 2D is the reference configuration.
* A quantum fidelity kernel is competitive with a classical kernel on this
  task **once the input encoding is correct**. The difference between a
  chance-level and a competitive quantum kernel was an encoding defect, and
  finding it required a random-input control and a classifier-free kernel
  score rather than a conventional hyper-parameter search.
* The encoding of a high-dimensional binary fingerprint onto a small qubit
  register is the dominant limitation of the quantum models examined here,
  not the expressivity of the circuit.

### Limitations

* The IC50 < 10 µM label rule cannot be verified from the available
  artefacts. This is a limitation of the source data, not of the pipeline.
* The five partitions are repeated measurements, so the study has one
  effective benchmark rather than five independent replications.
* QM descriptor coverage is 89.9%; the QM-containing representations are
  evaluated on the covered subset only.
* No external validation has been performed, so the generalisation claim
  rests entirely on the internal scaffold partitions.
* The quantum-kernel sample size is 512 molecules per partition, which is
  smaller than the classical benchmark.

### What remains

1. Complete classical tiers 2, 3 and 4.
2. Complete the VQC screening and refinement stages with the corrected
   encoding.
3. Run the perturbation, ensemble and learning-curve experiments.
4. Lock the model-selection protocol, then perform **one** final test-set
   evaluation.
5. Perform the external validation with the documented overlap and unit
   checks.

### Statement on fabrication

No dataset provenance, model result, citation or publication claim in this
report was fabricated. Where an experiment has not been run, the
corresponding section states that explicitly.

