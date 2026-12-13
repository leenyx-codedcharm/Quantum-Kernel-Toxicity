# Feature engineering

This document describes the molecular representations used in the project, how
they are generated, and how the preprocessing around them is controlled so that
no information leaks from the validation or test partitions into training.

---

## The seven representations

The configuration key for each is given in parentheses; these are the exact
names used in `configs/classical_benchmark_v2.yaml` and in every results table.

### 1. ECFP4 — 2,048-bit fingerprint (`ecfp4_2048`)

A circular fingerprint. For every atom in the molecule, the algorithm records
the set of atom types within a radius of 2 bonds, hashes each neighbourhood
into a bit, and collects 2,048 such bits.

In plain terms: **it answers "which small chemical motifs does this molecule
contain?"** Two molecules that share many substructures share many set bits, so
the bit vector behaves like a sparse, interpretable encoding of structural
similarity. This is the workhorse representation for hERG prediction, because
hERG blockade is driven by specific structural motifs (a lipophilic aromatic
region plus a basic amine) rather than by global bulk properties.

Properties: 2,048 bits, radius 2, chirality enabled, stored as `uint8`.

### 2. RDKit 2D — 14 descriptors (`rdkit_2d_14`)

Fourteen whole-molecule physicochemical descriptors: molecular weight, exact
mass, logP, polar surface area, hydrogen-bond donor and acceptor counts,
rotatable bonds, heavy-atom count, ring counts (total, aromatic, aliphatic),
fraction of sp³ carbons, heteroatom count and formal charge.

In plain terms: **these are the "bulk properties" of the molecule** — how big it
is, how greasy it is, how polar it is. They are low-dimensional, continuous and
easy to interpret, which makes them a good complement to the fingerprint rather
than a replacement for it.

The full list is in [data_dictionary.md](data_dictionary.md#the-14-rdkit-2d-descriptors).

### 3. MACCS — 167 structural keys (`maccs_167`)

167 binary questions about specific substructures, such as "does the molecule
contain a three-membered ring?" or "is there an aromatic nitrogen?".

In plain terms: **a checklist of named chemical fragments.** Unlike ECFP4, which
hashes neighbourhoods into anonymous bits, each MACCS key is a human-readable
alert. That makes MACCS attractive when interpretability matters, and weaker as
a predictive representation because it discards almost all the structural
detail.

### 4. ECFP4 + RDKit 2D (`ecfp4_rdkit_2d_14`)

The 2,048-bit fingerprint concatenated with the 14 descriptors — 2,062 features.

This is the **primary representation** of the benchmark, and the one on which
the model selection was locked. The intuition is that the fingerprint captures
*which* motifs are present while the descriptors capture *how greasy and how big*
the molecule is, and hERG liability needs both.

### 5. ECFP4 + MACCS (`ecfp4_maccs_167`)

The fingerprint concatenated with the 167 structural keys — 2,215 features.

A variant of representation 4 that swaps the continuous descriptors for the
binary fragment checklist. It was in the planned ablation grid but the Tier 4
ablation was only partially completed, so this representation has **not** been
evaluated to completion.

### 6. QM — 7 quantum-chemistry descriptors (`qm_7`)

Seven GFN2-xTB electronic descriptors computed on a single RDKit ETKDGv3
conformer: total energy (raw and per heavy atom), HOMO energy, LUMO energy, the
HOMO–LUMO gap, the molecular dipole moment and the molecular polarizability.

In plain terms: **these are electronic-structure properties that the standard
2D descriptors do not contain.** The HOMO–LUMO gap is a frontier-orbital
reactivity proxy; the dipole and polarizability describe how the molecule's
electron cloud is distributed and how easily it distorts. The intuition is that
these capture electronic properties relevant to binding a channel pore that
purely structural fingerprints cannot express.

### 7. ECFP4 + RDKit 2D + QM (`ecfp4_rdkit14_qm7`)

All three of the above concatenated.

This is the **hybrid representation**: classical structural and physicochemical
features plus quantum-chemistry features. The measured result is that this
representation **wins the ablation**. On `scaffold_r0`:

| Model | Representation | AUROC | F1 |
|---|---|---:|---:|
| `lightgbm` | `ecfp4_rdkit14_qm7` | 0.8429 | 0.7631 |
| `lightgbm` | `ecfp4_2048` | 0.8212 | 0.7388 |
| `lightgbm` | `rdkit_2d_14` | 0.7765 | 0.6860 |
| `lightgbm` | `qm_7` | 0.6557 | 0.6100 |
| `random_forest` | `ecfp4_rdkit14_qm7` | 0.8503 | 0.7657 |
| `random_forest` | `ecfp4_2048` | 0.8351 | 0.7507 |
| `random_forest` | `rdkit_2d_14` | 0.7892 | 0.6966 |
| `random_forest` | `qm_7` | 0.6620 | 0.6180 |

The hybrid beats the plain fingerprint for every model family evaluated
(`lightgbm` +0.0217 AUROC, `random_forest` +0.0152). The seven QM descriptors
*on their own* reach only 0.6557–0.6620 AUROC, so they **complement** the
fingerprint rather than replace it.

> **Scope limit.** This ablation covers `scaffold_r0` only, and only the
> `class_prior`, `lightgbm` and `random_forest` families. It is **not** a
> completed ablation over all five partitions and all model families. See
> [classical_methods.md](classical_methods.md#what-has-not-been-evaluated).

Source: `results/publication_benchmark_v1/RESUME_PROGRESS_REPORT.md` §4 and the
Tier 4 table.

---

## Feature generation

Structural features are generated once and **cached**, so that every model
sees exactly the same numbers and the cache can be checksummed.

| Step | Script | Output |
|---|---|---|
| Primary store | `scripts/07_generate_features.py` | `data/processed/features/hERG_Karim/` — ECFP4-2048, the 14 RDKit descriptors, Chemprop and MolFormer inputs, metadata, audit and manifest |
| Isolated stores | `scripts/21_generate_classical_features.py` | Separate ECFP4 / RDKit-2D-all / MACCS stores so each representation can be ablated independently |
| QM descriptors | `scripts/16_generate_qm_descriptors.py`, `18_generate_qm_descriptor_coverage.py`, `19_recover_qm_descriptors.py` | xTB descriptor tables with coverage and recovery records |

The feature generation stage does **not** fit preprocessing transforms, train
models or download pretrained weights. It only reads the frozen curated table
and the frozen splits and writes a cached matrix.

### Structural validation at generation time

`scripts/07_generate_features.py` maps curated representatives to raw rows by
`Drug_ID`, checks labels and molecular parent identity, confirms each split
exactly partitions the curated rows **without canonical-structure overlap**, and
records raw invalid structures, canonical duplicates, curation merges and
conflicts, legacy identity discrepancies, input checksums and split counts.

### QM descriptor generation

The xTB descriptors are computed with GFN2-xTB on a single ETKDGv3 conformer
per molecule. The conformer seed is derived deterministically from
`sha256(f"{seed}:{molecule_id}:{smiles}")`, so the geometry is reproducible. The
cache identity includes the descriptor schema version, the RDKit version, the
xTB version, the executable and GFN2-parameter SHA-256, the method, the geometry
method, the seed and the optimisation level.

`scripts/19_recover_qm_descriptors.py` recovers **only** the descriptors that
failed, using deterministic alternative conformers. It never re-runs a
successful calculation and never imputes a value.

---

## Feature selection

### ANOVA selection

`sklearn.feature_selection.SelectKBest` with the ANOVA F-test selects the
strongest individual features. This is a **univariate** filter: it scores each
feature on its own against the label and keeps the top *k*. It is cheap and
model-agnostic, but it cannot detect interactions between features.

The QERE-hERG fast-improvement experiment uses an 8-dimensional ANOVA
projection of the combined fingerprint-and-descriptor block (`anova_8d`), and
also defines a 4-dimensional variant (`anova_4d`) that was **not** swept.

### PCA

Principal component analysis is used to compress the dense representation where
the dimensionality is high relative to the sample count. As with ANOVA, the
projection is fitted **on training molecules only**.

### Correlation filtering

Features that are near-duplicates of one another (very high absolute
correlation) carry no additional information and can destabilise the scaling
and the tree models. The filter removes one member of each such pair.

### Which selection was actually used where

| Context | Selection | Fitted on |
|---|---|---|
| Classical benchmark (tiers 1–4) | The full cached representation, no feature selection | — |
| QERE-hERG fast improvement (VQC) | `anova_8d` of the combined block | Training cohort only |
| QERE-hERG fast improvement (VQC) | `anova_4d` — **defined but not swept** | Training cohort only |

---

## Scaling, imputation and missing values

### Scaling

Standardisation is needed by the models that optimise a convex objective —
Logistic Regression, Linear SVM and the MLP. Tree ensembles (Random Forest,
Extra Trees, LightGBM, Gradient Boosting) and the kernel models do not need
it and are not scaled.

**Scaling is fitted on training molecules only.** The fitted transform is then
applied unchanged to validation and test.

### Missing values

The RDKit 2D descriptor store records non-finite descriptor values: **12** in
the `hERG_Karim` secondary store and **8** in the `hERG` store. These are
handled by **fold-local imputation**: the imputer is fitted inside the
cross-validation fold on the training rows only, so no validation or test
statistic influences the imputation.

### Training-only preprocessing — the rule and how it is enforced

Every learned transformation — scaling, imputation, PCA, ANOVA selection,
correlation filtering, feature selection and calibration — is fitted **inside
the training pipeline**, never before the split.

This is enforced at three levels:

1. **Pipeline construction.** Learned steps are wrapped in scikit-learn
   `Pipeline` objects so that `fit` is called on training rows only and
   `transform` on everything else. Verified by
   `tests/test_classical_v2.py::test_training_only_scaler_and_sparse_input`.
2. **Fold-level fitting.** In cross-validation, the pipeline is re-fitted
   separately in each fold, so the fold's own validation rows never contribute
   to the fold's transform.
3. **Assertion and abort.** The benchmark runners verify the alignment of the
   cached feature arrays against the curated row order and abort if the check
   fails.

### A leakage bug that was found and fixed

`CalibratedClassifierCV` was originally used to calibrate the SVM. Because it
performs an internal stratified split *within* a fold, that split was **not
scaffold-grouped**, and it leaked **543 scaffold groups** across the
train/calibration boundary within a fold. The fix was to replace it with an
explicit `GroupShuffleSplit`-based calibration whose grouping matches the
outer splitter.

Source: `src/qktox/classical_evaluation.py` and the calibration code in
`scripts/31_benchmark_quantum_kernel.py`.

---

## Feature alignment

The identifier chain

```
row_index → orig_id → smiles → inchikey → parent_key → scaffold → label → feature row
```

is enforced at run time. Every feature matrix is built in the curated row
order, and the benchmark runners check the alignment of the cached feature
array, the descriptor table and the QM table against it, aborting on a
mismatch.

---

Related: [data_dictionary.md](data_dictionary.md) ·
[classical_methods.md](classical_methods.md) ·
[quantum_methods.md](quantum_methods.md) ·
[benchmark_protocol.md](benchmark_protocol.md)
