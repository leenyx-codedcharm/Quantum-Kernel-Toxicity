# Data dictionary

Every column that appears in the raw, curated, feature and prediction tables.
All names below are read from the actual files, not reconstructed from memory.

---

## Raw table — `data/raw/herg_karim.csv`

The table as distributed by the TDC `herg_karim` adapter. Three columns.

| Column | Type | Meaning |
|---|---|---|
| `Drug_ID` | integer | Positional record index assigned by the TDC loader, 0..13,444. It is a **positional identifier, not a registry accession**, and it is not stable across dataset versions. Unique in the raw table. |
| `Drug` | string | SMILES of the molecule as supplied by the source. May be a salt or an unnormalised stereochemical form; the curated table holds the standardised form. |
| `Y` | integer | Binary label. `1` = hERG blocker, `0` = non-blocker. Carried unchanged into the curated table. |

There is **no IC50 column, no activity value and no unit column** in the raw
table. See [dataset_and_curation.md](dataset_and_curation.md#the-ic50-rule-and-what-can-be-verified).

---

## Curated table — `data/processed/herg_karim.csv`

10,824 rows, one per retained molecule. This file is **frozen**: never edit,
reorder or regenerate it.

| Column | Type | Meaning |
|---|---|---|
| `orig_id` | integer | The original `Drug_ID` of the retained raw record. Traces every curated row back to exactly one raw row. Unique in the curated table. |
| `smiles` | string | The **standardised canonical SMILES**: normalised, largest-fragment (salt-stripped), uncharged and canonicalised. This is the structure all features are generated from. |
| `inchikey` | string | The full InChIKey of the standardised structure. Unique across all 10,824 curated rows. |
| `parent_key` | string | The **first block of the InChIKey** — the parent-molecule identity that ignores stereochemistry and protonation state. This is the grouping key for duplicate collapse, the split unit, and the sort key for row order. Unique across all 10,824 curated rows. |
| `scaffold` | string | The Bemis–Murcko scaffold SMILES. **5,784 distinct values.** Empty for the 17 acyclic molecules. This is the grouping unit for the scaffold-disjoint splits. |
| `label` | integer | Binary label carried unchanged from the raw table. `1` = blocker (5,342), `0` = non-blocker (5,482). |
| `acyclic` | boolean | `True` for the 17 molecules with no scaffold. They are grouped as singletons in the splits. |

### The molecule identifier

A molecule ID is `<dataset>_<row_index:06d>`, where `row_index` is the row
position in `data/processed/<dataset>.csv`. For example
`herg_karim_000013`. This identity must be preserved whenever a derived table
or prediction file is produced.

### The identity chain

```
row_index → orig_id → smiles → inchikey → parent_key → scaffold → label → feature row
```

This chain is one-to-one and is verified at run time by the benchmark runners,
which abort if any cached feature array, descriptor table or QM table is not
aligned to the curated row order.

---

## Feature tables — `data/processed/features/hERG_Karim/`

| File | Contents |
|---|---|
| `ecfp4_2048.npz` | The 2,048-bit ECFP4 fingerprint matrix, `uint8`, aligned to the curated row order. |
| `rdkit_descriptors.csv` | The 14 RDKit 2D descriptors, aligned to the curated row order. |
| `molecule_metadata.csv` | Per-molecule metadata: the original SMILES, its directly canonicalised form and InChIKey, the standardised raw form, and the scaffold. |
| `chemprop_input.csv` | Chemprop-compatible input. |
| `molformer_input.csv` | MolFormer-compatible input. |
| `feature_generation_audit.txt` | The generation audit: raw invalid structures, canonical duplicates, curation merges and conflicts, legacy identity discrepancies, input checksums and split counts. |
| `feature_manifest.json` | The machine-readable manifest. See below. |

### The 14 RDKit 2D descriptors

Read from `feature_manifest.json → descriptor_names`:

| # | Descriptor | What it measures |
|---:|---|---|
| 1 | `MolWt` | Average molecular weight |
| 2 | `ExactMolWt` | Monoisotopic exact mass |
| 3 | `MolLogP` | Wildman–Crippen octanol/water partition coefficient |
| 4 | `TPSA` | Topological polar surface area |
| 5 | `NumHDonors` | Hydrogen-bond donor count |
| 6 | `NumHAcceptors` | Hydrogen-bond acceptor count |
| 7 | `NumRotatableBonds` | Rotatable bond count |
| 8 | `HeavyAtomCount` | Non-hydrogen atom count |
| 9 | `RingCount` | Total ring count |
| 10 | `NumAromaticRings` | Aromatic ring count |
| 11 | `NumAliphaticRings` | Aliphatic ring count |
| 12 | `FractionCSP3` | Fraction of sp³ carbons — a measure of 3-dimensionality |
| 13 | `NumHeteroatoms` | Heteroatom count |
| 14 | `FormalCharge` | Net formal charge |

### ECFP4 fingerprint

| Property | Value |
|---|---|
| Type | Morgan / ECFP4 |
| Length | 2,048 bits |
| Radius | 2 |
| Chirality | enabled |

ECFP4 is a circular fingerprint: for each atom it records the environment
within 2 bonds, hashed into a 2,048-bit vector. Two molecules with similar
substructures share set bits, so the fingerprint behaves like a sparse
structural-similarity encoding.

### MACCS structural keys

167 binary structural keys, each answering a yes/no question about a specific
substructure — for example "does the molecule contain a three-membered ring",
"is there an aromatic nitrogen". Produced by `scripts/21_generate_classical_features.py`.

---

## QM descriptors

The seven quantum-chemistry descriptors computed with **GFN2-xTB** on a single
RDKit **ETKDGv3** conformer.

> **Two different seven-column sets exist in the codebase.** They are not
> interchangeable and are not merged here.
>
> **Set A** — `qktox.qm_qrc.QM_FEATURE_COLUMNS` (what the QM-QRC model consumes):
> `total_energy_hartree_per_heavy_atom`, `homo_ev`, `lumo_ev`,
> `homo_lumo_gap_ev`, `molecular_dipole_debye`, `molecular_polarizability_au`,
> `heavy_atom_count`.
>
> **Set B** — what the xTB parser produces
> (`qktox.qm_descriptors.parse_xtb_output`): `total_energy_hartree`,
> `total_energy_hartree_per_heavy_atom`, `homo_ev`, `lumo_ev`,
> `homo_lumo_gap_ev`, `molecular_dipole_debye`, `molecular_polarizability_au`.
>
> Set A includes the structural `heavy_atom_count` and omits the raw total
> energy; Set B is the opposite. The parser additionally enforces a
> consistency check that `|LUMO − HOMO − gap| ≤ 0.02` and that every value is
> finite.

| Descriptor | Units | What it measures |
|---|---|---|
| `total_energy_hartree` | Hartree | Total GFN2-xTB electronic energy of the optimised conformer |
| `total_energy_hartree_per_heavy_atom` | Hartree / heavy atom | The same energy normalised by heavy-atom count, which removes most of the size dependence |
| `homo_ev` | eV | Highest occupied molecular orbital energy |
| `lumo_ev` | eV | Lowest unoccupied molecular orbital energy |
| `homo_lumo_gap_ev` | eV | The HOMO–LUMO gap — a frontier-orbital reactivity proxy |
| `molecular_dipole_debye` | Debye | Molecular dipole moment — overall charge separation |
| `molecular_polarizability_au` | a.u. | Molecular polarizability — how easily the electron cloud distorts |
| `heavy_atom_count` | count | Non-hydrogen atom count (structural, not an xTB output) |

---

## Prediction tables

### Standard prediction file — `results/<dataset>/<split>/<model>.csv`

Exactly three columns:

| Column | Meaning |
|---|---|
| `mol_id` | The molecule identifier, `<dataset>_<row_index:06d>`. |
| `y_true` | The true binary label. |
| `p_pred` | The predicted probability of class 1 (the blocker class). |

Final prediction files contain **test molecules only**. The `.json` sidecar next
to each prediction file holds the chosen parameters, the number of tuning
trials and the package versions.

### Benchmark summary tables

| Table | Grain | Key columns |
|---|---|---|
| `candidate_fold_metrics.csv` | One row per (model, representation, candidate, split, fold). | `auroc`, `f1`, `precision`, `recall`, `macro_f1`, `mcc`, `auprc`, `brier_score`, `log_loss` |
| `candidate_summary.csv` | One row per (model, representation, candidate, split) with mean ± std over folds. | as above, plus `selected_by_cv` |
| `CLASSICAL_BENCHMARK_SUMMARY.csv` | One row per (model, representation, candidate, split) for the **selected** candidate. | `mean_auroc`, `mean_f1`, `fold_count` |
| `oof_threshold_analysis.csv` | Threshold sweep over training-side out-of-fold predictions. | threshold, F1 at that threshold |

The `selected_by_cv` column is the flag that marks which candidate was chosen
by the inner cross-validation for that (model, representation, split). Where it
is `False` for every row, the model family was **not** locked by CV and its
numbers are a best-by-AUROC exploration rather than a selection.

---

## Frozen split files — `data/splits/herg_karim_scaffold.json`

```json
{
  "scaffold_r0": {
    "train":        [3, 5, 6, 8, 9, ...],
    "val":          [0, 2, 4, 19, 24, ...],
    "test":         [...],
    "test_novelty": [...]
  },
  ...
}
```

Each of `scaffold_r0` … `scaffold_r4` holds `train`, `val`, `test` and
`test_novelty`. The arrays hold **positional indices into the curated CSV**,
not molecule identifiers. `test_novelty` aligns positionally with `test` and
carries the novelty bin of each test molecule.

---

## Curated tables for the secondary datasets

| File | Rows | Notes |
|---|---:|---|
| `data/processed/herg.csv` | 553 | The external hERG cohort. **Not independent** of the benchmark — 74.68 % parent-or-exact overlap. See [dataset_and_curation.md](dataset_and_curation.md#the-external-set-is-not-independent). |
| `data/processed/dili.csv` | 474 | The secondary DILI dataset. |
| `data/processed/herg_curation_log.csv` | — | Curation decisions for `herg.csv`. |
| `data/processed/dili_curation_log.csv` | — | Curation decisions for `dili.csv`. |
| `data/processed/herg_karim_curation_log.csv` | 2,103 | Curation decisions for the primary dataset. One row per raw record that was merged, dropped or retained-with-note. |

---

## Manifests and checksums

| File | Purpose |
|---|---|
| `data/raw/MANIFEST.json` | Source checksums and package versions at download time. |
| `data/processed/features/hERG_Karim/feature_manifest.json` | Feature provenance: input checksums, versions, descriptor names, split counts, curation accounting, identity discrepancies. |
| `results/publication_benchmark_v1/curation/data_sorting_manifest.json` | The row-order contract: the SHA-256 of the curated CSV that the positional split indices refer to. |
| `results/publication_benchmark_v1/manifests/REPRODUCIBILITY_MANIFEST.json` | Software versions, input checksums and output checksums for the publication benchmark. |
| `results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json` | The recorded model-selection decision, written **before** any test label was read. |

---

Related: [dataset_and_curation.md](dataset_and_curation.md) ·
[feature_engineering.md](feature_engineering.md) ·
[evaluation_and_metrics.md](evaluation_and_metrics.md) ·
[benchmark_protocol.md](benchmark_protocol.md)
