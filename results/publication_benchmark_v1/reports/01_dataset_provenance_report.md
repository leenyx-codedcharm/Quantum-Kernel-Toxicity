# Dataset Provenance Report - hERG-Karim

Generated: 2026-12-13T06:44:11.002045+00:00

## 1. Source

- Dataset: **hERG-Karim** (`herg_karim`).
- Role: main benchmark dataset.
- Acquisition route: Therapeutics Data Commons (TDC) 'herg_karim' adapter.
- TDC dataset name: `hERG_Karim`, distributed as `tab`.
- TDC version: The download manifest records 'unknown' for the TDC version, so the exact upstream release cannot be stated. The file content hash below is the authoritative provenance anchor.

### Scripts and modules (with content hashes)

| Artefact | Path | SHA-256 |
|---|---|---|
| downloader script | `scripts/01_download.py` | `b2abd3ae7e083b5a8309bfab152be90dc9e3b0cb419a81ac300a1b0a525fee0e` |
| curator script | `scripts/02_curate.py` | `1f36cb60f29b50f21a9bb3016407c095154047b4d3e7dc45ad3e223a8988d3d5` |
| split script | `scripts/03_make_splits.py` | `8126cf626450584b34df5163c6fdcf128dab6236c67b07ca3f1899663b515ff2` |
| curation module | `src/qktox/curate.py` | `d9fa4f3b3d715e194c3c20ea3359b070f871369b69445f21121879e4e3c8c0b1` |
| split module | `src/qktox/splits.py` | `83f53a5f3a33a6b44773b38f2eebd881fa4c1a4fa09b7c4016e7706996dc1e55` |

## 2. Source files

| Role | Path | Rows | SHA-256 |
|---|---|---:|---|
| raw_primary | `data/raw/herg_karim.csv` | 13445 | `554f5f6db861de0c887c72e267fa5124e732536d1268808eb5095fd7ffc106d8` |
| raw_tdc_tab_copy | `data/raw/herg_karim.tab` | 13445 | `b47cbff0d65bbb5c6ade5ecd4c5bab20158c6cbf631a68f355efbe7e5fafc099` |
| curated_dataset | `data/processed/herg_karim.csv` | 10824 | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| curation_log | `data/processed/herg_karim_curation_log.csv` | 2103 | `806b567977d0de95bb076ac3e40947e3395dbec2de60c46eb2e936100477dedb` |
| frozen_splits | `data/splits/herg_karim_scaffold.json` | - | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |

## 3. Identifiers

- Raw identifier column: `Drug_ID`.
  Integer row index 0..13444 assigned by the TDC loader. It is a positional record identifier, not a registry accession, and it is not stable across dataset versions.
  Unique in the raw table: True.
- orig_id carries the original Drug_ID of the retained raw record for each curated molecule, so every curated row can be traced back to exactly one raw row.
  Unique in the curated table: True.

## 4. Label source and the IC50 rule

The raw table distributed by TDC for `herg_karim` contains the columns `Drug_ID`, `Drug` and `Y` only. It contains **no IC50 column, no activity value and no unit column**.

| Check | Result |
|---|---|
| IC50 column present | False |
| Unit column present | False |
| Activity units present | False |
| Raw class 0 count | 6727 |
| Raw class 1 count | 6718 |

### Consequence for the IC50 < 10 uM rule

The commonly cited rule for this benchmark family is *IC50 below 10 uM is a hERG blocker (label 1), IC50 at or above 10 uM is a non-blocker (label 0)*.
**This rule cannot be verified from the artefacts available in this repository**, because the upstream data card ships pre-computed binary labels without the underlying IC50 measurements, units or assay metadata.

What *was* verified:

1. The binary labels are carried unchanged from the raw table into the curated table for every retained record.
2. The raw label distribution is balanced (6718 blockers vs 6727 non-blockers), which is the signature of a pre-thresholded, already-balanced publication cohort rather than a raw concentration table.
3. Conflicting-label records are detected and removed rather than arbitrarily resolved (see `DUPLICATE_AND_CONFLICT_AUDIT.csv`).

**This report does not assert that the upstream labels were produced with a 10 uM IC50 cutoff.** That provenance is unverifiable here and is stated as an open provenance question rather than a confirmed property of the dataset.

## 5. Standardisation procedure

The standardisation applied by `src/qktox/curate.py::standardise` is, in order:

1. **normalize** - rdMolStandardize.Normalizer.
2. **largest_fragment** - rdMolStandardize.LargestFragmentChooser (salt stripping).
3. **uncharge** - rdMolStandardize.Uncharger (charge normalisation).
4. **sanitize** - Chem.SanitizeMol.
5. **canonical_smiles** - Chem.MolToSmiles.
6. **inchikey** - Chem.inchi.MolToInchiKey.
7. **parent_key** - InChIKey first block.
8. **scaffold** - MurckoScaffold.MurckoScaffoldSmiles.

No additional standardisation rule was introduced by this audit. The audit replays the existing procedure and reports every record it would reject.

## 6. Software versions

| Package | Version |
|---|---|
| python | 3.11.9 |
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.9.1 |
| rdkit | 2026.9.1 |
