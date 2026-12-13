# hERG-LTN Phase 2: UnihERG_DB reconstruction and audit

Date: 2026-12-02

## Verdict: PARTIAL

The authors' processed UnihERG_DB table and feature artifacts were acquired
from the official data card and audited. A row-preserving working table was
reconstructed from `final-herg.csv`. The reported total and overall class
counts match exactly, and all 20,409 Morgan fingerprints were regenerated
from the supplied SMILES with exact feature-by-feature agreement.

This is **processed-table / feature-level reproduction**, not an exact
reconstruction from the six original assay databases. The data card does not
provide raw per-source assay records, IC50 values or units, or a reliable
per-molecule source label. Consequently, source-by-source provenance,
unit conversion, the 10 µM cutoff, and MolVS standardization cannot be
independently reproduced from the supplied inputs.

## Inputs and provenance

The 22 files listed in
[`data_card_inventory.json`](../experiments/herg_ltn_replication/data/manifests/data_card_inventory.json)
were downloaded from the public Google Drive data card associated with
[`hERG-LTN`](https://github.com/hossain013/hERG-LTN), audited commit
`9c5197a82d32dcea9f1cb9bd79afb8f9b8f94bba`.

The source and feature files are in the local, git-ignored experiment
workspace:

- `experiments/herg_ltn_replication/data/raw/`
- `experiments/herg_ltn_replication/data/processed/`
- `experiments/herg_ltn_replication/data/external/`

The inputs total 608,797,123 bytes (580.59 MiB). Each downloaded data-card
file's Drive ID, byte size, and SHA-256 are in
[`artifact_checksums.csv`](../experiments/herg_ltn_replication/data/manifests/artifact_checksums.csv).
The inventory preserves the public file IDs and download provenance.

The official repository contains notebooks and pretrained weights, but not
the six raw source datasets or their underlying IC50 observations. The data
card has only the authors' already-processed final table and derived
features. `final-herg.csv` fields are `id`, `std_smiles`, and `classes`;
there is no `Source` or IC50 field. `id` is absent for 21 rows, is
`CHEMBL240` for 11,780 rows, and is not a unique molecule ID. Structures
and class values therefore cannot be traced to raw measurements for all
six sources.

The working repository also contains a separate 13,445-row raw TDC
hERG-Karim table at `data/raw/herg_karim.csv` (`Drug_ID`, `Drug`, `Y`).
It has 6,718 positive and 6,727 negative labels, not the paper's published
5,097-row hERG-Karim subset. It contains no IC50 measurements or units and
was not used as a replacement for UnihERG_DB. The project's 10,824-row
curated hERG-Karim dataset was not used for this source cross-check.

## Counts and curation

| Audit item | Observed |
|---|---:|
| Processed rows | 20,409 |
| `blocks` (label 1) | 9,826 |
| `non-blocks` (label 0) | 10,583 |
| Missing/blank SMILES | 0 |
| Invalid SMILES under RDKit | 0 |
| Exact duplicate rows | 0 |
| Repeated standardized SMILES | 0 |
| Rows in repeated full InChIKey groups | 1,654 |
| Repeated full InChIKey groups | 816 |
| Excess rows beyond one per InChIKey | 838 |
| Full InChIKey groups with conflicting class labels | 7 |
| Missing `id` values | 21 |

The 20,409 rows and 9,826/10,583 class totals match the paper. Records have
unique canonical isomeric SMILES, but 816 full InChIKey groups recur across
different SMILES strings. These are retained in the reconstruction; they
were not silently deduplicated. InChIKey normalization can equate different
representations, so the count is reported as an identity warning rather
than a claim that every row is a duplicate assay record.

The `CHEMBL240` identifier group has 11,780 rows (5,460 blockers and 6,320
non-blockers), matching the paper's ChEMBL totals. The remaining 8,629
records have aggregate counts of 4,366 blockers and 4,263 non-blockers,
which equal the sum of the five other published sources. However, the
processed table does not identify which of those rows belong to hERG-Karim,
BindingDB, PubChem, hERG Blockers, or GTP. The individual five-source counts
cannot be independently verified from this file. `CHEMBL240` is an observed
identifier group, not a row-level source/compound identifier.

### Separate local TDC identity cross-check

The raw local TDC table was compared with UnihERG_DB by exact full InChIKey
only, as a provenance check rather than a source assignment. Of its 13,445
rows, 13,444 have an exact structural match in UnihERG_DB. These correspond
to 13,749 UnihERG_DB rows and 14,120 many-to-many row pairs because repeated
InChIKeys occur in both tables. Eighteen pairs across 16 keys have
disagreeing binary labels. One local raw row has no matching InChIKey.

This extensive overlap does not identify which UnihERG_DB rows came from
hERG-Karim: the local table is larger than the paper's reported cohort, and
the same structures can occur in multiple contributing databases. No rows
were reassigned, filtered, or relabeled from this comparison.

The paper reports:

| Source | Published blockers | Published non-blockers | Published total | Independently checked here |
|---|---:|---:|---:|---|
| ChEMBL | 5,460 | 6,320 | 11,780 | Grouped by observed `id == CHEMBL240`; counts match |
| hERG-Karim | 2,628 | 2,469 | 5,097 | No per-row source field |
| BindingDB | 952 | 955 | 1,907 | No per-row source field |
| PubChem | 719 | 749 | 1,468 | No per-row source field |
| hERG Blockers | 65 | 88 | 153 | No per-row source field |
| GTP | 2 | 2 | 4 | No per-row source field |
| **Total** | **9,826** | **10,583** | **20,409** | **Total and class counts match** |

No raw IC50 values or units are present, so the unit conversion and
`IC50 < 10 µM` decision cannot be recomputed for the final table. The
provided `std_smiles` column is already standardized; the original SMILES
and executable MolVS curation step are absent. The notebooks do not provide
the complete six-source curation implementation.

## Supplied assignments and implementation discrepancy

`final-herg-split.csv` has the same 20,409 rows in the same order as
`final-herg.csv`; its numeric labels map exactly to the source class names.
It contains:

| Assignment value | Rows | Blockers | Non-blockers |
|---|---:|---:|---:|
| 0 | 16,327 | 7,861 | 8,466 |
| 1 | 4,082 | 1,965 | 2,117 |

The fraction is approximately 80/20, not the paper's stated 90% training /
10% validation. Ten `cv_fold` values are present, with 2,040 or 2,041 rows
per fold. The artifact does not document the meaning of 0 versus 1, the
random seed, the assignment procedure, or how the folds are intended to
interact with the holdout.

The official LTN notebooks load the full feature table and derive labels
from the full class column. In the Morgan notebook, `ds_train` is created
from all rows; the 1,000-row `ds_test` sample is drawn from that same table.
The LTN notebooks do not establish the paper's 90/10 validation protocol.
No explicit seed-42 split operation was found. The supplied assignment
file is therefore audited as values 0/1; it is not assumed to be the
paper's validation split.

Identity checks found 263 distinct full InChIKeys represented in both
assignment values 0 and 1 (278 matched row pairs). A total of 726 full
InChIKeys also occur in more than one `cv_fold`. This is a potential
row-level leakage issue if those assignments are treated as independent
partitions; the semantic mapping and original use of these columns are
undocumented.

## Feature audit

| Artifact | Rows | Dimensions | Alignment / integrity |
|---|---:|---:|---|
| Morgan CSV | 20,409 | 2,048 | `Name` is row index 0..20408; all values exactly regenerate from SMILES using RDKit radius 2 |
| CDK CSV | 20,409 | 1,024 | `Name` row indices and binary values verified; exact PaDEL regeneration not performed |
| MegaMolBART NPY | 20,409 | 512 | Float32 and finite; array has no IDs or alignment manifest |
| Gemini Parquet | 20,409 | 768 | Metadata row alignment exact; no null/non-finite vectors |
| LLaMA Parquet | 20,409 | 2,048 | Metadata row alignment exact; no null/non-finite vectors |
| DeepSeek Parquet | 20,409 | 1,536 | Metadata row alignment exact; no null/non-finite vectors |

The three embedding Parquets include source table labels, structures, split
values, and folds, all of which align with the supplied split table in row
order. CDK values were not regenerated because the PaDEL-Py implementation
and matching environment were not available; only dimensions, bit values,
row positions, and labels were checked.

## Reconstruction and output files

`reconstruct_unigherg_dataset.py` writes
`data/processed/unigherg_db_reconstructed.csv` with stable row-position
`mol_id` values, the original `id` preserved as `source_id`, original
standardized SMILES and class, and binary labels. It does not re-standardize
SMILES, infer source attribution, deduplicate, or reconstruct IC50.

Machine-readable audit outputs:

- `results/herg_ltn_replication/dataset_audit/source_counts.csv`
- `results/herg_ltn_replication/dataset_audit/dataset_quality.csv`
- `results/herg_ltn_replication/dataset_audit/supplied_split.csv`
- `results/herg_ltn_replication/dataset_audit/feature_alignment.csv`
- `results/herg_ltn_replication/dataset_audit/unigherg_dataset_audit.json`
- `results/herg_ltn_replication/dataset_audit/reconstruction_summary.json`
- `results/herg_ltn_replication/dataset_audit/local_tdc_herg_karim_crosscheck.json`
- `results/herg_ltn_replication/dataset_audit/local_tdc_herg_karim_identity_overlaps.csv`
- `results/herg_ltn_replication/benchmark_audit/molecule_identity_summary.json`
- `experiments/herg_ltn_replication/data/manifests/artifact_checksums.csv`

Commands:

```powershell
.\.venv\Scripts\python.exe scripts\herg_ltn\reconstruct_unigherg_dataset.py
.\.venv\Scripts\python.exe scripts\herg_ltn\audit_unigherg_data.py
.\.venv\Scripts\python.exe scripts\herg_ltn\verify_molecule_identity.py
```

No LTN training, model selection, or benchmark prediction was performed.
The existing hERG-Karim processed data, frozen scaffold splits, PennyLane
work, and historical checkpoints were not changed.
