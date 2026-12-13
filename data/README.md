# `data/` — inputs and derived data

---

## What this directory contains

| Path | Contents | Committed? |
|---|---|---|
| `data/raw/` | The TDC-downloaded source tables, with `MANIFEST.json` recording the source checksums and package versions. | **No** — the raw dataset is not redistributed. |
| `data/processed/` | The curated tables and the curation logs. | The primary curated table and the split file **yes**; the rest where small. |
| `data/processed/features/` | The cached feature matrices: `ecfp4_2048.npz`, `rdkit_descriptors.csv`, `molecule_metadata.csv`, the Chemprop and MolFormer inputs, the audit and the manifest. | **No** — large and regenerable from the committed scripts. |
| `data/splits/` | `herg_karim_scaffold.json` — the five frozen scaffold splits. | **Yes** — frozen and hashed. |

---

## The important files

| File | Why it matters |
|---|---|
| `data/processed/herg_karim.csv` | **The curated dataset.** 10,824 rows. The row order is frozen; the split indices refer to its row positions. |
| `data/splits/herg_karim_scaffold.json` | **The five frozen splits.** Positional indices into the curated CSV. |
| `data/processed/features/hERG_Karim/feature_manifest.json` | The feature provenance: input checksums, versions, the 14 descriptor names, split counts, curation accounting. |
| `data/processed/herg_karim_curation_log.csv` | 2,103 rows — one per raw record that was merged, dropped or retained-with-note. |
| `data/raw/MANIFEST.json` | The source checksums at download time. |
| `data/processed/herg.csv`, `data/processed/dili.csv` | The secondary cohorts. |

---

## The frozen-data contract

| Artefact | SHA-256 |
|---|---|
| `data/processed/herg_karim.csv` | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |

Both are recorded in
`../results/publication_benchmark_v1/curation/data_sorting_manifest.json`.

> **Never edit, reorder or regenerate** `data/processed/herg_karim.csv` or
> `data/splits/herg_karim_scaffold.json`. They are **research inputs**. The
> split files store positional indices, so they are valid only against the
> curated CSV with that exact hash. The dataset and the splits must always be
> used together.

---

## Required inputs

### For the pipeline

`data/raw/herg_karim.csv`, fetched by:

```bash
.venv/Scripts/python.exe scripts/01_download.py
```

The download verifies the raw checksum against `data/raw/MANIFEST.json` and
skips the fetch if the file already matches.

### For the audits

The curated table, the curation log, the split file and the feature manifest.
The audit script is read-only:

```bash
.venv/Scripts/python.exe scripts/04_audit.py
```

It verifies raw and processed availability and schemas, binary labels,
curation accounting and duplicate-parent uniqueness, chemical/scaffold
consistency, manifest checksums, frozen split index and novelty alignment,
train/validation/test leakage, and cluster assignment coverage. It exits
non-zero if a check fails.

---

## Expected outputs

This directory holds the **inputs**. The scripts write their outputs to
`results/` and `experiments/`, never back into `data/`.

---

## How to resume

| Step | Resume behaviour |
|---|---|
| `01_download.py` | Idempotent — verifies the checksum and skips if the file matches. |
| `02_curate.py` | Deterministic from the raw table; re-runnable. |
| `03_make_splits.py` | Deterministic; re-runnable. |
| `07_generate_features.py` | Cached and checksummed; re-running verifies the cache identity rather than recomputing. |

> The `01` → `02` → `03` sequence **overwrites** the canonical processed
> files and the frozen split JSON. Do not run it in a checkout where those
> files matter without first making a disposable copy and reviewing the
> script writes. The curation and split steps are deterministic, so a
> deliberate rebuild reproduces the frozen artefacts exactly — but the split
> file's tag is `splits-v1` and any future split design must use new files
> and a new tag.

---

## The identity chain

```
row_index → orig_id → smiles → inchikey → parent_key → scaffold → label → feature row
```

This chain is one-to-one and is enforced at run time. The benchmark runners
abort if any cached feature array, descriptor table or QM table is not
aligned to the curated row order.

---

Related: [`../docs/dataset_and_curation.md`](../docs/dataset_and_curation.md) ·
[`../docs/data_dictionary.md`](../docs/data_dictionary.md) ·
[`../docs/feature_engineering.md`](../docs/feature_engineering.md) ·
[`../docs/reproducibility.md`](../docs/reproducibility.md)
