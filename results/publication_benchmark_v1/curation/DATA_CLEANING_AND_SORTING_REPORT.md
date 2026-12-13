# Data Cleaning and Sorting Report - hERG-Karim

Generated: 2026-12-13T06:44:11.002045+00:00

## 1. Data cleaning flow

Each stage reports its input rows, output rows, removals, retained rows and class balance. The stages reconcile arithmetically: the number of rows removed at each stage, subtracted from the raw count, equals the final curated count.

| Stage | Input | Output | Removed | Retained | Pos | Neg |
|---|---:|---:|---:|---:|---:|---:|
| 1_raw_records | 13445 | 13445 | 0 | 13445 | 6718 | 6727 |
| 2_valid_structures | 13445 | 13445 | 0 | 13445 | 6718 | 6727 |
| 3_standardised_structures | 13445 | 13445 | 0 | 13445 | 6718 | 6727 |
| 4_duplicate_audit | 13445 | 13445 | 0 | 13445 | 6718 | 6727 |
| 5_parent_identity_collapse | 13445 | 10824 | 2621 | 10824 | 5342 | 5482 |
| 6_label_verification | 10824 | 10824 | 0 | 10824 | 5342 | 5482 |
| 7_scaffold_assignment | 10824 | 10824 | 0 | 10824 | 5342 | 5482 |
| 8_final_curated_dataset | 10824 | 10824 | 0 | 10824 | 5342 | 5482 |

**Reconciliation:** 13445 raw rows - 2621 total removals = 10824; final curated dataset holds 10824 rows. Counts reconcile.

### Exclusion reasons by stage

- **1_raw_records**: Raw TDC hERG_Karim table as distributed.
- **2_valid_structures**: SMILES parse failure, empty molecule, or standardisation failure.
- **3_standardised_structures**: Normalisation, largest-fragment salt stripping, uncharging, sanitisation, canonical SMILES and InChIKey generation. No rows removed at this stage; the original row identity is preserved and only its representation changes.
- **4_duplicate_audit**: 2103 parent-identity groups contain more than one raw record (repeated assay records and stereoisomer variants). The audit reports them; collapse happens in stage 5.
- **5_parent_identity_collapse**: Repeated parent identities merged to one representative record (2538 excess rows removed; representative selection is the first occurrence in raw row order). Parent identities carrying conflicting labels are excluded here and accounted separately in the next stage; no row is counted as removed twice.
- **6_label_verification**: Label verification stage. 83 parent identities (202 raw records) carried both labels and were excluded in stage 5 rather than arbitrarily resolved, because no measurement metadata is available to adjudicate which measurement is correct. The surviving labels are carried through unchanged from the raw table; no label was modified, flipped or re-derived at this stage.
- **7_scaffold_assignment**: Bemis-Murcko scaffold assigned to every retained molecule (5784 distinct scaffolds). 17 molecules have no scaffold and are flagged acyclic for singleton split grouping.
- **8_final_curated_dataset**: Final curated dataset consumed by every downstream experiment.

## 2. Structural validation

- Raw rows inspected: 13445.
- Rows with a parseable, non-empty, sanitisable structure: 13445.
- Rows rejected: 0.
  - No raw record failed parsing, sanitisation or InChIKey generation.

## 3. Standardisation

- Records whose canonical SMILES differs from the supplied SMILES (salt/charge/stereo normalisation applied): 842 of 13445.
- The original supplied SMILES is retained in the audit table (`structure_validation.csv`) alongside the standardised representation, so no original structure is lost.

## 4. Duplicate detection at multiple levels

| Level | Distinct groups | Repeated groups | Rows in repeated groups | Excess rows |
|---|---:|---:|---:|---:|
| exact_input_smiles | 13445 | 0 | 0 | 0 |
| canonical_smiles | 13152 | 285 | 578 | 293 |
| full_inchikey | 12966 | 462 | 941 | 479 |
| parent_inchikey | 10907 | 2103 | 4641 | 2538 |
| scaffold | 5922 | 2236 | 9759 | 7523 |

Scaffold recurrence is expected and is **not** treated as duplication; the scaffold is the split grouping unit. Repeated full InChIKeys correspond to repeated assay records or to different SMILES strings that resolve to the same standardised parent.

## 5. Conflicting labels

| Audit level | Conflicting groups | Rows in conflicting groups |
|---|---:|---:|
| full_inchikey | 17 | 35 |
| parent_inchikey | 83 | 202 |
| exact_input_smiles | 0 | 0 |

Conflicting records are **removed, not relabelled**. No measurement metadata is available to adjudicate which of two conflicting activity labels is correct, so any arbitration would be an undocumented invention. The affected identities are listed in `DUPLICATE_AND_CONFLICT_AUDIT.csv`.

## 6. Class distribution

| Scope | Rows | Positive | Negative | Positive fraction |
|---|---:|---:|---:|---:|
| raw | 13445 | 6718 | 6727 | 0.4997 |
| curated | 10824 | 5342 | 5482 | 0.4935 |
| flow:1_raw_records | 13445 | 6718 | 6727 | 0.4997 |
| flow:2_valid_structures | 13445 | 6718 | 6727 | 0.4997 |
| flow:3_standardised_structures | 13445 | 6718 | 6727 | 0.4997 |
| flow:4_duplicate_audit | 13445 | 6718 | 6727 | 0.4997 |
| flow:5_parent_identity_collapse | 10824 | 5342 | 5482 | 0.4935 |
| flow:6_label_verification | 10824 | 5342 | 5482 | 0.4935 |
| flow:7_scaffold_assignment | 10824 | 5342 | 5482 | 0.4935 |
| flow:8_final_curated_dataset | 10824 | 5342 | 5482 | 0.4935 |

## 7. Sorting and row order

Rows are ordered by **ascending `parent_key`** (the first block of the InChIKey). This ordering is produced by the `pandas.groupby(sort=True)` operation inside `qktox.curate.curate`. It is deterministic, reproducible from the raw table, and independent of the class label.

The class label is **never** used as a sort key. The audit confirms this: the label sequence alternates across the whole table rather than forming two contiguous blocks.

The identifier chain `row_index -> orig_id -> smiles -> inchikey -> parent_key -> scaffold -> label -> feature row` is one-to-one and is enforced at run time: the benchmark runner aborts if any cached feature array, descriptor table or QM table is not aligned to this row order.

Because the frozen split files store **positional indices**, they are valid only against the curated CSV whose SHA-256 is recorded in `data_sorting_manifest.json`. The splits and the dataset must always be used together.

## 8. Preservation policy

- The original 13,445-row curated pipeline output was **not overwritten**.
- No alternative cleaning policy was applied, because no scientifically justified alternative was identified: the raw cohort has no invalid structures and no unit or measurement metadata that would justify a different standardisation.
- A versioned alternative dataset was therefore not created. The curation audit is a documentation and verification pass over the existing frozen artefacts.
