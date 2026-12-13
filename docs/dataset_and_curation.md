# Dataset and curation

The benchmark dataset is **hERG-Karim**, obtained through the Therapeutics Data
Commons (TDC) `herg_karim` adapter. It is the primary dataset of this project.

> **hERG-Karim is not UnihERG_DB.** The hERG-LTN paper's `UnihERG_DB` is a
> different, larger reconstruction built from a separate data card. This project
> benchmarks on hERG-Karim; the UnihERG_DB work is a separate replication track
> documented in [../docs/HERG_LTN_DATA_RECONSTRUCTION.md](HERG_LTN_DATA_RECONSTRUCTION.md)
> and is never mixed into the hERG-Karim results.

## Headline counts

| Stage | Rows | Positive (blocker) | Negative (non-blocker) | Positive fraction |
|---|---:|---:|---:|---:|
| Raw TDC records | 13,445 | 6,718 | 6,727 | 0.4997 |
| Curated dataset | 10,824 | 5,342 | 5,482 | 0.4935 |

The curated dataset holds **10,824 molecules**, of which **5,342 are hERG
blockers** and **5,482 are non-blockers**. It contains **5,784 distinct Bemis–
Murcko scaffolds**; 17 of the molecules are acyclic and carry no scaffold at all
(the `scaffold` field is empty for them and the `acyclic` flag is set).

Source of truth for these numbers:
`results/publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md`.

---

## The IC50 rule, and what can be verified

The rule commonly cited for this benchmark family is:

> IC50 below 10 µM → hERG blocker (label 1).
> IC50 at or above 10 µM → non-blocker (label 0).

**This rule cannot be verified from the artefacts available in this repository.**

The raw table distributed by TDC for `herg_karim` contains exactly three columns:

```
Drug_ID,Drug,Y
```

There is **no IC50 column, no activity value, no unit column and no assay
metadata**. The upstream data card ships pre-computed binary labels without the
underlying measurements.

What *was* verified:

1. The binary labels are carried **unchanged** from the raw table into the
   curated table for every retained record. No label was modified, flipped or
   re-derived at any point in the pipeline.
2. The raw label distribution is balanced (6,718 blockers against 6,727
   non-blockers), which is the signature of a pre-thresholded, already-balanced
   publication cohort rather than a raw concentration table.
3. Conflicting-label records are **detected and removed** rather than
   arbitrarily resolved.

The provenance audit therefore records the 10 µM rule as an **open provenance
question**, not as a confirmed property of the dataset.

Source: `results/publication_benchmark_v1/curation/DATASET_PROVENANCE_REPORT.md`
§4, and `scripts/28_audit_dataset_curation.py`.

---

## The cleaning flow

Eight stages, applied in order. The counts reconcile arithmetically:
13,445 raw − 2,621 removals = 10,824 curated.

| Stage | Input | Output | Removed | Retained | Pos | Neg |
|---|---:|---:|---:|---:|---:|---:|
| 1_raw_records | 13,445 | 13,445 | 0 | 13,445 | 6,718 | 6,727 |
| 2_valid_structures | 13,445 | 13,445 | 0 | 13,445 | 6,718 | 6,727 |
| 3_standardised_structures | 13,445 | 13,445 | 0 | 13,445 | 6,718 | 6,727 |
| 4_duplicate_audit | 13,445 | 13,445 | 0 | 13,445 | 6,718 | 6,727 |
| 5_parent_identity_collapse | 13,445 | 10,824 | 2,621 | 10,824 | 5,342 | 5,482 |
| 6_label_verification | 10,824 | 10,824 | 0 | 10,824 | 5,342 | 5,482 |
| 7_scaffold_assignment | 10,824 | 10,824 | 0 | 10,824 | 5,342 | 5,482 |
| 8_final_curated_dataset | 10,824 | 10,824 | 0 | 10,824 | 5,342 | 5,482 |

Stage by stage:

**1 — Raw records.** The TDC `hERG_Karim` table as distributed.

**2 — Structure validation.** Every raw record is parsed with RDKit and
sanitised. **13,445 of 13,445 parse; 0 rows are rejected.** No raw record
failed parsing, sanitisation or InChIKey generation.

**3 — Standardisation.** The structure is normalised, but the row identity is
preserved — only the representation changes. 842 of 13,445 records have a
canonical SMILES different from the supplied SMILES because of salt, charge or
stereochemistry normalisation. The original supplied SMILES is retained in
`results/publication_benchmark_v1/curation/structure_validation.csv`, so no
original structure is lost.

**4 — Duplicate audit.** 2,103 parent-identity groups contain more than one raw
record (repeated assay records and stereoisomer variants). This stage reports
them; the collapse happens in stage 5.

**5 — Parent identity collapse.** Repeated parent identities are merged to one
representative record. The representative is the **first occurrence in raw row
order**, so the choice is deterministic. 2,538 excess rows are removed here.

**6 — Label verification.** 83 parent identities covering 202 raw records
carried **both** labels. They were excluded in stage 5 and are accounted for
separately here, so no row is counted as removed twice. No measurement metadata
is available to adjudicate which of two conflicting labels is correct, so
arbitrating them would be an undocumented invention. The surviving labels are
carried through unchanged.

**7 — Scaffold assignment.** A Bemis–Murcko scaffold is assigned to every
retained molecule (5,784 distinct scaffolds). 17 molecules have no scaffold and
are flagged `acyclic` for singleton split grouping; their `scaffold` field is
empty.

**8 — Final curated dataset.** The table consumed by every downstream
experiment: `data/processed/herg_karim.csv`.

---

## Standardisation procedure

Applied by `qktox.curate.standardise` in this order:

1. `normalize` — RDKit `rdMolStandardize.Normalizer`.
2. `largest_fragment` — `rdMolStandardize.LargestFragmentChooser` (salt stripping).
3. `uncharge` — `rdMolStandardize.Uncharger` (charge normalisation).
4. `sanitize` — `Chem.SanitizeMol`.
5. `canonical_smiles` — `Chem.MolToSmiles`.
6. `inchikey` — `Chem.inchi.MolToInchiKey`.
7. `parent_key` — the first block of the InChIKey.
8. `scaffold` — `MurckoScaffold.MurckoScaffoldSmiles`.

No additional standardisation rule was introduced by the audit. The audit
replays the existing procedure and reports every record it would reject.

---

## Duplicate detection at multiple levels

| Level | Distinct groups | Repeated groups | Rows in repeated groups | Excess rows |
|---|---:|---:|---:|---:|
| `exact_input_smiles` | 13,445 | 0 | 0 | 0 |
| `canonical_smiles` | 13,152 | 285 | 578 | 293 |
| `full_inchikey` | 12,966 | 462 | 941 | 479 |
| `parent_inchikey` | 10,907 | 2,103 | 4,641 | 2,538 |
| `scaffold` | 5,922 | 2,236 | 9,759 | 7,523 |

Scaffold recurrence is **expected and is not treated as duplication** — the
scaffold is the split grouping unit, not a duplication signal. Repeated full
InChIKeys correspond either to repeated assay records or to different SMILES
strings that resolve to the same standardised parent.

### Conflicting labels

| Audit level | Conflicting groups | Rows in conflicting groups |
|---|---:|---:|
| `full_inchikey` | 17 | 35 |
| `parent_inchikey` | 83 | 202 |
| `exact_input_smiles` | 0 | 0 |

Conflicting records are **removed, not relabelled**.

---

## Stable row ordering

Rows are ordered by **ascending `parent_key`** (the first block of the
InChIKey). This ordering is produced by the `pandas.groupby(sort=True)`
operation inside `qktox.curate.curate`. It is deterministic, reproducible from
the raw table, and **independent of the class label**.

The audit confirms that the label sequence alternates across the whole table
rather than forming two contiguous blocks — the label is never used as a sort
key.

The identifier chain

```
row_index → orig_id → smiles → inchikey → parent_key → scaffold → label → feature row
```

is one-to-one and is enforced at run time: the benchmark runner aborts if any
cached feature array, descriptor table or QM table is not aligned to this row
order.

> **Consequence.** The frozen split files store **positional indices**, so they
> are valid only against the curated CSV whose SHA-256 is recorded in
> `results/publication_benchmark_v1/curation/data_sorting_manifest.json`. The
> splits and the dataset must always be used together.

---

## The five frozen scaffold splits

Split as `scaffold_r0` through `scaffold_r4`, each with `train`, `val`, `test`
and `test_novelty` partitions.

| Split | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `scaffold_r0` | 7,790 | 869 | 2,165 | 10,824 |
| `scaffold_r1` | 7,791 | 867 | 2,166 | 10,824 |
| `scaffold_r2` | 7,792 | 867 | 2,165 | 10,824 |
| `scaffold_r3` | 7,790 | 869 | 2,165 | 10,824 |
| `scaffold_r4` | 7,756 | 863 | 2,205 | 10,824 |

Each repeat is a different random assignment of the scaffold groups, so the
five repeats are **not five independent replications of the same experiment** —
they share the same 10,824 molecules and the same 5,784 scaffolds. They
measure how stable a method is under a different scaffold-to-partition
assignment, not how it generalises to a different dataset. See
`results/publication_benchmark_v1/split_audit/` and
`results/publication_benchmark_v1/statistics/PARTITION_STABILITY.csv`.

Novelty bins are fixed at `[0.0, 0.4, 0.6, 1.0]`: familiar `[0.0, 0.4]`,
intermediate `(0.4, 0.6]`, novel `(0.6, 1.0]`.

---

## Four different things that are easy to confuse

| Concept | What it is | What it may be used for | What it may not be used for |
|---|---|---|---|
| **Internal grouped cross-validation** | 5-fold `StratifiedGroupKFold` *inside the frozen training partition*, grouping by scaffold so no scaffold spans a fold. | Model selection, hyperparameter tuning, threshold locking, reporting a grouped-CV score. | Anything involving the validation or test partitions. |
| **Frozen validation** | The fixed `val` partition of a scaffold repeat. | Calibration and decision-threshold selection for an already-locked model. | Feature selection or hyperparameter search. |
| **Frozen test** | The fixed `test` partition of a scaffold repeat. | **Final evaluation only, exactly once, after the selection lock is recorded.** | Any selection decision whatsoever. |
| **Independent external validation** | A separate cohort (`data/processed/herg.csv`, 553 molecules) evaluated with a model trained on the benchmark. | Assessing transfer. | Treating as an independent test — see the overlap warning below. |

### The external set is not independent

The external hERG cohort overlaps the benchmark heavily:

| Overlap level | Molecules | Share of the 553 external molecules |
|---|---:|---:|
| Exact structure match | 293 | 52.98 % |
| Parent match or better | 413 | 74.68 % |
| Any identity match (incl. scaffold) | 483 | 87.34 % |
| No match | 70 | 12.66 % |

There are also **82 label conflicts** among the 483 overlapping molecules — a
16.98 % conflict rate. External results must therefore always be reported
stratified by overlap level. Source:
`results/publication_benchmark_v1/external_validation/EXTERNAL_OVERLAP_SUMMARY.json`.

---

## The two known audit findings

`scripts/04_audit.py` is read-only and exits non-zero if a check fails. It
currently reports **two** pre-existing findings, both in the **secondary**
cohorts:

```
AUDIT FAILED: 2 issue(s)
- herg: molecule/scaffold consistency failed (row 361: smiles differs from standardized molecule; 1 row(s))
- herg_karim: molecule/scaffold consistency failed (row 355: smiles differs from standardized molecule; 3 row(s))
```

The affected molecules are **organometallic and coordination compounds** — an
antimony complex (`O=C(O)[C@H](O)[C@@H](O)[C@H]1[O][SbH][O][C@@H]1CO`) and a
gold complex (`CC[P](CC)(CC)=[Au][S]...`). RDKit's standardisation chain is
**not idempotent** for these: the metal coordination bond changes the
canonical form between the initial standardisation and the audit's
re-standardisation, so the SMILES differ by representation rather than by
identity.

These findings are **pre-existing and unrelated to any recent change** — the
curated tables and the audit script are unmodified in the working tree, and
the same failure is reproducible from the committed state. They affect
**4 rows across two secondary cohorts** and do not touch the primary
benchmark path: the `herg_karim` scaffold counts, the split partition, the
label distribution and the feature alignment all check out.

The finding is recorded here rather than fixed because fixing it would mean
changing the standardisation behaviour of a frozen dataset, which the
preservation policy below forbids. It is also the kind of edge case worth
knowing about before anyone extends the curation to organometallic chemistry.

---

## Preservation policy

- The original 13,445-row curated pipeline output was **not overwritten**.
- No alternative cleaning policy was applied: the raw cohort has no invalid
  structures and no unit or measurement metadata that would justify a different
  standardisation.
- No versioned alternative dataset was created. The curation audit is a
  documentation and verification pass over the existing frozen artefacts.
- `data/processed/herg_karim.csv` and `data/splits/herg_karim_scaffold.json` are
  **research inputs**. Never edit, reorder or regenerate them.

---

Related: [research_overview.md](research_overview.md) ·
[data_dictionary.md](data_dictionary.md) ·
[feature_engineering.md](feature_engineering.md) ·
[benchmark_protocol.md](benchmark_protocol.md) ·
[../results/publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md](../results/publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md)
