# External validation report

**Status: overlap audit complete; external scoring deferred until the
model-selection protocol is locked.**

This report is deliberately not yet a performance report. The pre-registered
protocol requires that the external dataset is audited *before* it is scored,
and that the audit establishes whether the external set is independent at
all. The audit has been run and its verdict is that **the external set is not
independent**. The consequences for the external evaluation are described
below and must be honoured when the scoring is performed.

---

## 1. The external dataset

| Property | Value |
|---|---|
| Raw source | `data/raw/herg.csv` and its `herg_train` / `herg_valid` / `herg_test` parts |
| Curated file | `data/processed/herg.csv` |
| Raw records | 655 |
| Curated records | 553 |
| Positive / negative | 371 / 182 |
| Curation log | `data/processed/herg_curation_log.csv` |

The curation applied the same policy as the hERG-Karim curation: parent-level
de-duplication (`merge, duplicate_parent`) and removal of label-conflicting
records (`drop, label_conflict`).

## 2. Benchmark dataset for comparison

| Property | Value |
|---|---|
| Curated file | `data/processed/herg_karim.csv` |
| Molecules | 10,824 |
| Positive / negative | 5,342 / 5,482 |

## 3. Overlap audit

Produced by `scripts/41_audit_external_overlap.py`.

| Overlap level | Molecules | Share of external set | Meaning |
|---|---|---|---|
| `exact` | 293 | 53.0 % | Full InChIKey match — same chemical entity |
| `parent` | 120 | 21.7 % | Connectivity-layer InChIKey match — same parent structure |
| `scaffold` | 70 | 12.7 % | Shared Bemis-Murcko scaffold — similar, **not** duplicate |
| `none` | 70 | 12.7 % | No identity or scaffold overlap — genuinely independent |

**Identity overlap (exact + parent): 413 molecules, 74.7 % of the external
set. Any identity overlap of any kind: 87.3 %.**

Scaffold overlap is reported separately from identity overlap because a
shared scaffold is a *similarity*, not a duplicate. Collapsing the two would
overstate the contamination; separating them understates neither.

## 4. Membership in the frozen partitions

Every external molecule whose parent structure occurs in the benchmark was
located in the frozen partitions.

| Split | Matched by parent | In train | In validation | In test |
|---|---|---|---|---|
| `scaffold_r0` | 413 | 281 | 57 | 75 |
| `scaffold_r1` | 413 | 300 | 45 | 68 |
| `scaffold_r2` | 413 | 290 | 30 | 93 |
| `scaffold_r3` | 413 | 288 | 38 | 87 |
| `scaffold_r4` | 413 | 319 | 27 | 67 |

This is the decisive finding. Between **67 and 93** external molecules sit in
each partition's frozen **test** set. Those molecules have already been used
to evaluate the benchmark models, so a score on them is not an external
result at all — it is a re-scoring of the test set under a different name.

## 5. Label agreement on overlapping molecules

Among the 483 overlapping molecules, **82 disagree** with their benchmark
counterpart — a conflict rate of **17.0 %** (83.0 % agreement).

The conflicts are strongly but not perfectly directional: **79** are external
**positive** against benchmark **negative**, and **3** are external
**negative** against benchmark **positive**.

| External ID | External label | Benchmark ID | Benchmark label | Level |
|---|---|---|---|---|
| `ISOBUTYLMETHYLXANTHINE` | 1 | `12679` | 0 | exact |
| `PILSICAINIDE` | 1 | `9544` | 0 | exact |
| `WOMBAT17` | 1 | `3207` | 0 | exact |
| `TRIMETHAPHAN` | 1 | `12640` | 0 | parent |
| `JMC20066569-46` | 1 | `7203` | 0 | scaffold |

This is consistent with the external set using a **more permissive activity
threshold** than the benchmark's rule. A molecule that is negative under the
benchmark's threshold and positive under a looser one is not a curation
error; it is a difference in the definition of the endpoint. The three
conflicts in the opposite direction show the relationship is not a pure
threshold shift, so the two label sets are **not interchangeable**, and an
external score computed with the external labels is measuring a slightly
different task.

## 6. Verdict

> **NOT INDEPENDENT** — the external set overlaps the benchmark's training
> data substantially and cannot be reported as an independent external
> validation on its own.

The independent subset contains **70 molecules** (23 positive, 47 negative).
That is a usable but small evaluation set, and its class balance is
noticeably different from the benchmark's (41 % positive against 49 %).

## 7. How the external evaluation must be reported

When the locked model is scored on the external set, the following strata
must be reported separately and must not be pooled:

1. **Primary — the fully independent subset** (70 molecules, no exact,
   parent or scaffold overlap). This is the only figure that supports a
   generalisation claim, and its small size must be stated wherever it
   appears.
2. **Secondary — the identical-parent subset**, reported to show what the
   score looks like when identity overlap is removed but scaffold similarity
   is retained.
3. **Consistency check only — the full 553-molecule set.** This may be shown
   but must be labelled as not independent.

The threshold analysis must also be reported per stratum: because 17 % of the
overlapping molecules carry a different label under the external threshold
rule, a score on the overlapping portion of the set partly reflects the label
definition rather than the model's generalisation.

## 8. Files

| File | Contents |
|---|---|
| `EXTERNAL_OVERLAP_AUDIT.csv` | Per-molecule overlap level, matched benchmark ID and label agreement |
| `EXTERNAL_OVERLAP_SUMMARY.json` | Counts, percentages, conflict rate, verdict, interpretation |
| `EXTERNAL_PARTITION_MEMBERSHIP.csv` | Per-split train/validation/test membership of the matched external molecules |

## 9. What is deliberately absent

No model has been scored on the external set, and no external performance
number appears in this report. The protocol requires that the model-selection
protocol is locked first and that the single final test evaluation is
performed before any external scoring occurs. The audit above was produced
without fitting anything and without reading any frozen test label.
