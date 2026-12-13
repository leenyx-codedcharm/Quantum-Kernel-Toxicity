# Benchmark protocol

This document describes how the benchmark is run and, more importantly, what
is *not* allowed to influence a result. The pre-registered protocol itself
lives in [`paper/protocol.md`](../paper/protocol.md) and is the authoritative
record; this file is the readable summary.

---

## The governing principle

> **The test partition is held out from every modelling choice.**

Everything else follows from that. Hyperparameters are chosen by
scaffold-grouped cross-validation **inside the training partition**.
Calibration and the decision threshold are chosen on the validation
partition. The test partition is read exactly once, after the selection has
been written down and locked.

---

## The five frozen scaffold splits

The dataset is partitioned into five repeats, `scaffold_r0` … `scaffold_r4`,
each with `train`, `val`, `test` and `test_novelty` partitions. The split
files are frozen at `data/splits/herg_karim_scaffold.json` and store
**positional indices into the curated CSV**.

| Split | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `scaffold_r0` | 7,790 | 869 | 2,165 | 10,824 |
| `scaffold_r1` | 7,791 | 867 | 2,166 | 10,824 |
| `scaffold_r2` | 7,792 | 867 | 2,165 | 10,824 |
| `scaffold_r3` | 7,790 | 869 | 2,165 | 10,824 |
| `scaffold_r4` | 7,756 | 863 | 2,205 | 10,824 |

Each repeat is a **different random assignment of the same 5,784 Bemis–
Murcko scaffold groups** to the partitions. Because the repeats share the same
molecules and the same scaffolds, they are *not* independent replications of
the experiment. They measure how stable a method is under a different
scaffold-to-partition assignment, not how it generalises to a different
dataset. Every interval computed across the five repeats is therefore
**descriptive** and does not establish statistical superiority.

Novelty bins are fixed at `[0.0, 0.4, 0.6, 1.0]`: familiar `[0.0, 0.4]`,
intermediate `(0.4, 0.6]`, novel `(0.6, 1.0]`.

---

## The four evaluation contexts

These are four different measurements and are not interchangeable. See
[classical_methods.md](classical_methods.md#why-different-benchmark-procedures-are-not-directly-comparable)
for the consequences of confusing them.

| Context | Population | Used for | Never used for |
|---|---|---|---|
| **Grouped inner CV** | The training partition of one split, re-split into 5 scaffold-grouped folds. | Model selection, hyperparameter tuning, threshold locking, reporting a grouped-CV score. | Anything involving validation or test. |
| **Frozen validation** | The `val` partition of a scaffold repeat. | Calibration and threshold selection for an already-locked model. | Feature selection or hyperparameter search. |
| **Frozen test** | The `test` partition of a scaffold repeat. | Final evaluation only, exactly once, after the lock is recorded. | Any selection decision whatsoever. |
| **External validation** | A separate cohort (`data/processed/herg.csv`, 553 molecules). | Assessing transfer. | Treating as an independent test — it overlaps the benchmark heavily. |

### Grouped cross-validation

Five-fold `StratifiedGroupKFold` on the training partition, grouping by
scaffold so that **no scaffold spans a fold**. A training molecule with a
missing scaffold (the 17 acyclic molecules) receives a **molecule-specific**
group ID; missing scaffolds are not collapsed into one artificial group,
because that would make them a pseudo-scaffold spanning folds.

---

## The candidate budget

Every model family receives **exactly 12 candidate configurations per
(representation, split)**. Candidate values and their deterministic Cartesian
ordering are defined in `configs/classical_benchmark.yaml`.

Ties in mean training-CV AUROC are broken by the **earliest configured
candidate**.

This equal-budget rule exists so that a model family is not advantaged by
having been searched harder. It is the reason the comparison is meaningful
across families with very different hyperparameter sensitivities.

---

## Model selection and the lock

The selection rule, quoted from
`results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json`:

> "The (model, representation, candidate) with the highest mean
> inner-cross-validation AUROC across all five frozen partitions. Ties are
> broken by the lower candidate index. Only candidates with a complete
> five-fold inner cross-validation on every partition are eligible."

The lock records the status, the selected model, the representation, the
candidate index, the mean inner-CV AUROC, the standard deviation across
partitions, the number of eligible candidates, the registered primary metric
(AUROC) and the fixed decision threshold (0.50).

**The lock is written before any test label is read.** That is the point of
it.

---

## Calibration and threshold selection

Two thresholds are used in this project, and they are deliberately distinct.

### The fixed threshold — 0.50

The primary comparison uses a **fixed** decision threshold of 0.50. It is
not tuned. This is registered in the lock file.

### The training-side OOF threshold — exploratory

A separate **training-side out-of-fold threshold analysis** sweeps the
threshold over the out-of-fold predictions of the training partition and
reports the F1 at each threshold. The maximising threshold is reported as an
exploratory secondary analysis and **does not alter the locked 0.50**.

Using training-side OOF predictions rather than the validation partition for
this analysis means the analysis never touches the frozen validation or test
labels.

### Calibration

Where a model has no native probability, a **Platt sigmoid** is fitted:

- For models with native probabilities, the sigmoid is fitted to clipped
  validation logits.
- For SVMs, the sigmoid is fitted to validation decision margins.

The Platt calibrator uses fixed `C=1.0`. The class-prior control remains
uncalibrated with threshold 0.5. **No calibration or threshold procedure may
use test labels.**

> **A leakage bug that was found and fixed.** `CalibratedClassifierCV` was
> originally used to calibrate the SVM. Because it performs an internal
> stratified split *within* a fold, that split was **not scaffold-grouped**,
> and it leaked **543 scaffold groups** across the train/calibration boundary
> within a fold. The fix replaced it with an explicit `GroupShuffleSplit`
> whose grouping matches the outer splitter.
> See [feature_engineering.md](feature_engineering.md#a-leakage-bug-that-was-found-and-fixed).

---

## Training-only preprocessing

Every learned transformation — scaling, imputation, PCA, ANOVA selection,
correlation filtering and calibration — is fitted **inside the training
pipeline**, never before the split. This is enforced at three levels:

1. **Pipeline construction.** Learned steps are wrapped in scikit-learn
   `Pipeline` objects so `fit` is called on training rows only and `transform`
   on everything else.
2. **Fold-level fitting.** In cross-validation the pipeline is re-fitted
   separately in each fold, so the fold's own validation rows never
   contribute to the fold's transform.
3. **Assertion and abort.** The benchmark runners verify the alignment of the
   cached feature arrays against the curated row order and abort if the check
   fails.

---

## Label access policy

The label-access policy is recorded explicitly in the experiment manifests. For
example, the perturbation manifest states:

> "Only row positions belonging to the frozen split train partition are
> parsed. Frozen validation/test labels are not requested."

Some scripts physically only ever *parse* the row positions belonging to the
train partition, so the validation and test labels are not merely unused —
they are never loaded.

---

## Reporting rules

- Report the **mean**, **sample standard deviation**, and a **descriptive 95 %
  Student-t interval** across the five repeated scaffold splits for each test
  metric.
- Because the repeats share molecules and are not independent samples, these
  intervals are descriptive and do **not** establish statistical superiority.
- Report the **number of examples and positive rate** for each evaluation
  group.
- For the secondary `herg` and `dili` datasets, pool the five repeats and
  report intervals.
- Report AUROC, AUPRC, positive-class F1, macro-F1, balanced accuracy, MCC,
  Brier score and log loss, together with runtimes.
- **A result without a quantum gain is valid.** The protocol explicitly
  states: *"do not claim quantum advantage."*

---

## What is registered as primary, and what is not

| Registered primary endpoint | Metric |
|---|---|
| Primary comparison | AUROC, best quantum model vs best classical model in the matched-input track |
| Model selection | Mean inner-CV AUROC across the five partitions |
| Decision threshold | Fixed 0.50 for the primary comparison |

Several later additions are explicitly **not** pre-registered primary
endpoints and are labelled as such in `paper/protocol.md`:

- The post-evaluation reporting addendum (2026-11-05) — supplementary
  thresholded metrics computed from already-saved predictions. No model was
  retrained and no test result was used for selection.
- The grouped-CV F1 reporting addendum (2026-12-07) — candidate-level F1
  summaries computed from saved out-of-fold predictions at a fixed 0.5
  threshold, explicitly **descriptive** and not used to select models.
- The QM-QRC structural pilot (2026-11-19) — marked **exploratory, not
  pre-registered**, because its sampled test labels had already been observed
  when the methods record was written.
- The GFN2-xTB feasibility pilot (2026-11-19) — training-only, no labels
  loaded, no validation or test evaluation.

---

## Per-split versus pooled reporting

Two tables of classical results exist, and they answer different questions.
This distinction is stated in full in
[classical_methods.md](classical_methods.md#the-two-figures-are-different-measurements):

- **Per-split table** — the best candidate for each family on **one named
  split**. This is the *ceiling* for that family and flatters it.
- **Pooled table** — the mean over all five partitions, available only for the
  families that completed every candidate at every fold on all five
  partitions. This is the honest headline.

A family that appears only in the per-split table has not been demonstrated to
work consistently across scaffold assignments.

---

## The label rule is not registered as a property of the data

The 10 µM IC50 threshold is commonly cited for this benchmark family, but it
**cannot be verified from the artefacts in this repository** — the raw TDC
table contains only `Drug_ID, Drug, Y`. The provenance audit records the rule
as an **open provenance question**, not a confirmed property. See
[dataset_and_curation.md](dataset_and_curation.md#the-ic50-rule-and-what-can-be-verified).

The labels themselves were verified to be carried **unchanged** from the raw
table into the curated table for every retained record.

---

Related: [dataset_and_curation.md](dataset_and_curation.md) ·
[classical_methods.md](classical_methods.md) ·
[evaluation_and_metrics.md](evaluation_and_metrics.md) ·
[quantum_methods.md](quantum_methods.md) ·
[../paper/protocol.md](../paper/protocol.md)
