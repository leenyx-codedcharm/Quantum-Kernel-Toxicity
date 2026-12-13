# Limitations

This document states what this project has **not** established. It is the
counterpart to the results documents, and it should be read alongside them
rather than after them.

---

## 1. The label rule cannot be verified from the artefacts

The rule commonly cited for this benchmark family is:

> IC50 below 10 µM → hERG blocker (label 1).
> IC50 at or above 10 µM → non-blocker (label 0).

**This rule cannot be verified from the artefacts in this repository.** The raw
table distributed by TDC for `herg_karim` contains exactly three columns:

```
Drug_ID,Drug,Y
```

There is **no IC50 column, no activity value, no unit column and no assay
metadata**. The upstream data card ships pre-computed binary labels without
the underlying measurements.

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
question**, not a confirmed property of the dataset.

**Consequence.** The label semantics are taken on trust from the upstream
data card. If the upstream threshold was not 10 µM, or if it was applied
differently, then a *threshold-shift* error is present in the labels and no
model in this repository can detect it.

---

## 2. The five scaffold splits are not five independent replicates

`scaffold_r0` … `scaffold_r4` are five different random assignments of the
**same 5,784 scaffold groups over the same 10,824 molecules**. They are not
five independent samples of the experiment.

They measure how stable a method is under a different scaffold-to-partition
assignment. They do **not** measure generalisation to a different dataset, and
the Student-t intervals computed across them are **descriptive only**.

**Consequence.** A 0.02 AUROC difference between two models across the five
splits is a statement about scaffold assignment sensitivity, not a
statistically established difference.

---

## 3. The external hERG cohort is not independent

The external cohort (`data/processed/herg.csv`, 553 molecules) overlaps the
benchmark heavily:

| Overlap level | Molecules | Share |
|---|---:|---:|
| Exact structure match | 293 | 52.98 % |
| Parent match or better | 413 | 74.68 % |
| Any identity match (incl. scaffold) | 483 | 87.34 % |
| No match | 70 | 12.66 % |

There are also **82 label conflicts** among the 483 overlapping molecules — a
**16.98 %** conflict rate.

**Consequence.** External results must always be reported **stratified by
overlap level**. An unstratified external number mostly measures memorisation
of molecules the model has already seen.

---

## 4. The quantum fidelity kernel is at chance level

| Kernel | Mean AUROC | Mean F1 |
|---|---:|---:|
| `classical_rbf` | 0.7143 | 0.6246 |
| `classical_tanimoto` | 0.7142 | 0.6243 |
| `quantum_fidelity` | **0.4906** | **0.2551** |

This is reported as measured. The quantum-kernel benchmark covers a small
molecule sample (≈512 per fold) and three splits, so this is a **bounded**
result rather than a settled negative — but it is not evidence in favour of
the quantum kernel either.

Two earlier defects were found and fixed in this track (a complex-dtype
truncation and a rank-one centring that could break positive
semi-definiteness — see [quantum_methods.md](quantum_methods.md#the-complex-dtype-bug-and-the-fix)).
The result above is the **post-fix** measurement.

---

## 5. The best VQC result is a screening result

The headline VQC numbers — positive F1 **0.7063**, AUROC **0.6905** (best
0.6999) — come from:

- **one** 512-train / 869-validation cohort,
- with **two** seeds per configuration.

Two seeds detect gross seed instability but do **not** bound a confidence
interval on the seed-to-seed spread.

The result has **not** been confirmed across the five scaffold splits. The five
splits are different scaffold-to-partition assignments of the same 10,824
molecules, so confirmation across them is a genuine robustness check and is
**still outstanding**.

Every reported VQC metric is a **validation** metric on a development set. The
frozen test partition was never read for the quantum arm.

**Consequence.** The VQC result is a promising screening observation, not a
confirmed performance claim.

---

## 6. QML is not shown to be superior — and is behind on the matched control

On the identical eight-dimensional representation the VQC receives:

| Model | Representation | F1 | AUROC |
|---|---|---:|---:|
| **Best VQC** (`A3_sigmoid_8d_lr0.1_r1`) | `anova_8d` | 0.7063 | 0.6905 |
| `logistic_regression` | `anova_8d` | 0.6805 | **0.7228** |
| `lightgbm` | `ecfp4_2048` | 0.6837 | 0.7429 |
| `random_forest` | `ecfp4_2048` | 0.6766 | 0.7459 |

The best classical model on the *same* representation reaches AUROC 0.7228
against the VQC's 0.6999 — the VQC is **0.0323 AUROC behind**. The classical
models using the full 2,048-bit fingerprint are further ahead still.

**QML is not claimed to be superior in this project.**

---

## 7. The classical benchmark is incomplete

### Not all candidate configurations were run

The candidate budget is **12 per (model, representation, split)**. Each tier
ran a subset of that grid, and several groups are incomplete:

| Tier | Families | Coverage | Status |
|---|---|---|---|
| `tier1_trees` | Random Forest, Extra Trees, LightGBM | 925 candidate-fold evaluations; 20 of 20 groups complete at five folds | **Completed** |
| `tier2_fast` | Logistic Regression, Gradient Boosting, MLP | 768 evaluations; **18 of 20** groups complete | **Partial** — Gradient Boosting is missing candidates 8 and 10 (the 600-tree variants) |
| `tier3_kernels` | Tanimoto-SVM | 325 evaluations; 10 of 10 groups complete | **Partial** — **RBF-SVM was deprioritised and never ran** |
| `tier4_ablation` | class_prior, LightGBM, Random Forest | 245 evaluations; **`scaffold_r0` only** | **Partial** — no Extra Trees, MLP, Gradient Boosting or SVM |

### Not all seven representations were evaluated

The planned grid is eight model families × seven representations × five
partitions. The representation ablation was only run on `scaffold_r0` and only
for three families. `ecfp4_maccs_167` and `qm_7` have no complete evaluation.

### The Tier 4 ablation is not a complete feature ablation

Tier 4 covered `scaffold_r0` with `class_prior`, `lightgbm` and `random_forest`
over `ecfp4_2048`, `rdkit_2d_14`, `qm_7` and `ecfp4_rdkit14_qm7`. It is **not**
a complete ablation over all five partitions, all model families or all seven
representations, and it must not be labelled as one.

### Gradient Boosting was never CV-locked

Its candidate 4 carries `selected_by_cv = False` on **every** split. Its
figures are a best-by-AUROC exploration, not a CV-locked selection.

### No test-partition evaluation has been reported

The selection lock exists and is written, but the frozen test partitions have
not been evaluated and reported in this repository. **Every classical number
in this project is a training-partition measurement.**

---

## 8. The quantum arm was not fully swept

The measured per-configuration runtime put the following outside the compute
budget, and they were **not** swept:

- **SPSA** as an optimiser (Adam was used in every configuration of the
  fast-improvement experiment).
- The **three-layer** architecture.
- The **`anova_4d`** representation (defined but never swept).
- The **raw 2,048-bit fingerprint** as the VQC input.

The **three-layer**, **`anova_4d`**, **SPSA** and **raw-fingerprint** axes are
therefore untested, not tested-and-rejected.

---

## 9. Re-uploading and perturbation-aware training did not help — in a narrow setting

| Axis | Result |
|---|---|
| Data re-uploading | 1 encoding block → 2 blocks reduced positive F1 from 0.6942 to 0.6783 and AUROC from 0.6783 to 0.6629. |
| Perturbation-aware training | Every perturbed regime scored below the unperturbed baseline (see [perturbation_methods.md](perturbation_methods.md#axis-d--perturbation-aware-training)). |

Both were measured on the same 512-train / 869-validation cohort with two
seeds. They were not pursued further, but neither was tested across the five
splits or across a wider hyperparameter range.

---

## 10. The QM descriptors rest on a single conformer

The seven GFN2-xTB descriptors are computed on **one** ETKDGv3 conformer per
molecule, optimised with `--opt normal`. There is no conformer ensemble, no
conformers are sampled from a Boltzmann distribution, and no geometry
sensitivity analysis was performed.

The descriptor cache identity includes the descriptor schema version, the
RDKit version, the xTB version, the executable and GFN2-parameter SHA-256,
the method, the geometry method, the seed and the optimisation level — so a
cache hit requires the same toolchain, but the *chemistry* remains
single-conformer.

**Consequence.** Conformational sampling error is an unquantified component of
the `qm_7` representation's error budget.

The QM-only representation reaches only **0.6557–0.6620 AUROC** on its own,
so the QM descriptors **complement** the fingerprint rather than replace it.

### Two different seven-column sets exist

`qktox.qm_qrc.QM_FEATURE_COLUMNS` (what the QM-QRC model consumes) includes
`heavy_atom_count` and omits the raw total energy; the xTB parser
`qktox.qm_descriptors.parse_xtb_output` produces the opposite. They are **not
interchangeable and are not merged**. See
[data_dictionary.md](data_dictionary.md#qm-descriptors).

---

## 11. The perturbation baseline sits near chance

The perturbation benchmark runs on `scaffold_r0` with a per-fold baseline
AUROC ranging from **0.479 to 0.721** — several folds are at chance. The
absolute AUROC values in the noise table (~0.52) reflect that baseline, not
the noise.

Only the **relative** degradation is informative, and it is small: at the
shallow circuit depths used here (4 qubits, 2 layers) there are few entangling
gates for device noise to accumulate across.

---

## 12. The VQC model is not purely the product of the variational optimisation

The classical head is **refit in closed form** on the training cohort after the
variational optimisation, using a regularised logistic regression
(`LogisticRegression(C=1.0, max_iter=2000)`, `class_weight="balanced"` for
the weighted-BCE objective).

This was the fix for the seed-dependent decision boundary, and it works — the
predicted-positive rate went from a 26 %–75 % swing to 0.7227 ± 0.0407. But it
means the final model is the **circuit providing the features** plus the
**logistic regression providing the decision rule**.

**Consequence.** Comparing the VQC against a plain logistic regression on the
same representation is the fairest comparison available, and on that
comparison the VQC is behind. See [quantum_methods.md](quantum_methods.md#the-matched-classical-control).

---

## 13. The repository is a development state, not a release state

- The `results/` tree is **3.9 GB** and contains large regenerable caches,
  checkpoints and per-molecule prediction dumps. The committed subset carries
  the summaries, manifests and lock files; the bulk stays local.
- The `docs/` set is a snapshot of the current state of the research. It will
  need updating as the remaining tracks complete.
- The secondary `herg` and `dili` benchmarks are **not complete**.
- The hERG-LTN replication track is a **separate workstream**; its results are
  never mixed into the hERG-Karim results.

---

## 14. What would change the conclusions

| If this were run | The conclusion would change because |
|---|---|
| The VQC across all five splits and ≥5 seeds | The current VQC number is a single-cohort screening result. |
| The frozen test partitions | Every classical and quantum number here is a training-partition or validation measurement. |
| A complete representation × family × split grid | The representation ablation currently covers `scaffold_r0` only. |
| The remaining VQC architecture axes | SPSA, three layers, `anova_4d` and the raw fingerprint are untested, not rejected. |
| A conformer ensemble for the QM descriptors | Single-conformer geometry error is currently unquantified. |

---

Related: [research_overview.md](research_overview.md) ·
[classical_methods.md](classical_methods.md) ·
[quantum_methods.md](quantum_methods.md) ·
[benchmark_protocol.md](benchmark_protocol.md) ·
[dataset_and_curation.md](dataset_and_curation.md)
