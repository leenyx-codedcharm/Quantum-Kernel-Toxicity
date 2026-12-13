# Results summary

The headline numbers, with a pointer to the full index.

> **Read [`limitations.md`](limitations.md) alongside this file.** Every
> number here has a scope note that materially qualifies it.

---

## The headline table

| Model | Representation | F1 | AUROC | Scope | Source |
|---|---|---:|---:|---|---|
| **Random Forest** | `ecfp4_rdkit_2d_14` | 0.7560 | 0.8511 | **Pooled over all 5 partitions** | `results/publication_benchmark_v1/classical/tiers/tier1_trees/` |
| **LightGBM** | `ecfp4_rdkit_2d_14` | 0.7550 | 0.8449 | **Pooled over all 5 partitions** | same |
| **Extra Trees** | `ecfp4_rdkit_2d_14` | 0.7487 | 0.8409 | **Pooled over all 5 partitions** | same |
| **Best VQC** (`A3_sigmoid_8d_lr0.1_r1`) | `anova_8d` | 0.7063 | 0.6905 | **One 512/869 cohort, 2 seeds** | `experiments/qere_herg/qml_fast_improvement_v1/` |
| `logistic_regression` | `anova_8d` | 0.6805 | **0.7228** | Matched 512/869 control | same |
| `lightgbm` | `ecfp4_2048` | 0.6837 | 0.7429 | Matched 512/869 control | same |
| `random_forest` | `ecfp4_2048` | 0.6766 | 0.7459 | Matched 512/869 control | same |
| `quantum_fidelity` kernel | ECFP4 + descriptors | 0.2551 | 0.4906 | 3 splits, 5 folds — **at chance** | `results/publication_benchmark_v1/quantum_kernel/` |
| `classical_rbf` kernel | ECFP4 + descriptors | 0.6246 | 0.7143 | 3 splits, 5 folds | same |
| `class_prior` control | none | 0.0000 | 0.5000 | The floor | same |

**The classical and quantum rows are not the same measurement.** The pooled
classical row averages five scaffold splits of a 7,790-molecule training
partition; the VQC row is one 512-molecule cohort. Comparing them directly
would be an error. The **matched** comparison is the 512/869 block, and in
that block the VQC is **0.0323 AUROC behind** logistic regression on the
identical eight-dimensional representation.

---

## The five classical figures — with the split named

Each row is the best candidate for that family on **one** frozen split. This
is the *ceiling* for the family, not its typical performance.

| Model | Split | F1 | AUROC |
|---|---|---:|---:|
| `random_forest` | `scaffold_r1` | 0.7590 | 0.8565 |
| `tanimoto_svm` | `scaffold_r0` | 0.7544 | 0.8364 |
| `lightgbm` | `scaffold_r2` | 0.7539 | 0.8466 |
| `extra_trees` | `scaffold_r1` | 0.7504 | 0.8481 |
| `mlp` | `scaffold_r3` | 0.7319 | 0.8054 |
| `logistic_regression` | `scaffold_r3` | 0.7232 | 0.7960 |
| `gradient_boosting` | `scaffold_r1` | 0.7204 | 0.8190 |

> Gradient Boosting carries `selected_by_cv = False` on **every** split. Its
> figures are a best-by-AUROC exploration, not a CV-locked selection.

---

## The quantum results in one table

| Quantity | Previous corrected VQC | Best new VQC | Change |
|---|---:|---:|---:|
| Positive F1 | 0.4421 | **0.7063** | **+0.2642** |
| AUROC | 0.5827 | **0.6905** (best 0.6999) | **+0.1078** (+0.1172) |
| Positive F1 at a fixed 0.5 threshold | 0.4421 | 0.6775 | +0.2354 |

The improvement came from three corrections, each removing a defect rather
than adding capacity:

| # | Defect | Correction |
|---|---|---|
| 1 | One random projection per qubit destroyed molecular identity; the loss floored at ln(2). | Widen the projection to **four projections per qubit**. |
| 2 | The circuit features were computed **outside** the differentiated closure, so the variational parameters received no usable gradient. | Compute the features **inside** the differentiated objective. |
| 3 | The decision boundary moved with the random seed; the fixed 0.5 threshold sat above a compressed probability scale. | **Refit the classical head** in closed form and **lock the threshold** on training-side grouped OOF predictions. |

---

## What did not work

| Track | Result |
|---|---|
| **Data re-uploading** | 1 → 2 encoding blocks reduced positive F1 from 0.6942 to 0.6783 and AUROC from 0.6783 to 0.6629. |
| **Perturbation-aware training** | All four regimes (`none` 0.6862 F1, `parameter` 0.6741, `input` 0.6435, `aware` 0.6348) — every perturbed regime was below the baseline. |
| **Quantum fidelity kernel** | AUROC 0.4906 against the classical kernels' 0.71. **At chance.** |
| **Quantum–classical ensemble** | The ensemble AUROC was **below** its best single member. |
| **SPSA, three layers, `anova_4d`, the raw 2,048-bit fingerprint** | **Not swept** — outside the compute budget. Untested, not rejected. |

---

## The feature ablation

| Model | Representation | AUROC | F1 |
|---|---|---:|---:|
| `random_forest` | `ecfp4_rdkit14_qm7` | **0.8503** | **0.7657** |
| `random_forest` | `ecfp4_2048` | 0.8351 | 0.7507 |
| `random_forest` | `rdkit_2d_14` | 0.7892 | 0.6966 |
| `random_forest` | `qm_7` | 0.6620 | 0.6180 |

The seven QM descriptors **complement** the fingerprint rather than replace it.
This ablation covers `scaffold_r0` and three model families only — it is
**not** a complete ablation.

---

## The full index

Every experiment, with its date, configuration, population sizes, split, seed,
metrics, completion status and source path, is in
[`../results/benchmark_summaries/RESULTS_INDEX.md`](../results/benchmark_summaries/RESULTS_INDEX.md).

The original experiment outputs and historical reports are kept in place under
[`../results/`](../results/). They are never overwritten.

---

Related: [`research_overview.md`](research_overview.md) ·
[`classical_methods.md`](classical_methods.md) ·
[`quantum_methods.md`](quantum_methods.md) ·
[`limitations.md`](limitations.md) ·
[`../results/README.md`](../results/README.md)
