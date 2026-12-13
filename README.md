# Quantum Machine Learning for hERG Toxicity Prediction

A CSE 491 research project comparing **classical machine learning** with
**PennyLane quantum machine learning** for predicting hERG channel blockade
from molecular structure.

> **This project does not claim quantum advantage.** The classical models are
> stronger. What the project does establish is a large, well-diagnosed
> improvement in the quantum model after three specific defects were found and
> fixed — and a set of honest negative results.
>
> A result without a quantum gain is valid. See
> [`docs/limitations.md`](docs/limitations.md) for what has *not* been
> established.

---

## Table of contents

1. [Research overview](#research-overview)
2. [The research problem](#the-research-problem)
3. [Why hERG toxicity prediction matters](#why-herg-toxicity-prediction-matters)
4. [Research objectives](#research-objectives)
5. [Dataset overview](#dataset-overview)
6. [Data-cleaning and sorting procedure](#data-cleaning-and-sorting-procedure)
7. [Molecular feature representations](#molecular-feature-representations)
8. [Classical ML models](#classical-ml-models)
9. [PennyLane QML methodology](#pennylane-qml-methodology)
10. [VQC architecture](#vqc-architecture)
11. [Quantum fidelity-kernel research](#quantum-fidelity-kernel-research)
12. [Perturbation experiments](#perturbation-experiments)
13. [Benchmark results](#benchmark-results)
14. [Classical versus quantum comparison](#classical-versus-quantum-comparison)
15. [Current limitations](#current-limitations)
16. [Installation instructions](#installation-instructions)
17. [Environment requirements](#environment-requirements)
18. [How to run the experiments](#how-to-run-the-experiments)
19. [How to run the tests](#how-to-run-the-tests)
20. [Output locations](#output-locations)
21. [Citation and reproducibility information](#citation-and-reproducibility-information)
22. [Repository map](#repository-map)

---

## Research overview

This project uses cleaned hERG molecular data to predict possible channel
blockers from chemical structure. It compares classical machine learning with
PennyLane quantum models to investigate whether quantum learning can improve
toxicity prediction.

The primary dataset is **hERG-Karim**, obtained through the Therapeutics Data
Commons (TDC) `herg_karim` adapter: 13,445 raw records curated down to
**10,824 molecules** (5,342 hERG blockers, 5,482 non-blockers) spanning
**5,784 distinct Bemis–Murcko scaffolds**.

The research contribution, stated honestly:

| Track | Outcome |
|---|---|
| **Classical prediction** | Strong. Random Forest reaches **0.7560 F1 / 0.8511 AUROC** pooled over all five scaffold splits. |
| **VQC improvement** | Large, after three architecture corrections. Positive F1 rose from **0.4421 to 0.7063**; AUROC from **0.5827 to 0.6905**. |
| **QML superiority** | **Not demonstrated.** On the identical matched cohort, the VQC is **0.0323 AUROC behind** logistic regression. |
| **Quantum kernel** | **At chance** (AUROC 0.4906 against the classical kernels' 0.71). |
| **Quantum–classical ensemble** | **Did not improve** on the classical member. |

See [`docs/research_overview.md`](docs/research_overview.md) for the full
statement.

---

## The research problem

hERG blockade is a well-known cause of drug withdrawal. A molecule that
blocks the hERG potassium channel can cause **QT prolongation and Torsades de
Pointes**, a potentially fatal arrhythmia. A drug that is later found to be a
hERG blocker has usually already passed years of testing — the failure is
found late, and expensively.

So the practical question is: **can we predict hERG blockade from molecular
structure, before a compound reaches the clinic?**

The specific challenge that makes this interesting for machine learning is
that a model must generalise to **structurally unfamiliar molecules**. A
chemist designing a new scaffold wants to know whether the new scaffold is
safe *before* the synthesis, and the compounds they care about are, by
definition, the ones the training set does not contain.

That is why every split in this project is **scaffold-disjoint**: no Bemis–
Murcko scaffold appears in both the training and the test partition.

---

## Why hERG toxicity prediction matters

| Point | Detail |
|---|---|
| **Clinical impact** | hERG blockade is the single most common reason a drug candidate is abandoned late in development, and cardiotoxicity is a leading cause of post-marketing withdrawals. |
| **Economic impact** | The cost of a late drug failure is dominated by the sunk cost of the full clinical programme, not the molecule itself. Screening a design out earlier is worth a great deal. |
| **Structural motivation** | hERG blockade is driven by specific structural motifs — a lipophilic aromatic region together with a basic amine that can enter the channel pore. That is exactly the kind of signal a molecular fingerprint encodes well. |
| **Why it is a fair ML test** | The dataset is large (10,824 molecules), balanced (49.35 % positive), and the scaffold-disjoint split makes the evaluation honest rather than flattering. |

---

## Research objectives

1. **Build a clean, auditable dataset** from the raw TDC table, with every
   removal and merge accounted for, and a deterministic row order.
2. **Establish a strong classical baseline** under a scaffold-disjoint,
   training-only-preprocessing protocol with an equal hyperparameter budget
   across model families.
3. **Implement and diagnose the quantum arm** — PennyLane variational
   quantum classifiers, quantum fidelity kernels, and quantum reservoir
   computing — and find out *why* it underperforms rather than only reporting
   that it does.
4. **Measure robustness** to parameter perturbation, input perturbation and
   quantum device noise.
5. **Report the comparison honestly**, including the negative results.

---

## Dataset overview

| Stage | Rows | Positive (blocker) | Negative (non-blocker) | Positive fraction |
|---|---:|---:|---:|---:|
| Raw TDC records | 13,445 | 6,718 | 6,727 | 0.4997 |
| Curated dataset | **10,824** | **5,342** | **5,482** | **0.4935** |

**5,784 distinct Bemis–Murcko scaffolds.** 17 of the molecules are acyclic
and carry no scaffold at all.

### The five frozen scaffold splits

| Split | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `scaffold_r0` | 7,790 | 869 | 2,165 | 10,824 |
| `scaffold_r1` | 7,791 | 867 | 2,166 | 10,824 |
| `scaffold_r2` | 7,792 | 867 | 2,165 | 10,824 |
| `scaffold_r3` | 7,790 | 869 | 2,165 | 10,824 |
| `scaffold_r4` | 7,756 | 863 | 2,205 | 10,824 |

Each repeat is a **different random assignment of the same scaffold groups**.
They are not independent replications — they measure stability under a
different scaffold-to-partition assignment, not generalisation to a new
dataset.

### A provenance caveat

The rule commonly cited for this dataset family is "IC50 below 10 µM = blocker".
**That rule cannot be verified from the artefacts in this repository** — the
raw TDC table contains only `Drug_ID, Drug, Y`, with no activity column and
no units. The provenance audit records it as an **open question**, not a
confirmed property. What *was* verified is that the binary labels are carried
**unchanged** from the raw table into the curated table for every retained
record.

See [`docs/dataset_and_curation.md`](docs/dataset_and_curation.md).

---

## Data-cleaning and sorting procedure

Eight stages, applied in order. The counts reconcile arithmetically:
13,445 raw − 2,621 removals = 10,824 curated.

| Stage | Removed | Retained | Pos | Neg |
|---|---:|---:|---:|---:|
| 1 — raw records | 0 | 13,445 | 6,718 | 6,727 |
| 2 — structure validation | 0 | 13,445 | 6,718 | 6,727 |
| 3 — structure standardisation | 0 | 13,445 | 6,718 | 6,727 |
| 4 — duplicate audit | 0 | 13,445 | 6,718 | 6,727 |
| 5 — parent-identity collapse | 2,621 | **10,824** | 5,342 | 5,482 |
| 6 — label verification | 0 | 10,824 | 5,342 | 5,482 |
| 7 — scaffold assignment | 0 | 10,824 | 5,342 | 5,482 |
| 8 — final curated dataset | 0 | 10,824 | 5,342 | 5,482 |

**Every raw record parsed.** 13,445 of 13,445 structures validated and
sanitised; none were rejected.

**Standardisation** (in order): `normalize` → `largest_fragment` (salt
stripping) → `uncharge` → `sanitize` → `canonical_smiles` → `inchikey` →
`parent_key` (the first InChIKey block) → `scaffold` (Bemis–Murcko).

**Conflicting labels are removed, not relabelled.** 83 parent identities
covering 202 raw records carried both labels; no measurement metadata exists
to adjudicate them, so arbitrating would be an invention.

**Row order is stable and label-independent.** Rows are ordered by ascending
`parent_key`, produced by `pandas.groupby(sort=True)`. The label sequence
alternates across the whole table rather than forming two contiguous blocks —
the label was never used as a sort key.

**The identity chain** is enforced at run time:

```
row_index → orig_id → smiles → inchikey → parent_key → scaffold → label → feature row
```

The benchmark runners abort if any cached feature array, descriptor table or
QM table is not aligned to this row order.

---

## Molecular feature representations

Seven representations, all documented in
[`docs/feature_engineering.md`](docs/feature_engineering.md).

| Key | Representation | Size | What it captures |
|---|---|---:|---|
| `ecfp4_2048` | ECFP4 (Morgan, radius 2, chirality) | 2,048 bits | *Which* small chemical motifs the molecule contains. |
| `rdkit_2d_14` | RDKit 2D descriptors | 14 | The molecule's *bulk* properties — size, greasiness, polarity. |
| `maccs_167` | MACCS structural keys | 167 | A checklist of named chemical fragments. |
| `ecfp4_rdkit_2d_14` | ECFP4 + RDKit 2D | 2,062 | **The primary representation.** Motifs *and* bulk properties. |
| `ecfp4_maccs_167` | ECFP4 + MACCS | 2,215 | Motifs plus a human-readable fragment checklist. |
| `qm_7` | GFN2-xTB QM descriptors | 7 | Electronic structure the 2D descriptors cannot express. |
| `ecfp4_rdkit14_qm7` | ECFP4 + RDKit 2D + QM7 | 2,069 | **The hybrid representation.** |

The QM descriptors are total energy (raw and per heavy atom), HOMO, LUMO, the
HOMO–LUMO gap, the molecular dipole and the molecular polarizability, computed
with GFN2-xTB on a single deterministic ETKDGv3 conformer.

**The hybrid representation wins the ablation.** On `scaffold_r0`, the hybrid
beats the plain fingerprint for every family evaluated (`lightgbm` +0.0217
AUROC, `random_forest` +0.0152), while the seven QM descriptors *on their own*
reach only 0.6557–0.6620 AUROC. They **complement** the fingerprint rather
than replace it.

### Training-only preprocessing

Every learned transformation — scaling, imputation, PCA, ANOVA selection,
correlation filtering and calibration — is fitted **inside the training
pipeline**, never before the split. This is enforced at three levels:
scikit-learn `Pipeline` construction, fold-level refitting, and an assertion
that aborts the run on a misalignment.

---

## Classical ML models

Nine families, all in the tiered benchmark driver
`scripts/30_run_classical_tiered.py`. See
[`docs/classical_methods.md`](docs/classical_methods.md).

| Model | Family | Status |
|---|---|---|
| **Random Forest** | Bagged decision trees | **The strongest baseline and the locked selection.** |
| **Extra Trees** | Extremely randomised trees | Close cousin of RF; tests whether extra variance helps. |
| **LightGBM** | Gradient-boosted trees | Leaf-wise boosting. |
| **Gradient Boosting** | Boosted decision trees | The scikit-learn reference implementation. `selected_by_cv=False` on every split. |
| **Logistic Regression** | Linear, L1/L2/elastic-net | The interpretable reference, and the closest classical analogue of a VQC's linear readout. |
| **RBF-SVM** | Gaussian kernel | The standard strong kernel baseline. **Never run** — deprioritised for compute. |
| **Tanimoto-SVM** | Molecular similarity kernel | The chemically appropriate kernel. |
| **MLP** | Feed-forward network | The neural-network control. |
| **Class-prior control** | None | Predicts the training prevalence. AUROC 0.5000, F1 0.0000. **The floor.** |

### The locked selection

Recorded in `results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json`
**before any test label was read**:

| Field | Value |
|---|---|
| Selected model | `random_forest` |
| Representation | `ecfp4_rdkit_2d_14` |
| Candidate index | 9 |
| Mean inner-CV AUROC | 0.8507947 |
| Std across partitions | 0.0043171 |
| Eligible candidates | 37 |
| Decision threshold | 0.50, fixed, not tuned on test data |

---

## PennyLane QML methodology

PennyLane **0.45.1** with PennyLane Lightning 0.45.0, in a dedicated
`.venv-pennylane` environment. Full detail in
[`docs/quantum_methods.md`](docs/quantum_methods.md).

| Building block | Implementation |
|---|---|
| **Qubits** | 2, 4 or 6. Four is the default. Fewer than two raises `ValueError`. |
| **Angle encoding** | Four modes: `angle`, `sequential`, `projected`, `multi_projected`. The last is the one that works. |
| **Rotation gates** | `RX`, `RY`, `RZ`. One angle per qubit per layer. |
| **Entanglement** | `CNOT`. `linear` (consecutive pairs) or `ring` (adds the wrap-around pair). |
| **Pauli-Z readout** | `⟨Z⟩` per qubit, plus `⟨Z_i Z_j⟩` per entangled pair. 7 observables for 4 qubits with linear entanglement. |
| **Overlap readout** | Squared fidelity against 16 reference states drawn from the **training molecules only** and held fixed. |
| **Optimisers** | Adam (used everywhere), SPSA, and a SciPy COBYLA adapter (PennyLane removed its own COBYLA in the 0.44/0.45 cycle). |
| **Losses** | `bce`, `weighted_bce`, `focal`, all written with `autograd.numpy.logaddexp` for numerical stability. |
| **Devices** | `default.qubit` by default. It is **228× faster** than `lightning.qubit` on this circuit and numerically identical. |

---

## VQC architecture

```
multi_projected encoding  →  variational layer (RY/RX/RZ + CNOT)  →  readout
```

The best configuration is **`A3_sigmoid_8d_lr0.1_r1`**, seed 20261202:
4 qubits, 2 variational layers, 1 data re-upload, `multi_projected` encoding
with 4 projections per qubit, `anova_8d` features, PauliZ sigmoid readout,
Adam at learning rate 0.1, 60 epochs, patience 12.

### The three corrections

The earlier VQC was limited by three separate defects, each with its own fix:

| # | Defect | Correction | Effect |
|---|---|---|---|
| 1 | **One random projection per qubit** destroyed molecular identity, so the loss floored at ln(2) = 0.6931 — the loss of a constant predictor. | Widen the projection to **four projections per qubit**. | Logit standard deviation ×18; loss drops below ln(2). |
| 2 | **The circuit features were computed outside the differentiated closure**, so the variational parameters received no usable gradient. | Compute the features **inside** the differentiated objective. | Measured gradient norm went from **0.0** to **0.013–0.030**. |
| 3 | **The decision boundary moved with the random seed**, and the fixed 0.5 threshold sat above a compressed probability scale. | **Refit the classical head** in closed form on the training cohort, and **lock the threshold** on training-side scaffold-grouped out-of-fold predictions. | Predicted-positive rate went from a 26 %–75 % swing to **0.7227 ± 0.0407**. |

### The result

| Quantity | Previous corrected VQC | Best new VQC | Change |
|---|---:|---:|---:|
| Positive F1 | 0.4421 | **0.7063** | **+0.2642** |
| AUROC | 0.5827 | **0.6905** (best 0.6999) | **+0.1078** (+0.1172) |

**The best VQC F1 of 0.7063 is a screening result** — one 512-train /
869-validation cohort, two seeds per configuration. It has not been confirmed
across the five scaffold splits.

---

## Quantum fidelity-kernel research

A fidelity kernel maps a molecule to a quantum state and uses the squared
overlap as a similarity:

```
K(x, x') = |⟨ψ(x) | ψ(x')⟩|²
```

Five feature maps were implemented: `hamming`, `angle`, `amplitude`, `zz` and
`projected`. Two defects were found and fixed along the way:

- **The complex-dtype bug.** The kernel cast the state vector to `float64`,
  silently discarding the imaginary component. The maximum absolute
  difference between the truncated and correct kernels was **0.896** — a
  different kernel, not a numerical perturbation.
- **The centring bug.** A rank-one subtraction was replaced with the standard
  double centring `HKH`, which cannot destroy positive semi-definiteness.

### The measured result

| Kernel | Mean AUROC | Mean F1 |
|---|---:|---:|
| `classical_rbf` | 0.7143 | 0.6246 |
| `classical_tanimoto` | 0.7142 | 0.6243 |
| `quantum_fidelity` | **0.4906** | **0.2551** |

**The quantum fidelity kernel is at chance level** on these folds, while the
classical kernels reach 0.71. This is reported as measured. The benchmark
covers a small molecule sample (≈512 per fold) and three splits, so this is a
**bounded** result rather than a settled negative.

---

## Perturbation experiments

Three independent axes plus a training regime. Full detail in
[`docs/perturbation_methods.md`](docs/perturbation_methods.md).

| Axis | What is perturbed | What is measured |
|---|---|---|
| **Parameter** | The trainable circuit parameters, around the trained optimum. | Stability under parameter noise; a per-parameter sensitivity profile; the SPSA gradient signal. |
| **Input** | The continuous RDKit descriptors, with bounded Gaussian noise. | How far the prediction moves when the molecular description is slightly wrong. |
| **Quantum noise** | The device: depolarising, bit-flip, phase-flip, readout error. | Degradation relative to the ideal simulator, on a shot-based device. |
| **Aware** | The training objective. | Whether training on a perturbed signal produces a more robust model. |

**Binary fingerprints are never perturbed.** Flipping a fingerprint bit does
not produce a molecule, so the operation raises by construction.

**The input perturbation is 18.4× stronger** than the parameter perturbation
at the same nominal scale (mean absolute probability change 0.013562 against
0.000736).

**The device noise effect is very small.** At 4 qubits and 2 layers there are
few entangling gates for noise to accumulate across, and the AUROC movement
is under 0.001 across every channel and probability.

**Perturbation-aware training did not help.** Every regime scored below the
unperturbed baseline: `none` 0.6862 F1, `parameter` 0.6741, `input` 0.6435,
`aware` 0.6348.

> A shot-matched baseline correction was required: the noise conditions run on
> a finite-shot device while the training baseline is analytic. Comparing
> them directly would attribute the whole analytic-vs-shot gap to the noise
> channel.

---

## Benchmark results

### The classical headline — pooled over all five partitions

| Model | Representation | Mean F1 | Mean AUROC | AUROC spread |
|---|---|---:|---:|---:|
| `random_forest` | `ecfp4_rdkit_2d_14` | 0.7560 | 0.8511 | 0.0115 |
| `lightgbm` | `ecfp4_rdkit_2d_14` | 0.7550 | 0.8449 | 0.0043 |
| `extra_trees` | `ecfp4_rdkit_2d_14` | 0.7487 | 0.8409 | 0.0126 |
| `class_prior` | none | 0.0000 | 0.5000 | 0.0000 |

### The best candidate per family — with the split named

| Model | Split | F1 | AUROC |
|---|---|---:|---:|
| `random_forest` | `scaffold_r1` | 0.7590 | 0.8565 |
| `tanimoto_svm` | `scaffold_r0` | 0.7544 | 0.8364 |
| `lightgbm` | `scaffold_r2` | 0.7539 | 0.8466 |
| `extra_trees` | `scaffold_r1` | 0.7504 | 0.8481 |
| `mlp` | `scaffold_r3` | 0.7319 | 0.8054 |
| `logistic_regression` | `scaffold_r3` | 0.7232 | 0.7960 |
| `gradient_boosting` | `scaffold_r1` | 0.7204 | 0.8190 |

> **These are two different measurements.** The per-split table is the
> *ceiling* for a family on one split; the pooled table is the honest
> *typical* performance. A family that appears only in the per-split table
> has not been shown to work consistently across scaffold assignments.
>
> Gradient Boosting carries `selected_by_cv = False` on every split — its
> figures are a best-by-AUROC exploration, not a CV-locked selection.

Every result, with its date, configuration, population sizes, split, seed,
status and source path, is indexed in
[`results/benchmark_summaries/RESULTS_INDEX.md`](results/benchmark_summaries/RESULTS_INDEX.md).

---

## Classical versus quantum comparison

This is the **only valid comparison**: the VQC and the classical controls are
trained on exactly the same 512 training molecules and evaluated on exactly
the same 869 validation molecules.

| Model | Representation | Features | F1 | AUROC |
|---|---|---:|---:|---:|
| **Best VQC** (`A3_sigmoid_8d_lr0.1_r1`) | `anova_8d` | 8 | **0.7063** | 0.6905 |
| `logistic_regression` | `anova_8d` | 8 | 0.6805 | **0.7228** |
| `lightgbm` | `ecfp4_2048` | 2,048 | 0.6837 | 0.7429 |
| `random_forest` | `ecfp4_2048` | 2,048 | 0.6766 | 0.7459 |
| `gradient_boosting` | `anova_8d` | 8 | 0.6442 | 0.7208 |
| `random_forest` | `anova_8d` | 8 | 0.6606 | 0.7168 |
| `gradient_boosting` | `ecfp4_2048` | 2,048 | 0.6525 | 0.6977 |
| `logistic_regression` | `ecfp4_2048` | 2,048 | 0.6543 | 0.6966 |
| `lightgbm` | `anova_8d` | 8 | 0.6327 | 0.6788 |

On the **identical eight-dimensional representation** the VQC receives, the
best classical model reaches AUROC 0.7228 against the VQC's 0.6999 — the VQC
is **0.0323 AUROC behind**.

**QML is not claimed to be superior.** The classical models that use the full
2,048-bit fingerprint are further ahead still.

### The invalid comparisons

These look similar and are **not** the same measurement:

- A grouped-CV AUROC against a test-partition AUROC.
- The 5,342-molecule-scale legacy baseline against the 512-molecule matched
  control.
- The VQC's 869-molecule validation F1 against the published 7,790-molecule
  five-fold Random Forest benchmark.

---

## Current limitations

The full statement is in
[`docs/limitations.md`](docs/limitations.md). The headline points:

1. **The IC50 rule is unverifiable here.** No activity column exists in the
   artefacts.
2. **The five splits are not independent replicates.** They share molecules
   and scaffolds, so their intervals are descriptive.
3. **The external hERG cohort is not independent** — 74.68 % parent-or-better
   overlap and 82 label conflicts. External results must be stratified by
   overlap level.
4. **The quantum fidelity kernel is at chance.**
5. **The best VQC result is a screening result** — one cohort, two seeds, no
   five-split confirmation.
6. **The classical benchmark is incomplete** — RBF-SVM never ran, Gradient
   Boosting was never CV-locked, the Tier 4 ablation covers `scaffold_r0` and
   three families only, and **no test-partition evaluation has been
   reported**.
7. **Four VQC axes were never swept** — SPSA, three layers, `anova_4d` and the
   raw 2,048-bit fingerprint. These are untested, not rejected.
8. **The QM descriptors rest on a single conformer** per molecule.

---

## Installation instructions

```bash
# From the repository root.
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

The quantum environment:

```bash
python -m venv .venv-pennylane
.venv-pennylane/Scripts/python.exe -m pip install --upgrade pip
.venv-pennylane/Scripts/python.exe -m pip install -r configs/pennylane_requirements_lock.txt
```

**Do not install packages into an existing environment to make a script
work.** The environment split exists so the dependency sets stay resolvable.

---

## Environment requirements

| Environment | Purpose | Key packages |
|---|---|---|
| `.venv` | Data, curation, features, classical benchmark, tests | numpy 2.4.6, pandas 3.1.0, rdkit 2026.9.1, scikit-learn 1.9.1, lightgbm 4.6.0, PyTDC 0.4.1, PyYAML 6.0.3, matplotlib 3.11.2, pytest 9.1.1 |
| `.venv-pennylane` | Quantum ML | pennylane 0.45.1, pennylane_lightning 0.45.0, autograd 1.8.0, scipy 1.17.1 |
| `.venv-quantum` | Legacy Qiskit experiments | qiskit |
| `.venv-rdkit2026` | RDKit-pinned comparison runs | rdkit 2026.9.1 |
| `.venv-report` | Report and figure generation | matplotlib, pandas, jinja2 |

All on **Python 3.11.9**.

> The quantum environment has **no `yaml` and no `rdkit`**. Shared modules
> therefore import both **lazily**, inside the functions that need them.

---

## How to run the experiments

```bash
# Stage 1 — data
.venv/Scripts/python.exe scripts/01_download.py
.venv/Scripts/python.exe scripts/02_curate.py
.venv/Scripts/python.exe scripts/03_make_splits.py

# Stage 2 — features
.venv/Scripts/python.exe scripts/07_generate_features.py
.venv/Scripts/python.exe scripts/21_generate_classical_features.py

# Stage 3 — the classical benchmark
.venv/Scripts/python.exe scripts/30_run_classical_tiered.py

# Stage 4 — the quantum experiments
.venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py
.venv-pennylane/Scripts/python.exe scripts/31_benchmark_quantum_kernel.py
.venv-pennylane/Scripts/python.exe scripts/33_run_perturbation_experiments.py
```

The full script-by-script index is in
[`scripts/README.md`](scripts/README.md). The resume procedure for each
experiment is in [`docs/reproducibility.md`](docs/reproducibility.md).

> **Never edit, reorder or regenerate** `data/processed/herg_karim.csv` or
> `data/splits/herg_karim_scaffold.json`. They are research inputs, and the
> split indices refer to the curated CSV's row positions.

---

## How to run the tests

```bash
.venv/Scripts/python.exe -m pytest -q
```

Expected result:

```
124 passed, 2 skipped, 4 warnings
```

Or `make test`. `pytest.ini` sets `testpaths = tests`.

---

## Output locations

| What | Where |
|---|---|
| **The results index** | [`results/benchmark_summaries/RESULTS_INDEX.md`](results/benchmark_summaries/RESULTS_INDEX.md) |
| The main benchmark | `results/publication_benchmark_v1/` — `curation/`, `classical/`, `split_audit/`, `statistics/`, `manifests/`, `perturbation/`, `quantum_kernel/`, `quantum_vqc/`, `ensembles/`, `learning_curves/`, `external_validation/`, `figures/`, `reports/` |
| Quantum experiments | `results/quantum_benchmarks/` |
| The QML fast-improvement deliverables | `experiments/qere_herg/qml_fast_improvement_v1/` |
| Per-molecule predictions | `results/<dataset>/<split>/<model>.csv` with columns `mol_id, y_true, p_pred` |
| Curated data and frozen splits | `data/processed/`, `data/splits/` |
| Cached features | `data/processed/features/` |
| The protocol | `paper/protocol.md` |
| The manuscript | `paper/quantum_benchmark/` |

**Result directories are never overwritten.** A corrected run goes to a new
directory and the superseded one moves to `archive_<reason>_<date>/`.

---

## Citation and reproducibility information

### The pre-registered protocol

[`paper/protocol.md`](paper/protocol.md) is the authoritative record of what
was registered before what, with dated addenda for each later extension. It
states, in its own words:

> "No performance results are asserted here. A result without a quantum gain
> is valid; do not claim quantum advantage."

### The frozen-data contract

| Artefact | SHA-256 |
|---|---|
| `data/processed/herg_karim.csv` | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |

Both are recorded in
`results/publication_benchmark_v1/curation/data_sorting_manifest.json`.

### The manifests

| File | Purpose |
|---|---|
| `data/raw/MANIFEST.json` | Source checksums and package versions at download time. |
| `data/processed/features/hERG_Karim/feature_manifest.json` | Feature provenance and descriptor names. |
| `results/publication_benchmark_v1/manifests/REPRODUCIBILITY_MANIFEST.json` | Software versions and output checksums. |
| `results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json` | The selection decision, written before any test label was read. |

### The dataset

hERG-Karim, obtained through the Therapeutics Data Commons `herg_karim`
adapter. Cite the TDC dataset and the original publication. **This project
also benchmarks hERG-LTN's `UnihERG_DB` in a separate replication track,
which is never mixed into the hERG-Karim results.**

### Reproducing

See [`docs/reproducibility.md`](docs/reproducibility.md) for the environments,
the seeds, the determinism guarantees and the verification checklist.

---

## Repository map

| Directory | Contents |
|---|---|
| [`docs/`](docs/README.md) | The documentation set — start at [`docs/research_overview.md`](docs/research_overview.md). |
| [`src/qktox/`](src/qktox/README.md) | 36 importable modules. |
| [`scripts/`](scripts/README.md) | 43 numbered runners plus 4 subdirectories. |
| [`tests/`](tests/README.md) | 29 test modules. |
| [`configs/`](configs/README.md) | 15 YAML configuration files. |
| [`data/`](data/README.md) | Raw, processed and split data. |
| [`experiments/`](experiments/README.md) | Per-experiment deliverables and reports. |
| [`results/`](results/README.md) | All experiment outputs and the results index. |
| [`paper/`](paper/README.md) | The protocol, progress reports and the manuscript. |

---

## A note on the numbers in this README

Every figure above is traceable to a source file. Where a measurement is
partial, bounded or single-cohort, the scope is stated next to it — because a
number without its scope is not a result.

The documentation set was assembled by verifying each claim against the
artefacts it came from, not by transcribing earlier summaries. Where an
earlier document disagreed with the artefacts, the artefacts won and the
disagreement is recorded.

---

Related: [`docs/README.md`](docs/README.md) ·
[`docs/research_overview.md`](docs/research_overview.md) ·
[`docs/limitations.md`](docs/limitations.md) ·
[`docs/benchmark_protocol.md`](docs/benchmark_protocol.md) ·
[`paper/protocol.md`](paper/protocol.md)
