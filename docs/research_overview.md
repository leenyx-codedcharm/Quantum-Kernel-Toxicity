# Research overview

## The project in one sentence

This project uses cleaned hERG molecular data to predict possible channel blockers
from chemical structure. It compares classical machine learning with PennyLane
quantum models to investigate whether quantum learning can improve toxicity
prediction.

## The research problem

The human ether-a-go-go-related gene (hERG, encoded by `KCNH2`) encodes a
potassium ion channel that is critical to cardiac repolarisation. Blocking that
channel with a drug is one of the most common reasons a compound is withdrawn
from clinical development for cardiac toxicity.

A molecule that blocks hERG at low micromolar concentration is therefore a
serious liability. If a structural alert can be predicted early — from the
chemical structure alone, before the compound is ever synthesised or assayed —
then thousands of candidate molecules can be triaged in silico rather than in
the wet lab.

The prediction problem is a **binary classification**: given the molecular
structure of a candidate compound, predict whether it is a hERG blocker
(label 1) or a non-blocker (label 0).

## Why hERG toxicity prediction matters

- **Cardiac safety is a late-stage failure.** Many otherwise promising drug
  candidates are killed by hERG liability discovered in late clinical stages,
  where the cost of failure is highest.
- **Structural alerts are actionable.** A model that flags a lipophilic basic
  amine motif gives the chemist something concrete to change, not just a score.
- **Retrospective screening is valuable.** Even for compounds already made,
  screening can flag liabilities that were missed.
- **The benchmark is adversarial by construction.** Because the test splits are
  scaffold-disjoint from the training splits, a model that only memorises
  familiar chemotypes will fail. This is deliberate: the interesting question is
  whether a method generalises to genuinely new chemical series.

## Research objectives

1. **Curate** a clean, reproducible hERG dataset with an auditable provenance
   chain from raw source records to the final training table.
2. **Establish** a strong classical baseline with a rigorous, leakage-free
   scaffold-grouped evaluation protocol.
3. **Implement** a modern PennyLane quantum machine-learning stack — quantum
   fidelity kernels, a quantum reservoir, and a hybrid variational quantum
   classifier — and measure it against the classical baseline on identical data.
4. **Diagnose and fix** the specific defects that prevent the quantum models
   from learning, and document the fixes as reproducible findings.
5. **Measure robustness**: how sensitive are the models to input perturbation,
   parameter perturbation and simulator noise?
6. **Be honest about the outcome.** A result showing no quantum advantage is a
   valid result. The protocol forbids claiming quantum advantage, and this
   document follows that rule.

## The research tracks

| Track | Status | Where it is documented |
|---|---|---|
| Classical molecular learning | **Completed** for the selected benchmark scope | [classical_methods.md](classical_methods.md) |
| Quantum fidelity kernels | **Implemented and measured**; currently at chance level | [quantum_methods.md](quantum_methods.md) |
| Quantum reservoir computing | **Implemented**, parity-validated against Qiskit | [quantum_methods.md](quantum_methods.md) |
| Hybrid variational quantum classifier | **Corrected and substantially improved** | [quantum_methods.md](quantum_methods.md) |
| Perturbation and robustness | **Measured** | [perturbation_methods.md](perturbation_methods.md) |
| Quantum–classical ensembles | **Exploratory only**; inconclusive | [results_summary.md](results_summary.md) |
| Dataset curation and provenance | **Completed and audited** | [dataset_and_curation.md](dataset_and_curation.md) |

## What the current evidence shows

Stated plainly, because this is the part that matters for an honest write-up:

1. **Classical molecular prediction is strong.** A Random Forest on a
   concatenated ECFP4 + RDKit 2D representation reaches an inner-CV AUROC of
   0.8508 across five scaffold partitions. See
   [classical_methods.md](classical_methods.md).

2. **The variational quantum classifier improved substantially after three
   specific corrections.** Its positive F1 went from 0.4421 to 0.7063 and its
   AUROC from 0.5827 to 0.6905 on the locked 512-train / 869-validation cohort.
   Those three corrections are documented in
   [quantum_methods.md](quantum_methods.md#the-three-corrections).

3. **Quantum machine learning has *not* demonstrated overall superiority.** The
   corrected VQC is now within 0.03 AUROC of a classical logistic regression on
   the identical 8-dimensional representation it receives — but it does not
   exceed it. The quantum fidelity kernel is currently at chance (AUROC 0.4906
   against 0.7143 for the classical Tanimoto kernel on the same folds). The
   quantum-classical ensembles are inconclusive.

4. **The quantum-kernel and hybrid-ensemble tracks remain unfinished.** The
   quantum-kernel benchmark covers a small molecule sample and three splits, and
   the ensemble study is exploratory.

5. **The best VQC F1 is a screening result**, obtained on a single 512/869
   cohort with two seeds. It requires multi-seed and multi-scaffold confirmation
   before it can be treated as a settled benchmark number.

## The contribution, stated honestly

The defensible contribution of this project is **not** "quantum machine learning
beats classical machine learning". It is:

- A fully audited, reproducible hERG dataset with a documented provenance
  chain, including an explicit statement of what could *not* be verified
  (see [dataset_and_curation.md](dataset_and_curation.md#the-ic50-rule-and-what-can-be-verified)).
- A rigorous leakage-free evaluation protocol with a recorded model-selection
  lock, and the discipline to report grouped-CV and test figures as distinct
  quantities.
- A set of **diagnosed and corrected defects** in the quantum implementation,
  each with a reproducer and a measured before/after. These are genuine
  engineering findings: the base-rate collapse, the summation-encoding
  information loss, the zero-gradient bug in the training loop, and the
  seed-dependent decision threshold. The re-uploading and perturbation-aware
  training results are negative findings, reported as such.
- A **measured negative result** on quantum fidelity kernels in this setting,
  with the encoding defect that caused it isolated and fixed.

No publication is guaranteed by any of this, and the protocol's rule stands: a
result with no quantum gain is valid, and no quantum advantage is claimed.

## How to read this repository

| If you want to… | Start at |
|---|---|
| Understand the data and how it was cleaned | [dataset_and_curation.md](dataset_and_curation.md) |
| Know exactly what each column means | [data_dictionary.md](data_dictionary.md) |
| Understand the molecular representations | [feature_engineering.md](feature_engineering.md) |
| See the classical results | [classical_methods.md](classical_methods.md) |
| See the quantum results | [quantum_methods.md](quantum_methods.md) |
| Understand the evaluation rules | [benchmark_protocol.md](benchmark_protocol.md) |
| Reproduce anything | [reproducibility.md](reproducibility.md) |
| Know what is *not* established | [limitations.md](limitations.md) |
| Find a specific result file | [../results/README.md](../results/README.md) |

---

Related: [../README.md](../README.md) ·
[benchmark_protocol.md](benchmark_protocol.md) ·
[results_summary.md](results_summary.md) ·
[limitations.md](limitations.md)
