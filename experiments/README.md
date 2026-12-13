# `experiments/` — per-experiment deliverables

Each experiment keeps its configuration, its predictions and its report
together, so that a result and its provenance travel as a unit.

---

## What this directory contains

| Directory | Contents |
|---|---|
| `experiments/qere_herg/` | The QERE-hERG expanded track. |
| `experiments/herg_ltn_replication/` | The hERG-LTN replication track — a **separate workstream**. |

---

## `experiments/qere_herg/`

| Subdirectory | Contents |
|---|---|
| `configs/` | `qere_herg.yaml` — the stage configuration. |
| `pilot/` | The first QERE-hERG pilot. |
| `expanded_v1/`, `expanded_v2/`, `expanded_v3/` | The successive expanded stages, each with its own features and results. |
| `features_v2/` | The feature set for the v2 stage. |
| `qml_fast_improvement_v1/` | **The QML fast-improvement deliverables** — the most recent and most complete quantum experiment in the project. |
| `reports/` | The phase-A audits, the pilot report, and the pilot validation-comparison figures. |

### `qml_fast_improvement_v1/` — the important files

| File | Contents |
|---|---|
| `VQC_IMPROVEMENT_REPORT.md` | The full report: the three corrections, the architecture and loss comparisons, the perturbation regimes, the seed stability, the threshold analysis. |
| `VQC_OPTIMISATION_RESULTS.csv` | One row per configuration: the spec, the run status and the full metric bundle. |
| `VQC_CLASSICAL_COMPARISON.csv` | The **matched 512/869 classical controls**. The only valid classical comparator for the VQC. |
| `VQC_LOSS_COMPARISON.csv` | `weighted_bce` vs `bce` vs `focal`. |
| `VQC_PERTURBATION_RESULTS.csv` | The four perturbation regimes, two seeds each. |
| `VQC_THRESHOLD_ANALYSIS.csv` | The threshold sweep and the locked thresholds. |
| `VQC_TRAINING_HISTORY.csv` | The per-epoch loss, gradient norms and early-stopping trace. |
| `VQC_RUN_MANIFEST.json` | The run configuration and completion status. |
| `checkpoints/`, `logs/`, `predictions/` | The per-configuration checkpoints, the run logs and the per-molecule predictions. |

The headline result: **positive F1 0.7063, AUROC 0.6905** for
`A3_sigmoid_8d_lr0.1_r1` at seed 20261202 — on **one** 512-train /
869-validation cohort, with **two** seeds per configuration.

---

## `experiments/herg_ltn_replication/`

The hERG-LTN replication track. Its `data/` subdirectory holds **licensed
source tables** and is **not committed**.

> **hERG-Karim is not UnihERG_DB.** The hERG-LTN paper's `UnihERG_DB` is a
> different, larger reconstruction built from a separate data card. This
> project benchmarks on hERG-Karim, and the replication results are **never**
> mixed into the hERG-Karim results.

The audit documents are in [`../docs/`](../docs/README.md):
`HERG_LTN_BENCHMARK_AUDIT.md`, `HERG_LTN_DATA_AUDIT.md` and
`HERG_LTN_DATA_RECONSTRUCTION.md`.

---

## Required inputs

| Experiment | Inputs |
|---|---|
| The QERE-hERG stages | `data/processed/herg_karim.csv`, `data/splits/herg_karim_scaffold.json`, the cached features. |
| The fast improvement | The 512-molecule training cohort and the 869-molecule validation cohort, plus the `anova_8d` projection fitted on the training cohort only. |
| The hERG-LTN replication | The licensed source tables, which must be obtained separately. |

---

## Expected outputs

Every experiment writes its deliverables into its own directory here, and its
aggregate outputs into [`../results/`](../results/README.md). A result and its
report stay together; the aggregate tables live with the rest of the results
tree.

---

## How to resume

The fast-improvement runner
(`scripts/qere_herg/11_run_fast_improvement.py`) writes a checkpoint per
configuration into `qml_fast_improvement_v1/checkpoints/` and skips completed
configurations. The `--stage` flag selects which stage to run.

**Readout comparisons need their own stage directory.** Two stages must never
run against the same `vqc_fold_metrics.csv` — the second would overwrite the
first's evidence. The stages are separate for this reason.

---

Related: [`../results/README.md`](../results/README.md) ·
[`../docs/quantum_methods.md`](../docs/quantum_methods.md) ·
[`../scripts/README.md`](../scripts/README.md) ·
[`../docs/limitations.md`](../docs/limitations.md)
