# `results/` — all experiment outputs

---

## What this directory contains

| Directory | Contents |
|---|---|
| `benchmark_summaries/` | **The results index** — `RESULTS_INDEX.md`, one row per experiment. |
| `publication_benchmark_v1/` | The main benchmark: `curation/`, `classical/`, `split_audit/`, `statistics/`, `manifests/`, `data_audit/`, `external_validation/`, `perturbation/`, `quantum_kernel/`, `quantum_vqc/`, `ensembles/`, `learning_curves/`, `figures/`, `reports/`, `logs/`. |
| `quantum_benchmarks/` | The quantum experiment outputs, including the PennyLane research tree and the QM descriptor caches. |
| `qere_herg/` | The QERE-hERG outputs. |
| `herg_ltn_replication/` | The hERG-LTN replication outputs — a separate workstream. |
| `paper_replication/` | The paper-facing replication runs. |
| `classical_baselines/`, `herg_karim/` | The earlier baseline runs. Historical reference only. |
| `targeted_classical_optimization_v1/` | The targeted classical optimisation track. |
| `reports/` | Curated research tables, progress reports and manuscript-facing summaries. |
| `visualizations/` | The generated scientific figures. |

---

## The important files

| File | Why it matters |
|---|---|
| [`benchmark_summaries/RESULTS_INDEX.md`](benchmark_summaries/RESULTS_INDEX.md) | **The index.** Every experiment with its date, configuration, population sizes, split, seed, metrics, completion status and source path. |
| `publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json` | The recorded model-selection decision, written **before** any test label was read. |
| `publication_benchmark_v1/curation/data_sorting_manifest.json` | The row-order contract and the two frozen SHA-256 hashes. |
| `publication_benchmark_v1/curation/DATA_CLEANING_AND_SORTING_REPORT.md` | The source of truth for the curation counts. |
| `publication_benchmark_v1/curation/DATASET_PROVENANCE_REPORT.md` | The IC50 provenance question. |
| `publication_benchmark_v1/manifests/REPRODUCIBILITY_MANIFEST.json` | Software versions, input checksums and output checksums. |
| `publication_benchmark_v1/RESUME_PROGRESS_REPORT.md` | The per-tier results and the pooled table. |
| `publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_SUMMARY.csv` | The kernel comparison — `quantum_fidelity` at AUROC 0.4906. |
| `publication_benchmark_v1/perturbation/perturbation_manifest.json` | The perturbation configuration, axes, scales and label-access policy. |
| `publication_benchmark_v1/external_validation/EXTERNAL_OVERLAP_SUMMARY.json` | The external overlap percentages and the 82 label conflicts. |
| `publication_benchmark_v1/split_audit/` | The per-split counts and the leakage checks. |
| `publication_benchmark_v1/statistics/PAIRED_COMPARISONS.csv` | The DeLong tests and the bootstrap comparisons. |

---

## Provenance

Every reported result is traceable to:

- an experiment configuration,
- frozen molecule IDs and split definitions,
- saved predictions,
- a model-selection record,
- an experiment manifest.

**Exploratory single-split results are labelled as such.** They are never
combined with five-scaffold averages as though they were measured under the
same evaluation design.

---

## The archive convention

**Result directories are never overwritten.** When a procedure is corrected,
the superseded outputs move to an `archive_<reason>_<date>/` subdirectory
rather than being deleted. This preserves the defect narrative, which is part
of the research record.

| Archive | What it documents |
|---|---|
| `publication_benchmark_v1/perturbation/archive_unmatched_noise_baseline_20261214/` | The analytic-vs-shot baseline mismatch in the noise axis. |
| `publication_benchmark_v1/perturbation/archive_projected_collapse_20261213/` | The base-rate collapse under the single-projection encoding. |
| `publication_benchmark_v1/perturbation/archive_nan_ablation_20261213/` | The NaN-producing configuration found during the ablation sweep. |
| `publication_benchmark_v1/quantum_kernel/archive_realcast_bug_20261213/` | The complex-dtype truncation in the fidelity kernel. |
| `publication_benchmark_v1/quantum_kernel/archive_summation_encoding_20261213/` | The collapsed summation encoding. |
| `publication_benchmark_v1/quantum_vqc/archive_projected_collapse_20261213/` | The VQC base-rate collapse. |

---

## What is committed and what is not

**Committed:** the summary CSVs, the manifests, the lock files, the reports,
the small prediction tables, and the QERE-hERG deliverables.

**Not committed:** the raw dataset, the large feature matrices, the xTB
descriptor caches, the model checkpoints and the per-molecule out-of-fold
prediction dumps. These are regenerable from the committed scripts and
manifests, and each carries the instructions needed to regenerate it.

The exclusions are declared in the repository `.gitignore` with explanatory
comments.

---

## Expected outputs of each script

| Script | Writes to |
|---|---|
| `01_download.py` | `data/raw/` + `data/raw/MANIFEST.json` |
| `02_curate.py` | `data/processed/` |
| `03_make_splits.py` | `data/splits/` |
| `07_generate_features.py` | `data/processed/features/hERG_Karim/` |
| `30_run_classical_tiered.py` | `publication_benchmark_v1/classical/tiers/` |
| `31_benchmark_quantum_kernel.py` | `publication_benchmark_v1/quantum_kernel/` |
| `32_benchmark_vqc.py` | `publication_benchmark_v1/quantum_vqc/` |
| `33_run_perturbation_experiments.py` | `publication_benchmark_v1/perturbation/` |
| `34_run_ensembles.py` | `publication_benchmark_v1/ensembles/` |
| `35_run_learning_curves.py` | `publication_benchmark_v1/learning_curves/` |
| `41_audit_external_overlap.py` | `publication_benchmark_v1/external_validation/` |
| `scripts/qere_herg/11_run_fast_improvement.py` | `experiments/qere_herg/qml_fast_improvement_v1/` |

---

## How to resume

Every runner writes a checkpoint and skips completed work. The resume
procedure per experiment is in
[`../docs/reproducibility.md`](../docs/reproducibility.md).

When a procedure changes, write to a **new** directory and archive the old
one. Do not overwrite.

---

Related: [`benchmark_summaries/RESULTS_INDEX.md`](benchmark_summaries/RESULTS_INDEX.md) ·
[`../docs/results_summary.md`](../docs/results_summary.md) ·
[`../docs/limitations.md`](../docs/limitations.md) ·
[`../experiments/README.md`](../experiments/README.md)
