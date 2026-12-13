# Experiment scripts

Every script in this directory is a **direct Python entry point**. Run them from
the repository root, for example:

```powershell
.\.venv\Scripts\python.exe scripts\04_audit.py
```

## Why the scripts are not grouped into subdirectories

A previous organisation proposal suggested splitting `scripts/` into
`classical/`, `quantum/`, `data/`, `evaluation/` and `reporting/` subdirectories.
**That was not done, deliberately.** Fifteen script paths are recorded inside the
manifests and result files under `results/` and `experiments/`, and six test
modules resolve script paths at run time:

- `tests/test_grouped_cv_f1_replay_script.py:10`
- `tests/test_qere_expanded_v2.py:39,45`
- `tests/test_qere_expanded_v3.py:8,70`
- `tests/test_herg_ltn_data_audit.py:7`
- `tests/test_generate_qm_descriptor_coverage_script.py:11`
- `tests/test_generate_qm_descriptors_script.py:11`

Moving the numbered entry points would silently invalidate the provenance of
every published artefact and break the test suite. The research tracks are
therefore documented below instead of encoded in the directory layout. See
`docs/repository_structure.md` for the full rationale.

The one exception is `scripts/probes/`, which holds one-off diagnostic scripts
that no manifest, result or test references.

---

## Research track map

| Track | Scripts | Primary outputs |
|---|---|---|
| **Data acquisition** | `01`, `04_download_dilirank2` | `data/raw/` |
| **Curation and splits** | `02`, `03`, `28`, `29` | `data/processed/`, `data/splits/`, curation audits |
| **Features** | `07`, `21` | `data/processed/features/` |
| **Audit and verification** | `04`, `05`, `06` | console audit reports, `data/raw/` review tables |
| **Classical modelling** | `08`, `20`, `22`, `23`, `24`, `25_*`, `26_*`, `27`, `30`, `30b` | `results/classical_baselines/`, `results/paper_replication/`, `results/targeted_classical_optimization_v1/` |
| **Quantum modelling** | `10`–`15`, `17`, `18`, `19`, `31`, `32`, `38` | `results/quantum_benchmarks/`, `results/quantum_fidelity/` |
| **Perturbation and ensembles** | `33`, `34`, `35` | `results/publication_benchmark_v1/perturbation/`, `.../ensembles/`, `.../learning_curves/` |
| **Evaluation, locking and reporting** | `36`, `39`, `40`, `41`, `42`, `43` | `results/publication_benchmark_v1/` |
| **hERG-LTN replication** | `herg_ltn/` | `results/herg_ltn_replication/` |
| **QERE-hERG expanded cohorts** | `qere_herg/` | `experiments/qere_herg/` |
| **QM hybrid research** | `qm_hybrid/` | `results/quantum_benchmarks/herg_karim/qm_hybrid_v1/` |
| **Diagnostic probes** | `probes/` | console output only; see `probes/README.md` |

---

## Script-by-script index

### Data acquisition, curation and splits

| Script | What it does | Notes |
|---|---|---|
| `01_download.py` | Downloads the TDC datasets (`herg`, `herg_karim`, `dili`) and records SHA-256 checksums plus package versions in `data/raw/MANIFEST.json`. | **Overwrites `data/raw/`.** Do not run in a canonical checkout. |
| `02_curate.py` | Curates the raw tables into `data/processed/<dataset>.csv` and a curation log. | **Overwrites the frozen curated CSV.** Never run in a canonical checkout. |
| `03_make_splits.py` | Writes the five frozen scaffold splits to `data/splits/*_scaffold.json`. | **Overwrites the frozen splits.** Never run in a canonical checkout. |
| `04_audit.py` | Read-only checks on raw and processed availability, schemas, binary labels, curation accounting, duplicate-parent uniqueness, chemical and scaffold consistency, manifest checksums, split alignment, train/validation/test leakage and cluster coverage. | **Safe to run.** Exits non-zero on failure. This is the first command to run after cloning. |
| `04_download_dilirank2.py` | Downloads FDA DILIrank 2.0 and maps FDA compound names to PubChem structures. | Writes to `data/raw/`. |
| `05_audit_dilist.py` | Audits the DILIst supplementary table. | Read-only over `data/raw/`. |
| `06_map_dilist.py` | Maps DILIst compounds to structures via PubChem. | Network access required. |
| `28_audit_dataset_curation.py` | Full provenance, curation, duplicate, label and sorting audit for hERG-Karim. Produces `results/publication_benchmark_v1/curation/`. | Read-only. |
| `29_audit_splits.py` | Audits the five frozen scaffold partitions for leakage and replicate independence. | Read-only. |

### Features

| Script | What it does | Notes |
|---|---|---|
| `07_generate_features.py` | Generates ECFP4-2048 fingerprints, 14 RDKit 2D descriptors, Chemprop and Molformer inputs for the frozen hERG-Karim dataset. | Reads the frozen tables without modifying them. |
| `21_generate_classical_features.py` | Generates isolated ECFP4, RDKit 2D and MACCS feature stores. | Separate stores so each representation can be ablated independently. |

### Classical modelling

| Script | What it does | Notes |
|---|---|---|
| `08_train_classical_baselines.py` | Tunes and evaluates the classical hERG-Karim baselines. Supports `--pilot`. | Writes to `results/herg_karim/`. |
| `20_run_classical_cv_timing_pilot.py` | Bounded, training-only grouped-CV timing pilot. | Exits with code 2 when the time budget is exhausted. |
| `22_select_classical_models.py` | Selects classical settings using training-only scaffold-grouped CV. | No validation or test labels. |
| `23_lock_classical_validation.py` | Fits CV-selected models and locks validation calibration settings. | Writes the selection lock. |
| `24_evaluate_locked_classical_models.py` | Evaluates locked classical models on the frozen test sets. | **The only script that reads test labels.** Run once, after the lock exists. |
| `25_calculate_grouped_cv_f1.py` | Replays selected completed grouped-CV candidates for a fixed-threshold F1 report. | Referenced by `tests/test_grouped_cv_f1_replay_script.py`. |
| `25_run_secondary_classical_cv.py` | Grouped-CV selection for the secondary hERG and DILI datasets. | Secondary scope. |
| `26_analyze_grouped_cv_f1.py` | Reproduces out-of-fold grouped-CV predictions and summarises fixed-threshold F1. | |
| `26_run_classical_benchmark_v2.py` | Isolated, cached-feature grouped-CV classical benchmark v2. | Resumable. |
| `27_run_classical_stage_a.py` | Stage A of the publication classical benchmark: completes every model family on the primary representation. | |
| `30_run_classical_tiered.py` | Tiered classical benchmark driver: eight model families × seven representations × five partitions. | **The long-running driver.** Resumable. |
| `30b_run_classical_tiered_parallel.py` | Runs one classical tier with one worker process per frozen partition. | Parallel driver for `30`. |

### Quantum modelling

| Script | What it does | Notes |
|---|---|---|
| `10_quantum_smoke_test.py` | Minimal Qiskit circuit smoke test. | Historical. |
| `11_fidelity_quantum_pilot.py` | Locked two-phase hERG-Karim fidelity-kernel pilot. | |
| `12_vqc_pilot.py` | Matched four-qubit VQC SLSQP pilot. | Runs in the quantum environment. |
| `13_trainable_fidelity_pilot.py` | Matched two-phase trainable fidelity-kernel pilot. | |
| `14_vqc_optimizer_pilot.py` | Matched VQC pilot comparisons for SLSQP, COBYLA and SPSA. | |
| `15_generate_quantum_benchmark_report.py` | Generates a unified report from the completed matched quantum pilot artefacts. | |
| `16_generate_qm_descriptors.py` | Generates a small, train-only GFN2-xTB descriptor feasibility pilot. | Needs an xTB build; refuses to overwrite an existing output directory. |
| `17_train_qm_qrc.py` | Runs a fixed-reservoir hERG pilot on the matched fidelity-pilot molecules. | |
| `18_generate_qm_descriptor_coverage.py` | Generates train-only-sampled xTB coverage plus frozen validation and test features. | |
| `19_recover_qm_descriptors.py` | Recovers only failed xTB descriptors using deterministic alternative conformers. | |
| `31_benchmark_quantum_kernel.py` | Quantum kernel SVM benchmark comparing PennyLane fidelity kernels against the classical RBF and Tanimoto kernels. | |
| `32_benchmark_vqc.py` | Systematic PennyLane hybrid VQC benchmark sweeping the axes required by the benchmark protocol. | |
| `38_compare_vqc_encodings.py` | Controlled comparison of the VQC input encodings. | This is the experiment that isolated the summation-encoding defect. |

### Perturbation, ensembles and learning curves

| Script | What it does | Notes |
|---|---|---|
| `33_run_perturbation_experiments.py` | Perturbation experiments across three independent axes: parameter perturbation, input perturbation and quantum noise. | |
| `34_run_ensembles.py` | Quantum-classical ensemble experiments. | |
| `35_run_learning_curves.py` | Learning curves at training-set sizes 256, 512, 1024 and 2048. | |

### Evaluation, locking and reporting

| Script | What it does | Notes |
|---|---|---|
| `36_build_publication_deliverables.py` | Assembles the `results/publication_benchmark_v1/` package. | |
| `39_generate_publication_report.py` | Generates the publication benchmark report from the results that actually exist. | |
| `40_run_locked_evaluation.py` | Paired statistical comparisons and model-selection optimism. | Produces `results/publication_benchmark_v1/statistics/`. |
| `41_audit_external_overlap.py` | Overlap audit between the external hERG set and the hERG-Karim benchmark. | |
| `42_lock_model_selection.py` | Locks the model-selection decision before any test label is read. | Writes `MODEL_SELECTION_LOCK.json`. **Must run before any test evaluation.** |
| `43_generate_resume_report.py` | Generates the consolidated progress report for the resumed hERG benchmark. | |

### Sub-directories

| Directory | Contents | Key entry point |
|---|---|---|
| `qere_herg/` | The QERE-hERG expanded-cohort experiment: locked 512-train / 869-validation cohorts, the VQC fast-improvement experiment and its report generator. | `qere_herg/11_run_fast_improvement.py` — see `experiments/qere_herg/qml_fast_improvement_v1/`. |
| `qm_hybrid/` | QM-hybrid VQC validation, learning-curve screen, batched-execution and gradient validation. | `qm_hybrid/train_vqc_validation.py` |
| `herg_ltn/` | hERG-LTN / UnihERG_DB reconstruction, identity verification and external benchmark audit. | `herg_ltn/reconstruct_unigherg_dataset.py` |
| `probes/` | One-off diagnostic probes. Not part of any pipeline. | See `probes/README.md`. |

### Unnumbered helper scripts

| Script | Purpose |
|---|---|
| `calculate_grouped_cv_f1.py` | Shared grouped-CV F1 helper. |
| `analyze_herg_classical_quantum_representations.py` | Cross-representation comparison helper. |
| `generate_overall_progress_pdf.py` | Builds the overall progress PDF in `paper/progress_reports/`. |
| `generate_pennylane_qrc_pilot_features.py` | Generates PennyLane QRC pilot features. |
| `pennylane_hybrid_vqc.py` | Standalone PennyLane hybrid VQC driver. |
| `pennylane_qrc_parity.py` | Validates PennyLane QRC feature parity against Qiskit. |
| `validate_pennylane_qrc_depths.py` | Validates QRC parity at 2, 4 and 6 encoding layers. |
| `inspect_classical_models.py` | Interactive inspection of the classical model registry. |
| `inspect_f1_pipeline.py` | Interactive inspection of the F1 pipeline. |

---

## General rules for writing a new script

1. Read the frozen data; never modify `data/processed/` or `data/splits/`.
2. Write only to a new designated output directory.
3. Configure paths and seeds in `configs/`, not hard-coded in the script.
4. Put reusable logic in `src/qktox/` and cover it with a test in `tests/`.
5. Record the runtime and package versions in the output manifest.
6. Never read test labels except through the locked-evaluation path.
7. Print a concise summary and exit non-zero on failure.
