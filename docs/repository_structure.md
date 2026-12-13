# Repository structure

This document is the map of the repository: what each directory contains, what
to run, and where the results live.

---

## The top level

```
qk-tox/
├── README.md              ← the project entry point
├── docs/                  ← the documentation set (this directory)
├── src/qktox/             ← the library: 36 modules
├── scripts/               ← 43 numbered runners + 4 subdirectories
├── tests/                 ← 29 test modules
├── configs/               ← 15 YAML configuration files
├── data/                  ← raw, processed and split data
├── experiments/           ← per-experiment deliverables and reports
├── results/               ← all experiment outputs
├── paper/                 ← the protocol, progress reports and the manuscript
├── docs/, requirements.txt, Makefile, pytest.ini
└── .venv*                 ← five local virtual environments (not committed)
```

---

## `src/qktox/` — the library

36 importable modules. `qktox` is installed in development mode, so the
package resolves from the repository root.

| Group | Modules |
|---|---|
| **Data and curation** | `curate.py`, `splits.py`, `audit.py`, `external_data.py`, `benchmark_datasets.py` |
| **Features** | `feature_generation.py`, `classical_features.py`, `qm_descriptors.py`, `qm_descriptor_recovery.py` |
| **Classical ML** | `classical_benchmark.py`, `classical_v2.py`, `classical_cv.py`, `classical_evaluation.py`, `classical_f1_analysis.py`, `classical_locking.py`, `classical_secondary.py`, `baselines.py`, `kernels.py` |
| **Quantum ML** | `pennylane_vqc.py`, `pennylane_kernel.py`, `projected_quantum.py`, `quantum_pilot.py`, `quantum_reservoir.py`, `trainable_kernel.py`, `vqc.py`, `perturbation.py` |
| **QML fast-improvement track** | `qml_fast_train.py`, `qml_fast_improvement.py` |
| **QERE-hERG track** | `qere_herg.py`, `qere_expanded.py`, `qere_expanded_v3.py` |
| **QM-QRC track** | `qm_qrc.py` |
| **Statistics** | `statistics.py`, `novelty.py` |
| **Reporting** | `visualization.py` |

> **Design constraint.** Modules shared between the classical and quantum
> environments import `yaml` and `rdkit` **lazily**. The quantum environment
> has neither, so a module-level import would break every quantum script.

---

## `scripts/` — the runners

**See [`../scripts/README.md`](../scripts/README.md) for the full
script-by-script index.** The taxonomy map lives there.

`scripts/` has four subdirectories:

| Subdirectory | Contents |
|---|---|
| `scripts/qere_herg/` | 16 runners for the QERE-hERG expanded track, `01_audit_inputs.py` … `12_generate_improvement_report.py`, plus four inspection helpers. |
| `scripts/qm_hybrid/` | 11 runners for the QM-hybrid track: cohort preparation, batched execution and gradient validation, learning curves, test evaluation, paired bootstrap. |
| `scripts/herg_ltn/` | 5 runners for the hERG-LTN replication track: the UnihERG_DB audit, the reconstruction, the external-benchmark audit and the identity verification. |
| `scripts/probes/` | 17 one-off diagnostic probes, moved out of the numbered namespace. Each is documented in `scripts/probes/README.md`. |

### Why the numbered scripts were not reorganised into subdirectories

The suggested layout for this project grouped `scripts/` into
`classical/`, `quantum/`, `data/`, `evaluation/` and `reporting/`. **That was
not done, deliberately.**

Two independent couplings make the move unsafe:

1. **15 distinct script paths are recorded inside `results/` and
   `experiments/` manifests.** Moving a script silently invalidates the
   provenance of every artefact that names it — the manifest would point at a
   path that no longer exists.

2. **Six test modules resolve script paths at runtime:**

   | Test module | Lines |
   |---|---|
   | `tests/test_grouped_cv_f1_replay_script.py` | 10–11 |
   | `tests/test_qere_expanded_v2.py` | 39, 45 |
   | `tests/test_qere_expanded_v3.py` | 8, 70 |
   | `tests/test_herg_ltn_data_audit.py` | 7 |
   | `tests/test_generate_qm_descriptor_coverage_script.py` | 11 |
   | `tests/test_generate_qm_descriptors_script.py` | 11 |

   Moving the scripts breaks these tests, and rewriting the tests to point
   elsewhere would break the experiments they verify.

`paper/protocol.md`, the root README, the `Makefile` and `docs/` all reference
the current paths as well.

**The resolution:** `scripts/` keeps its numbered layout, and
`scripts/README.md` becomes the **authoritative taxonomy map** — which
numbers belong to which research track, what each script consumes and
produces. The deviation from the suggested layout is recorded here, as the
brief requires ("Preserve existing paths where moving them would break
experiment reproducibility").

The only scripts that were moved are the 17 `scripts/_tmp_*.py` probes, which
were verified to be referenced by **no** manifest, result, document, paper file
or test.

---

## `tests/` — the test suite

29 test modules, run with `pytest -q` from the repository root.
`pytest.ini` sets `testpaths = tests`.

```
.venv/Scripts/python.exe -m pytest -q
# → 124 passed, 2 skipped, 4 warnings
```

The suite covers curation, splits, feature generation, the classical
benchmark and evaluation, the statistical tests, the QERE-hERG track, the
quantum modules, the QM-QRC track and the QM descriptor recovery, plus six
script-level tests that execute a runner end to end.

---

## `configs/` — configuration

15 YAML files. Each names the candidates, splits, features or quantum
specification for one stage.

| File | Purpose |
|---|---|
| `data.yaml` | The dataset, the novelty bins and the split parameters. |
| `features.yaml` | The feature-generation settings. |
| `classical_baselines.yaml` | The original baseline configurations. |
| `classical_benchmark.yaml` | The 12-candidate grid and its deterministic ordering. |
| `classical_benchmark_v2.yaml` | The v2 representation list and the tier plan. |
| `pennylane_requirements_lock.txt` | The pinned PennyLane dependency set. |
| `qm_descriptors_pilot.yaml`, `qm_qrc_pilot.yaml`, `qm_descriptor_coverage_1024.yaml`, `qm_descriptor_recovery.yaml` | The GFN2-xTB stages. |
| `quantum_fidelity_pilot.yaml`, `trainable_fidelity_pilot.yaml` | The fidelity-kernel pilots. |
| `vqc_pilot.yaml`, `vqc_optimizer_pilot.yaml` | The VQC pilots. |
| `qm_hybrid/` | The QM-hybrid configurations. |

---

## `data/` — inputs and derived data

| Path | Contents | Committed? |
|---|---|---|
| `data/raw/` | The TDC-downloaded source tables, with `MANIFEST.json`. | **No** — redistribution. |
| `data/processed/` | The curated tables (`herg_karim.csv`, `herg.csv`, `dili.csv`) and the curation logs. | `herg_karim.csv` and the split file **yes**; the others where small. |
| `data/processed/features/` | The cached feature matrices (ECFP4-2048, the 14 descriptors, MACCS). | **No** — large and regenerable. |
| `data/splits/` | `herg_karim_scaffold.json` — the five frozen splits. | **Yes** — frozen and hashed. |

> The curated CSV and the split file are **research inputs**. Never edit,
> reorder or regenerate them. Their SHA-256 hashes are recorded in
> `results/publication_benchmark_v1/curation/data_sorting_manifest.json`.

---

## `docs/` — the documentation set

| File | Content |
|---|---|
| [`research_overview.md`](research_overview.md) | The plain-English research framing and the honest contribution statement. |
| [`dataset_and_curation.md`](dataset_and_curation.md) | The dataset, the 8-stage cleaning flow, the IC50 caveat, the five splits. |
| [`data_dictionary.md`](data_dictionary.md) | Every column of every table, read from the actual files. |
| [`feature_engineering.md`](feature_engineering.md) | The seven representations, selection, scaling, training-only preprocessing. |
| [`classical_methods.md`](classical_methods.md) | The nine model families, both result tables, the lock, what was not evaluated. |
| [`quantum_methods.md`](quantum_methods.md) | The PennyLane stack, the three VQC corrections, the kernel work, the readout reversal. |
| [`perturbation_methods.md`](perturbation_methods.md) | The four perturbation axes, the consistency penalty, the shot-matched baseline fix. |
| [`benchmark_protocol.md`](benchmark_protocol.md) | The protocol, the label-access policy, what is and is not registered as primary. |
| [`evaluation_and_metrics.md`](evaluation_and_metrics.md) | Every metric, the threshold problem, the statistical tests. |
| [`reproducibility.md`](reproducibility.md) | The five environments, the frozen hashes, the resume commands. |
| [`results_summary.md`](results_summary.md) | The headline table and the pointer to the results index. |
| [`limitations.md`](limitations.md) | What this project has **not** established. |
| [`repository_structure.md`](repository_structure.md) | This file. |
| [`README.md`](README.md) | The index of this directory. |

Four further documents live here and are specific to the hERG-LTN replication
track: `HERG_LTN_BENCHMARK_AUDIT.md`, `HERG_LTN_DATA_AUDIT.md`,
`HERG_LTN_DATA_RECONSTRUCTION.md`, `PENNYLANE_MIGRATION.md`. Two older
status documents, `PROJECT_OVERVIEW.md` and `RESEARCH_PROGRESS.md`, are kept
for history.

---

## `experiments/` — per-experiment deliverables

Each experiment keeps its configuration, its predictions and its report
together, so that a result and its provenance travel as a unit.

| Directory | Contents |
|---|---|
| `experiments/qere_herg/qml_fast_improvement_v1/` | The QML fast-improvement deliverables: `VQC_IMPROVEMENT_REPORT.md`, the optimisation, loss, perturbation, threshold and classical-comparison CSVs, the training history, the run manifest, plus `checkpoints/`, `logs/` and `predictions/`. |
| `experiments/qere_herg/expanded_v1/`, `expanded_v2/`, `expanded_v3/`, `pilot/`, `features_v2/` | The earlier expanded QERE-hERG stages. |
| `experiments/qere_herg/reports/` and `configs/` | The stage reports and the stage configurations. |
| `experiments/herg_ltn_replication/` | The hERG-LTN replication track. Its `data/` directory is **not committed** (licensed source tables). |

---

## `results/` — all experiment outputs

**See [`../results/README.md`](../results/README.md) for the index and
[`../results/benchmark_summaries/RESULTS_INDEX.md`](../results/benchmark_summaries/RESULTS_INDEX.md)
for the per-experiment table.**

| Directory | Contents |
|---|---|
| `results/publication_benchmark_v1/` | The main benchmark: `curation/`, `classical/`, `split_audit/`, `statistics/`, `manifests/`, `data_audit/`, `external_validation/`, `perturbation/`, `quantum_kernel/`, `quantum_vqc/`, `ensembles/`, `learning_curves/`, `figures/`, `reports/`, `logs/`. |
| `results/quantum_benchmarks/` | The quantum experiment outputs, including the PennyLane research tree and the QM descriptor caches. |
| `results/qere_herg/` | The QERE-hERG outputs. |
| `results/herg_ltn_replication/` | The hERG-LTN replication outputs. |
| `results/paper_replication/` | The paper-facing replication runs. |
| `results/classical_baselines/`, `results/herg_karim/` | The earlier baseline runs. Historical reference. |
| `results/reports/` | Curated research tables and progress reports. |
| `results/visualizations/` | Generated scientific figures. |
| `results/targeted_classical_optimization_v1/` | The targeted classical optimisation track. |

The large regenerable caches — the xTB descriptor caches, the model
checkpoints and the per-molecule out-of-fold prediction dumps — are excluded
from the commit by `.gitignore` and regenerated by the committed scripts.

---

## `paper/` — the protocol and the manuscript

| Path | Contents |
|---|---|
| `paper/protocol.md` | The **pre-registered protocol**, with the dated addenda. This is the authoritative record of what was registered before what. |
| `paper/progress_reports/` | The dated progress reports. |
| `paper/quantum_benchmark/` | The LaTeX manuscript: `main.tex`, `references.bib`, `sections/`. |

---

## Naming conventions

| Kind | Convention | Example |
|---|---|---|
| Scripts | `NN_verb_noun.py`, zero-padded, in pipeline order | `30_run_classical_tiered.py` |
| Modules | `snake_case.py` | `classical_evaluation.py` |
| Tests | `test_<subject>.py` | `test_classical_cv.py` |
| Configs | `snake_case.yaml` | `classical_benchmark_v2.yaml` |
| Docs | `snake_case.md` | `evaluation_and_metrics.md` |
| Result tables | `UPPER_SNAKE.csv` for fixed artefacts, `snake_case.csv` for generated tables | `MODEL_SELECTION_LOCK.json` |

**Result directories are never overwritten.** A corrected run goes to a new
directory, and the superseded one is moved to an `archive_<reason>_<date>/`
subdirectory rather than deleted. This is why the perturbation track carries
three archives.

---

Related: [`../README.md`](../README.md) ·
[`../scripts/README.md`](../scripts/README.md) ·
[`../results/README.md`](../results/README.md) ·
[`benchmark_protocol.md`](benchmark_protocol.md) ·
[`reproducibility.md`](reproducibility.md)
