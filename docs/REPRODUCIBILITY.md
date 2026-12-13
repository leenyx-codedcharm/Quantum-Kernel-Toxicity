# Reproducibility

This document describes how to install the project, run it, and verify that a
run reproduces the published numbers.

---

## General rules

These apply to every experiment in this repository.

1. Use the frozen dataset and scaffold split files already present in the
   project.
2. Preserve molecule IDs and row-order checks.
3. Fit preprocessing on training data only.
4. Select models and thresholds on validation data only.
5. Evaluate test data only after recording a selection lock.
6. Do not overwrite completed experiment directories.
7. Preserve configuration files, random seeds, manifests, checksums, and
   prediction files.

---

## The five environments

The project runs in **five separate virtual environments**, all on Python
**3.11.9**. They are separate because the RDKit and quantum dependency sets
resolve differently in a single interpreter.

| Environment | Purpose | Key packages |
|---|---|---|
| `.venv` | **Primary.** Data, curation, features, classical benchmark, tests. | numpy 2.4.6, pandas 3.1.0, rdkit 2026.9.1, scikit-learn 1.9.1, lightgbm 4.6.0, PyTDC 0.4.1, PyYAML 6.0.3, matplotlib 3.11.2, joblib 1.6.0, pytest 9.1.1 |
| `.venv-pennylane` | **Primary quantum.** PennyLane VQC, kernels, reservoir, QML experiments. | pennylane 0.45.1, pennylane_lightning 0.45.0, autograd 1.8.0, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1 |
| `.venv-quantum` | Legacy Qiskit experiments. | qiskit and its dependency set |
| `.venv-rdkit2026` | RDKit-version-pinned runs for cross-version comparison. | rdkit 2026.9.1 |
| `.venv-report` | Report and figure generation. | matplotlib, pandas, jinja2 |

> **The quantum environment lacks `yaml` and `rdkit`.** Shared modules
> therefore **import `yaml` and `rdkit` lazily** — inside the functions that
> need them — rather than at module import time. A module-level import of
> either would break every quantum script in that environment. This is a
> deliberate design constraint, not an accident.

The full PennyLane dependency set is pinned in
`configs/pennylane_requirements_lock.txt`.

---

## Installation

```bash
# From the repository root.
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

The quantum environment is created the same way, with the PennyLane lock
file:

```bash
python -m venv .venv-pennylane
.venv-pennylane/Scripts/python.exe -m pip install --upgrade pip
.venv-pennylane/Scripts/python.exe -m pip install -r configs/pennylane_requirements_lock.txt
```

**Do not install packages into an existing environment to make a script
work.** The environment split exists precisely so that the dependency sets
stay resolvable. If a script needs a package that is missing, the fix is to
use the environment that has it.

---

## Running the tests

```bash
.venv/Scripts/python.exe -m pytest -q
```

The expected result is:

```
124 passed, 2 skipped, 4 warnings
```

The two skips are environment-dependent (they require the quantum stack or an
external executable). `pytest.ini` sets `testpaths = tests`.

`Makefile` provides the shorthand:

```bash
make test        # pytest -q
make data        # download → curate → splits
```

---

## The frozen-data contract

Two artefacts are frozen and their SHA-256 hashes are recorded:

| Artefact | SHA-256 |
|---|---|
| `data/processed/herg_karim.csv` | `33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c` |
| `data/splits/herg_karim_scaffold.json` | `9445819e21204de914fad5252a6a5db8c6c0d83c17e29c455cbed6ce85335ba3` |

The split files store **positional indices into the curated CSV**, so they
are valid *only* against the curated CSV with that hash. The dataset and the
splits must always be used together.

Both hashes are recorded in
`results/publication_benchmark_v1/curation/data_sorting_manifest.json`, which
also records the ordering rule, the identifier chain and the label-sorting
audit.

> **Never edit, reorder or regenerate** `data/processed/herg_karim.csv` or
> `data/splits/herg_karim_scaffold.json`. They are research inputs.

---

## The pipeline, in order

```
01_download.py  →  02_curate.py  →  03_make_splits.py  →  07_generate_features.py
                                                                        ↓
                        16/18/19_generate_qm_descriptors.py (GFN2-xTB)
                                                                        ↓
                          21_generate_classical_features.py (ECFP4 / RDKit-all / MACCS)
                                                                        ↓
                                    30_run_classical_tiered.py  (the classical benchmark)
```

### Stage 1 — data

```bash
.venv/Scripts/python.exe scripts/01_download.py
.venv/Scripts/python.exe scripts/02_curate.py
.venv/Scripts/python.exe scripts/03_make_splits.py
```

**Inputs:** `data/raw/herg_karim.csv` (fetched by TDC).
**Outputs:** `data/processed/herg_karim.csv`, `data/splits/herg_karim_scaffold.json`.

**To resume:** re-running the download is idempotent — it verifies the raw
checksum against `data/raw/MANIFEST.json` and skips the download if the file
already matches. Curation and split creation are deterministic and can be
re-run from the raw table at any time.

### Stage 2 — features

```bash
.venv/Scripts/python.exe scripts/07_generate_features.py
.venv/Scripts/python.exe scripts/21_generate_classical_features.py
```

**Inputs:** the curated CSV and the frozen splits.
**Outputs:** `data/processed/features/hERG_Karim/` (ECFP4-2048, the 14 RDKit
descriptors, metadata, audit, manifest) and the isolated per-representation
stores.

**To resume:** the generation stage is cached and checksummed. Re-running it
verifies the cache identity rather than recomputing. The QM descriptors
(`scripts/16`, `18`, `19`) are cached by a composite identity — descriptor
schema version, RDKit version, xTB version, executable hash, GFN2-parameter
hash, method, geometry method, seed and optimisation level — so a cache hit
requires the *same* inputs and toolchain.

### Stage 3 — the classical benchmark

```bash
.venv/Scripts/python.exe scripts/30_run_classical_tiered.py
```

**Inputs:** the cached features, the curated CSV, the frozen splits, and
`configs/classical_benchmark_v2.yaml`.
**Outputs:** `results/publication_benchmark_v1/classical/tiers/`.

**To resume:** the tiered runner writes a checkpoint per fold and skips
folds that are already complete. `scripts/30b_run_classical_tiered_parallel.py`
runs the same tiers in parallel across partitions.

### Stage 4 — the quantum experiments

```bash
.venv-pennylane/Scripts/python.exe scripts/32_benchmark_vqc.py
.venv-pennylane/Scripts/python.exe scripts/31_benchmark_quantum_kernel.py
.venv-pennylane/Scripts/python.exe scripts/33_run_perturbation_experiments.py
```

**To resume:** the QML fast-improvement experiment
(`scripts/qere_herg/11_run_fast_improvement.py`) writes a checkpoint per
configuration into `experiments/qere_herg/qml_fast_improvement_v1/checkpoints/`
and skips completed configurations. The `--stage` flag selects which stage to
run.

### The existing hybrid VQC pilot

The selection phase uses training and validation data:

```powershell
.\.venv-pennylane\Scripts\python.exe .\scripts\pennylane_hybrid_vqc.py --phase select
```

The final pilot evaluation is a separate command:

```powershell
.\.venv-pennylane\Scripts\python.exe .\scripts\pennylane_hybrid_vqc.py --phase evaluate
```

Do not rerun selection in an existing output directory unless the script and
experiment configuration explicitly support a new, separate run.

Experiment-specific outputs are stored under
`results/quantum_benchmarks/herg_karim/pennylane_research/`. Each experiment
has a unique directory and retains its configuration, selection lock, metrics,
predictions, and runtime metadata.

---

## Seeds

Every experiment records its seed in its manifest.

| Seed | Used by |
|---|---|
| `42` | The perturbation benchmark (`perturbation_manifest.json`). |
| `20261118` | The fidelity-kernel pilot (train/validation/test samplers use `seed`, `seed+1`, `seed+2`). |
| `20261119` | The QM-QRC reservoir angle table and the classical reservoir control. |
| `20261120` | The GFN2-xTB geometry seed base. |
| `20260913` | The fixed projection matrix in the noisy-device circuit. |
| `20261201`, `20261202` | The QERE-hERG fast-improvement VQC seeds. |

The QM conformer seed is derived deterministically from
`sha256(f"{seed}:{molecule_id}:{smiles}")`, so the geometry for a given
molecule is reproducible regardless of the order in which molecules are
processed.

---

## Determinism

| Stage | Deterministic? | Notes |
|---|---|---|
| Curation | Yes | The row order is `pandas.groupby(sort=True)` on `parent_key`, which is independent of the label. |
| Splits | Yes | Frozen and hashed. |
| Feature generation | Yes | Cached and checksummed. |
| QM descriptors | Yes | Deterministic conformer seed; cached by composite identity. |
| Classical benchmark | Yes | Fixed fold construction; the candidate grid is a deterministic Cartesian product. |
| VQC training | Seeded, not bit-exact | Floating-point accumulation order on the quantum simulator differs between runs. This is why the VQC results are reported with a seed spread. |

---

## Verification checklist

| Check | Command | Expected |
|---|---|---|
| Test suite | `.venv/Scripts/python.exe -m pytest -q` | 124 passed, 2 skipped |
| Imports | `.venv/Scripts/python.exe -c "import qktox.curate, qktox.classical_v2, ..."` | no error |
| Config loading | parse every file in `configs/` | no parse error |
| CLI help | `.venv/Scripts/python.exe scripts/04_audit.py --help` | usage text |
| Dataset hash | recompute the SHA-256 of `data/processed/herg_karim.csv` | matches the manifest |
| Split hash | recompute the SHA-256 of `data/splits/herg_karim_scaffold.json` | matches the manifest |
| Feature alignment | the benchmark runner's own alignment check | passes, or the run aborts |

---

## Manifests and checksums

| File | Purpose |
|---|---|
| `data/raw/MANIFEST.json` | Source checksums and package versions at download time. |
| `data/processed/features/hERG_Karim/feature_manifest.json` | Feature provenance: input checksums, versions, descriptor names, split counts, curation accounting, identity discrepancies. |
| `results/publication_benchmark_v1/curation/data_sorting_manifest.json` | The row-order contract and the two frozen hashes. |
| `results/publication_benchmark_v1/manifests/REPRODUCIBILITY_MANIFEST.json` | Software versions, input checksums and output checksums for the publication benchmark. |
| `results/publication_benchmark_v1/statistics/MODEL_SELECTION_LOCK.json` | The recorded model-selection decision, written **before** any test label was read. |
| `results/publication_benchmark_v1/perturbation/perturbation_manifest.json` | The perturbation configuration, axes, scales and label-access policy. |
| `experiments/qere_herg/qml_fast_improvement_v1/VQC_RUN_MANIFEST.json` | The fast-improvement run configuration and completion status. |

---

## Paths in the documentation and code

Documentation uses **repository-relative paths** throughout. The single
machine-specific absolute path in the codebase is a report *string* in
`scripts/39_generate_publication_report.py`, which is written as a portable
token rather than a `D:\qk-tox` literal.

---

## Interpretation

Exact numerical agreement between Qiskit and PennyLane verifies implementation
parity for the tested circuits. It does not show that the quantum model
predicts better than a classical model.

---

## What is committed and what is not

**Committed:** source, tests, configs, documentation, the frozen split files,
all benchmark summary CSVs, all manifests, all lock files, the small
prediction tables and the QERE-hERG deliverables.

**Not committed:** the raw dataset (redistribution), the large feature
matrices, the xTB descriptor caches, the model checkpoints, the per-molecule
out-of-fold prediction dumps, and the virtual environments. These are
regenerable from the committed scripts and manifests, and each carries the
instructions needed to regenerate it.

---

Related: [benchmark_protocol.md](benchmark_protocol.md) ·
[dataset_and_curation.md](dataset_and_curation.md) ·
[../paper/protocol.md](../paper/protocol.md) ·
[../scripts/README.md](../scripts/README.md)
