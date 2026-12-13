# `src/qktox/` — the library

36 importable modules. The package resolves from the repository root in
development mode, so `import qktox.<module>` works from any script under
`scripts/`.

---

## What this directory contains

| Group | Modules | What they do |
|---|---:|---|
| **Data and curation** | `curate.py`, `splits.py`, `audit.py`, `external_data.py`, `benchmark_datasets.py` | Standardisation, the scaffold splits, the read-only audit, the external cohort, the dataset registry. |
| **Features** | `feature_generation.py`, `classical_features.py`, `qm_descriptors.py`, `qm_descriptor_recovery.py` | ECFP4/RDKit/MACCS generation, the GFN2-xTB descriptors and their recovery. |
| **Classical ML** | `classical_benchmark.py`, `classical_v2.py`, `classical_cv.py`, `classical_evaluation.py`, `classical_f1_analysis.py`, `classical_locking.py`, `classical_secondary.py`, `baselines.py`, `kernels.py` | The tiered benchmark, the grouped CV, the metric bundle, the selection lock, the F1 replay, the Tanimoto kernel. |
| **Quantum ML** | `pennylane_vqc.py`, `pennylane_kernel.py`, `projected_quantum.py`, `quantum_pilot.py`, `quantum_reservoir.py`, `trainable_kernel.py`, `vqc.py`, `perturbation.py` | The VQC specification and circuits, the fidelity kernels, the reservoir, the perturbation axes. |
| **QML fast-improvement track** | `qml_fast_train.py`, `qml_fast_improvement.py` | The fast training loop, the four perturbation regimes, the head refit, the threshold locking. |
| **QERE-hERG track** | `qere_herg.py`, `qere_expanded.py`, `qere_expanded_v3.py` | The expanded QERE-hERG stages and the matched-input pilots. |
| **QM-QRC track** | `qm_qrc.py` | The QM descriptor feature columns and the quantum reservoir readout. |
| **Statistics** | `statistics.py`, `novelty.py` | DeLong's test, the paired and scaffold bootstraps, partition stability, the novelty bins. |
| **Reporting** | `visualization.py` | The scientific figures. |

---

## The important modules

| Module | Why it matters |
|---|---|
| `curate.py` | The 8-step standardisation chain and the `groupby(sort=True)` ordering that the frozen split indices depend on. |
| `splits.py` | The scaffold-disjoint split construction, including the molecule-specific group for the 17 acyclic molecules. |
| `classical_v2.py` | The benchmark runner core. `_load_inputs` verifies the feature/descriptor/QM alignment and **aborts** on a mismatch. |
| `classical_evaluation.py` | `binary_metrics` — the single definition of every metric, so no two experiment families can differ in how they define one. |
| `classical_locking.py` | The model-selection lock, written before any test label is read. |
| `pennylane_vqc.py` | `VQCSpec` — the dataclass that configures qubits, layers, encoding, gates, entanglement, readout and optimiser. |
| `pennylane_kernel.py` | The fidelity kernels, including the complex-dtype preservation and the `HKH` double centring. |
| `qml_fast_train.py` | The fast training loop, the four perturbation regimes and the consistency penalty. |
| `perturbation.py` | The three perturbation axes, including the binary-fingerprint refusal. |
| `statistics.py` | DeLong's test on **placement values** (not mid-ranks), the paired bootstrap and the scaffold-grouped bootstrap. |

---

## Design constraints

### Lazy imports of `yaml` and `rdkit`

The quantum environment (`.venv-pennylane`) has **neither `yaml` nor `rdkit`**.
Any module shared between the classical and quantum stacks must therefore
import both **lazily** — inside the function that needs them — not at module
import time. A module-level import of either breaks every quantum script.

### No scientific algorithm is changed for convenience

The modules implement the protocol as written. Where a procedure was
corrected, the correction is in the code and the superseded behaviour is
archived in `results/`, not silently replaced.

---

## Inputs

| Input | Where it comes from |
|---|---|
| `data/processed/herg_karim.csv` | The frozen curated table. Never edited or regenerated. |
| `data/splits/herg_karim_scaffold.json` | The five frozen splits. Positional indices into the curated CSV. |
| `data/processed/features/` | The cached feature matrices, checksummed against the manifest. |

Every loader that reads a cached artefact checks its alignment against the
curated row order and aborts on a mismatch.

---

## Expected outputs

The library writes to `results/`, never to `data/`. The output schema for
per-molecule predictions is exactly three columns:

```
mol_id,y_true,p_pred
```

---

## How to resume

The library itself is stateless — it is the scripts that own the checkpoints.
Every stage caches its output and verifies the cache identity on re-run
rather than recomputing:

| Stage | Cache identity |
|---|---|
| Features | The feature manifest checksum. |
| QM descriptors | Schema version, RDKit version, xTB version, executable hash, GFN2-parameter hash, method, geometry method, seed, optimisation level. |
| Classical benchmark | A checkpoint per (model, representation, candidate, split, fold). |
| VQC training | A checkpoint per configuration. |

---

## Tests

The library is covered by 29 test modules in [`../../tests/`](../../tests/README.md):

```bash
.venv/Scripts/python.exe -m pytest -q
```

---

Related: [`../../docs/repository_structure.md`](../../docs/repository_structure.md) ·
[`../../docs/feature_engineering.md`](../../docs/feature_engineering.md) ·
[`../../docs/quantum_methods.md`](../../docs/quantum_methods.md) ·
[`../../docs/evaluation_and_metrics.md`](../../docs/evaluation_and_metrics.md)
