# `tests/` — the test suite

29 test modules. Run them from the repository root:

```bash
.venv/Scripts/python.exe -m pytest -q
```

Expected result:

```
124 passed, 2 skipped, 4 warnings
```

`pytest.ini` sets `testpaths = tests`. `make test` is the shorthand.

---

## What this directory contains

| Area | Modules |
|---|---|
| **Data and curation** | `test_curate.py`, `test_audit.py`, `test_benchmark_datasets.py`, `test_external_data.py` |
| **Features** | `test_feature_generation.py`, `test_classical_features.py`, `test_qm_descriptors.py`, `test_qm_descriptor_recovery.py`, `test_generate_qm_descriptors_script.py`, `test_generate_qm_descriptor_coverage_script.py` |
| **Classical ML** | `test_classical_cv.py`, `test_classical_v2.py`, `test_classical_evaluation.py`, `test_classical_f1_analysis.py`, `test_classical_locking.py`, `test_classical_secondary.py`, `test_baselines.py`, `test_grouped_cv_f1_replay_script.py` |
| **Quantum ML** | `test_vqc.py`, `test_quantum_pilot.py`, `test_quantum_reservoir.py`, `test_qere_herg.py`, `test_qere_expanded.py`, `test_qere_expanded_v2.py`, `test_qere_expanded_v3.py`, `test_qm_qrc.py`, `test_herg_ltn_data_audit.py` |
| **Reporting** | `test_visualization.py` |

`tests/qm_hybrid/` holds the QM-hybrid track's tests.

---

## The important tests

| Test | What it protects |
|---|---|
| `test_classical_v2.py::test_training_only_scaler_and_sparse_input` | That the scaler is fitted on training rows only and that sparse input is handled. |
| `test_classical_evaluation.py` | The metric bundle — the single definition of every metric. |
| `test_classical_locking.py` | The selection lock and the eligible-candidate rule. |
| `test_curate.py` | The standardisation chain, the duplicate levels, the conflicting-label removal and the `parent_key` ordering. |
| `test_qm_descriptors.py` | The xTB parser, including the `|LUMO − HOMO − gap| ≤ 0.02` consistency check and the finiteness check. |
| `test_quantum_reservoir.py` | The Qiskit ↔ PennyLane feature parity. |
| `test_herg_ltn_data_audit.py` | The hERG-LTN data audit and its script path resolution. |
| The six script-level tests | That the runners still work end to end at their current paths. |

---

## The six script-path couplings

Six test modules resolve script paths at runtime. This is why the numbered
`scripts/` were **not** reorganised into subdirectories:

| Test module | Lines |
|---|---|
| `tests/test_grouped_cv_f1_replay_script.py` | 10–11 |
| `tests/test_qere_expanded_v2.py` | 39, 45 |
| `tests/test_qere_expanded_v3.py` | 8, 70 |
| `tests/test_herg_ltn_data_audit.py` | 7 |
| `tests/test_generate_qm_descriptor_coverage_script.py` | 11 |
| `tests/test_generate_qm_descriptors_script.py` | 11 |

Moving the scripts would break these, and rewriting the tests to point
elsewhere would break the experiments they verify. See
[`../docs/repository_structure.md`](../docs/repository_structure.md#why-the-numbered-scripts-were-not-reorganised-into-subdirectories).

---

## The two skips

The two skipped tests are environment-dependent: they require the quantum
stack or an external executable that is not present in every environment. Run
the quantum-dependent ones with the PennyLane environment if you need them.

---

## Requirements

Only the primary environment is needed:

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

`pytest==9.1.1` is pinned in `requirements.txt`.

---

## Rules

- **Do not alter a scientific algorithm to make a test pass.** If a test
  fails, find out why the behaviour changed and fix the justified issue only.
- **Do not install or upgrade packages** to make a test pass.
- Tests must not read the frozen test-partition labels.

---

Related: [`../src/qktox/README.md`](../src/qktox/README.md) ·
[`../scripts/README.md`](../scripts/README.md) ·
[`../docs/reproducibility.md`](../docs/reproducibility.md)
