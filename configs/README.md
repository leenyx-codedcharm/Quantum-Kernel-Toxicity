# `configs/` — configuration

15 YAML files (plus one requirements lock). Each names the candidates, splits,
features or quantum specification for one stage of the pipeline.

---

## What this directory contains

| File | Purpose |
|---|---|
| `data.yaml` | The dataset, the novelty bins (`[0.0, 0.4, 0.6, 1.0]`) and the split parameters. |
| `features.yaml` | The feature-generation settings. |
| `classical_baselines.yaml` | The original baseline configurations. |
| `classical_benchmark.yaml` | **The 12-candidate grid** and its deterministic Cartesian ordering. |
| `classical_benchmark_v2.yaml` | The v2 representation list and the tier plan. |
| `pennylane_requirements_lock.txt` | The pinned PennyLane dependency set. |
| `qm_descriptors_pilot.yaml` | The 32-molecule GFN2-xTB feasibility pilot. |
| `qm_qrc_pilot.yaml` | The QM-QRC structural pilot. |
| `qm_descriptor_coverage_1024.yaml` | The 9,780-molecule coverage plan across all five splits. |
| `qm_descriptor_recovery.yaml` | The deterministic recovery of failed xTB calculations. |
| `quantum_fidelity_pilot.yaml` | The fidelity-kernel pilot. |
| `trainable_fidelity_pilot.yaml` | The trainable fidelity-kernel pilot. |
| `vqc_pilot.yaml` | The VQC pilot. |
| `vqc_optimizer_pilot.yaml` | The VQC optimiser pilot. |
| `qm_hybrid/` | The QM-hybrid track configurations. |

---

## The important files

### `classical_benchmark.yaml`

This file defines the **12 candidate configurations per (model, representation,
split)** and their **deterministic Cartesian ordering**. Two rules depend on
it:

1. **Equal budget.** Every model family receives exactly 12 candidates per
   representation per split. A family is not advantaged by having been
   searched harder.
2. **Deterministic tie-breaking.** Ties in mean training-CV AUROC are broken
   by the earliest configured candidate, and the model-selection lock breaks
   them by the lower candidate index.

### `data.yaml`

Holds the **fixed novelty bins**: familiar `[0.0, 0.4]`, intermediate
`(0.4, 0.6]`, novel `(0.6, 1.0]`. These are registered in the pre-registered
protocol and must not be changed.

### `qm_descriptor_coverage_1024.yaml`

The coverage plan for the GFN2-xTB descriptors. It records the exact molecule
IDs and partition memberships for all five splits, with nested prefixes of
64/128/256/512/1,024 training molecules.

---

## Required inputs

The configs reference the frozen curated dataset and the frozen split file:

- `data/processed/herg_karim.csv`
- `data/splits/herg_karim_scaffold.json`

Neither may be edited or regenerated.

---

## Expected outputs

A config is **read-only input** to a script. It produces no artefact of its
own — the script writes the manifest that records the config it used, for
example `results/publication_benchmark_v1/perturbation/perturbation_manifest.json`.

---

## How to resume

Configs are declarative and hold no state. Re-running a script re-reads its
config and resumes from the checkpoints the script maintains. Changing a
config mid-way through a tier means the completed checkpoints no longer
correspond to the same configuration, so the affected tier must be re-run
into a **new output directory** rather than resumed in place.

---

## Conventions

| Kind | Convention |
|---|---|
| File names | `snake_case.yaml` |
| Structure | Nested mappings keyed by stage, then by model or representation |
| Candidate ordering | Explicit — the order in the file *is* the tie-break order |
| Paths | Repository-relative, forward slashes, so the configs work on any platform |

---

Related: [`../docs/benchmark_protocol.md`](../docs/benchmark_protocol.md) ·
[`../docs/classical_methods.md`](../docs/classical_methods.md) ·
[`../docs/feature_engineering.md`](../docs/feature_engineering.md) ·
[`../scripts/README.md`](../scripts/README.md)
