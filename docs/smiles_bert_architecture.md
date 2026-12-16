# SMILES-BERT hybrid pipeline — architecture

How the pipeline is put together, what each piece refuses to do, and where the
boundaries are. For *what it found* see
[`smiles_bert_hybrid_pipeline.md`](smiles_bert_hybrid_pipeline.md); for *how to
run it* see the reproduction section there.

---

## The shape of it

```
                        data/processed/herg_karim.csv   (10,824 rows, frozen order)
                        data/splits/herg_karim_scaffold.json  (scaffold_r0 positions)
                                    │
                                    ▼
                        experiments/qere_herg/expanded_v1/data/
                          cohort_512_scaffold_r0.npz   (512 train / 869 val)
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        │  mol_id = f"herg_karim_{row_index:06d}"               │
        │  (derived from the curated row POSITION, never stored)│
        └───────────────────────────┬───────────────────────────┘
                                    ▼
   ┌────────────────────────────────────────────────────────────────┐
   │  ENCODER ENVIRONMENT (.venv-smilesbert: torch + transformers)  │
   │                                                                │
   │  tokenizer.py    RDKit verify (never re-canonicalise)          │
   │                  byte-level BPE, max_length 510                │
   │        │                                                       │
   │        ▼                                                       │
   │  encoder.py      frozen RoBERTa, eval(), inference_mode()      │
   │        │         add_pooling_layer=False  (see below)          │
   │        ▼                                                       │
   │  pooling.py      CLS | masked mean (padding excluded)          │
   │        │                                                       │
   │        ▼                                                       │
   │  embedding_cache.py   resumable, checksummed, ID-verified      │
   │        │              → results/.../cache/  (git-ignored)      │
   │        ▼                                                       │
   │  projection.py   TrainOnlyProjection (fit on TRAIN only)       │
   │        │         scaler + PCA/ANOVA + angle map, all inside    │
   │        ▼                                                       │
   │  features/*.npz  train, validation, train_angles,              │
   │                  validation_angles, mol_ids, labels            │
   └────────────────────────────┬───────────────────────────────────┘
                                │  the SAME .npz files
            ┌───────────────────┴───────────────────┐
            ▼                                       ▼
   ┌─────────────────────────┐            ┌─────────────────────────┐
   │ CLASSICAL (.venv)       │            │ QUANTUM (.venv)         │
   │                         │            │                         │
   │ classical.py            │            │ quantum.py              │
   │   full  (768-D)         │            │   reduced × 1 scalar    │
   │   reduced (4/8/16-D)    │            │   → angles              │
   │                         │            │   → pennylane_vqc       │
   │                         │            │   → overlap | sigmoid   │
   └────────────┬────────────┘            └────────────┬────────────┘
                └───────────────────┬──────────────────┘
                                    ▼
   ┌────────────────────────────────────────────────────────────────┐
   │  evaluation.py   metrics, thresholds, scaffold-grouped OOF     │
   │  07_compare_models.py   matched comparison, DeLong + bootstrap │
   │  trace.py       one molecule, input to output, both arms       │
   └────────────────────────────────────────────────────────────────┘
```

---

## The two environments, and why

torch and PennyLane are not installed together, and installing them together
was not an option (the brief forbids upgrading existing scientific packages).
The pipeline is therefore split at the embedding matrix, which is the natural
boundary: everything above it needs torch, everything below it needs
PennyLane.

| | `.venv-smilesbert` | `.venv` |
|---|---|---|
| torch / transformers | 2.5.1+cpu / 4.46.3 | absent |
| pennylane | absent | 0.45.1 |
| sklearn | yes | 1.9.1 |
| rdkit | yes | yes |
| lightgbm | — | yes |
| pytest | **absent** | 9.1.1 |

Three consequences are structural rather than incidental:

1. **`features.py` is the boundary module.** It reassembles a cached matrix and
   verifies its identity *without importing torch or transformers*. The
   classical and quantum scripts run in `.venv`, which has no torch, so they
   read the verified batch files rather than re-encoding.
2. **The trace is built in two stages.** `trace_molecule` needs torch;
   `add_quantum_trace` needs PennyLane and deliberately does not need torch.
   Each stage records which environment it ran in, so the artefact never
   implies that a step was computed somewhere it was not.
3. **`evaluation.py` re-implements `scaffold_group_ids`** rather than importing
   it from `qktox.classical_cv`, because this package must import cleanly in
   the transformer environment, which does not have every classical
   dependency. The docstring says so, so the duplication reads as deliberate.

Shared modules import `yaml` and `rdkit` lazily. The PennyLane environment has
neither, and a module-level import would break every quantum script.

---

## The modules

`src/qktox/smiles_bert/` — 13 modules, 3,048 lines.

| Module | Lines | Responsibility | What it refuses |
|---|---:|---|---|
| `model_registry.py` | 171 | verified model IDs, frozen revisions, licences, rejection reasons | an unverified licence (`license_verified=False` is not selectable) |
| `tokenizer.py` | 184 | RDKit verification, byte-level BPE tokenisation | re-canonicalising the dataset; an invalid molecule gets no canonical form |
| `encoder.py` | 194 | frozen transformer inference | any gradient; any training mode; a `max_length` beyond the position table |
| `pooling.py` | 84 | CLS and masked mean | unmasked mean (not implemented); a mask with values other than 0/1; a row with no real token |
| `embedding_cache.py` | 301 | resumable, checksummed, molecule-ID-verified cache | duplicate IDs; a stale batch; a cache holding different molecules |
| `features.py` | 96 | reassemble a cached matrix without torch | a missing manifest; a missing batch; a batch whose IDs or row indices differ |
| `projection.py` | 357 | training-fold-only scaler + PCA/ANOVA + angle map | an unnamed fold; transform before fit; `fit` on validation; serialising an unfitted projection |
| `classical.py` | 248 | four fixed-hyperparameter classifiers, two regimes | an unknown model name; misaligned features and labels |
| `quantum.py` | 509 | PennyLane VQC over the identical reduced matrix | an unknown encoding or readout; non-finite input; predicting without the training references |
| `evaluation.py` | 226 | metrics, thresholds, scaffold-grouped folds | R² (not a classification metric); misaligned or non-binary input; too few scaffold groups |
| `visualization.py` | 261 | t-SNE / UMAP inspection | presenting a picture as evidence |
| `trace.py` | 345 | one molecule, input to output, both arms | predicting against a different reference set than the trained model used |
| `__init__.py` | 31 | package docstring and the registry export | — |

---

## The decisions that matter

### The encoder is frozen, and two details keep it deterministic

`model.eval()`, `torch.inference_mode()`, and `requires_grad_(False)` on every
parameter. Two implementation details are less obvious:

- **`add_pooling_layer=False`.** `AutoModel.from_pretrained` on a RoBERTa
  checkpoint adds a pooler whose weights are *not* in the checkpoint, so
  Hugging Face randomly initialises it and warns. The pooler is never used by
  either pooling strategy, but a randomly initialised tensor in the model makes
  the loaded object non-deterministic, so it is switched off.
- **`max_length` is capped at `max_position_embeddings - 2`.** RoBERTa
  reserves two positions for the offset, so a longer sequence would silently
  index outside the position embedding table. The effective value here is 510.

### The curated string is the model input, not the RDKit form

`verify_and_canonicalise` *verifies* and records; it never re-cleans. The
curated dataset was already standardised by `qktox.curate.standardise`, and
re-running that pipeline on an already-standardised molecule is not guaranteed
to be a no-op in every RDKit version. So 2 of 10,824 molecules canonicalise to
a different string, and in both cases the **curated** string is what the
tokenizer receives. Molecule identity never changes: no salt stripping, no
neutralisation, no re-ordering.

### The projection makes leakage structural

The scaler, the PCA and the ANOVA selector are all **inside**
`TrainOnlyProjection`, so there is no way to transform validation data with a
differently fitted scaler. `fit` refuses an empty `fold_name`, because an
anonymous projection cannot be audited after the fact. `load` is used rather
than a refit, because a refit on different rows would silently produce a
different projection and a trace built on it would not describe the reported
model.

### The angle map is one scalar, and the run is refused if it is not

`angle = reduced * (angle_scale / max|reduced_train|)`. One scalar, not one
per column, because a per-column rescaling would re-weight the principal
components and change the geometry the classical arm sees in the same matrix.
`06_run_quantum.py` measures the deviation and writes it into the results; a
deviation above tolerance refuses the run. Measured: **6.94e-18** and
**5.55e-17**.

### The circuit is reused, not re-implemented

`quantum.py` builds a `VQCSpec` and calls `qktox.pennylane_vqc`. Three
corrections measured earlier in this repository are inherited:

| correction | the defect it fixes |
|---|---|
| `multi_projected` encoding, 4 projections/qubit | single-projection `projected` collapsed the observable vector and floored the loss at ln(2) for every lr and qubit count |
| `overlap` readout against training-only reference states | PauliZ readout lost the Tanimoto similarity structure the state fidelity keeps (−0.006 vs +0.828) |
| `diff_method="backprop"` on state-returning QNodes | PennyLane cannot parameter-shift a state-returning circuit |

The overlap readout's reference molecules **travel with the trained result**
(`result["reference_features"]`), so a prediction can never be made against a
different reference set than the reported model used. `predict_quantum` and
`add_quantum_trace` both refuse a result without them.

### The quantum arm is fitted with no evaluation set

`train_quantum` accepts `x_eval`/`y_eval` for the inner out-of-fold folds, but
the final model is fitted with neither. `validation_used_for_early_stopping`
is `False`, and the `final_model` rows of the training history carry no
per-epoch validation score. The `oof_fold` rows do have one, and it is
training-side.

### The threshold is fixed, and the secondary one is training-side

The primary threshold is the constant `0.50` and is applied identically to both
arms. The secondary threshold is selected by `select_oof_threshold` from
training-side scaffold-grouped out-of-fold predictions only — it never sees a
validation or test label, because none is passed to it. Ties resolve towards
the candidate closest to 0.50 and then towards the lower value, so a rerun
picks the same threshold.

### Out-of-fold is honest by construction

`grouped_folds` uses `StratifiedGroupKFold` and then *checks* the result: no
scaffold may span a fold boundary, both classes must be present in both sides,
and every molecule must be assigned exactly once. A missing scaffold becomes
its own group (`__missing_scaffold__:{mol_id}`), because acyclic molecules all
share the empty Murcko string and treating it as one group would make the split
look more scaffold-disjoint than it is.

`tests/test_smiles_bert_classical.py` proves the property rather than asserting
it: flipping one molecule's label leaves **its own** out-of-fold probability
unchanged while moving others.

---

## The cache

Keyed on six identity-bearing fields:

```
model_id, model_revision, tokenizer_revision, pooling, max_length, cohort_smiles_digest
```

`cohort_smiles_digest` is a SHA-256 over the per-molecule SMILES hashes **in
order**, so a re-sorted cohort is a different cache.

Each batch file stores `mol_id`, `row_index`, `smiles_sha256` and
`embeddings`. On resume a batch is reused only if all three identity arrays
match and the row count is right; otherwise it is **rebuilt, never trusted**.
Writes are atomic (`.tmp` then `replace`), so an interrupted run leaves no
half-written batch.

The cache directory is git-ignored (7.1 MB) and regenerated deterministically.
The manifest that describes each cache is committed.

---

## The scripts

`scripts/smiles_bert/` — 8 entry points, 4,683 lines.

| Script | Phase | Environment | Writes |
|---|---|---|---|
| `01_audit_inputs.py` | A | `.venv` | `SMILES_BERT_DATA_AUDIT.json` |
| `02_select_encoder.py` | A | `.venv-smilesbert` | `SMILES_BERT_MODEL_SELECTION.{json,md}` |
| `03_extract_embeddings.py` | B | `.venv-smilesbert` | `cache/`, `SMILES_BERT_EMBEDDING_MANIFEST.json` |
| `04_analyze_embeddings.py` | C | `.venv-smilesbert` | `features/*.npz`, `*_projection.json`, the t-SNE/UMAP figures, `SMILES_BERT_FEATURE_ANALYSIS.json` |
| `05_run_classical.py` | D | `.venv` | `SMILES_BERT_CLASSICAL_{RESULTS,RUNS,SUMMARY}.csv`, predictions, manifest |
| `06_run_quantum.py` | E | `.venv` | `SMILES_BERT_QUANTUM_{RESULTS,SUMMARY}.csv`, predictions, manifest, training history |
| `07_compare_models.py` | F | `.venv` | `SMILES_BERT_MATCHED_COMPARISON{,_SUMMARY}.csv`, manifest |
| `08_generate_report.py` | F | both | `SMILES_BERT_SAMPLE_TRACE.{json,md}`, `SMILES_BERT_PIPELINE_REPORT.md` |

**The numbered scripts are not grouped into subdirectories.** Fifteen script
paths are recorded inside manifests and result files under `results/`, and six
existing test modules resolve script paths at run time, so moving them would
silently invalidate the provenance of published artefacts. The rationale is in
[`repository_structure.md`](repository_structure.md). The `smiles_bert/`
subdirectory is the one exception, because it is a new track with no
pre-existing references.

**The secondary readout writes to its own files.** The deliverables list fixes
the primary filename, so `--readout sigmoid` appends `_sigmoid` rather than
overwriting. A test pins this: the two files must carry different readouts and
different numbers.

---

## Configuration

`configs/smiles_bert_hybrid.yaml` records every value that shapes a run: the
dataset hash, the encoder revision, the cohort sizes, the projection methods
and dimensions, the angle scale, the classical models, the quantum
configuration and seeds, the evaluation protocol and the figure parameters.

Every value is **also** recorded in the run artefacts, so a result can be
traced back to the configuration that produced it. Nothing in the file is tuned
against the validation partition or against test labels, and the file says so.

The configuration label names everything that changes the circuit:

```
q4_l2_multi_projected_p4_overlap_lr0.1_s20261201
```

A test asserts that changing any of qubits, layers, encoding, readout,
projections-per-qubit or seed changes the label — otherwise a checkpoint from
one configuration would be silently reused for another.

---

## Where the numbers live

| Question | File |
|---|---|
| What did the classical arm score? | `SMILES_BERT_CLASSICAL_RESULTS.csv` (24 rows) |
| What did the quantum arm score? | `SMILES_BERT_QUANTUM_RESULTS.csv` (12 rows) |
| Which is better, matched? | `SMILES_BERT_MATCHED_COMPARISON.csv`, panel `matched` (48 rows) |
| What does the reduction cost? | same file, panel `classical_regime` (24 rows) |
| Is SMILES-BERT better than the fingerprint here? | same file, panel `representation_matched` (4 rows) |
| Did the circuits converge? | `SMILES_BERT_TRAINING_HISTORY.csv` (1,138 epoch records) |
| Can I follow one molecule end to end? | `SMILES_BERT_SAMPLE_TRACE.{json,md}` |
| What was held identical? | the manifests' `verification` and `*_used_for_*` blocks |

**Every reported metric is recomputable from the stored molecule-level
predictions**, and the tests check that rather than trusting the summary rows:
all 24 classical rows and all 12 quantum rows recompute AUROC, F1 and MCC to
1e-9, and all 36 out-of-fold thresholds recompute to 1e-12.

---

## What is deliberately not here

- **No fine-tuning.** It would change the embedding both arms share, so it
  would no longer be a test of a frozen feature extractor.
- **No atom-level attribution.** Attention in a transformer is not a causal
  explanation, and the trace says so rather than implying otherwise.
- **No hyperparameter search.** The classical grid is fixed at what the
  existing qk-tox benchmark measured; this is a matched comparison against a
  four-qubit circuit, not a classical tuning exercise.
- **No 2-D picture as evidence.** The figures are fitted on training rows only,
  carry an explicit caveat, and chose nothing.
- **No test-partition access at any stage.**

---

Related: [`smiles_bert_hybrid_pipeline.md`](smiles_bert_hybrid_pipeline.md) ·
[`smiles_bert_student_guide.md`](smiles_bert_student_guide.md) ·
[`supervisor_demo_2026-12-20.md`](supervisor_demo_2026-12-20.md) ·
[`reproducibility.md`](reproducibility.md) ·
[`repository_structure.md`](repository_structure.md)
