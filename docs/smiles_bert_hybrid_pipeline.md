# The SMILES-BERT hybrid pipeline

A transparent two-arm pipeline on the frozen hERG-Karim benchmark. Both arms
share the dataset, the molecule IDs, the pretrained encoder, the embedding
matrix, the projection and the evaluation protocol. They differ in exactly one
step, which is the step the research question is about.

| | Version A — classical | Version B — quantum |
|---|---|---|
| 1 | SMILES string | SMILES string |
| 2 | frozen SMILES-BERT → 768-D embedding | frozen SMILES-BERT → 768-D embedding |
| 3 | training-fold-only projection → 4-D or 8-D | training-fold-only projection → 4-D or 8-D |
| 4 | — | one global scalar → rotation angles |
| 5 | classical classifier | PennyLane VQC → classical readout |
| 6 | probability → threshold → class | probability → threshold → class |

Steps 1–3 are literally the same code path and the same `.npz` files. Step 4 is
a bijection. Steps 5–6 are the two arms.

---

## The answer, and what it is not

**On the 512-molecule pilot cohort, the quantum arm did not beat the strongest
classical model on the identical reduced matrix.** The size of the gap depends
on the readout, and both readouts are reported rather than only the
pre-registered one:

| readout | pre-registered | classical-favouring (p < 0.05) | quantum-favouring | inconclusive | best quantum AUROC |
|---|---|---:|---:|---:|---:|
| `overlap` | yes | 33 of 48 | 0 | 15 | 0.6387 |
| `sigmoid` | no (run afterwards) | 13 of 48 | 9 | 26 | 0.7035 |

Best classical AUROC on the same matrices: **0.7158** (`smiles_bert_pca_8d`,
MLP). Best quantum AUROC on the identical matrix: **0.6387** with the
pre-registered readout, **0.7035** with the second one.

Two things follow, and both are reported because they cut in opposite
directions:

- The `sigmoid` readout is genuinely better than `overlap` **here**. The two
  readouts reverse their ordering between the earlier fingerprint input and
  this SMILES-BERT input, so neither is established as the better readout in
  general, and the `sigmoid` run is a finding to replicate rather than a
  confirmed effect.
- All 9 `sigmoid` rows that favour the quantum arm are against `lightgbm` or
  `random_forest` only. The strongest classical model on each representation is
  never significantly beaten. The honest reading is that the circuit can beat
  the weaker classical models on these four-to-eight-feature matrices, and that
  it does not beat the best one.

**What this does not show.** It does not show that quantum machine learning
cannot help on hERG, and it does not show that it can. It shows that a
four-qubit, two-layer circuit with a multi-projected encoding, given four or
eight PCA or ANOVA features of a frozen SMILES-BERT embedding, did not beat the
strongest classical model on the identical matrix under either readout. The
circuit was not a straw man: it inherited the corrections measured earlier in
this repository, and every run passed a gradient gate and an input-sensitivity
gate.

---

## The encoder

**Selected:** `DeepChem/ChemBERTa-100M-MLM`, frozen revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`, CLS pooling, 768 dimensions,
`max_length` 510.

**"SMILES-BERT" is not literally what is used here, and that is stated rather
than hidden.** The original SMILES-BERT of Wang et al. (2019) has never
released pretrained weights; its official repository still reads *"Our
pre-trained model will be uploaded soon and the link will be updated here."*
There is no artefact to download, so this pipeline does not claim to use it.
What is used instead is a verified SMILES-pretrained molecular transformer — a
masked-language-model encoder pretrained on SMILES strings — which is the same
idea applied with a RoBERTa implementation.

The full selection record, the five rejected candidates with reasons, the
measured runtime and one real molecule's tokenisation are in
[`../results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.md`](../results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.md).

**The licence filter decided this, not the score.** The ineligible
`ChemBERTa-77M-MLM` scored *higher* (0.6691 against 0.6572) on training-side
grouped CV. A model whose licence cannot be verified is not eligible for a
reproducible result regardless of its score, and the gap between the two
candidates is smaller than the across-fold standard deviation. The
within-candidate pooling gap is the larger effect and is what the pooling
decision rests on.

---

## The data

10,824 curated hERG-Karim molecules: 5,342 blockers, 5,482 non-blockers. The
curated SHA-256 matches the frozen copy. RDKit parsed all 10,824 structures
with 0 invalid.

**The label rule is documented but not verifiable.** `IC50 < 10 µM = blocker`
is stated by the source dataset, but the file ships pre-computed labels with no
IC50 column, so the rule cannot be checked from the artefacts. The audit
records this as a limitation rather than as a passing check.

**The curated row order is alphabetical by `parent_key`** (the curation ends
with a `groupby`). The frozen splits store *positions*, so a re-sorted CSV would
silently invalidate every split. The audit records the SHA-256, and
`tests/test_smiles_bert_alignment.py` re-derives the alignment from the files
on disk rather than trusting the artefacts' own claims.

**The pilot cohort.** 512 training molecules (265 positive, 247 negative) and
all 869 validation molecules of `scaffold_r0`, from
`experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz`. 448
training scaffolds against 441 validation scaffolds, **zero shared scaffolds**
excluding the empty acyclic string.

**The five `scaffold_r0`–`r4` partitions are not independent replicates.** They
split the same 10,824 molecules, and their test sets overlap at a Jaccard of
about 0.11 (402–481 shared test molecules per pair). Their spread must never be
reported as a standard error.

**The test partition was never loaded.** `test_partition_loaded` and
`test_labels_loaded` are `False` in every manifest that carries them, and
`tests/test_smiles_bert_leakage.py` checks every stored prediction file for a
test molecule ID.

---

## The projection, and the single-scalar angle map

The transformer embedding is 768-dimensional; a four-qubit circuit can accept
four numbers. The reduction is where leakage most easily enters a pipeline like
this one, so the rule is structural rather than a matter of discipline:

- `TrainOnlyProjection` is **fitted** on training rows and then **applied** to
  any other rows. It has no `fit` on validation data, and `fit` refuses an
  unnamed fold because an anonymous projection cannot be audited afterwards.
- The scaler, the PCA and the ANOVA selector are all **inside** the object, so
  there is no way to transform validation data with a differently fitted
  scaler.
- The fitted parameters are all serialised, so a projection can be audited
  after the fact, and `load` is used rather than a refit.

**The angle map is one global scalar.** A rotation gate needs a bounded angle
and a raw principal component can be any real number, so the map is

```
angle = reduced * (angle_scale / max|reduced_train|)      angle_scale = pi / 2
```

Measured deviation from a single scalar across the four representations:
**6.94e-18** (PCA) and **5.55e-17** (ANOVA), with residual **0.0**.

One scalar rather than one per column, because a per-column rescaling would
re-weight the principal components and therefore change the geometry the
classical arm sees in the same matrix. With a single factor the circuit
receives exactly the reduced-space geometry the classical model receives, only
expressed in radians. A single scalar is a bijection, so no feature is added,
dropped, re-weighted or re-ordered — and `06_run_quantum.py` **measures** this
and refuses the run if it does not hold.

A validation molecule outside the training range keeps its true angle and is
**not clipped**, because clipping would discard information the classical arm is
allowed to use. The stored matrices record where that happens.

**The 2-D pictures are not evidence.** t-SNE and UMAP were fitted on training
rows only and are inspection tools. No model, pooling method or projection was
chosen on the basis of them, and no test data was used to make them. The
artefact records the cross-validated AUROC of a linear model *on the 2-D
picture itself* alongside an explicit caveat that it describes how separable
the picture is, not how well any model generalises.

---

## The classical arm

Two regimes, never conflated in one row:

| regime | representation | features | purpose |
|---|---|---:|---|
| `full` | `smiles_bert_cls_768d` | 768 | the SMILES-BERT baseline |
| `reduced` | `smiles_bert_pca_4d`, `pca_8d`, `anova_4d`, `anova_8d`, `pca_16d` | 4, 8, 16 | the matched comparison |

A model fitted on `full` and a model fitted on `reduced` are different
experiments. `pca_16d` is a classical comparison point only and is never fed to
the circuit — it carries no angle scale, which is how that is enforced.

Four models with fixed, recorded hyperparameters: `logistic_regression`,
`random_forest`, `lightgbm`, `mlp`. The grid is deliberately small — this is a
matched comparison against a four-qubit circuit, not a classical hyperparameter
search, and the values are taken from what the existing qk-tox benchmark already
measured on this dataset.

---

## The quantum arm

The circuit is **not re-implemented**. `qktox.smiles_bert.quantum` reuses
`qktox.pennylane_vqc`, which is the corrected implementation in this
repository, and inherits three corrections that were measured there:

1. **`multi_projected` encoding** (four independent random projections per
   qubit) instead of the single-projection `projected` encoding, which was
   measured to collapse the observable vector and floor the training loss at
   ln(2) for every learning rate and qubit count.
2. **`overlap` readout**, reading out the squared fidelity against reference
   states prepared from **training molecules only**. The PauliZ readout was
   measured to lose the Tanimoto similarity structure the state fidelity keeps
   (−0.006 against +0.828 correlation).
3. **`diff_method="backprop"`** wherever a QNode returns the state, because
   PennyLane cannot parameter-shift a state-returning circuit.

The reference molecules **travel with the trained result**, so a prediction can
never be made against a different set of references than the reported model
used. Predicting without them is refused.

**Two verifications gate the training**, and neither touches validation:

| gate | what it measures | why |
|---|---|---|
| `verify_gradients` | every circuit parameter receives a non-zero gradient | the regression test for the zero-gradient defect that made earlier runs train silently to the base rate |
| `verify_input_sensitivity` | every reduced dimension changes the circuit output | a dimension the circuit discards would break the matched comparison |

Configuration: 4 qubits, 2 layers, linear entanglement, RY gates, Adam,
learning rate 0.1, 40 epochs, patience 12, `default.qubit`, three seeds
(20261201, 20261202, 20261203).

**The quantum arm is fitted with no evaluation set.** That is deliberate:
`validation_used_for_early_stopping` is `False`, and the final-model rows of
`SMILES_BERT_TRAINING_HISTORY.csv` carry no per-epoch validation score. The
inner out-of-fold models do have one, and it is training-side.

---

## The matched comparison

A comparison is only evidence if the two arms differ in exactly one thing.
`07_compare_models.py` builds the comparison from the **molecule-level
predictions** rather than from summary tables, and verifies the match before it
reports anything: same molecules in the same order (`mol_id` equality, not a
count), same training rows, same threshold policy, and the quantum input equal
to the classical input up to the measured scalar.

Four panels, deliberately kept apart:

| panel | rows | what it answers |
|---|---:|---|
| `matched` | 48 | **the research question.** Classical vs quantum on the identical reduced matrix. A difference here is attributable to the circuit and to nothing else. |
| `classical_regime` | 24 | what the dimension reduction costs, not what the circuit buys |
| `representation_matched` | 4 | whether the SMILES-BERT embedding beats the fingerprint on this cohort, with the model definition held identical |
| `external_reference_matched_cohort` | 4 | the ECFP4 + RDKit reference run on the identical 512 molecules with the identical protocol |
| `external_reference_not_matched` | 5 | context only, labelled as NOT matched in every row |

**The unmatched reference is never presented as a like-for-like comparison.** It
was fitted on the whole 7,790-molecule `scaffold_r0` training partition and
scored on the 2,165-molecule test partition over five folds; this pipeline was
fitted on 512 molecules and scored on 869 validation molecules with a single
fit. Different training sizes and different scoring partitions.

**The statistical tests.** DeLong's test for two correlated ROC curves on the
paired molecule-level predictions — the correct test for two models scored on
the same cases — plus a scaffold-grouped paired bootstrap for the difference in
positive F1 (2,000 replicates, resampling **scaffold groups** rather than
molecules, so a scaffold's molecules move together). 441 validation scaffold
groups participate.

---

## The white-box trace

One validation molecule, `herg_karim_000000` (row 0, true label 0), followed
from SMILES to class in both arms. Every intermediate quantity is recorded: the
curated string, the RDKit canonical form, the token sequence, the token IDs, the
attention mask, the hidden-state shape, the pooling operation, the reduced
values, the rotation angles, the circuit measurement, the readout logit, the
probability, the threshold and the class.

The trace is built in **two stages by two environments**, because the encoder
needs torch and the circuit needs PennyLane and neither environment has both.
Each stage records which environment it ran in, so the artefact never implies
that a step was computed somewhere it was not.

The trace uses the **loaded** projection and the **cached** embedding the
reported models actually consumed — never a refit and never a re-encode. The
freshly computed single-molecule embedding differs from the cached one by
2.38e-06 because the cache was built with batched inference and the trace runs
one molecule with no padding, so float32 accumulation follows a different
order. That difference is recorded, not smoothed over.

**No atom-level attribution is claimed.** Attention in a transformer is not a
causal explanation, and the trace says so explicitly.

---

## Reproducing it

Two environments, because torch and PennyLane are not installed together:

| environment | has | runs |
|---|---|---|
| `.venv-smilesbert` | torch 2.5.1+cpu, transformers 4.46.3, rdkit, sklearn | `02`, `03`, `04`, `08 --stage encoder` |
| `.venv` | pennylane 0.45.1, sklearn 1.9.1, lightgbm, rdkit, pytest | `01`, `05`, `06`, `07`, `08 --stage quantum`, `08 --stage report`, all tests |

```bash
# Phase A - audit and encoder selection
.venv/Scripts/python.exe          scripts/smiles_bert/01_audit_inputs.py
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/02_select_encoder.py

# Phase B - frozen embeddings
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/03_extract_embeddings.py --cohort pilot

# Phase C - feature analysis and train-only reduction
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/04_analyze_embeddings.py --cohort pilot

# Phase D - classical
.venv/Scripts/python.exe          scripts/smiles_bert/05_run_classical.py --cohort pilot

# Phase E - quantum
.venv/Scripts/python.exe          scripts/smiles_bert/06_run_quantum.py --cohort pilot

# Phase F - matched comparison, trace and report
.venv/Scripts/python.exe          scripts/smiles_bert/07_compare_models.py --cohort pilot
.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/08_generate_report.py --stage encoder
.venv/Scripts/python.exe          scripts/smiles_bert/08_generate_report.py --stage quantum
.venv/Scripts/python.exe          scripts/smiles_bert/08_generate_report.py --stage report
```

Every stage is resumable: the embedding cache is keyed on the model revision,
pooling, max length and the per-molecule SMILES hashes, so a rerun reuses
complete batches and rebuilds none. A stale batch is rebuilt rather than
trusted, and a cache holding different molecules is refused.

**What is committed and what is not.** The embedding cache
(`results/smiles_bert_hybrid/cache/`, 7.1 MB) and the per-molecule prediction
tables (`predictions/`, 11 MB) are git-ignored and regenerated deterministically.
The metric rows, manifests, training history, projections and report are
committed. The tests skip any artefact that is not present locally, so a clean
checkout runs the suite without them and a full checkout verifies every reported
number against them.

---

## The test suite

Eight files, 187 tests, all passing. Full repository suite: 311 passed,
2 skipped.

| File | Tests | What it pins |
|---|---:|---|
| `test_smiles_bert_tokenization.py` | 10 | byte-level BPE is neither a character split nor a word split; the curated string is the model input |
| `test_smiles_bert_embeddings.py` | 21 | masked pooling is independent of padded length; the cache identity checks |
| `test_smiles_bert_alignment.py` | 16 | row, molecule-ID and partition alignment re-derived from the files on disk |
| `test_smiles_bert_projection.py` | 21 | train-only fitting, the single-scalar angle map, JSON round-trip, load rather than refit |
| `test_smiles_bert_classical.py` | 28 | the two regimes, the threshold policy, the out-of-fold protocol, every metric recomputed from stored predictions |
| `test_smiles_bert_quantum.py` | 26 | the encoding and readout sets, the gradient and sensitivity gates, every quantum metric and OOF threshold recomputed |
| `test_smiles_bert_leakage.py` | 38 | perturbation proofs that validation and test data never moved a fitted parameter, a threshold or an out-of-fold prediction |
| `test_smiles_bert_trace.py` | 27 | the trace's internal arithmetic and its agreement with the stored artefacts |

The leakage tests are the strongest form: they **perturb** the thing a stage
must be blind to and require the output for the rows it is allowed to see to be
bit-identical, rather than asserting that a flag says "no leakage".

---

## Honest limitations

1. **This is a 512-molecule pilot, not the full benchmark.** The existing
   ECFP4 + RDKit reference uses 7,790 training molecules. A 512-molecule model
   and a 7,790-molecule model are different experiments; the matched-cohort
   reference exists precisely so that the comparison here is like-for-like.
2. **The circuits did not all converge.** In 4 of 12 runs the loss was still
   improving when the epoch budget ran out. A longer budget is the first thing
   to try.
3. **The result is specific to this circuit on this input** — see "The answer,
   and what it is not" above.
4. **The readout choice was not settled in advance.** `overlap` was
   pre-selected from earlier fingerprint experiments; `sigmoid` was run
   afterwards and turned out better here. A post-hoc second readout is a
   finding to replicate, not a confirmed effect, and it is reported separately
   rather than substituted for the pre-registered result.
5. **The frozen encoder was not pretrained on hERG.** ChemBERTa was pretrained
   on a ZINC20 subset with a masked-language-model objective. Fine-tuning on
   hERG was deliberately not attempted, because it would change the embedding
   the two arms share and would no longer be a test of a frozen feature
   extractor.
6. **The group-aware test rests on thin support.** There are 441 validation
   scaffold groups but only 44 have two or more molecules and both classes, so
   the per-group test rests on a small subset even though
   `group_aware_p_value` is populated for all 48 rows.
7. **The label rule cannot be verified from the artefacts** — see "The data".
8. **The 2-D pictures are not evidence** — see "The projection".

---

## What to do next

- Re-run the quantum arm with a longer epoch budget and confirm whether the
  AUROC gap closes or widens. `SMILES_BERT_TRAINING_HISTORY.csv` shows which
  runs were budget-limited.
- Replicate the readout comparison on a second cohort before preferring
  `sigmoid` over `overlap`. The two readouts reverse their ordering between the
  fingerprint input and this SMILES-BERT input, which means neither is
  established as the better readout in general.
- Scale to the full 7,790-molecule `scaffold_r0` training partition and repeat
  the matched comparison. The 512-molecule pilot cannot settle a question about
  a 10,824-molecule dataset.
- Investigate the degenerate `anova_4d` runs. The AUROC says the ranking is
  informative while the MCC says the decision boundary is not, which points at
  the readout calibration rather than at the circuit.
- Test whether a fine-tuned encoder changes the representation comparison, as a
  separate experiment with its own controls.

---

## The deliverables

All in `results/smiles_bert_hybrid/`:

| File | Content |
|---|---|
| `SMILES_BERT_MODEL_SELECTION.md` / `.json` | the encoder choice, the rejected candidates, the measured runtime |
| `SMILES_BERT_DATA_AUDIT.json` | 11 of 11 checks passing, plus the unverifiable label rule |
| `SMILES_BERT_EMBEDDING_MANIFEST.json` | per-partition identity, alignment and checksums |
| `SMILES_BERT_TOKENIZATION_EXAMPLE.json` | one real molecule's tokens, IDs and mask |
| `SMILES_BERT_FEATURE_SPACE_TSNE.png` / `_UMAP.png` | training-rows-only inspection pictures |
| `SMILES_BERT_FEATURE_ANALYSIS.json` | the projections, the explained variance, the figure caveats |
| `SMILES_BERT_CLASSICAL_RESULTS.csv` | 24 rows: 4 models × 6 representations, both regimes |
| `SMILES_BERT_QUANTUM_RESULTS.csv` | 12 rows: 4 representations × 3 seeds |
| `SMILES_BERT_MATCHED_COMPARISON.csv` | 85 rows across the panels |
| `SMILES_BERT_SAMPLE_TRACE.json` / `.md` | one molecule, input to output, both arms |
| `SMILES_BERT_TRAINING_HISTORY.csv` | 1,138 epoch records, final model and inner folds |
| `SMILES_BERT_PIPELINE_REPORT.md` | the narrative report |

Plus the secondary readout's own files (`*_sigmoid.*`), which never overwrite
the pre-registered ones.

---

Related: [`smiles_bert_architecture.md`](smiles_bert_architecture.md) ·
[`smiles_bert_student_guide.md`](smiles_bert_student_guide.md) ·
[`supervisor_demo_2026-12-20.md`](supervisor_demo_2026-12-20.md) ·
[`benchmark_protocol.md`](benchmark_protocol.md) ·
[`quantum_methods.md`](quantum_methods.md)
