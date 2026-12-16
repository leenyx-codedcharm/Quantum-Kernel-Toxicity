# Supervisor demonstration — 20 December 2026

The run of show for the SMILES-BERT hybrid pipeline demonstration. Everything
here is already produced and committed to
`research/smiles-bert-hybrid-pipeline-2026-12-16`; nothing in this document
depends on a computation that has not been run.

Read [`smiles_bert_hybrid_pipeline.md`](smiles_bert_hybrid_pipeline.md) first
if you want the findings, and
[`smiles_bert_architecture.md`](smiles_bert_architecture.md) if you want the
build.

---

## The one-sentence answer

**On a 512-molecule pilot cohort, a four-qubit PennyLane circuit fed with the
identical reduced SMILES-BERT embedding did not beat the strongest classical
model on that same matrix — under either of the two readouts that were run.**

That is a result, and it is the result. The demonstration is about showing that
the measurement is trustworthy enough for the negative finding to mean
something, and about being precise about the scope.

---

## What this demo is, and is not

| It is | It is not |
|---|---|
| a transparent, matched, reproducible two-arm comparison | a claim that quantum machine learning helps or cannot help on hERG |
| a 512-molecule pilot with a full audit trail | the full 10,824-molecule benchmark |
| a negative result for the circuit on this input | a negative result for the representation — that question has its own panel |
| evidence that the pipeline is leakage-free by construction | a tuned or searched pipeline — there was no hyperparameter search |

**Say the scope out loud at the start.** The existing ECFP4 + RDKit reference
uses 7,790 training molecules. A 512-molecule model and a 7,790-molecule model
are different experiments, and the matched-cohort reference exists precisely so
the comparison in this demo is like-for-like.

---

## Before the demo

- [ ] Branch `research/smiles-bert-hybrid-pipeline-2026-12-16` checked out,
      working tree clean.
- [ ] Both environments present: `.venv` (pennylane, sklearn, lightgbm, pytest)
      and `.venv-smilesbert` (torch 2.5.1+cpu, transformers 4.46.3). Neither
      has both, by design.
- [ ] Full suite green: `.venv/Scripts/python.exe -m pytest -q` →
      **311 passed, 2 skipped**.
- [ ] `results/smiles_bert_hybrid/` present with all 12 deliverables. The cache
      (`cache/`, 7.1 MB) and the prediction tables (`predictions/`, 11 MB) are
      git-ignored and regenerate deterministically; if they are missing locally,
      the tests skip rather than fail, but the live demo of the trace needs them.
- [ ] The two figures open:
      `SMILES_BERT_FEATURE_SPACE_TSNE.png`, `SMILES_BERT_FEATURE_SPACE_UMAP.png`.
- [ ] `SMILES_BERT_SAMPLE_TRACE.md` open in a second window — it is the fastest
      way to answer "show me one molecule end to end".

---

## Run of show

Roughly 20 minutes, plus questions. Every live step is short; the long
computations were done once and are shown as artefacts.

### 1 — The question and the shape (3 min)

Show the two-arm diagram from
[`smiles_bert_architecture.md`](smiles_bert_architecture.md#the-shape-of-it).
The point to land: **steps 1–3 are literally the same code path and the same
`.npz` files.** The classical and quantum scripts read the same matrices. If
their scores differ, the only thing left to blame is the fork.

> "This is not two models compared. It is one pipeline with one step swapped,
> and the swap is the thing the research question is about."

### 2 — The data, and what could not be verified (3 min)

Open `SMILES_BERT_DATA_AUDIT.json`.

| | |
|---|---|
| rows | 10,824 (5,342 blockers / 5,482 non-blockers) |
| curated SHA-256 | matches the frozen copy |
| RDKit parse | 10,824 valid, 0 invalid |
| audit checks | **11 of 11 pass** |
| pilot cohort | 512 train (265 / 247), 869 validation (440 / 429) |
| scaffold overlap | 448 training vs 441 validation scaffolds, **0 shared** |
| test partition | **never loaded**, at any stage |

Two things to volunteer rather than wait to be asked:

- **The label rule is documented but not verifiable.** `IC50 < 10 µM = blocker`
  is stated by the source dataset, but the file ships pre-computed labels with
  no IC50 column. The audit records this as a limitation, not as a passing
  check.
- **The curated row order is alphabetical by `parent_key`**, because the
  curation ends with a `groupby`. The frozen splits store *positions*, so a
  re-sorted CSV would silently invalidate every split.

### 3 — The encoder, and the substitution (2 min)

Open `SMILES_BERT_MODEL_SELECTION.md`.

Selected: **`DeepChem/ChemBERTa-100M-MLM`**, frozen revision
`f5c45f44d3061f0346888f5c09db17ec1146d29d`, CLS pooling, 768 dimensions,
`max_length` 510, MIT licence, pretrained on ZINC20.

Be direct about the name:

> "The original SMILES-BERT of Wang et al. has never released pretrained
> weights — its repository still says the model will be uploaded soon. So this
> pipeline does not claim to use it. It uses a verified SMILES-pretrained
> molecular transformer, which is the same idea with a RoBERTa implementation,
> and the substitution is stated in the selection record rather than hidden."

And the fact that makes the selection honest:

> "The ineligible `ChemBERTa-77M-MLM` scored *higher* — 0.6691 against 0.6572.
> The licence filter decided this, not the score. The gap is smaller than the
> across-fold standard deviation."

### 4 — The projection and the angle map (3 min)

This is the part worth slowing down on, because it is where a matched
comparison is most easily broken.

768 dimensions down to 4, by a `TrainOnlyProjection` fitted on training rows
only, with the scaler, PCA and ANOVA selector all **inside** the object so
validation data cannot be transformed with a differently fitted scaler.

Then the quantum arm needs angles, and `-8.6129` is not an angle:

```
angle = reduced × (angle_scale / max|reduced_train|)      angle_scale = π/2
```

**One scalar, not one per column.** A per-column rescaling would re-weight the
principal components and change the geometry the classical arm sees in the same
matrix — the comparison would be quietly broken. One scalar is a bijection.

Measured, not asserted:

| representation | angle factor | max deviation from a single scalar | residual |
|---|---:|---:|---:|
| `pca_4d`, `pca_8d` | 0.05696551 | **6.94e-18** | 0.0 |
| `anova_4d`, `anova_8d` | 0.44393221 | **5.55e-17** | 0.0 |

`06_run_quantum.py` measures this and **refuses the run** if it does not hold.

### 5 — The results (5 min)

Open `SMILES_BERT_PIPELINE_REPORT.md` alongside
`SMILES_BERT_MATCHED_COMPARISON_SUMMARY.csv`.

**The matched panel — the research question.**

| readout | pre-registered | classical-favouring (p < 0.05) | quantum-favouring | inconclusive | best quantum AUROC |
|---|---|---:|---:|---:|---:|
| `overlap` | yes | 33 of 48 | **0** | 15 | 0.6387 |
| `sigmoid` | no (run afterwards) | 13 of 48 | 9 | 26 | 0.7035 |

Best classical AUROC on the identical reduced matrices: **0.7158**
(`smiles_bert_pca_8d`, MLP). Full 768-D embedding peaks at **0.7267**
(`random_forest`); `pca_16d` peaks at **0.7264** (`logistic_regression`).

Three things to say unprompted:

1. **The `sigmoid` result is real but post-hoc.** It is better here, but the
   two readouts *reverse* their ordering between the earlier fingerprint input
   and this SMILES-BERT input, so neither is established as the better readout
   in general. It is a finding to replicate. It got its own files
   (`*_sigmoid.*`) rather than overwriting the pre-registered ones.
2. **All 9 `sigmoid` rows that favour the quantum arm are against `lightgbm` or
   `random_forest` only.** The strongest classical model on each representation
   is never significantly beaten. The circuit can beat the weaker classical
   models on 4-to-8-feature matrices; it does not beat the best one.
3. **The circuit was not a straw man.** It inherited three corrections measured
   earlier in this repository — `multi_projected` encoding, `overlap` readout
   against training-only references, `backprop` on state-returning QNodes — and
   every run passed a gradient gate and an input-sensitivity gate.

**The representation question, kept separate.**

On the matched cohort (identical molecules, identical model definitions,
identical folds, identical threshold policy), ECFP4 + RDKit beats the SMILES-BERT
embedding on AUROC for 2 of 4 models significantly, and the embedding is
significantly better for 0. On positive F1 the embedding is significantly better
for 1 (MLP: 0.6410 against 0.5495).

> "A frozen SMILES-BERT embedding, pretrained on ZINC rather than on hERG, is
> not a better representation than fingerprints on this cohort at this training
> size. That is a negative result for the representation and it is reported as
> one."

### 6 — The white-box trace (3 min)

Open `SMILES_BERT_SAMPLE_TRACE.md`. One molecule, `herg_karim_000000`, row 0,
true label 0:

| step | value |
|---|---|
| tokens | 44, not truncated |
| hidden states | (1, 44, 768) |
| pooling | `cls` → 768-D embedding |
| reduced | `[-3.6665, -8.6129, 8.7751, 3.8479]` |
| angles | `[-0.2089, -0.4906, 0.4999, 0.2192]` |
| classical | probability 0.5813 → threshold 0.50 → class 1 |
| circuit measurement | 16 squared fidelities |
| readout logit | −0.0195 |
| quantum | probability 0.4951 → threshold 0.50 → class 0 |

Say the three honesty points:

- The trace uses the **loaded** projection and the **cached** embedding the
  reported models actually consumed — never a refit, never a re-encode. The
  freshly computed single-molecule embedding differs by **2.38e-06** because
  the cache used batched inference and the trace ran one molecule with no
  padding, so float32 accumulation follows a different order. That difference
  is recorded, not smoothed over.
- The trace's reduced values match the stored matrix to **1.78e-15** and the
  angles to **1.11e-16**. The quantum probability is exactly
  `sigmoid(measurement · weights + bias)` and matches the stored prediction
  row.
- **No atom-level attribution is claimed.** Attention in a transformer is not a
  causal explanation, and the trace says so.

And the caveat that keeps it honest: on this one molecule the quantum arm was
right and the classical arm was wrong. That tells you nothing about which model
is better. One molecule is one molecule.

### 7 — The test suite (2 min)

**187 tests in 8 files**, all passing. Full repository suite: **311 passed,
2 skipped**.

The strongest ones are the leakage tests, and the reason is worth stating:

> "They do not check a flag that says 'no leakage'. They perturb the thing a
> stage must be blind to and require the output for the rows it is allowed to
> see to be bit-identical."

Examples to name:

- Perturb a validation row → the fitted scaler, components and selected
  features must not move.
- Flip one molecule's label → **its own** out-of-fold probability must be
  unchanged while the others move.
- All 24 classical rows and all 12 quantum rows recompute AUROC, F1 and MCC
  from the stored molecule-level predictions to **1e-9**; all 36 out-of-fold
  thresholds recompute to **1e-12**.

Live, if asked: `.venv/Scripts/python.exe -m pytest tests/test_smiles_bert_*.py -q`
runs in about 9 seconds.

---

## Live commands, with timings

Nothing here takes more than a minute. The expensive stages are shown as
artefacts, not re-run.

| what | command | measured |
|---|---|---|
| the tests | `.venv/Scripts/python.exe -m pytest tests/test_smiles_bert_*.py -q` | ~9 s |
| the full suite | `.venv/Scripts/python.exe -m pytest -q` | ~36 s |
| the data audit | `.venv/Scripts/python.exe scripts/smiles_bert/01_audit_inputs.py` | seconds |
| classical arm | `.venv/Scripts/python.exe scripts/smiles_bert/05_run_classical.py --cohort pilot` | fits are 0.005–6.4 s each |
| quantum arm, `overlap` | `.venv/Scripts/python.exe scripts/smiles_bert/06_run_quantum.py --cohort pilot` | 21.7 s fit + 56.2 s OOF |
| quantum arm, `sigmoid` | same, `--readout sigmoid` | 33.2 s fit + 66.2 s OOF |
| matched comparison | `.venv/Scripts/python.exe scripts/smiles_bert/07_compare_models.py --cohort pilot` | seconds |
| trace, encoder stage | `.venv-smilesbert/Scripts/python.exe scripts/smiles_bert/08_generate_report.py --stage encoder` | needs torch |
| trace, quantum stage | `.venv/Scripts/python.exe scripts/smiles_bert/08_generate_report.py --stage quantum` | needs pennylane |
| trace, report stage | `.venv/Scripts/python.exe scripts/smiles_bert/08_generate_report.py --stage report` | seconds |

**Why two environments.** torch and PennyLane are not installed together, and
installing them together was not an option — the brief forbids upgrading
existing scientific packages. The pipeline is split at the embedding matrix,
which is the natural boundary: everything above it needs torch, everything below
it needs PennyLane. `features.py` is the boundary module and reassembles a
cached matrix **without importing torch or transformers**.

**If you only run one thing live, run the tests.** They are fast, they are the
strongest evidence, and they cannot be faked by a summary table.

---

## Questions you will be asked, and the honest answers

**"Is SMILES-BERT better than the fingerprints?"**
No, not on this cohort at this training size. On the matched panel the
fingerprint wins on AUROC for 2 of 4 models significantly and loses for none.
On positive F1 the embedding is significantly better for one model (MLP). The
encoder was pretrained on ZINC with a masked-language-model objective, not on
hERG, and fine-tuning was deliberately not attempted because it would change the
embedding both arms share.

**"Did the circuit at least learn something?"**
The AUROC says yes and the decision boundary says not always. Three of the
twelve `overlap` runs on `anova_4d` produced MCC exactly 0 — they predicted
class 1 for all 869 validation molecules, which is the base rate. Their AUROC of
about 0.62 shows the *ranking* was not random, so the failure is in the readout
calibration, not in the circuit's ability to order molecules. The fixed 0.50
primary threshold was not moved to hide it.

**"Why 40 epochs?"**
It was the pre-registered budget, and it turned out not to be enough. In **4 of
12** `overlap` runs and **8 of 12** `sigmoid` runs the best epoch was the last
epoch, meaning the loss was still improving when the budget ran out. The quantum
numbers are therefore a **lower bound** on what this circuit could reach, not a
converged result. That is the first thing a longer run should revisit.

**"Why only 512 molecules?"**
The brief said not to start a huge full-data quantum run before the pilot
pipeline works. The pilot is what proves the pipeline is correct; the scale-up
is Phase G. The 512-molecule pilot cannot settle a question about a 10,824-
molecule dataset, and this demo does not claim it does.

**"Are the five scaffold partitions five replicates?"**
No, and this matters. `scaffold_r0`–`r4` split the same 10,824 molecules, and
their test sets overlap at a Jaccard of about 0.11 (402–481 shared test
molecules per pair). Their spread must never be reported as a standard error.
The audit records this explicitly.

**"Is the group-aware p-value solid?"**
It is populated for all 48 rows but rests on thin support. There are 441
validation scaffold groups, but only **44** have two or more molecules and both
classes. The per-group test therefore rests on a small subset. This is
limitation 6 in the pipeline document.

**"Could the validation set have leaked through the projection?"**
No, and it is tested rather than asserted. `TrainOnlyProjection` holds the
scaler, the PCA and the ANOVA selector inside one object, so validation data
cannot be transformed with a differently fitted scaler. `tests/test_smiles_bert_leakage.py`
perturbs validation rows and requires the training-side outputs to be
bit-identical.

**"Why is the angle map one scalar and not per-column?"**
Because a per-column rescaling would re-weight the principal components and
change the geometry the classical arm sees in the same matrix. One scalar is a
bijection — no feature is added, dropped, re-weighted or re-ordered — and the
deviation from a single scalar is measured (6.94e-18) and the run refused if it
exceeds tolerance.

**"What would change your mind?"**
Three things, in order: a longer epoch budget (4 of 12 runs were budget-limited);
replicating the readout comparison on a second cohort (the readouts reverse
their ordering between inputs); and the scale-up to 7,790 training molecules.
A fine-tuned encoder is a separate experiment with its own controls.

---

## What not to claim

| do not say | say instead |
|---|---|
| "quantum is competitive with classical here" | "the circuit beat the two weaker classical models on 4-to-8-feature matrices under one of two readouts, and did not beat the best one" |
| "SMILES-BERT beats fingerprints" | "on this cohort at this training size the fingerprint wins on AUROC; the embedding wins on positive F1 for one model" |
| "the circuit did not converge, so the result is provisional" | "4 of 12 runs were budget-limited, so these are a lower bound — stated, and the first thing to revisit" |
| "AUROC 0.70 for the quantum arm" | "0.6387 with the pre-registered readout; 0.7035 with a second readout run afterwards" |
| "the t-SNE shows the classes separate" | "the t-SNE is an inspection tool fitted on training rows only; no model was chosen on it" |
| "the circuit explains the prediction" | "the trace shows the computation; no atom-level attribution is claimed, because attention is not a causal explanation" |
| "we used SMILES-BERT" | "we used a verified SMILES-pretrained transformer, because the original SMILES-BERT never released weights" |
| "five scaffold splits, so the spread is a standard error" | "the five partitions share 402–481 test molecules per pair and are not independent replicates" |

---

## If something fails live

| symptom | fallback |
|---|---|
| a script errors on the demo machine | show the committed artefact it would have written — every stage's output is in `results/smiles_bert_hybrid/` |
| the cache is missing so the trace cannot be rebuilt | `SMILES_BERT_SAMPLE_TRACE.md` is committed and self-contained; walk it from the file |
| the encoder environment is unavailable | `SMILES_BERT_TOKENIZATION_EXAMPLE.json` and the trace carry the real token sequence, IDs and mask for a real molecule |
| the full suite is slow | run only `tests/test_smiles_bert_leakage.py` (38 tests, ~2 s) — it is the strongest evidence and the fastest |
| a question needs a number you do not have in front of you | the answer is in `SMILES_BERT_PIPELINE_REPORT.md` or the CSV it cites; say which file, do not estimate |

---

## What comes next

Phase G is the scale-up to the full `scaffold_r0` partition: 7,790 training
molecules against the same 869 validation molecules. Two things are already
known to need work:

- `build_matched_ecfp4_reference` in `07_compare_models.py` currently refuses
  any cohort other than `pilot`, so the matched-cohort reference panel has to be
  redefined for the full run.
- The quantum epoch budget needs raising before the scale-up, or the same
  budget-limited caveat will carry over.

Beyond that, in the order the pipeline document recommends: a longer budget,
then a readout replication on a second cohort, then the scale-up.

---

## The deliverables, for the walk-through

All in `results/smiles_bert_hybrid/`:

| File | Show it for |
|---|---|
| `SMILES_BERT_MODEL_SELECTION.md` / `.json` | the encoder choice, the rejected candidates, the measured runtime |
| `SMILES_BERT_DATA_AUDIT.json` | 11 of 11 checks, the unverifiable label rule, the non-independent partitions |
| `SMILES_BERT_EMBEDDING_MANIFEST.json` | per-partition identity, alignment, checksums |
| `SMILES_BERT_TOKENIZATION_EXAMPLE.json` | one real molecule's tokens, IDs and mask |
| `SMILES_BERT_FEATURE_SPACE_TSNE.png` / `_UMAP.png` | training-rows-only inspection pictures, with the caveat |
| `SMILES_BERT_FEATURE_ANALYSIS.json` | the projections, explained variance, figure caveats |
| `SMILES_BERT_CLASSICAL_RESULTS.csv` | 24 rows: 4 models × 6 representations, both regimes |
| `SMILES_BERT_QUANTUM_RESULTS.csv` | 12 rows: 4 representations × 3 seeds |
| `SMILES_BERT_MATCHED_COMPARISON.csv` | 85 rows across 5 panels, 48 of them the matched panel |
| `SMILES_BERT_SAMPLE_TRACE.json` / `.md` | one molecule, input to output, both arms |
| `SMILES_BERT_TRAINING_HISTORY.csv` | 1,138 epoch records: 342 final-model, 796 inner-fold |
| `SMILES_BERT_PIPELINE_REPORT.md` | the narrative report |

Plus the secondary readout's own files (`*_sigmoid.*`), which never overwrite
the pre-registered ones.

---

Related: [`smiles_bert_hybrid_pipeline.md`](smiles_bert_hybrid_pipeline.md) ·
[`smiles_bert_architecture.md`](smiles_bert_architecture.md) ·
[`smiles_bert_student_guide.md`](smiles_bert_student_guide.md) ·
[`reproducibility.md`](reproducibility.md) ·
[`limitations.md`](limitations.md)
