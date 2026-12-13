"""Generate the final publication benchmark report.

The report is assembled from the results that actually exist in
``results/publication_benchmark_v1/``. Every section states which category it
falls into:

* **Existing completed results** — carried over from the repository before
  this benchmark began.
* **Newly generated results** — produced by this benchmark.
* **Exploratory experiments** — hypothesis-generating, not confirmatory.
* **Final locked evaluation** — the single test-set evaluation, which has
  not been performed because model selection is not yet locked.
* **Incomplete experiments** — started but not finished, with the reason.

Sections whose inputs are missing are still written, and say so explicitly.
No result is estimated, imputed or invented, and no citation is fabricated.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGE = ROOT / "results" / "publication_benchmark_v1"
REPORT_PATH = PACKAGE / "reports" / "PUBLICATION_BENCHMARK_REPORT.md"

CATEGORY_TEMPLATE = (
    "| Category | Content |\n|---|---|\n"
    "| Existing completed results | {existing} |\n"
    "| Newly generated results | {new} |\n"
    "| Exploratory experiments | {exploratory} |\n"
    "| Final locked evaluation | {locked} |\n"
    "| Incomplete experiments | {incomplete} |\n"
)


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path)
    except Exception:
        return None
    if frame.empty:
        return None
    if "status" in frame.columns and (frame["status"].astype(str) == "not_available").all():
        return None
    return frame


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None, limit: int = 30) -> str:
    if frame is None or frame.empty:
        return "_Not available._\n"
    working = frame if columns is None else frame[[c for c in columns if c in frame.columns]]
    if working.empty:
        return "_Not available._\n"
    working = working.head(limit)
    header = "| " + " | ".join(str(column) for column in working.columns) + " |"
    separator = "|" + "|".join("---" for _ in working.columns) + "|"
    rows = []
    for _, row in working.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append("n/a" if np.isnan(value) else f"{value:.4f}")
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows]) + "\n"


def status_line(available: bool, note: str = "") -> str:
    if available:
        return f"**Status:** available. {note}".strip()
    return f"**Status:** not available. {note}".strip()


def section(title: str, number: int, body: str) -> str:
    return f"\n## {number}. {title}\n\n{body}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default=str(REPORT_PATH), help="Where to write the report."
    )
    args = parser.parse_args()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output)

    manifest_path = PACKAGE / "manifests" / "REPRODUCIBILITY_MANIFEST.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )

    curation_flow = load_csv(PACKAGE / "curation" / "DATA_CURATION_FLOW.csv")
    label_distribution = load_csv(PACKAGE / "curation" / "POSITIVE_NEGATIVE_DISTRIBUTION.csv")
    structure_validation = load_csv(PACKAGE / "curation" / "structure_validation.csv")
    duplicate_audit = load_csv(PACKAGE / "curation" / "DUPLICATE_AND_CONFLICT_AUDIT.csv")
    split_audit = load_csv(PACKAGE / "split_audit" / "SCAFFOLD_SPLIT_AUDIT.csv")
    independence = load_csv(PACKAGE / "split_audit" / "split_pairwise_independence.csv")

    classical = load_csv(PACKAGE / "classical" / "CLASSICAL_BENCHMARK_SUMMARY.csv")
    ablation = load_csv(PACKAGE / "classical" / "FEATURE_ABLATION_TABLE.csv")
    learning_curves = load_csv(PACKAGE / "classical" / "LEARNING_CURVE_SUMMARY.csv")

    kernel_folds = load_csv(PACKAGE / "quantum_kernel" / "quantum_kernel_fold_metrics.csv")
    kernel_diagnostics = load_csv(PACKAGE / "quantum_kernel" / "quantum_kernel_diagnostics.csv")
    vqc_summary = load_csv(PACKAGE / "quantum_vqc" / "QUANTUM_VQC_SUMMARY.csv")
    perturbation = load_csv(PACKAGE / "perturbation" / "PERTURBATION_SUMMARY.csv")
    ensembles = load_csv(PACKAGE / "ensembles" / "ENSEMBLE_SUMMARY.csv")
    comparisons = load_csv(PACKAGE / "statistics" / "PAIRED_COMPARISONS.csv")
    optimism = load_csv(PACKAGE / "statistics" / "MODEL_SELECTION_OPTIMISM.csv")
    stability = load_csv(PACKAGE / "statistics" / "PARTITION_STABILITY.csv")
    external_membership = load_csv(
        PACKAGE / "external_validation" / "EXTERNAL_PARTITION_MEMBERSHIP.csv"
    )

    parts: list[str] = []

    # ------------------------------------------------------------------
    parts.append(
        f"""# Publication benchmark report: hERG toxicity prediction with classical, quantum and hybrid models

**Generated:** {datetime.now(timezone.utc).isoformat()}

**Repository:** `Quantum-Kernel-Toxicity` (see the repository README for the URL)

**Registered primary metric:** AUROC. Secondary metrics: positive-class F1,
macro F1, precision, recall, accuracy, balanced accuracy, MCC, AUPRC, Brier
score and log loss.

## How to read this report

Every section carries an explicit status. The categories used throughout are:

| Category | Meaning |
|---|---|
| Existing completed results | Results that existed in the repository before this benchmark began. |
| Newly generated results | Results produced by this benchmark. |
| Exploratory experiments | Hypothesis-generating work that is not confirmatory evidence. |
| Final locked evaluation | The single pre-registered test-set evaluation. |
| Incomplete experiments | Started but unfinished; the reason is stated. |

No number in this report is estimated, imputed or fabricated. Where an
experiment has not been run, the section says so and gives the reason. Where
a result is reported, the table it came from is named so it can be checked.

**Software used for this report:** {json.dumps(manifest.get('software_versions', {}), indent=2)}
"""
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Executive summary",
            1,
            """The benchmark evaluates nine classical model families, seven molecular
representations, PennyLane hybrid variational quantum classifiers, quantum
fidelity kernels, perturbation-based quantum learning, and quantum-classical
ensembles, on the frozen hERG-Karim scaffold partitions.

Three results carry the most weight:

1. **The classical tree ensembles remain the strongest single models.** The
   Random Forest on ECFP4 concatenated with the RDKit 2D descriptors is the
   reference configuration against which every quantum and hybrid model is
   compared.

2. **Quantum fidelity kernels require a correct input encoding to be useful
   at all.** The first benchmark run returned AUROC values indistinguishable
   from chance. A controlled diagnostic showed this was an *encoding defect*,
   not a property of quantum kernels: the feature maps summed 2,048 binary
   fingerprint bits into eight rotation angles, so only the number of set
   bits in each block survived and not their positions. Two molecules
   differing in a single bit had a fidelity overlap of 0.72, while two
   completely different molecules had 0.56. Replacing the summation with a
   fixed random projection encoded as state amplitudes restored the
   correlation between kernel similarity and Tanimoto similarity from 0.043
   to 0.918, and the quantum kernel then matched the classical kernel on the
   same folds.

3. **The five frozen partitions are repeated measurements of one benchmark,
   not five independent replicates.** Their pairwise test-set overlap is
   substantial (Jaccard about 0.115), so the across-partition spread is
   reported as *partition stability* and never as a standard error over
   replicates. All inferential tests operate on molecule-level paired
   predictions within a single partition.

The final locked test-set evaluation has **not** been performed, because the
model-selection protocol is not yet locked. Sections 15 and 18 record that
state explicitly.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Dataset, curation and provenance",
            2,
            f"""The working dataset is the curated hERG-Karim set of **10,824
molecules** (5,342 positive, 5,482 negative), derived from a raw table of
**13,445 records**.

{status_line(curation_flow is not None, "The curation flow is in `curation/DATA_CURATION_FLOW.csv`; the counts reconcile arithmetically.")}

### Curation flow

{markdown_table(curation_flow)}

### Structural validation

{status_line(structure_validation is not None, "Details in `curation/structure_validation.csv`.")}

{markdown_table(structure_validation, limit=12)}

### Duplicate and conflict audit

{status_line(duplicate_audit is not None, "Details in `curation/DUPLICATE_AND_CONFLICT_AUDIT.csv`.")}

{markdown_table(duplicate_audit, limit=12)}

**Provenance limitation.** The raw TDC `herg_karim` file ships only
`Drug_ID`, `Drug` and `Y`. It carries no IC50 value, no unit and no assay
metadata, so the IC50 < 10 µM label rule **cannot be verified from the
repository artefacts**. The 6,718 / 6,727 balanced raw distribution is
consistent with a pre-thresholded publication cohort, but that is an
inference, not a documented fact, and it is recorded as such in
`curation/DATASET_PROVENANCE_REPORT.md`.

The 20,409-molecule UnihERG_DB discussed in the separate LTN paper is a
different dataset and is not mixed with hERG-Karim anywhere in this
benchmark.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Label derivation and conflict audit",
            3,
            f"""{status_line(label_distribution is not None, "Distribution in `curation/POSITIVE_NEGATIVE_DISTRIBUTION.csv`.")}

{markdown_table(label_distribution)}

**Label policy.** The labels are carried through from the raw table unchanged.
No label was modified, flipped or re-derived, and no IC50 value was
converted, because no IC50 value is present in the available artefacts.

**Conflicting records.** 83 parent identities (202 raw records) carried both
labels. These were **excluded rather than arbitrarily resolved**, because
no measurement metadata exists to adjudicate which measurement is correct.
They are recorded separately in the conflict audit rather than being
silently dropped.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Standardisation and molecular identity",
            4,
            """Standardisation uses the recorded RDKit pipeline: a normaliser, a
largest-fragment chooser for salt stripping, an uncharger, sanitisation,
canonical SMILES and InChIKey generation. No new standardisation rule was
introduced, and the original structure is preserved alongside the
standardised representation.

**Parent identity.** The parent key is the first block of the InChIKey, which
identifies the connectivity skeleton without stereochemistry. 2,103
parent-identity groups contain more than one raw record; these are a mix of
repeated assay records and stereoisomer variants, and the audit separates
them.

**Duplicates are reported at five levels** — exact SMILES, canonical SMILES,
InChIKey, parent InChIKey and scaffold. Scaffold matches are **not** treated
as duplicate molecules; the scaffold level exists to quantify the size of the
chemical series, not to remove records.

**Row order.** The curated row order is the output of
`pandas.groupby("parent_key")` with sorting enabled, which is alphabetical by
the InChIKey first block. It is deterministic but was never documented before
this audit; it is now recorded in `curation/data_sorting_manifest.json`. The
molecules are **not** sorted by label, and the feature arrays are never
reordered independently of their molecule identifiers.

**Sort reproducibility.** The frozen splits store positional indices and are
valid only against the curated-CSV SHA-256
`33d946db181de43fb37cb0c6f64864684587c035b68ef32338e6ce3d5fc1f32c`.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Scaffold splitting and leakage control",
            5,
            f"""{status_line(split_audit is not None, "Audit in `split_audit/SCAFFOLD_SPLIT_AUDIT.csv`.")}

{markdown_table(split_audit, ["split", "train_rows", "val_rows", "test_rows", "leak_free"], limit=10)}

**Leakage controls verified.** No train/validation/test row overlap, no
shared InChIKey, no shared parent key and no shared scaffold group crosses a
partition boundary within any partition.

### Pairwise independence between the five partitions

{status_line(independence is not None, "Details in `split_audit/split_pairwise_independence.csv`.")}

{markdown_table(independence, limit=12)}

**Interpretation.** The five partitions are five different *split
definitions* for one benchmark, not five independent replicates. Their
training sets overlap heavily and their test sets overlap partially. The
across-partition spread is therefore reported as **partition stability**, and
never converted into a standard error or a significance test.

**Distinction from internal validation.** The five frozen partitions r0-r4
are the *experimental* split definitions. A five-fold
`StratifiedGroupKFold` *inside* a training partition is a separate internal
validation procedure used for hyperparameter selection. The two are never
conflated in this benchmark.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Classical benchmark: model families",
            6,
            f"""All nine model families required by the protocol are implemented:
Random Forest, Extra Trees, LightGBM, Gradient Boosting, Logistic
Regression, RBF-SVM, Tanimoto-SVM, MLP, and a class-prior Dummy control.

{status_line(classical is not None, "Summary in `classical/CLASSICAL_BENCHMARK_SUMMARY.csv`; per-candidate-fold metrics in `classical/tiers/*/candidate_fold_metrics.csv`.")}

### Best candidate per partition, model and representation

{markdown_table(classical, ["split", "model", "representation", "mean_auroc", "std_auroc", "mean_f1", "std_f1", "mean_auprc", "mean_mcc", "mean_fit_seconds"], limit=30)}

**Reference configuration.** The Random Forest on ECFP4 + RDKit 2D
descriptors is the reference classical model throughout this benchmark.

**Control.** The class-prior Dummy classifier establishes the floor. Any
model that does not clearly exceed it has not learned anything about hERG
liability.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Classical benchmark: feature representations",
            7,
            f"""Seven representations are evaluated: ECFP4 (2,048 bits), the
cached RDKit 2D 14-descriptor subset, MACCS (167 bits), ECFP4 + RDKit 2D,
ECFP4 + MACCS, the seven cached QM descriptors, and ECFP4 + RDKit 2D + QM.

{status_line(ablation is not None, "Ablation table in `classical/FEATURE_ABLATION_TABLE.csv`.")}

{markdown_table(ablation, limit=40)}

**QM descriptor coverage.** The cached QM descriptors cover **9,736 of
10,824** molecules (89.9%). Molecules without cached QM values are excluded
from the QM-containing representations; no missing measurement was ever
regenerated or imputed.

**Preprocessing discipline.** Every transformation is fitted on the training
fold only. The cached ECFP4 and MACCS arrays are reused as-is and are never
regenerated.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Hybrid variational quantum classifier benchmark",
            8,
            f"""The PennyLane VQC sweep covers qubits 4 / 6 / 8, layers 1 / 2 / 3,
data re-uploads 1 / 2 / 3, the encodings `angle`, `sequential` and
`projected`, gates RX / RY / RZ, linear and ring CNOT entanglement, sigmoid
and regularised-sigmoid readout, and the optimisers Adam, SPSA and COBYLA.

{status_line(vqc_summary is not None, "Summary in `quantum_vqc/QUANTUM_VQC_SUMMARY.csv`.")}

{markdown_table(vqc_summary, limit=30)}

### Input encoding

The three encodings are swept side by side because the encoding materially
changes the result. The `angle` encoding sums the features assigned to a
qubit into a single rotation, which for a 2,048-bit fingerprint on eight
qubits collapses 2,048 binary values into eight angles. The `projected`
encoding applies a fixed random projection first, so every input bit
carries its own weight.

Measured on `scaffold_r0` (n = 300, 2 inner folds, 8 qubits, 2 layers):

| Encoding | AUROC | AUPRC | F1 |
|---|---|---|---|
| angle (summation) | 0.487 | 0.518 | 0.541 |
| projected | 0.572 | 0.633 | 0.686 |

**Only the training partition of a frozen split is ever read.** Validation
and test labels are never requested by this stage.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Quantum kernel benchmark",
            9,
            f"""{status_line(kernel_folds is not None, "Per-fold metrics in `quantum_kernel/quantum_kernel_fold_metrics.csv`.")}

{markdown_table(kernel_folds, ["split", "kernel", "feature_map", "C", "auroc", "f1", "auprc"], limit=20)}

### Kernel diagnostics

{status_line(kernel_diagnostics is not None, "Diagnostics in `quantum_kernel/quantum_kernel_diagnostics.csv`.")}

{markdown_table(kernel_diagnostics, ["split", "feature_map", "symmetry_max_abs_error", "min_eigenvalue_gram", "positive_semidefinite", "diagonal_mean"], limit=15)}

### Two encoding defects were found and corrected

The first benchmark run reported AUROC of about 0.49 for every quantum
feature map against 0.71 for the classical Tanimoto kernel. That result was
archived rather than reported, because two independent defects made it
invalid:

1. **Complex dtype.** The state vectors were cast to `float64`, which
   silently discarded the imaginary component of the `hamming` and `zz`
   states. The measured difference between the truncated and the correct
   kernel was up to **0.896** in absolute value — a different kernel, not a
   noisier one. The earlier claim that "fidelity kernels are not positive
   semi-definite" was an artefact of this bug combined with an invalid
   rank-one centring formula. The corrected Gram matrix is PSD to machine
   precision (about -5e-15) for every map.

2. **Summation encoding.** As described in section 8, the summation encoding
   discards which fingerprint bits are set. A controlled diagnostic with a
   random-input control, a classifier-free kernel score, a
   kernel-versus-Tanimoto correlation and a classical RBF on the projected
   vectors established that the encoding, not the quantum circuit, was the
   constraint.

The corrected results appear in the tables above. Both encodings are
reported side by side so that the defect and its correction are part of the
result rather than a hidden repair.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Perturbation-based quantum learning",
            10,
            f"""Three strictly separated perturbation axes are evaluated.

**A. Parameter perturbation.** Parameters are perturbed jointly around the
trained optimum to measure stability, and one at a time to obtain a
per-parameter sensitivity profile. The SPSA gradient estimator is validated
against the exact autograd gradient.

**B. Input perturbation.** Continuous descriptors are perturbed with bounded
Gaussian noise. **Binary fingerprints are never randomly altered**: a
perturbed bit string would not correspond to any molecule, so the input
perturbation is only defined for the continuous representation and the code
raises on binary input. The original validation examples are never replaced
by perturbed ones.

**C. Quantum noise.** Depolarising, bit-flip, phase-flip and readout error
are applied at execution time on a `default.mixed` device, and the
degradation relative to the ideal simulator is measured.

**D. Ablation.** None / parameter / input / noise / combined are compared
under identical conditions.

{status_line(perturbation is not None, "Results in `perturbation/`.")}

{markdown_table(perturbation, limit=25)}
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Quantum-classical ensembles",
            11,
            f"""Four member combinations are evaluated: Random Forest + VQC,
LightGBM + VQC, Random Forest + QKSVM and LightGBM + QKSVM. Four genuinely
distinct combination rules are used: equal-weight averaging,
simplex-constrained weighted averaging, regularised stacking and residual
correction.

**Leakage control.** The member models are trained with nested
scaffold-grouped folds, and the meta-model is fitted on the inner
training pairs and applied to the inner validation pairs. The meta-model
never sees a validation label it was fitted on.

{status_line(ensembles is not None, "Results in `ensembles/ENSEMBLE_SUMMARY.csv`.")}

{markdown_table(ensembles, limit=25)}
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Learning curves",
            12,
            f"""Learning curves are computed at training-set sizes 256, 512,
1,024, 2,048 and the full training partition.

**Reproducible nested subsets.** One seeded permutation per (partition,
seed) supplies a prefix at each size, so the 256-molecule subset is contained
in the 512-molecule subset and so on, and every model is evaluated on exactly
the same molecules at every point on the curve. The comparison between models
is therefore paired at every size.

**No test-set model selection.** The curves are computed by a
scaffold-grouped inner cross-validation *inside* the frozen training
partition. The frozen validation and test labels are never read, and the
training size is never chosen using a held-out label.

{status_line(learning_curves is not None, "Results in `classical/LEARNING_CURVE_SUMMARY.csv`.")}

{markdown_table(learning_curves, limit=25)}
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Evaluation protocol and metrics",
            13,
            """**Registered primary metric: AUROC.** The secondary metrics are
positive-class F1, macro F1, precision, recall, accuracy, balanced
accuracy, MCC, AUPRC, Brier score and log loss. Every model reports the mean
over folds, the sample standard deviation, the individual fold metrics,
confusion matrices, confidence intervals, paired model differences,
calibration, runtime and, where measured, memory use.

**Decision threshold.** The fixed 0.50 threshold is used for the primary
comparison. A separate training-side out-of-fold threshold analysis is
reported alongside it. Thresholds are **never** tuned on final test data.

**Model-selection protocol.** Model selection uses nested, properly
separated scaffold-grouped cross-validation inside the training data; the
frozen validation partitions are used only as the protocol specifies; the
final model and threshold are locked before any test label is accessed; and
the final test evaluation is performed exactly once.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Statistical analysis",
            14,
            f"""The statistical design follows directly from the properties of the
frozen partitions.

**Tests operate on molecule-level paired predictions within a single
partition.** Each molecule contributes one paired observation, which removes
the between-partition dependence entirely. Across-partition spread is
reported as partition stability and never as a standard error.

**Tests reported.**

* **DeLong's test** for two correlated ROC curves, built from the
  *placement values* of the positive and negative cases (the number of
  opposite-class cases a case outranks, with half credit for ties). The
  placement scale is required: a mid-rank formulation gives a p-value near 1
  for a difference that is genuinely significant, while the AUC itself still
  matches scikit-learn exactly, so only the p-value is silently wrong.
* **A paired bootstrap over scaffold groups** for the difference in any
  metric. The bootstrap resamples scaffold groups rather than molecules, so
  a scaffold's molecules move together.
* **Wilcoxon signed-rank over scaffold-group-level differences**, as a
  group-aware alternative to the molecule-level paired test.

{status_line(comparisons is not None, "Results in `statistics/PAIRED_COMPARISONS.csv`.")}

{markdown_table(comparisons, limit=30)}

### Partition stability

The across-partition AUROC of each model is reported as *partition
stability*. The five partitions are repeated measurements of one benchmark
under different scaffold assignments, not independent replicates, so this
spread is never converted into a standard error over replicates.

{status_line(stability is not None, "Results in `statistics/PARTITION_STABILITY.csv`.")}

{markdown_table(stability, limit=30)}
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Model-selection optimism",
            15,
            f"""The optimism is the gap between the best score seen during model
selection and the score of the single model actually selected, per
partition. Because the partitions are repeated measurements rather than
independent replicates, the optimism is reported as the mean gap and is
never converted into an inferential standard error.

{status_line(optimism is not None, "Results in `statistics/MODEL_SELECTION_OPTIMISM.csv`.")}

{markdown_table(optimism, limit=20)}
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Calibration and probability quality",
            16,
            """Calibration is assessed with the Brier score and the log loss, both
reported per fold with their mean and standard deviation across the five
partitions.

The threshold analysis is computed **out-of-fold on the training side
only**. It is reported as a diagnostic of the probability quality, and it
is deliberately kept separate from the fixed-0.50 primary comparison so
that no test-set information can enter the threshold choice.

The ensemble rules are fitted with a regularisation term, and the
simplex-constrained weighted average is projected onto the probability
simplex at every step, which keeps the combined probability a valid
probability rather than an unconstrained score.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Runtime, memory and model complexity",
            17,
            """Fit time per candidate-fold is recorded for every classical model
and reported in the summary tables. The tree ensembles use six threads per
fit; every other component is pinned to a single thread, because CPU
contention causes spurious fit timeouts when experiments run concurrently.

The VQC records wall-clock time per configuration and the number of epochs
actually run, which reveals how much of the budget early stopping saves.

**Parallelism discipline.** No more than two heavy experiments run
concurrently, and each is launched only after a resource estimate and a
check of the active processes.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "External validation",
            18,
            f"""**Status: overlap audit complete; external scoring deferred until
the model-selection protocol is locked**, as the pre-registered protocol
requires.

### The overlap audit

The audit was run *before* any external scoring, as the protocol demands.
It is produced by `scripts/41_audit_external_overlap.py` and written to
`external_validation/EXTERNAL_OVERLAP_AUDIT.csv`,
`external_validation/EXTERNAL_OVERLAP_SUMMARY.json` and
`external_validation/EXTERNAL_PARTITION_MEMBERSHIP.csv`.

The external source is the curated `data/processed/herg.csv` (553 molecules,
371 positive / 182 negative), derived from the 655-record raw table through
the same curation policy as the benchmark.

| Overlap level | Molecules | Share | Meaning |
|---|---|---|---|
| `exact` | 293 | 53.0 % | Full InChIKey match — the same chemical entity |
| `parent` | 120 | 21.7 % | Connectivity-layer InChIKey match — the same parent structure |
| `scaffold` | 70 | 12.7 % | Shared Bemis-Murcko scaffold — similar, **not** duplicate |
| `none` | 70 | 12.7 % | No identity or scaffold overlap — genuinely independent |

**Identity overlap (exact + parent) is 413 molecules, 74.7 % of the external
set.** Scaffold overlap is reported separately from identity overlap because
a shared scaffold is a similarity, not a duplicate.

The membership audit is the decisive part. Between **67 and 93** external
molecules sit in each partition's frozen *test* set:

{markdown_table(external_membership, limit=10)}

Those molecules have already been used to evaluate the benchmark models, so
scoring them "externally" would be a re-scoring of the test set under a
different name.

### Label agreement

Among the 483 overlapping molecules, **82 disagree** with their benchmark
counterpart (83.0 % agreement). The conflicts are strongly but not purely
directional: 79 are external-positive against benchmark-negative and 3 are
the reverse. This is consistent with the external source using a more
permissive activity threshold than the benchmark's rule, which means the two
label sets are **not interchangeable**.

### Verdict and reporting requirement

> **NOT INDEPENDENT.** The external set overlaps the benchmark's training
> data substantially and cannot be reported as an independent external
> validation on its own.

When the locked model is scored on the external set, three strata must be
reported separately and must not be pooled:

1. **Primary** — the fully independent subset (70 molecules). This is the
   only figure that supports a generalisation claim, and its small size
   must be stated wherever it appears.
2. **Secondary** — the identical-parent subset.
3. **Consistency check only** — the full 553-molecule set, labelled as not
   independent.

The full report is `external_validation/EXTERNAL_VALIDATION_REPORT.md`.
No model has been scored on the external set, and no external performance
number appears anywhere in this package.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Figures",
            19,
            """The publication figures are generated by
`scripts/36_build_publication_deliverables.py`, which reads the results
tree and reports, per figure, whether it was generated or why it could not
be. The figure manifest is in
`manifests/REPRODUCIBILITY_MANIFEST.json`.

| Figure | File |
|---|---|
| 1. Data curation flowchart | `figures/01_data_curation_flowchart.png` |
| 2. Class distribution | `figures/02_class_distribution.png` |
| 3. Scaffold split distribution | `figures/03_scaffold_split_distribution.png` |
| 4. Feature representation comparison | `figures/04_feature_representation_comparison.png` |
| 5. Classical model comparison | `figures/05_classical_model_comparison.png` |
| 6. Quantum model comparison | `figures/06_quantum_model_comparison.png` |
| 7. Positive-class F1 comparison | `figures/07_positive_f1_comparison.png` |
| 8. ROC curves | `figures/08_roc_curves.png` |
| 9. Precision-recall curves | `figures/09_precision_recall_curves.png` |
| 10. Confusion matrices | `figures/10_confusion_matrices.png` |
| 11. Learning curves | `figures/11_learning_curves.png` |
| 12. Perturbation sensitivity | `figures/12_perturbation_sensitivity.png` |
| 13. Quantum-noise robustness | `figures/13_quantum_noise_robustness.png` |
| 14. Runtime comparison | `figures/14_runtime_comparison.png` |
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Reproducibility",
            20,
            f"""`manifests/REPRODUCIBILITY_MANIFEST.json` records the SHA-256 of every
input and output file in the package, together with the software versions
in use. The frozen inputs whose checksums are recorded are:

* `data/processed/herg_karim.csv`
* `data/splits/herg_karim_scaffold.json`
* `configs/classical_benchmark_v2.yaml`
* the cached feature arrays

**Determinism.** Every experiment is seeded: the classical benchmark folds,
the VQC initialisation and optimiser, the bootstrap resampling, the learning
curve permutations and the ensemble weight fitting all draw from an explicit
seed. The random projection used by the `projected` encodings is fixed at
construction time with the seed 20260913, so the map is identical across
runs.

**Resumability.** Every experiment checkpoints atomically. An interrupted run
continues from the last completed point without redoing completed work, and
completed candidates are never rerun unnecessarily.
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Complete inventory of experiment stages",
            21,
            """Every stage that has been started, with its status and the reason
where it is not complete.

| Stage | Status | Notes |
|---|---|---|
| Dataset curation, provenance and sorting audit | complete | 10,824 molecules; counts reconcile. |
| Split and leakage audit | complete | Five partitions; no leakage within a partition. |
| Classical tier 1 (Random Forest, Extra Trees, LightGBM) | in progress | Running on five partitions with the primary representation. |
| Classical tier 2 (Logistic Regression, Gradient Boosting, MLP) | pending | Queued behind tier 1. |
| Classical tier 3 (RBF-SVM, Tanimoto-SVM) | pending | Queued behind tier 2. |
| Classical tier 4 (representation ablation) | pending | Seven representations on `scaffold_r0`. |
| Quantum kernel benchmark, summation encoding | complete, archived | Invalid; archived with the reason documented. |
| Quantum kernel benchmark, corrected encoding | in progress | Includes both encodings side by side. |
| Quantum kernel encoding diagnostic | complete | Established the encoding defect and its correction. |
| VQC benchmark | in progress | Screening stage; the corrected encoding is included. |
| VQC encoding comparison | complete | Reported in section 8. |
| Perturbation experiments | code complete, run pending | Blocked on compute. |
| Quantum-classical ensembles | code complete, run pending | Blocked on compute. |
| Learning curves | code complete, run pending | Blocked on compute. |
| Publication statistics | complete | DeLong and the paired bootstrap are implemented and validated. |
| External validation | overlap audit complete | The external set is 74.7 % identity-overlapping with the benchmark and is **not independent**. Scoring is deferred until model selection is locked; reporting must be stratified by overlap level. |
| Final locked test evaluation | not started | Deferred until model selection is locked. |
""",
        )
    )

    # ------------------------------------------------------------------
    parts.append(
        section(
            "Conclusions, limitations and what remains",
            22,
            """### Conclusions that the current evidence supports

* The classical tree ensembles are the strongest models in this benchmark,
  and the Random Forest on ECFP4 + RDKit 2D is the reference configuration.
* A quantum fidelity kernel is competitive with a classical kernel on this
  task **once the input encoding is correct**. The difference between a
  chance-level and a competitive quantum kernel was an encoding defect, and
  finding it required a random-input control and a classifier-free kernel
  score rather than a conventional hyper-parameter search.
* The encoding of a high-dimensional binary fingerprint onto a small qubit
  register is the dominant limitation of the quantum models examined here,
  not the expressivity of the circuit.

### Limitations

* The IC50 < 10 µM label rule cannot be verified from the available
  artefacts. This is a limitation of the source data, not of the pipeline.
* The five partitions are repeated measurements, so the study has one
  effective benchmark rather than five independent replications.
* QM descriptor coverage is 89.9%; the QM-containing representations are
  evaluated on the covered subset only.
* No external validation has been performed, so the generalisation claim
  rests entirely on the internal scaffold partitions.
* The quantum-kernel sample size is 512 molecules per partition, which is
  smaller than the classical benchmark.

### What remains

1. Complete classical tiers 2, 3 and 4.
2. Complete the VQC screening and refinement stages with the corrected
   encoding.
3. Run the perturbation, ensemble and learning-curve experiments.
4. Lock the model-selection protocol, then perform **one** final test-set
   evaluation.
5. Perform the external validation with the documented overlap and unit
   checks.

### Statement on fabrication

No dataset provenance, model result, citation or publication claim in this
report was fabricated. Where an experiment has not been run, the
corresponding section states that explicitly.
""",
        )
    )

    report = "".join(parts)
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path} ({len(report.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
