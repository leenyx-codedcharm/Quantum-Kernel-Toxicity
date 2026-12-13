# `paper/` — the protocol, progress reports and the manuscript

---

## What this directory contains

| Path | Contents |
|---|---|
| `protocol.md` | **The pre-registered protocol**, with dated addenda for every later extension. |
| `progress_reports/` | `Quantum_Kernel_Toxicity_Overall_Progress_Report.pdf` — the overall progress report. |
| `quantum_benchmark/` | The LaTeX manuscript: `main.tex`, `references.bib`, `sections/`. |

---

## The important files

### `protocol.md` — the authoritative record

This file records **what was registered before what**. It is not a summary of
results; it is the commitments made in advance.

| Section | What it registers |
|---|---|
| The header | The primary dataset, the primary metric (AUROC), the frozen novelty bins, the label-access policy, the equal tuning budget, and the reporting rules across the five repeats. |
| `2026-11-18` fidelity-kernel pilot | The 64/128/128 pilot design, the training-fitted scaler and PCA, the feature map, the matched Tanimoto control, and the lock-before-test rule. |
| `2026-11-05` reporting addendum | The supplementary thresholded metrics — explicitly **not** newly pre-registered primary endpoints. |
| `2026-11-18` trainable fidelity kernel | The SLSQP/4-rotation design and the locked C and class-weight selection. |
| `2026-11-19` QM-QRC structural pilot | Marked **exploratory, not pre-registered**, because its sampled test labels had already been observed. |
| `2026-11-19` GFN2-xTB feasibility pilot | The training-only, 32-molecule design. |
| QM-QRC feature-fusion design | The three representation variants, the training-only preprocessing, and the identity-checksum requirement. |
| QM-QRC descriptor coverage plan | The 9,780-molecule plan across all five splits. |
| `2026-12-07` expanded classical benchmark | The 12-candidate, five-fold, training-only grouped-CV design. |
| `2026-12-07` hERG-70 external-label addendum | The pIC50 ≥ 5 endpoint and the pIC50 > 5 sensitivity analysis. |
| `2026-12-07` secondary and xTB addendum | The secondary-dataset design and the coverage-limited xTB track. |
| `2026-12-07` external duplicate-handling addendum | The first-InChIKey-block grouping rule for the external cohort. |
| `2026-12-07` grouped-CV F1 reporting addendum | The descriptive F1 replay at a fixed 0.5 threshold. |

> The protocol's own words: *"No performance results are asserted here. A
> result without a quantum gain is valid; do not claim quantum advantage."*

### `quantum_benchmark/` — the manuscript

| File | Contents |
|---|---|
| `main.tex` | The document root. |
| `references.bib` | The bibliography. |
| `sections/abstract.tex` | The abstract. |
| `sections/introduction.tex` | The introduction. |
| `sections/methodology.tex` | The methods. |
| `sections/results.tex` | The results. |
| `sections/discussion.tex` | The discussion. |
| `sections/limitations.tex` | The limitations. |
| `sections/reproducibility.tex` | The reproducibility statement. |

---

## Required inputs

The manuscript draws its numbers from
[`../results/`](../results/README.md) and its methods from
[`../docs/`](../docs/README.md). Every figure it cites has a source path in
the results index.

---

## Expected outputs

The manuscript builds to a PDF. The progress report is already generated and
committed.

---

## How to build

```bash
cd paper/quantum_benchmark
latexmk -pdf main.tex
```

The build is **not** part of the test suite and requires a LaTeX
distribution, which is not installed in the project environments.

---

## Rules

- **Never write a result into the protocol.** The protocol records
  commitments, not outcomes. Results belong in the results tree.
- **Dated addenda, not edits.** When a stage extends the protocol, add a new
  dated section rather than modifying an earlier one — the sequence is the
  provenance.
- Any pilot whose test labels were observed before its methods were written
  is marked **exploratory**. See the QM-QRC structural pilot for the
  precedent.

---

Related: [`../docs/benchmark_protocol.md`](../docs/benchmark_protocol.md) ·
[`../docs/reproducibility.md`](../docs/reproducibility.md) ·
[`../results/README.md`](../results/README.md) ·
[`quantum_benchmark/README.md`](quantum_benchmark/README.md)
