# Quantum Benchmark Report

The editable LaTeX source for the matched hERG-Karim quantum benchmark
report.

**This directory does not assert completed five-split or DILI benchmarks.**
The manuscript's claims are bounded by what the results tree actually
contains, and by the scope notes in
[`../../docs/results_summary.md`](../../docs/results_summary.md).

---

## Contents

| File | Contents |
|---|---|
| `main.tex` | The document root and the preamble. |
| `references.bib` | The bibliography. |
| `sections/abstract.tex` | The abstract. |
| `sections/introduction.tex` | The introduction. |
| `sections/methodology.tex` | The methods — the dataset, the curation, the protocol and the quantum stack. |
| `sections/results.tex` | The results. |
| `sections/discussion.tex` | The discussion. |
| `sections/limitations.tex` | The limitations. |
| `sections/reproducibility.tex` | The reproducibility statement. |

---

## Building

```bash
cd paper/quantum_benchmark
latexmk -pdf main.tex
```

Requires a LaTeX distribution, which is **not** installed in the project
virtual environments. The build is not part of the test suite.

---

## Rules for editing

1. **Every figure cites a source path.** A number without a source in
   [`../../results/benchmark_summaries/RESULTS_INDEX.md`](../../results/benchmark_summaries/RESULTS_INDEX.md)
   is not usable in the manuscript.
2. **Scope notes travel with the numbers.** A figure pooled over five splits
   and a figure from one cohort must not be presented side by side without
   saying which is which.
3. **The negative results stay in.** The quantum fidelity kernel at chance,
   the ensemble that did not improve, and the perturbation-aware training
   that did not help are all part of the result.
4. **The pre-registered protocol is in [`../protocol.md`](../protocol.md)** —
   not in this manuscript. The manuscript reports outcomes; the protocol
   records commitments.

---

Related: [`../README.md`](../README.md) ·
[`../../docs/results_summary.md`](../../docs/results_summary.md) ·
[`../../docs/limitations.md`](../../docs/limitations.md)
