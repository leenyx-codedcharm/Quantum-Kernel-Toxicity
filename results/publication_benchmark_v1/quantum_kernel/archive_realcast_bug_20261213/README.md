# Archived: quantum kernel outputs from the real-cast state-vector bug

These files were produced on 2026-12-13 by
`scripts/31_benchmark_quantum_kernel.py` before the state-vector dtype bug was
fixed. They are retained for provenance and are **superseded** by the outputs in
the parent directory.

## Why these results are invalid

`src/qktox/pennylane_kernel.py` originally cast the PennyLane state vector to
`float64` before computing the fidelity

    K(x, x') = |<U(x) | U(x')>|^2

The `hamming` and `zz` feature maps produce states with a non-zero imaginary
component (max |imag| ~ 0.25 on the hamming map). Casting to a real dtype
silently discarded that component, so the kernel was computed from truncated
amplitudes rather than the full complex overlap.

Measured impact on a 24x24 test matrix: maximum absolute difference between the
truncated kernel and the correct complex kernel was **0.896** — not a small
numerical perturbation but a different kernel.

Two secondary issues were corrected at the same time:

1. The `kernel_diagnostics` centring step used
   `K - outer(diag, diag) / mean(diag)`, which is a rank-one subtraction and
   not a projection. It can destroy the PSD property of a valid Gram matrix.
   It was replaced by the standard double-centring `H K H`.
2. The PSD claim was evaluated on the *centred* matrix rather than on the
   Gram matrix itself. For a fidelity kernel the uncentred matrix is a Gram
   matrix of the prepared states and is the matrix an SVM actually consumes.

## Consequence for the earlier "kernels are not PSD" observation

An earlier exploratory finding in this project reported that the PennyLane
squared-fidelity kernels were not positive semi-definite (minimum eigenvalue
around -37). That conclusion was an artefact of the two bugs above, not a
property of the kernels. With the complex dtype and correct centring, the raw
Gram matrix is positive semi-definite to machine precision (minimum eigenvalue
of order 1e-15) for every feature map tested.

Any downstream document, figure or report that repeats the "fidelity kernels
are not PSD" claim must be corrected.

## Files

- `QUANTUM_KERNEL_BENCHMARK.csv` — per-split summary table (superseded)
- `quantum_kernel_fold_metrics.csv` — per-fold metrics (superseded)
- `quantum_kernel_diagnostics.csv` — kernel diagnostics (superseded; the
  `min_eigenvalue_centred` column reflects the invalid centring formula and
  there is no `min_eigenvalue_gram` column)
- `quantum_kernel_manifest.json` — run manifest for the superseded run

The run was stopped after `scaffold_r0` had completed all eight feature maps
and `scaffold_r1` had started, i.e. the archived tables are also incomplete.
