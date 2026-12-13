# Archived: quantum kernel benchmark with the summation encoding

These files are the output of the quantum-kernel benchmark run on 2026-12-13
using the `hamming`, `angle` and `zz` feature maps.

## Why these results are archived and not reported

The quantum kernels in this archive achieve an AUROC of 0.49 — indistinguishable
from chance — while the classical Tanimoto kernel on the same folds reaches
0.71. That gap was initially read as a scientific finding about the
limitations of quantum kernels. A controlled diagnostic
(`scripts/37_diagnose_quantum_kernel_signal.py`) showed it was an **encoding
defect in the feature map**, not a property of quantum kernels.

## The defect

The `hamming`, `angle` and `zz` feature maps *sum* the input features that
belong to a qubit and apply the sum as a single rotation:

```python
total = x[start % n_features]
for offset in range(1, features_per_qubit):
    total = total + x[(start + offset) % n_features]
qml.RZ(total, wires=wire)
```

For a 2,048-bit ECFP4 fingerprint on eight qubits this collapses 2,048 binary
values into **eight rotation angles**. The only surviving information is how
many bits are set in each block of 256 — not which bits are set.

Measured consequence: two molecules differing in a **single** bit had a
fidelity overlap of 0.72, while two completely different molecules had 0.56.
The kernel barely distinguished the two cases.

## The diagnostic ladder that isolated it

1. **Random feature-map control.** The identical circuit fed random vectors
   instead of fingerprints. The quantum kernel scored *below* this control, so
   the classifier was not at fault.
2. **Kernel used directly as a score**, with no classifier at all. The
   quantum kernel gave 0.48 while the classical Tanimoto kernel gave 0.79.
3. **Kernel-similarity versus Tanimoto-similarity correlation.** 0.043 for
   the quantum kernel: the kernel carried essentially no molecular
   information.
4. **A classical RBF SVM on the projected vectors**, which isolated the
   dimensionality as the binding constraint rather than the circuit:
   a 16-dimensional projection dropped the classical AUROC from 0.747 to
   0.618, while a 256-dimensional projection retained 0.762.

## The correction

The `projected` feature map applies a fixed random projection `x -> x W` and
encodes the projected coordinates as **state amplitudes** rather than
rotation angles. The register holds `2 ** qubits` amplitudes, so with ten
qubits a 2,048-bit fingerprint is projected onto 1,024 coordinates and every
amplitude is used.

| encoding | kernel-vs-Tanimoto Pearson | quantum SVM AUROC |
|---|---|---|
| summation, 8 qubits | 0.043 | 0.498 |
| projected, 8 qubits | 0.799 | 0.753 |
| projected, 10 qubits | 0.918 | 0.771 |

Classical Tanimoto SVM on the same folds: 0.746. The corrected quantum
kernel matches or exceeds the classical kernel. Confirmed on `scaffold_r1`
(correlation 0.928; quantum 0.736 versus classical 0.734).

## What this archive is still good for

The summation-encoding results are retained as the *baseline* of the encoding
comparison. The re-run benchmark reports both encodings side by side, so the
defect and its correction are part of the reported result rather than a
hidden correction.
