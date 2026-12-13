# Quantum machine learning: methods and results

## Environment

| Package | Version |
|---|---|
| PennyLane | 0.45.1 |
| PennyLane Lightning | 0.45.0 |
| Python | 3.11.9 |

PennyLane is the primary framework for new quantum model development. The
earlier Qiskit experiments are retained as historical references. The quantum
stack runs in a **separate virtual environment** (`.venv-pennylane`) because
the RDKit and quantum dependency sets resolve differently in a single
interpreter. See [reproducibility.md](reproducibility.md).

---

## The building blocks

### Qubits

The circuits use a small number of qubits (2, 4 or 6). Four is the default
throughout the VQC experiments. Fewer than two qubits raises `ValueError`.

### Angle encoding

A classical feature vector is turned into rotation angles. The critical
finding of this project is that **how** the features are mapped onto angles
decides whether the circuit can learn at all. Four encodings are implemented:

| Encoding | Projections per qubit | What survives |
|---|---:|---|
| `angle` | 0 | The features assigned to a qubit are **summed** into one rotation angle. |
| `sequential` | 0 | Each feature is encoded in sequence onto `slot % qubits`. |
| `projected` | 1 | `X @ projection`; the projection width equals the qubit count. |
| `multi_projected` | 4 (default) | `X @ projection`; the projection width equals `qubits × projections_per_qubit`, and wire *w* uses columns `w·ppq + offset`. |

### The summation-encoding defect

The `angle` encoding sums the features belonging to a qubit into a single
rotation. For a 2,048-bit ECFP4 fingerprint on eight qubits this collapses
**2,048 binary values into eight rotation angles**. The only surviving
information is *how many* bits are set in each block of 256 — not *which* bits
are set.

Measured consequence: two molecules differing in a **single** bit had a fidelity
overlap of **0.72**, while two completely different molecules had **0.56**. The
kernel barely distinguished the two cases. The quantum-kernel similarity
correlates with Tanimoto at only **0.043** under the summation encoding, against
**0.918** for the projected encoding at ten qubits.

This was initially misread as a scientific finding about the limitations of
quantum kernels. It was an encoding defect. The archived outputs are retained
under `results/publication_benchmark_v1/quantum_kernel/archive_summation_encoding_20261213/`.

### The base-rate collapse

With a single random projection per qubit, the VQC's training loss floored at
**ln(2) = 0.6931** — the loss of a constant predictor — for *every* learning
rate and *every* qubit count. Per-coordinate AUROC sat in the 0.45–0.53 range,
the observable spread was 0.031 and the logit standard deviation 0.029. The
circuit had lost the molecule's identity before training even started.

With **four** projections per qubit: observable spread 0.120, logit standard
deviation 0.524, training loss 0.667 and AUROC 0.634. The collapse was resolved
by widening the projection, not by adding capacity.

### Rotation gates

`RX`, `RY` and `RZ` are all supported. One rotation angle is allocated per
qubit per layer, so the parameter count is `layers × qubits`.

### Entanglement

`CNOT` gates. Two patterns:

- `linear` — consecutive pairs: (0,1), (1,2), (2,3), …
- `ring` — the linear pairs plus (qubits−1, 0) when there are at least 3 qubits.

### Pauli-Z measurement

The `sigmoid` readout measures `⟨Z⟩` on each qubit, and — when
`extra_observables=True` — `⟨Z_i Z_j⟩` on each entangled pair. For 4 qubits
with linear entanglement that is 4 single-qubit plus 3 two-qubit observables,
7 in total.

### The overlap readout

The `overlap` readout instead reads the **squared fidelity** of the prepared
state against a set of reference states:

```
K(x, x') = |⟨ψ(x) | ψ(x')⟩|²
```

16 reference states are used by default. They are selected from the
**training molecules only** — the molecules closest to the class centroids in
the encoded space, half per class, with overflow backfill. The reference
states are prepared once at the initial parameters and then **held fixed**, so
they contribute no trainable parameters.

The states are unit-normalised before the overlap is taken, and the overlap is
computed as `abs(conj(stacked) @ reference_states.T) ** 2`.

**Why this readout exists.** On 60 hERG-Karim molecules, the centred cosine
similarity of the PauliZ observable vector correlates with Tanimoto at
**−0.006** (top-50 similarity overlap: 0 of 50), while the squared fidelity
correlates at **+0.828** (top-50 overlap: 42 of 50). The observable readout
destroys the similarity structure that the state fidelity preserves.

The overlap QNode uses `diff_method="backprop"`, because parameter-shift
differentiation cannot handle a state-vector circuit.

---

## The variational quantum circuit

### Structure

```
multi_projected encoding  →  variational layer (RY/RX/RZ + CNOT)  →  readout
```

The variational layer count, the qubit count, the encoding mode, the gate
family, the entanglement pattern and the readout are all configurable through
the `VQCSpec` dataclass in `src/qktox/pennylane_vqc.py`.

### Data re-uploading

The data encoding is re-applied between trainable layers when
`reuploads > 1` and the layer is not the last one. So `reuploads=2` on
`layers=2` yields **one** re-encode (before the final layer); `reuploads=3`
yields two.

**Re-uploading did not help in the tested setup.** On the locked cohort,
moving from 1 encoding block to 2 blocks *reduced* the positive F1 from 0.6942
to 0.6783 and the AUROC from 0.6783 to 0.6629. The re-upload axis is not where
the remaining headroom is.

### Readouts

- **`sigmoid`** — the PauliZ observable vector, combined with a trainable
  readout head and bias through a logistic function. The head is initialised
  from `N(0, 0.08)`.
- **`regularised_sigmoid`** — the same, plus a `readout_regularisation ×
  Σ head²` penalty.
- **`overlap`** — the 16 squared-fidelity features, with a logistic readout.

### The classical head refit

In the fast-improvement experiment the classical head is **refit in closed
form** on the training cohort after the variational optimisation, using a
regularised logistic regression (`LogisticRegression(C=1.0, max_iter=2000)`,
with `class_weight="balanced"` for the weighted-BCE objective).

This was the fix for the seed-dependent decision boundary. Previously the same
configuration produced between 26 % and 75 % predicted positives on the same
869 molecules depending only on the random seed. After the refit, the
predicted-positive rate for the best configuration is **0.7227 ± 0.0407**.

The refit also means the final model is no longer purely the product of the
variational optimisation — the circuit provides the features and the logistic
regression provides the decision rule.

### Optimisers

| Optimiser | Configuration |
|---|---|
| `adam` | `qml.AdamOptimizer(stepsize=learning_rate)` |
| `spsa` | `qml.SPSAOptimizer(maxiter=100, alpha=0.602, gamma=0.101, c=0.2, a=0.2, A=10.0)` |
| `cobyla` | A SciPy `scipy.optimize.minimize(method="COBYLA")` adapter, because PennyLane removed its own COBYLA in the 0.44/0.45 cycle. |

> **Note on the SPSA keywords.** The `alpha`/`gamma`/`c`/`a`/`A` names are the
> PennyLane 0.45 spelling. The source comment states that the keywords are
> "selected from the installed signature", but in fact they are hard-coded —
> so this module requires PennyLane ≥ 0.45.

**Adam was the optimiser used in every configuration of the fast-improvement
experiment.** SPSA was not run: with a measured runtime of 13 s per
configuration, the three-configuration shortlist did not leave room for a
fourth optimiser axis.

### Devices

`spec.device` is passed straight to `qml.device(...)`. The default is
**`default.qubit`**.

This default is a measured decision. On a 409-molecule batch of the same
4-qubit circuit:

| Operation | `lightning.qubit` | `default.qubit` |
|---|---:|---:|
| Forward pass | 2.05 s | **0.009 s** |
| Gradient | 2.06 s | **0.018 s** |

The two are numerically identical for this circuit. `lightning.qubit` remains
available for the PauliZ path and for the noisy runs, which use
`default.mixed` with 2,000 shots.

### Losses

All three are written with `autograd.numpy.logaddexp` so that they are
numerically stable for large logits and differentiable by PennyLane's autograd
interface. The sigmoid is never formed inside the objective, because forming it
explicitly makes the gradient vanish when the logits are large.

| Loss | Definition |
|---|---|
| `bce` | `mean(logaddexp(0, z) − y·z)` |
| `weighted_bce` | `mean(w(y)·(logaddexp(0, z) − y·z))`, with `w(y) = 1 + (positive_weight − 1)·y` |
| `focal` | `mean((1 − p_t)^γ · (logaddexp(0, z) − y·z))`, with `p_t = sigmoid(z·(2y−1))` and `γ = 2` |

---

## Quantum fidelity kernels

### Feature maps

`hamming`, `angle`, `amplitude`, `zz` and `projected`.

- `hamming` — Hadamard on every wire, a summed diagonal `RZ`, then per
  entanglement pair a `CNOT`-`RZ`-`CNOT` sandwich.
- `angle` — a summed `RY` per qubit.
- `amplitude` — the normalised feature vector as an amplitude embedding.
- `zz` — a Hadamard layer then per pair `CNOT`, `RZ(2x)`, `CNOT`.
- `projected` — a projection onto **amplitudes** rather than angles, with
  `n_amplitudes = 2^qubits`, followed by trainable rotation layers and CNOTs.

### The complex-dtype bug, and the fix

The kernel implementation originally cast the PennyLane state vector to
`float64` before computing the overlap. The `hamming` and `zz` feature maps
produce states with a non-zero imaginary component (maximum |imag| ≈ 0.25 on
the hamming map), so casting to a real dtype **silently discarded that
component** and the kernel was computed from truncated amplitudes.

Measured impact on a 24×24 test matrix: the maximum absolute difference
between the truncated kernel and the correct complex kernel was **0.896** —
not a numerical perturbation but a different kernel.

The fix preserves the complex amplitudes: the state is cast to `np.complex128`
and the overlap is taken as `abs(...) ** 2`, never as the real part. The same
holds in `qktox.qere_herg.fidelity_kernel_from_states`, which additionally
checks that every value is finite.

The archived invalid outputs are retained under
`results/publication_benchmark_v1/quantum_kernel/archive_realcast_bug_20261213/`.

### Centring

The original centring step subtracted `outer(diag, diag) / mean(diag)` — a
rank-one subtraction that is **not** a projection and can destroy the positive
semi-definiteness of a valid Gram matrix. It was replaced with the standard
double centring `H K H`, where `H = I − 11ᵀ/n`.

The PSD claim is evaluated on the **Gram matrix itself**, not on the centred
matrix: for a fidelity kernel the uncentred matrix is a Gram matrix of the
prepared states and is the matrix an SVM actually consumes.

### The SVM on the kernel

`SVC(kernel="precomputed", C=...)` fitted on the precomputed Gram matrix.

Calibration is done **by hand**, not through `CalibratedClassifierCV`, which
slices kernel rows rather than samples and would leak scaffold groups. A
scaffold-grouped `StratifiedGroupKFold` inner loop produces out-of-fold
decision values, and a `LogisticRegression(C=1e6, solver="lbfgs")` (Platt
scaling) is fitted on those and applied to the validation kernel.

### Measured kernel results

| Kernel | Mean AUROC | Mean F1 |
|---|---:|---:|
| `classical_rbf` | 0.7143 | 0.6246 |
| `classical_tanimoto` | 0.7142 | 0.6243 |
| `quantum_fidelity` | **0.4906** | 0.2551 |

**The quantum fidelity kernel is at chance level** on these folds, while the
classical kernels reach 0.71. This is reported as measured. The quantum-kernel
benchmark covers a small molecule sample (≈512 per fold) and three splits, so
this is a bounded result rather than a settled negative. See
[limitations.md](limitations.md).

Source: `results/publication_benchmark_v1/quantum_kernel/QUANTUM_KERNEL_SUMMARY.csv`.

---

## Quantum reservoir computing

A **fixed** (non-trainable) random reservoir followed by a classical readout.
The rotation parameters are drawn once from `U(−π, π)` and frozen.

Per encoding step, each qubit receives `ry(π·tanh(x_i))` and `rz(0.5·π·tanh(x_i))`,
followed by a fixed random `rx`/`ry`/`rz` layer and the entanglement pattern.
The readout observables are `X_i`, `Y_i`, `Z_i` for each qubit plus adjacent
`Z_i Z_{i+1}`, giving `3n + n − 1` features per layer — 15 for 4 qubits — and
15 × layers features in total (30 for 2 layers, 60 for 4, 90 for 6).

### Qiskit parity

The PennyLane reservoir was validated against the Qiskit implementation:

| Depth | Feature shape | Max absolute error | Passed |
|---|---|---:|---|
| 2 layers | (8, 30) | 8.88e-16 | ✅ |
| 4 layers | (8, 60) | 8.88e-16 | ✅ |
| 6 layers | (8, 90) | 8.88e-16 | ✅ |

Tolerance 1e-8. This verifies **numerical feature parity** for the tested
simulator configurations. It does **not** demonstrate better model accuracy.

Sources: `results/quantum_benchmarks/herg_karim/pennylane_research/qrc_parity/parity_report.json`
and `.../qrc_depth_validation/parity_report.json`.

---

## The VQC results

### The three corrections

The earlier VQC was limited by three separate defects, each with its own fix:

| # | Defect | Correction | Effect |
|---|---|---|---|
| 1 | **One random projection per qubit** destroyed molecular identity, so the loss floored at ln(2). | Widen the projection to **four projections per qubit** (`multi_projected`). | Logit standard deviation ×18; loss drops below ln(2). |
| 2 | **The circuit features were computed outside the differentiated closure**, so the variational parameters received no usable gradient. | Compute the features **inside** the differentiated objective. | Measured gradient norm went from **0.0** to **0.013–0.030**. |
| 3 | **The decision boundary moved with the random seed**, and the fixed 0.5 threshold sat above a compressed probability scale. | **Refit the classical head** on the full training cohort in closed form, and **lock the threshold** on training-side scaffold-grouped out-of-fold predictions. | Predicted-positive rate went from a 26 %–75 % swing to **0.7227 ± 0.0407**. |

### The headline comparison

| Quantity | Previous corrected VQC | Best new VQC | Change |
|---|---:|---:|---:|
| Positive F1 | 0.4421 | **0.7063** | **+0.2642** |
| AUROC | 0.5827 | **0.6905** (best 0.6999) | **+0.1078** (+0.1172) |
| Positive F1 at a fixed 0.5 threshold | 0.4421 | 0.6775 | +0.2354 |

Best configuration: **`A3_sigmoid_8d_lr0.1_r1`, seed 20261202** —
4 qubits, 2 variational layers, 1 data re-upload, `multi_projected` encoding
with 4 projections per qubit, `anova_8d` features, PauliZ sigmoid readout,
Adam at learning rate 0.1, 60 epochs, patience 12.

Per-seed figures for the best configuration:

| Seed | Positive F1 | AUROC | Precision | Recall | MCC | AUPRC | Locked threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20261201 | 0.7021 | 0.6999 | — | — | — | — | — |
| 20261202 | **0.7063** | 0.6905 | 0.5911 | 0.8773 | 0.2949 | 0.6291 | 0.3453 |

Mean over the two seeds: F1 0.7021 ± 0.0059, AUROC 0.6952 ± 0.0066.

### The readout comparison reversed

| Readout | Mean F1 (locked) | Mean AUROC | AUROC std | Runs |
|---|---:|---:|---:|---:|
| `sigmoid` | 0.7021 | 0.6952 | 0.0066 | 2 |
| `overlap` | 0.6823 | 0.6622 | 0.0127 | 4 |

This **reverses** the earlier readout comparison, which had the overlap readout
ahead of the PauliZ readout (AUROC 0.5827 against 0.5484). Two changes explain
the reversal, and both remove confounds rather than adding capacity:

1. The earlier comparison used a fixed 0.5 threshold on a probability scale
   whose location moved with the seed. The overlap readout's advantage was
   measured on a ranking largely decided by where the random initialisation put
   the boundary, and one of its three folds collapsed to zero predicted
   positives at that threshold.
2. The earlier comparison trained on 256-molecule inner folds of the
   512-molecule cohort. Here the model trains on all 512 training molecules and
   the classical head is refitted in closed form.

**The physical claim is not in dispute.** The squared fidelity does preserve the
similarity structure that the PauliZ expectation values destroy, and that was
measured directly. What this experiment shows is that on *this* cohort, with a
well-fitted head, the PauliZ observable vector carries enough class signal to be
the better readout, and that the earlier readout ranking was partly an artefact
of the decision rule.

### Loss comparison

| Loss | F1 (locked) | AUROC | Precision | Recall | Macro F1 | MCC | AUPRC | Seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `weighted_bce` | 0.6863 ± 0.0192 | 0.6096 | 0.5446 | 0.9386 | 0.4640 | 0.1533 | 0.6010 | 2 |
| `bce` | 0.6862 ± 0.0005 | 0.6615 | 0.5589 | 0.8898 | 0.5421 | 0.2135 | 0.6420 | 2 |
| `focal` | 0.6841 ± 0.0145 | 0.6171 | 0.5386 | 0.9443 | 0.4573 | 0.1509 | 0.6062 | 2 |

The best loss is `weighted_bce`, but the margin over plain `bce` is **within
noise**. This is expected: the cohort is close to balanced (51.8 % positive in
training, 50.6 % in validation), so class weighting should be near-neutral. The
measurement settles that rather than assuming it.

### The failure mode is recall, not precision

The best configuration recalls **87.7 %** of the positives at a precision of
**59.1 %**. A fixed threshold of 0.5 sits too far up a probability scale
compressed toward the base rate, so it discards positives that the ranking does
place above the positives it keeps. The threshold locked on training-side
out-of-fold predictions averages 0.3796 against the fixed 0.5, and gains
**+0.0379** positive F1 on average (range +0.0035 to +0.1056).

---

## The matched classical control

The VQC and the classical controls are trained on exactly the same 512
training molecules and evaluated on exactly the same 869 validation molecules.

| Model | Representation | Features | F1 | AUROC |
|---|---|---:|---:|---:|
| **Best VQC** (`A3_sigmoid_8d_lr0.1_r1`) | `anova_8d` | 8 | 0.7063 | 0.6905 |
| `logistic_regression` | `anova_8d` | 8 | 0.6805 | **0.7228** |
| `random_forest` | `ecfp4_2048` | 2,048 | 0.6766 | 0.7459 |
| `lightgbm` | `ecfp4_2048` | 2,048 | 0.6837 | 0.7429 |

On the identical eight-dimensional representation the VQC receives, the best
classical model reaches AUROC 0.7228 against the VQC's 0.6999 — the VQC is
**0.0323 AUROC behind**.

**QML is not claimed to be superior.** The classical models that use the full
2,048-bit fingerprint are further ahead still.

---

## Honest scope of the VQC result

- The best VQC F1 of 0.7063 is a **screening result**. It comes from one
  512-train / 869-validation cohort with **two** seeds per configuration.
  Two seeds detect gross seed instability but do not bound a confidence
  interval on the seed-to-seed spread.
- It has **not** been confirmed across the five scaffold splits. The five
  splits are different scaffold-to-partition assignments of the same 10,824
  molecules, so confirmation across them is a genuine robustness check and is
  still outstanding.
- The training-side threshold was locked on out-of-fold predictions only, and
  the frozen test partition was never read. But every reported VQC metric is
  still a **validation** metric on a development set.
- The classical head refit means the final model is not purely the product of
  the variational optimisation.
- SPSA, the three-layer architecture, the `anova_4d` representation and the raw
  2,048-bit fingerprint were **not swept**, because the measured per-config
  runtime put them outside the compute budget.

---

Related: [research_overview.md](research_overview.md) ·
[classical_methods.md](classical_methods.md) ·
[perturbation_methods.md](perturbation_methods.md) ·
[evaluation_and_metrics.md](evaluation_and_metrics.md) ·
[../experiments/qere_herg/qml_fast_improvement_v1/VQC_IMPROVEMENT_REPORT.md](../experiments/qere_herg/qml_fast_improvement_v1/VQC_IMPROVEMENT_REPORT.md)
