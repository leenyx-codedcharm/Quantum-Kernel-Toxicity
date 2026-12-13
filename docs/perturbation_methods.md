# Perturbation experiments

The perturbation track asks a stability question: **how much does the model
change when you nudge it?** Three independent axes are measured, and a fourth
— perturbation-aware *training* — asks whether training on a perturbed signal
makes the final model more robust.

Implementation: `src/qktox/perturbation.py` (axes A–C) and
`src/qktox/qml_fast_train.py` (axis D, the training regime). Runner:
`scripts/33_run_perturbation_experiments.py`.

| Axis | What is perturbed | What is measured |
|---|---|---|
| **A — parameter** | The trainable circuit parameters `θ`, around the trained optimum. | Stability of the trained model under parameter noise; a per-parameter sensitivity profile; the signal an SPSA gradient estimator consumes. |
| **B — input** | The continuous molecular descriptors, with bounded Gaussian noise. | How far the prediction moves when the molecular description is slightly wrong. |
| **C — quantum noise** | The *device*, at execution time: depolarising, bit-flip, phase-flip and readout error. | Degradation relative to the ideal simulator, on a shot-based device. |
| **D — aware** | The training objective itself. | Whether training with a perturbed signal produces a more robust model. |

**The three axes are strictly separated.** Parameter perturbation does not
touch the data; input perturbation does not touch the circuit; device noise is
applied only at execution. This separation is stated in the module docstring
and enforced by the code.

---

## Axis A — parameter perturbation

### The perturbation

`apply_parameter_perturbation` adds zero-mean Gaussian noise to `θ`, scaled by
the **standard deviation of each parameter column**:

```python
column_scale = theta.std(axis=0, keepdims=True)
column_scale = np.where(column_scale > 0, column_scale, 1.0)
return theta + rng.normal(0.0, scale, size=theta.shape) * column_scale
```

Scaling per column rather than per element means a parameter the optimiser drove
to a large magnitude is perturbed proportionally — a fixed absolute noise would
be negligible for a large parameter and destructive for a small one.

### What is measured

`parameter_sensitivity` returns three things:

1. **Joint sensitivity** — all parameters perturbed at once, `replicates` times.
   The mean and maximum absolute change in the predicted probability is the
   stability of the trained model under parameter noise.
2. **Per-parameter profile** — each trainable parameter perturbed *on its own*,
   in turn. The profile identifies which individual parameters the trained
   solution actually relies on.
3. **The SPSA gradient estimate** — `spsa_gradient_estimate` implements the
   standard simultaneous-perturbation form: a random sign vector is applied in
   both directions and the loss difference is divided by the perturbation size,
   then averaged over replicates.

### The measured magnitude

On the publication benchmark (`scaffold_r0`, 5 folds, 8 trainable parameters):

| Scale | Mean absolute probability change (mean over folds) |
|---:|---:|
| 0.01 | 1.77e-05 |
| 0.05 | 8.87e-05 |
| 0.1 | 1.78e-04 |
| 0.2 | 3.60e-04 |
| 0.4 | **7.36e-04** |

The change is **linear in the scale**, and small in absolute terms: even at
scale 0.4 the predicted probability moves by well under 0.1 %.

The SPSA estimator is compared against the exact gradient in the same table
(`spsa_exact_cosine_similarity`, `spsa_relative_error`). The cosine similarity
to the exact gradient ranges from **0.635 to 0.965** across the five folds, with
a relative error between **0.32 and 0.84**. The estimator is therefore usable
but noticeably noisy — consistent with its use as a low-cost gradient
approximation rather than an exact one.

Source: `results/publication_benchmark_v1/perturbation/perturbation_parameter.csv`.

---

## Axis B — input perturbation

### The binary-fingerprint refusal

Perturbing a binary fingerprint would produce bit strings that do not
correspond to any molecule, so the operation is **refused by construction**:

```python
if is_binary_matrix(x) and not allow_binary:
    raise ValueError(
        "Refusing to perturb a binary fingerprint: the perturbed values "
        "would not correspond to a chemically valid molecule."
    )
```

`is_binary_matrix` tests every entry against `{0, 1}` within a tolerance of
`1e-9`. The override `allow_binary=True` exists for internal use but is not
used by any published experiment.

### The perturbation

`perturb_continuous_inputs` adds zero-mean Gaussian noise of the requested scale
and then **clips the result to ±3σ around the original value**, so a descriptor
stays in a physically plausible range:

```python
noise = rng.normal(0.0, scale, size=x.shape)
return np.clip(x + noise, x - 3.0 * scale, x + 3.0 * scale)
```

### Perturbed inputs are evaluation-only

The original validation molecules are **never** replaced by perturbed ones.
`input_sensitivity` computes the baseline probabilities from the untouched
inputs and applies the perturbation to a copy. This is stated in the module
docstring and in the perturbation manifest.

### The measured result — input perturbation is ~18× stronger than parameter perturbation

At a scale of 0.4 on `scaffold_r0`, averaged over the five folds:

| Condition | Mean absolute probability change | Mean AUROC change |
|---|---:|---:|
| `parameter_perturbation_posthoc` | 0.000736 | −0.001163 |
| `input_perturbation_posthoc` | **0.013562** | +0.016993 |

The input perturbation produces a **18.4× larger** probability change than the
parameter perturbation at the same nominal scale.

The reason is structural rather than incidental: the continuous RDKit 2D
descriptors are *already* the model's inputs, so a perturbation of scale 0.4
is a large fraction of the descriptors' own scale. The circuit parameters,
by contrast, sit behind the readout head and their effect on the probability
is attenuated.

Note also that the **AUROC change is not a degradation here** — the input
perturbation AUROC is, on average, slightly *higher* than the baseline. On a
baseline model that is already at chance level (the per-fold baseline AUROC
ranges from 0.479 to 0.721), an AUROC difference of this size is noise, not
signal. The perturbation does not make the model better; it makes the
measurement noisy.

Source: `results/publication_benchmark_v1/perturbation/perturbation_ablation.csv`
and `perturbation_input.csv`.

---

## Axis C — quantum device noise

### The setup

Noise is applied to the **device**, not to the data. `noisy_device` mirrors
`pennylane_vqc.build_circuit` but inserts an error channel after every
entangling gate, so the device noise accumulates across the depth of the
circuit:

| Channel | PennyLane 0.45 class |
|---|---|
| depolarising | `qml.DepolarizingChannel` |
| bit-flip | `qml.ops.channel.BitFlip` |
| phase-flip | `qml.ops.channel.PhaseFlip` |

Readout error is implemented as a symmetric bit-flip confusion model on the
measured wire. PennyLane 0.45.1 stores the readout error on the device as
`readout_err` and forwards it to the measurement routine, but the measurement
routine iterates that value as a list of channel callables — passing a plain
float raises `TypeError: 'float' object is not iterable` inside PennyLane. The
attribute is therefore set directly to the list the measurement routine
expects.

### The shot-matched baseline correction

This is the most important detail in the noise axis, and it was a bug that had
to be fixed.

The noise conditions are evaluated on a **shot-based** device (`default.mixed`
with 2,000 shots), while the training-time baseline is an **analytic**
evaluation. Comparing the two directly attributes the entire difference
between an analytic evaluation and a finite-shot evaluation to the noise
channel.

The fix computes a **matched reference** first: the same shot-based device,
the same shot count and the same measurement path, but with the noise
probability set to zero. Every `auroc_drop` in the noise table is measured
against that reference, so it isolates the applied channel.

The pre-fix outputs are archived under
`results/publication_benchmark_v1/perturbation/archive_unmatched_noise_baseline_20261214/`.

### The measured result — very small effects

Averaged over the five folds of `scaffold_r0`, mean AUROC under each noise
configuration:

| Channel | p=0.001 | p=0.005 | p=0.01 | p=0.02 | p=0.05 | p=0.1 |
|---|---:|---:|---:|---:|---:|---:|
| depolarising | 0.5236 | 0.5244 | 0.5248 | 0.5249 | 0.5245 | 0.5220 |
| bit-flip | 0.5232 | 0.5244 | 0.5245 | 0.5241 | 0.5252 | 0.5219 |
| phase-flip | 0.5237 | 0.5234 | 0.5232 | 0.5230 | 0.5239 | 0.5260 |

With readout error of 0.01 and 0.05 (evaluated only at the lowest channel
probability), AUROC moves by less than 0.001 in every case — for example
depolarising at p=0.001 goes 0.5236 → 0.5228 (readout 0.01) → 0.5227
(readout 0.05).

**The measured noise effect is very small.** At the shallow circuit depths used
here (4 qubits, 2 layers), there are few entangling gates for the noise to
accumulate across, so the degradations are within the run-to-run variation of
the baseline itself.

> **Scope limit.** These absolute AUROC values sit near chance because the
> underlying model is near chance on this benchmark configuration. The
> *relative* degradation is the informative quantity, and it is small.

Source: `results/publication_benchmark_v1/perturbation/perturbation_noise.csv`,
manifest `perturbation_manifest.json`.

---

## Axis D — perturbation-aware training

### The four training regimes

`qml_fast_train` implements four regimes, selected by the `perturbation` field
of the run configuration:

| Regime | What happens during training |
|---|---|
| `none` | The plain objective: the loss on the clean batch only. |
| `parameter` | The circuit parameters are perturbed at each step and the loss is evaluated at the perturbed point. |
| `input` | The input features are perturbed at each step and the loss is evaluated at the perturbed point. |
| `aware` | The model is trained on the clean batch *and* its perturbed copy, with the two logit vectors tied together by a consistency penalty. |

### The consistency penalty — the exact formula

For the `aware` regime:

```python
clean = features_of(theta_value, x_batch)
clean_logits = pnp.dot(clean, readout_value) + bias_value
clean_loss = loss_fn(clean_logits, y_batch)

noisy = features_of(theta_perturbed, x_perturbed)
noisy_logits = pnp.dot(noisy, readout_value) + bias_value
noisy_loss = loss_fn(noisy_logits, y_batch)

consistency = anp.mean((clean_logits - noisy_logits) ** 2)
return (
    0.5 * (clean_loss + noisy_loss)
    + config.consistency_weight * consistency
)
```

The consistency term is the **mean squared difference between the clean and
the noisy logit vectors**. `consistency_weight` defaults to **1.0** and is
recorded in the run manifest and in the `consistency_weight` column of
`VQC_PERTURBATION_RESULTS.csv`.

The `aware` regime is a genuine perturbation-aware training, not a gradient
evaluated at a jittered point: the consistency term has a non-zero optimum
that differs from the clean optimum, so the trained parameters genuinely
change. That distinction is stated in the source comment and is the reason the
`parameter` and `input` regimes are separate from `aware`.

### The measured result — perturbation-aware training made things worse

| Training regime | F1 (locked) mean | AUROC mean | Precision | Recall | Runs |
|---|---:|---:|---:|---:|---:|
| `none` | **0.6862** | **0.6615** | 0.5589 | 0.8898 | 2 |
| `parameter` | 0.6741 | 0.6159 | 0.5392 | 0.9102 | 2 |
| `input` | 0.6435 | 0.5078 | 0.5093 | 0.8739 | 2 |
| `aware` | 0.6348 | 0.5228 | 0.5137 | 0.8307 | 2 |

Every perturbation regime scores **below** the unperturbed baseline on both
F1 and AUROC. The `aware` regime — the most elaborate of the four, and the one
that ought to help most — is the **worst**.

The interpretation is consistent with the axis B finding: the input
perturbation is already the dominant perturbation axis (18× the parameter
axis), so tying the two logit vectors together with a consistency penalty
forces the model to fit a noisy signal at the cost of the clean one. On a
cohort of 512 training molecules that is a net loss.

**Perturbation-aware training did not improve the tested setup.** It was not
pursued further.

> **Scope limit.** Two seeds per regime, on one 512-train / 869-validation
> cohort. The `input` and `aware` AUROC values (0.5078 and 0.5228) are close
> to chance, so the *ordering* between `input` and `aware` is not resolved by
> this measurement. The gap between `none` and the perturbed regimes is much
> larger than the seed spread and is the reliable finding.

Source: `experiments/qere_herg/qml_fast_improvement_v1/VQC_PERTURBATION_RESULTS.csv`
and `VQC_IMPROVEMENT_REPORT.md` §9.

---

## The label-access policy

The perturbation manifest records:

> "Only row positions belonging to the frozen split train partition are
> parsed. Frozen validation/test labels are not requested."

The perturbation experiments run **entirely inside the frozen training
partition** of `scaffold_r0`, using scaffold-grouped inner cross-validation
(5 folds, 384 molecules per fold, 25 epochs, patience 8, 6 replicates). No
frozen validation or test label is read.

---

## Archived defect investigations

Three earlier states of this track are archived rather than deleted, because
the defect narrative is part of the research record:

| Archive | What it documents |
|---|---|
| `archive_unmatched_noise_baseline_20261214/` | The unmatched analytic-vs-shot baseline described above. |
| `archive_projected_collapse_20261213/` | The base-rate collapse under the single-projection encoding. |
| `archive_nan_ablation_20261213/` | The NaN-producing configuration found during the ablation sweep. |

---

Related: [quantum_methods.md](quantum_methods.md) ·
[evaluation_and_metrics.md](evaluation_and_metrics.md) ·
[benchmark_protocol.md](benchmark_protocol.md) ·
[research_overview.md](research_overview.md)
