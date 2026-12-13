# Evaluation and metrics

Implementation: `src/qktox/classical_evaluation.py` (the metric bundle and the
locked-test evaluator) and `src/qktox/statistics.py` (the statistical
comparisons).

---

## The metric bundle

`binary_metrics(labels, probabilities, threshold)` computes every metric in
one place, so that no two experiment families can differ in how they define
one.

It validates its inputs first: the arrays must be aligned 1-D arrays of equal
length, the probabilities must be finite and within `[0, 1]`, and the labels
must be binary. A violated check raises rather than silently producing a
misleading number.

### Ranking metrics — threshold-free

| Metric | Definition | Notes |
|---|---|---|
| **AUROC** | Area under the ROC curve, from the class-1 probability as the score. | The **registered primary metric**. Undefined (NaN) if the fold contains only one class. |
| **AUPRC** | Average precision. | Undefined (NaN) if the fold contains only one class. |

Ranking metrics use the **probability**, not the thresholded label, so they
are unaffected by where the decision threshold sits. This matters: it is why
AUROC can distinguish a good ranking from a bad decision rule, and it is the
metric the earlier readout comparison was re-measured on.

### Thresholded metrics — computed at the stated threshold

The predicted class is `probabilities >= threshold`.

| Metric | Definition |
|---|---|
| **Accuracy** | Fraction of molecules predicted correctly. |
| **Sensitivity / Recall** | `TP / (TP + FN)` — the fraction of true positives that are caught. |
| **Specificity** | `TN / (TN + FP)`. |
| **Precision** | `TP / (TP + FP)`, or 0.0 when nothing is predicted positive. |
| **Positive-class F1** | The harmonic mean of precision and recall for class 1. `zero_division=0`. |
| **Macro F1** | The unweighted mean of the class-0 and class-1 F1 scores, computed with `labels=[0, 1]` so it is defined even when a class is absent. |
| **MCC** | Matthews correlation coefficient. NaN when a class is absent. |
| **Balanced accuracy** | The mean of sensitivity and specificity. NaN when a class is absent. |

### Probability quality metrics

| Metric | Definition | Lower is better |
|---|---|---|
| **Brier score** | Mean squared error between the predicted probability and the label. | yes |
| **Log loss** | Negative log-likelihood, with `labels=[0, 1]` so the class support is explicit. | yes |

Log loss is sensitive to probabilities near 0 or 1 and is the metric that
punishes the compressed probability scale described below.

### Counts

Every metric bundle also returns `n`, `n_positive` and `n_negative`, so that
a metric is never reported without the class support that produced it.

---

## The threshold problem, and what is done about it

This is the single most important measurement subtlety in the project.

### The observation

The best VQC configuration recalls **87.7 %** of the positives at a precision
of **59.1 %**. A fixed threshold of 0.5 sits too far up a probability scale
that is **compressed toward the base rate**, so it discards positives that
the ranking does place above the positives it keeps.

In other words: the *ranking* is better than the *decision rule* is. Two
models with the same AUROC can have very different F1 at 0.5 purely because
of where their probability mass sits.

The failure mode is **recall, not precision**.

### Two thresholds, deliberately separate

| Threshold | How it is chosen | What it is for |
|---|---|---|
| **Fixed 0.50** | Not tuned. Registered in the lock file. | The primary comparison. Applies to every model family equally. |
| **Training-side OOF** | Swept over the out-of-fold predictions of the training partition; the F1-maximising threshold is taken. | An **exploratory secondary analysis**. Never touches validation or test labels. |

The OOF threshold exists because the fixed threshold is not always the right
one, and the honest way to show that is to estimate the better threshold
**without** looking at the labels you are about to report on.

### The measured gain

Across the 20 completed configurations of the fast-improvement experiment, the
training-side-OOF-locked threshold gains **+0.0379 positive F1** over the
fixed 0.5 threshold on average (range **+0.0035 to +0.1056**). The locked
threshold averages **0.3796** against the fixed 0.5, so the locked rule
predicts *more* positives than the fixed one.

### The seed-dependent boundary — a defect that was fixed

Before the classical head was refit in closed form, the same configuration
produced between **26 % and 75 %** predicted positives on the same 869
molecules depending only on the random seed. A metric on a cohort whose
predicted-positive rate swings that much is not measuring the model; it is
measuring the initialisation.

After the refit, the predicted-positive rate for the best configuration is
**0.7227 ± 0.0407**. That spread is the direct check that the defect is
gone.

---

## Probability calibration

Where a model has no native probability, a **Platt sigmoid** is fitted:

- Models with native probabilities → the sigmoid is fitted to **clipped
  validation logits**.
- SVMs → the sigmoid is fitted to **validation decision margins**.

The Platt calibrator uses fixed `C=1.0`. The class-prior control remains
uncalibrated with threshold 0.5.

Calibration is fitted on the **validation** partition only, after the grouped
CV parameters are locked, and it **may not use test labels**.

For the quantum kernel SVM, the calibration is done **by hand** rather than
through `CalibratedClassifierCV`: the library slices kernel *rows* rather
than samples, which would leak scaffold groups. A scaffold-grouped
`StratifiedGroupKFold` inner loop produces out-of-fold decision values and a
`LogisticRegression(C=1e6, solver="lbfgs")` is fitted on those.

---

## Statistical comparisons

`src/qktox/statistics.py` implements four comparison tools.

### DeLong's test for two correlated ROC curves

`delong_roc_variance(labels, predictions_a, predictions_b)` returns
`(auc_a, auc_b, p_value)`.

The estimator is built from **placement values**: the placement of a case is
the number of opposite-class cases it outranks, with half credit for ties.
The AUC is the mean placement of the positive cases divided by the number of
negatives, and the variance follows from the variance of the placements.

> **A correctness detail worth recording.** DeLong's estimator needs
> *placement values*, not mid-ranks. An implementation that substitutes
> mid-ranks produces a variance that is numerically close but not the
> DeLong quantity, and the resulting p-value is not a DeLong p-value. This
> module computes the placements directly.

The test is **paired**: the covariance between the two models' AUC estimates
comes from the covariance between their placements, which is what makes it
more powerful than comparing two independent AUCs.

### Paired bootstrap

`paired_bootstrap` resamples molecule pairs, keeping the pairing intact, and
reports the mean difference, its standard deviation, a confidence interval and
a p-value.

### Scaffold bootstrap

`scaffold_bootstrap_metric` resamples **scaffold groups**, not molecules. This
matters because molecules in the same scaffold are not independent samples —
resampling molecules would understate the variance.

### Partition stability and optimism

`partition_stability` and `optimism_estimate` quantify how much a model's
performance moves when the scaffold-to-partition assignment changes, and how
optimistic the inner-CV estimate is relative to the outer validation.

---

## The grouped-CV F1 replay

A separate, purely descriptive analysis (`scripts/25_calculate_grouped_cv_f1.py`,
`scripts/26_analyze_grouped_cv_f1.py`) replays the same five scaffold-grouped
folds and reports candidate-level F1 at a **fixed 0.5 threshold**, predicting
class 1 when `p_pred >= 0.5`.

The out-of-fold predictions, the processed row positions, the molecule IDs,
the fold assignments and the true validation labels are all saved, so the
replay is auditable.

**This analysis does not change the registered AUROC-based model-selection
procedure.** It is a description of what the candidates would have scored at a
common threshold, not a selection mechanism.

---

## Per-fold and pooled aggregation

Metrics are computed **per fold**, then summarised as the **mean ± sample
standard deviation** over the five inner folds of one split.

Across the five frozen splits, the summary is again a mean and a sample
standard deviation, plus a **descriptive 95 % Student-t interval**.

> **The interval is descriptive only.** The five repeats share the same
> molecules and the same scaffolds. They are different assignments of the same
> data, not independent samples, so the interval does not establish
> statistical superiority.

---

## The metrics that were deliberately not used

| Metric | Why not |
|---|---|
| Accuracy | Misleading on a near-balanced cohort where a constant predictor reaches ~0.50. The class-prior control exists precisely to make this visible. |
| The training loss | Not comparable across model families — the quantum loss is a quantum objective, not the evaluated metric. The readout comparison in particular had to be re-run on AUROC rather than on loss. |
| The fixed-0.5 F1 as the sole headline | The threshold problem above. It is reported, but never alone. |

---

## The class-prior control

Predicts the training prevalence for every molecule, with no features at all.

| Metric | Value |
|---|---:|
| AUROC | 0.5000 |
| Positive F1 | 0.0000 |

**Any model that cannot beat it has learned nothing.** This control is the
floor of every table in this project, and it is what makes the near-chance
quantum-kernel result and the near-chance perturbation baselines interpretable
rather than mysterious.

---

Related: [benchmark_protocol.md](benchmark_protocol.md) ·
[classical_methods.md](classical_methods.md) ·
[quantum_methods.md](quantum_methods.md) ·
[perturbation_methods.md](perturbation_methods.md) ·
[data_dictionary.md](data_dictionary.md)
