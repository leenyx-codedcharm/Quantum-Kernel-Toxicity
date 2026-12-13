"""Paired statistical testing and confidence intervals for the benchmark.

The statistical design follows directly from the properties of the frozen
partitions:

* The five frozen partitions r0-r4 are **repeated measurements of one
  benchmark**, not five independent replicates. Their test sets overlap
  substantially (measured pairwise test-set Jaccard of about 0.115). Treating
  the across-split spread as an independent-replicate standard error would
  inflate significance, so the across-partition spread is reported as
  *partition stability* and never as a standard error over replicates.
* Statistical tests therefore operate on **molecule-level paired
  predictions within a single partition**. Each molecule contributes one
  paired observation (the prediction of model A and the prediction of model
  B), which removes the between-partition dependence entirely.
* Group-aware resampling is used where the dependence structure needs to be
  respected: the bootstrap resamples *scaffold groups* rather than molecules,
  so a scaffold's molecules move together.

The tests reported are:

* DeLong's test for two correlated ROC curves (the standard test for
  comparing two classifiers on the same cases).
* A paired bootstrap over scaffold groups for the difference in any metric.
* Wilcoxon signed-rank over scaffold-group-level differences, used as a
  group-aware alternative to the molecule-level paired test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PairedComparison:
    """The outcome of one paired comparison between two models."""

    metric: str
    n_pairs: int
    mean_difference: float
    median_difference: float
    difference_std: float
    confidence_low: float
    confidence_high: float
    p_value: float
    test: str
    group_aware_p_value: float | None = None
    group_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "n_pairs": self.n_pairs,
            "mean_difference": self.mean_difference,
            "median_difference": self.median_difference,
            "difference_std": self.difference_std,
            "confidence_low": self.confidence_low,
            "confidence_high": self.confidence_high,
            "p_value": self.p_value,
            "test": self.test,
            "group_aware_p_value": self.group_aware_p_value,
            "group_count": self.group_count,
        }


def _placement_values(
    model: np.ndarray, positive: np.ndarray, negative: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Placement values of the positive and negative cases of one model.

    The placement of a case is the number of opposite-class cases it
    outranks, with half credit for ties. This is the quantity DeLong's
    estimator is built on: the AUC is the mean placement of the positive
    cases divided by the number of negative cases, and the variance of the
    AUC follows from the variance of these placements.
    """
    positive_scores = model[positive]
    negative_scores = model[negative]
    positive_placement = np.array(
        [
            np.sum(negative_scores < value) + 0.5 * np.sum(negative_scores == value)
            for value in positive_scores
        ]
    )
    negative_placement = np.array(
        [
            np.sum(positive_scores < value) + 0.5 * np.sum(positive_scores == value)
            for value in negative_scores
        ]
    )
    return positive_placement, negative_placement


def delong_roc_variance(
    labels: np.ndarray, predictions_a: np.ndarray, predictions_b: np.ndarray
) -> tuple[float, float, float]:
    """DeLong's test for two correlated ROC curves.

    Returns ``(auc_a, auc_b, p_value)``.

    The estimator is built from the *placement values* of the positive and
    negative cases. For one model the placement of a positive case is the
    number of negative cases it outranks, with half credit for ties, so the
    AUC is the mean positive placement divided by the number of negatives.
    The variance of the AUC follows from the variance of the placements, and
    the covariance between the two models' AUC estimates follows from the
    covariance of their placements, which is what makes the test *paired* and
    therefore more powerful than comparing two independent AUCs.
    """
    labels = np.asarray(labels).astype(np.int8)
    positive = labels == 1
    negative = labels == 0
    n_positive = int(positive.sum())
    n_negative = int(negative.sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan"), float("nan"), float("nan")

    predictions_a = np.asarray(predictions_a, dtype=np.float64)
    predictions_b = np.asarray(predictions_b, dtype=np.float64)

    positive_placement_a, negative_placement_a = _placement_values(
        predictions_a, positive, negative
    )
    positive_placement_b, negative_placement_b = _placement_values(
        predictions_b, positive, negative
    )

    auc_a = float(positive_placement_a.mean() / n_negative)
    auc_b = float(positive_placement_b.mean() / n_negative)

    # The placements are converted to AUC units before the variances are
    # taken: a positive placement divided by the number of negatives is the
    # quantity the AUC averages, and a negative placement divided by the
    # number of positives is its counterpart.
    scale_positive = n_positive * n_negative * n_negative
    scale_negative = n_negative * n_positive * n_positive

    variance_positive_a = np.var(positive_placement_a, ddof=1) / scale_positive
    variance_negative_a = np.var(negative_placement_a, ddof=1) / scale_negative
    variance_positive_b = np.var(positive_placement_b, ddof=1) / scale_positive
    variance_negative_b = np.var(negative_placement_b, ddof=1) / scale_negative

    covariance_positive = (
        np.cov(positive_placement_a, positive_placement_b, ddof=1)[0, 1]
        / scale_positive
    )
    covariance_negative = (
        np.cov(negative_placement_a, negative_placement_b, ddof=1)[0, 1]
        / scale_negative
    )

    variance = (
        variance_positive_a
        + variance_negative_a
        + variance_positive_b
        + variance_negative_b
        - 2 * (covariance_positive + covariance_negative)
    )

    difference = auc_a - auc_b
    denominator = np.sqrt(max(variance, 1e-30))
    z_statistic = difference / denominator
    p_value = float(2 * stats.norm.sf(abs(z_statistic)))
    return auc_a, auc_b, p_value


def paired_bootstrap(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    groups: np.ndarray | None = None,
    replicates: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> PairedComparison:
    """Paired comparison of two models on the same molecules.

    The confidence interval is obtained by a paired bootstrap. When ``groups``
    is supplied the bootstrap resamples *groups* rather than molecules, which
    respects the scaffold dependence structure: every molecule of a resampled
    scaffold is included or excluded together.
    """
    labels = np.asarray(labels)
    predictions_a = np.asarray(predictions_a, dtype=np.float64)
    predictions_b = np.asarray(predictions_b, dtype=np.float64)

    base_a = metric(labels, predictions_a)
    base_b = metric(labels, predictions_b)
    difference = base_a - base_b

    rng = np.random.default_rng(seed)
    if groups is None:
        # Without groups every molecule is its own resampling unit.
        group_members = {index: np.array([index]) for index in range(len(labels))}
        group_list = list(range(len(labels)))
    else:
        groups_array = np.asarray(groups)
        unique_groups = np.unique(groups_array)
        group_members = {
            group: np.flatnonzero(groups_array == group) for group in unique_groups
        }
        group_list = list(unique_groups)

    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        chosen = rng.choice(len(group_list), size=len(group_list), replace=True)
        selected = np.concatenate([group_members[group_list[c]] for c in chosen])
        if len(selected) == 0 or len(np.unique(labels[selected])) < 2:
            samples[index] = np.nan
            continue
        samples[index] = (
            metric(labels[selected], predictions_a[selected])
            - metric(labels[selected], predictions_b[selected])
        )

    valid = samples[np.isfinite(samples)]
    if len(valid) < 2:
        return PairedComparison(
            metric="",
            n_pairs=len(labels),
            mean_difference=difference,
            median_difference=float("nan"),
            difference_std=float("nan"),
            confidence_low=float("nan"),
            confidence_high=float("nan"),
            p_value=float("nan"),
            test="paired_bootstrap",
            group_count=len(group_list),
        )

    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(valid, [alpha, 1.0 - alpha])

    # A two-sided bootstrap p-value: twice the smaller tail proportion.
    tail = min((valid <= 0).mean(), (valid >= 0).mean())
    p_value = float(min(1.0, 2.0 * tail))

    # Group-aware alternative: the per-group mean differences are treated as
    # the independent units, which is conservative when scaffolds differ in
    # size.
    group_aware_p = None
    if groups is not None:
        per_group = []
        for group in group_list:
            members = group_members[group]
            if len(members) < 2 or len(np.unique(labels[members])) < 2:
                continue
            per_group.append(
                metric(labels[members], predictions_a[members])
                - metric(labels[members], predictions_b[members])
            )
        if len(per_group) >= 5:
            group_aware_p = float(
                stats.wilcoxon(per_group, zero_method="zsplit").pvalue
            )

    return PairedComparison(
        metric="",
        n_pairs=len(labels),
        mean_difference=float(difference),
        median_difference=float(np.median(valid)),
        difference_std=float(np.std(valid, ddof=1)),
        confidence_low=float(low),
        confidence_high=float(high),
        p_value=p_value,
        test="paired_bootstrap",
        group_aware_p_value=group_aware_p,
        group_count=len(group_list),
    )


def scaffold_bootstrap_metric(
    labels: np.ndarray,
    predictions: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    groups: np.ndarray,
    *,
    replicates: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Confidence interval for a single model's metric, resampling scaffolds."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions, dtype=np.float64)
    groups = np.asarray(groups)

    unique_groups = np.unique(groups)
    group_members = {
        group: np.flatnonzero(groups == group) for group in unique_groups
    }
    group_list = list(unique_groups)

    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        chosen = rng.choice(len(group_list), size=len(group_list), replace=True)
        selected = np.concatenate([group_members[group_list[c]] for c in chosen])
        if len(selected) == 0 or len(np.unique(labels[selected])) < 2:
            samples[index] = np.nan
            continue
        samples[index] = metric(labels[selected], predictions[selected])

    valid = samples[np.isfinite(samples)]
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(valid, [alpha, 1.0 - alpha])
    return float(np.mean(valid)), float(low), float(high)


def partition_stability(
    per_split_values: list[float]
) -> dict[str, float]:
    """Summarise the spread of a metric across the frozen partitions.

    The spread is reported as *partition stability*, not as a standard error
    over independent replicates, because the five partitions are repeated
    measurements of one benchmark under different scaffold assignments.
    """
    values = np.asarray([value for value in per_split_values if np.isfinite(value)])
    if len(values) == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "range": float("nan"),
            "n_partitions": 0,
        }
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        "min": float(values.min()),
        "max": float(values.max()),
        "range": float(values.max() - values.min()),
        "n_partitions": int(len(values)),
    }


def optimism_estimate(
    selection_scores: list[float], selected_scores: list[float]
) -> dict[str, float]:
    """Estimate the model-selection optimism.

    ``selection_scores`` are the best scores seen during model selection per
    partition; ``selected_scores`` are the scores of the single model that
    was actually selected. The optimism is the gap between the two. Because
    the frozen partitions are repeated measurements rather than independent
    replicates, the optimism is reported as the mean gap and never converted
    into an inferential standard error.
    """
    selection = np.asarray([value for value in selection_scores if np.isfinite(value)])
    selected = np.asarray([value for value in selected_scores if np.isfinite(value)])
    n = min(len(selection), len(selected))
    if n == 0:
        return {"optimism": float("nan"), "n_partitions": 0}
    gaps = selection[:n] - selected[:n]
    return {
        "optimism": float(gaps.mean()),
        "optimism_std": float(gaps.std(ddof=1)) if n > 1 else float("nan"),
        "n_partitions": int(n),
    }
