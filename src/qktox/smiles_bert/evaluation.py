"""Metrics, thresholds and the training-side out-of-fold protocol.

Both arms of the experiment are scored by the functions in this module, so a
classical and a quantum number in the same table were produced by the same
code path from the same molecule IDs.

Threshold policy
----------------
The **primary** threshold is the fixed ``0.50``. The **secondary** threshold
is chosen on training-side scaffold-grouped out-of-fold predictions only and
then applied unchanged to validation. ``select_oof_threshold`` never sees a
validation or test label, and it is applied identically to both arms.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

FIXED_THRESHOLD = 0.50

METRIC_NAMES: tuple[str, ...] = (
    "accuracy",
    "precision",
    "recall",
    "positive_f1",
    "macro_f1",
    "balanced_accuracy",
    "auroc",
    "auprc",
    "mcc",
    "brier_score",
    "log_loss",
)


def classification_metrics(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    threshold: float = FIXED_THRESHOLD,
) -> dict[str, Any]:
    """Binary metrics for one (labels, probabilities) pair.

    AUROC is the registered primary metric and positive-class F1 the important
    secondary metric. R-squared is deliberately absent: it is not a
    classification metric.
    """
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be aligned 1-D arrays")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite values in [0, 1]")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1")

    predicted = (p >= threshold).astype(np.int8)
    tp = int(((y == 1) & (predicted == 1)).sum())
    tn = int(((y == 0) & (predicted == 0)).sum())
    fp = int(((y == 0) & (predicted == 1)).sum())
    fn = int(((y == 1) & (predicted == 0)).sum())
    both_classes = bool(y.sum() and (len(y) - y.sum()))
    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)

    return {
        "n": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int(len(y) - y.sum()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "positive_f1": float(f1_score(y, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "auroc": float(roc_auc_score(y, p)) if both_classes else math.nan,
        "auprc": float(average_precision_score(y, p)) if both_classes else math.nan,
        "mcc": float(matthews_corrcoef(y, predicted)) if both_classes else math.nan,
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        },
    }


def select_oof_threshold(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    metric: str = "positive_f1",
) -> dict[str, Any]:
    """Choose a threshold from training-side out-of-fold predictions only.

    Every distinct out-of-fold probability is a candidate threshold. Ties are
    broken towards the candidate closest to 0.50 and then towards the lower
    threshold, so the choice is deterministic.
    """
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if len(y) != len(p):
        raise ValueError("Labels and probabilities are misaligned")
    if len(y) == 0:
        raise ValueError("Cannot select a threshold from an empty OOF set")
    candidates = np.unique(np.concatenate((p, np.array([FIXED_THRESHOLD]))))
    predicted = (p[None, :] >= candidates[:, None]).astype(np.int8)
    tp = (predicted & (y[None, :] == 1)).sum(axis=1)
    fp = (predicted & (y[None, :] == 0)).sum(axis=1)
    fn = ((1 - predicted) & (y[None, :] == 1)).sum(axis=1)
    tn = ((1 - predicted) & (y[None, :] == 0)).sum(axis=1)

    if metric == "positive_f1":
        scores = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    elif metric == "balanced_accuracy":
        positive_recall = tp / np.maximum(tp + fn, 1)
        negative_recall = tn / np.maximum(tn + fp, 1)
        scores = (positive_recall + negative_recall) / 2.0
    else:
        raise ValueError(f"Unknown threshold metric '{metric}'")

    best_score = float(np.max(scores))
    best_threshold = min(
        (
            float(threshold)
            for threshold, score in zip(candidates, scores)
            if np.isclose(score, best_score)
        ),
        key=lambda threshold: (abs(threshold - FIXED_THRESHOLD), threshold),
    )
    return {
        "threshold": best_threshold,
        "threshold_metric": metric,
        "oof_score": best_score,
        "n_candidates": int(len(candidates)),
        "selected_on": "training-side scaffold-grouped out-of-fold predictions",
    }


def scaffold_group_ids(scaffolds: Sequence[Any], molecule_ids: Sequence[str]) -> np.ndarray:
    """Group key per molecule; a missing scaffold becomes its own group.

    This mirrors ``qktox.classical_cv.scaffold_group_ids`` so that the folds
    used by this pipeline are the same grouped folds the rest of the benchmark
    uses. It is re-implemented here rather than imported because this package
    must import cleanly in the transformer environment, which does not have
    every classical dependency.
    """
    if len(scaffolds) != len(molecule_ids):
        raise ValueError("Scaffold and molecule-ID counts differ")
    groups = []
    for scaffold, molecule_id in zip(scaffolds, molecule_ids):
        if scaffold is None or (isinstance(scaffold, float) and math.isnan(scaffold)):
            groups.append(f"__missing_scaffold__:{molecule_id}")
            continue
        text = str(scaffold).strip()
        groups.append(f"__missing_scaffold__:{molecule_id}" if not text else text)
    return np.asarray(groups, dtype=object)


def grouped_folds(
    labels: Sequence[int],
    groups: Sequence[Any],
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds that keep every scaffold group inside one fold."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(labels, dtype=np.int8)
    g = np.asarray(groups, dtype=object)
    if len(y) != len(g):
        raise ValueError("Labels and groups have different lengths")
    if n_splits < 2 or len(np.unique(g)) < n_splits:
        raise ValueError("Insufficient scaffold groups for the requested folds")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(y)), y, g))
    assigned: list[int] = []
    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        if set(g[train_indices]) & set(g[validation_indices]):
            raise ValueError(f"Scaffold group leakage in CV fold {fold_number}")
        if len(np.unique(y[train_indices])) != 2 or len(
            np.unique(y[validation_indices])
        ) != 2:
            raise ValueError(f"Fold {fold_number} is missing a class")
        assigned.extend(validation_indices.tolist())
    if sorted(assigned) != list(range(len(y))):
        raise ValueError("CV folds do not assign each molecule exactly once")
    return folds


def summarise_across_seeds(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean and standard deviation of the scalar metrics across runs."""
    if not rows:
        return {}
    summary: dict[str, Any] = {"n_runs": len(rows)}
    for metric in METRIC_NAMES:
        values = [
            float(row[metric])
            for row in rows
            if metric in row and row[metric] is not None and not math.isnan(float(row[metric]))
        ]
        if not values:
            continue
        summary[f"mean_{metric}"] = float(np.mean(values))
        summary[f"std_{metric}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[f"n_{metric}"] = len(values)
    return summary
