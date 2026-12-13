import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_evaluation import binary_metrics, novelty_bin


def test_novelty_bins_include_registered_boundaries():
    actual = novelty_bin(np.array([0.0, 0.4, 0.4001, 0.6, 0.6001, 1.0]))
    assert actual.tolist() == [
        "familiar",
        "familiar",
        "intermediate",
        "intermediate",
        "novel",
        "novel",
    ]


def test_binary_metrics_return_requested_counts_and_performance():
    metrics = binary_metrics(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.4, 0.6, 0.9]),
        threshold=0.5,
    )
    assert metrics["n"] == 4
    assert metrics["n_positive"] == 2
    assert metrics["n_negative"] == 2
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1"] == 1.0


def test_single_class_novelty_group_marks_auc_and_balanced_metrics_undefined():
    metrics = binary_metrics(
        np.array([1, 1]),
        np.array([0.6, 0.9]),
        threshold=0.5,
    )
    assert np.isnan(metrics["auroc"])
    assert np.isnan(metrics["auprc"])
    assert np.isnan(metrics["balanced_accuracy"])
    assert np.isnan(metrics["mcc"])
    assert metrics["n_positive"] == 2
    assert metrics["n_negative"] == 0


def test_empty_novelty_group_returns_counts_and_undefined_metrics():
    metrics = binary_metrics(
        np.array([], dtype=np.int8),
        np.array([], dtype=float),
        threshold=0.5,
    )
    assert metrics["n"] == 0
    assert np.isnan(metrics["auroc"])
