import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "25_calculate_grouped_cv_f1.py"
)
SPEC = importlib.util.spec_from_file_location("grouped_cv_f1_replay", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
f1_replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f1_replay)


def test_metric_row_uses_fixed_threshold_and_returns_required_metrics():
    actual = f1_replay.metric_row(
        np.array([0, 0, 1, 1]),
        np.array([0.49, 0.5, 0.5, 0.9]),
    )

    assert actual["accuracy"] == 0.75
    assert actual["precision"] == 2 / 3
    assert actual["recall"] == 1.0
    assert actual["positive_f1"] == 0.8
    assert np.isclose(actual["macro_f1"], 11 / 15)
    assert actual["balanced_accuracy"] == 0.75
    assert np.isclose(actual["mcc"], 1 / np.sqrt(3))
    assert actual["auroc"] == 0.875
    assert np.isclose(actual["auprc"], 5 / 6)


def test_training_label_reader_skips_held_out_label_values(tmp_path):
    source = tmp_path / "labels.csv"
    source.write_text(
        "smiles,label\n"
        "training-a,0\n"
        "held-out-a,not-a-label\n"
        "training-b,1\n"
        "held-out-b,also-not-a-label\n",
        encoding="utf-8",
    )

    labels = f1_replay.read_training_labels(source, [0, 2])

    assert labels.tolist() == [0, 1]


def test_candidate_selection_keeps_best_complete_candidate_and_prior():
    trials = pd.DataFrame(
        [
            {
                "split": "scaffold_r0",
                "model": "class_prior",
                "representation": "none",
                "candidate_index": 0,
                "fold_count": 5,
                "mean_cv_auroc": 0.5,
            },
            {
                "split": "scaffold_r0",
                "model": "logistic_regression",
                "representation": "ecfp4_2048",
                "candidate_index": 0,
                "fold_count": 5,
                "mean_cv_auroc": 0.75,
            },
            {
                "split": "scaffold_r0",
                "model": "logistic_regression",
                "representation": "ecfp4_2048",
                "candidate_index": 1,
                "fold_count": 5,
                "mean_cv_auroc": 0.8,
            },
            {
                "split": "scaffold_r0",
                "model": "random_forest",
                "representation": "ecfp4_2048",
                "candidate_index": 0,
                "fold_count": 3,
                "mean_cv_auroc": 0.9,
            },
        ]
    )

    selected, incomplete = f1_replay.select_best_completed(trials)

    assert set(selected["model"]) == {"class_prior", "logistic_regression"}
    assert int(
        selected.loc[
            selected["model"].eq("logistic_regression"), "candidate_index"
        ].iloc[0]
    ) == 1
    assert len(incomplete) == 1


def test_fold_aggregation_reports_sample_standard_deviation():
    fold_metrics = pd.DataFrame(
        [
            {
                "split": "scaffold_r0",
                "model": "class_prior",
                "representation": "none",
                "candidate_index": 0,
                "parameters": "{}",
                "fold": fold,
                "n": 10,
                "n_positive": 5,
                "n_negative": 5,
                **{metric: value for metric, value in zip(f1_replay.METRICS, values)},
            }
            for fold, values in enumerate(
                [
                    [0.5, 0.4, 0.5, 0.44, 0.45, 0.5, 0.0, 0.6, 0.55],
                    [0.6, 0.5, 0.6, 0.55, 0.56, 0.6, 0.2, 0.7, 0.65],
                ]
            )
        ]
    )

    result = f1_replay.aggregate_metrics(fold_metrics).iloc[0]

    assert result["fold_count"] == 2
    assert result["oof_rows"] == 20
    assert np.isclose(result["positive_f1_mean"], 0.495)
    assert np.isclose(result["positive_f1_std"], np.std([0.44, 0.55], ddof=1))
