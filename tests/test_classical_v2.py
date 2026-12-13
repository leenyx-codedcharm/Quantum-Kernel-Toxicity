import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_cv import candidate_grid
from qktox.classical_v2 import (
    MODEL_NAMES,
    BenchmarkFitTimeout,
    _load_checkpoint,
    _save_checkpoint,
    _ensemble_outputs,
    _append_status,
    binary_metrics,
    make_v2_estimator,
    read_selected_labels_only,
)
from qktox.kernels import tanimoto_kernel_matrix


def test_selected_label_reader_does_not_parse_unrequested_rows(tmp_path):
    source = tmp_path / "curated.csv"
    source.write_text(
        "smiles,label\nC,0\nCC,not-a-label\nCCC,1\nCCCC,0\n",
        encoding="utf-8",
    )
    labels = read_selected_labels_only(source, [3, 0], total_rows=4)
    np.testing.assert_array_equal(labels, np.array([0, 0], dtype=np.int8))


def test_selected_label_reader_rejects_nonbinary_requested_labels(tmp_path):
    source = tmp_path / "curated.csv"
    source.write_text("smiles,label\nC,0\nCC,2\n", encoding="utf-8")
    with np.testing.assert_raises_regex(ValueError, "binary"):
        read_selected_labels_only(source, [1], total_rows=2)


def test_v2_candidate_budgets_are_equal_and_include_gradient_boosting():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs" / "classical_benchmark_v2.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert set(config["models"]) == set(MODEL_NAMES)
    for model_name, parameters in config["models"].items():
        assert len(candidate_grid(parameters)) == 12, model_name


def test_training_only_scaler_and_sparse_input():
    estimator = make_v2_estimator(
        "logistic_regression",
        {"C": 1.0, "l1_ratio": 0.0, "class_weight": None},
        seed=7,
        sparse_input=True,
    )
    training = csr_matrix(
        np.array([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.float32)
    )
    estimator.fit(training, np.array([0, 0, 1, 1]))
    scaler = estimator.named_steps["scaler"]
    np.testing.assert_allclose(scaler.mean_, np.asarray(training.mean(axis=0)).ravel())
    assert scaler.with_mean is False


def test_mlp_accepts_training_fold_weights():
    estimator = make_v2_estimator(
        "mlp",
        {"hidden_layer_sizes": [4], "alpha": 0.01, "class_weight": "balanced"},
        seed=3,
    )
    values = np.arange(48, dtype=np.float32).reshape(12, 4)
    labels = np.tile(np.array([0, 1], dtype=np.int8), 6)
    weights = np.ones(len(labels), dtype=np.float64)
    estimator.fit(values, labels, model__sample_weight=weights)
    probabilities = estimator.predict_proba(values)[:, 1]
    assert probabilities.shape == (len(labels),)
    assert np.isfinite(probabilities).all()


def test_svm_calibration_produces_probabilities_from_training_fold_only():
    rng = np.random.default_rng(7)
    values = rng.integers(0, 2, size=(40, 16)).astype(np.float32)
    labels = np.tile(np.array([0, 1], dtype=np.int8), 20)
    train_values, validation_values = values[:32], values[32:]
    train_labels = labels[:32]
    rbf = make_v2_estimator(
        "rbf_svm",
        {"C": 1.0, "gamma": "scale", "class_weight": "balanced"},
        seed=11,
    )
    rbf.fit(train_values, train_labels)
    rbf_probabilities = rbf.predict_proba(validation_values)[:, 1]
    assert rbf_probabilities.shape == (len(validation_values),)

    train_kernel = tanimoto_kernel_matrix(train_values, train_values)
    validation_kernel = tanimoto_kernel_matrix(validation_values, train_values)
    tanimoto = make_v2_estimator(
        "tanimoto_svm",
        {"C": 1.0, "class_weight": None},
        seed=13,
    )
    tanimoto.fit(train_kernel, train_labels)
    tanimoto_probabilities = tanimoto.predict_proba(validation_kernel)[:, 1]
    assert tanimoto_probabilities.shape == (len(validation_values),)
    assert np.isfinite(tanimoto_probabilities).all()


def test_gradient_boosting_group_early_stop_is_bounded_by_candidate_budget():
    from qktox.classical_v2 import _fit_fold_predict

    rng = np.random.default_rng(42)
    values = rng.normal(size=(80, 6)).astype(np.float32)
    labels = np.tile(np.array([0, 1], dtype=np.int8), 40)
    groups = np.repeat([f"scaffold_{index}" for index in range(20)], 4)
    train_indices = np.arange(64)
    validation_indices = np.arange(64, 80)
    probabilities, _, effective_estimators, convergence_warnings = _fit_fold_predict(
        "gradient_boosting",
        {
            "n_estimators": 8,
            "class_weight": "balanced",
            "early_stopping": True,
        },
        values,
        labels,
        groups,
        train_indices,
        validation_indices,
        representation="rdkit_2d_14",
        seed=17,
    )
    assert 1 <= effective_estimators <= 8
    assert probabilities.shape == (len(validation_indices),)
    assert isinstance(convergence_warnings, list)


def test_metrics_report_thresholded_and_probability_metrics():
    metrics = binary_metrics(
        np.array([0, 0, 1, 1], dtype=np.int8),
        np.array([0.1, 0.4, 0.6, 0.9]),
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["tn"] == 2
    assert metrics["tp"] == 2


def test_checkpoint_round_trip_preserves_row_alignment(tmp_path):
    path = tmp_path / "checkpoints" / "fold_0.npz"
    row_indices = np.array([9, 3, 12], dtype=np.int64)
    labels = np.array([1, 0, 1], dtype=np.int8)
    probabilities = np.array([0.8, 0.2, 0.9], dtype=np.float32)
    _save_checkpoint(path, row_indices, labels, probabilities, 12, 4.5)
    loaded = _load_checkpoint(path)
    np.testing.assert_array_equal(loaded["row_indices"], row_indices)
    np.testing.assert_array_equal(loaded["y_true"], labels)
    np.testing.assert_allclose(loaded["p_pred"], probabilities)
    assert loaded["effective_estimators"] == 12
    assert loaded["fit_seconds"] == 4.5
    assert loaded["convergence_warnings"] == []


def test_v2_ensemble_outputs_include_soft_weighted_and_stacking():
    import pandas as pd

    rows = []
    for fold in range(5):
        for position in range(8):
            label = position % 2
            for model_index, model_name in enumerate(
                ("logistic_regression", "random_forest")
            ):
                probability = (
                    0.75 - (position * 0.07)
                    if model_index == 0
                    else 0.65 - (position * 0.05)
                )
                rows.append(
                    {
                        "split": "scaffold_r0",
                        "fold": fold,
                        "row_index": fold * 8 + position,
                        "mol_id": f"herg_karim_{fold * 8 + position:06d}",
                        "smiles": "C",
                        "y_true": label,
                        "p_pred": probability,
                        "model": model_name,
                        "representation": "ecfp4_2048",
                        "candidate_index": 0,
                    }
                )

    predictions, metrics = _ensemble_outputs(pd.DataFrame(rows))
    assert set(predictions["model"].unique()) == {
        "soft_vote_ecfp4",
        "weighted_vote_ecfp4",
        "stacking_lr_ecfp4",
    }
    assert set(metrics["model"].unique()) == set(predictions["model"].unique())


def test_v2_status_records_failed_and_completed_fold_state(tmp_path):
    status_path = tmp_path / "experiment_status.csv"
    _append_status(
        status_path,
        {
            "split": "scaffold_r0",
            "model": "random_forest",
            "representation": "ecfp4_2048",
            "candidate_index": 0,
            "fold": 2,
            "status": "timed_out",
            "elapsed_seconds": 601.0,
            "last_successful_checkpoint_utc": None,
            "available_memory_mb": 1024.0,
            "error": "fit exceeded 600 seconds",
            "traceback": "test traceback",
        },
    )
    _append_status(
        status_path,
        {
            "split": "scaffold_r0",
            "model": "random_forest",
            "representation": "ecfp4_2048",
            "candidate_index": 0,
            "fold": 2,
            "status": "completed",
            "elapsed_seconds": 55.0,
            "last_successful_checkpoint_utc": "2026-12-07T00:00:00+00:00",
            "available_memory_mb": 1024.0,
            "error": None,
            "traceback": None,
        },
    )
    import pandas as pd

    status = pd.read_csv(status_path)
    assert len(status) == 1
    assert status.iloc[0]["status"] == "completed"
