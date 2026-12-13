import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/qere_herg"))
from qktox.qere_expanded_v3 import (
    ARCHITECTURES,
    Architecture,
    binary_metrics,
    build_reuploading_qnode,
    verify_feature_sensitivity,
)


def test_v3_architectures_have_the_requested_feature_and_wire_shapes():
    assert [(item.qubits, item.input_dimension, item.encodings) for item in ARCHITECTURES] == [
        (4, 4, 1),
        (4, 4, 2),
        (4, 4, 3),
        (4, 8, 2),
        (8, 8, 1),
        (8, 8, 2),
        (8, 8, 3),
    ]
    assert ARCHITECTURES[3].sequential_chunks


def test_sequential_four_qubit_circuit_is_sensitive_to_each_of_eight_features():
    for architecture in ARCHITECTURES:
        result = verify_feature_sensitivity(architecture)
        assert result["passed"]
        assert len(result["per_feature_max_abs_delta"]) == architecture.input_dimension
        assert min(result["per_feature_max_abs_delta"]) > result["minimum_sensitivity"]


def test_metrics_use_fixed_probability_threshold_and_all_requested_scores():
    y = np.asarray([0, 1, 0, 1], dtype=np.int8)
    p = np.asarray([0.2, 0.8, 0.6, 0.4])
    metrics = binary_metrics(y, p, threshold=0.5)
    assert metrics["positive_f1"] == 0.5
    assert set(metrics) == {
        "positive_f1",
        "macro_f1",
        "precision",
        "recall",
        "mcc",
        "auroc",
        "auprc",
    }


def test_sequential_mapping_rejects_non_two_chunk_configuration():
    invalid = Architecture("invalid", 4, 8, 3, sequential_chunks=True)
    try:
        verify_feature_sensitivity(invalid)
    except ValueError as exc:
        assert "2 encodings" in str(exc)
    else:
        raise AssertionError("Invalid sequential mapping should fail explicitly")


def test_adam_training_checkpoint_resumes_completed_seed(tmp_path):
    import importlib.util

    runner_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "qere_herg"
        / "10_run_expanded_v3.py"
    )
    spec = importlib.util.spec_from_file_location("qere_v3_runner", runner_path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    y_fit = np.asarray([0, 1] * 4, dtype=np.int8)
    for architecture in (ARCHITECTURES[0], ARCHITECTURES[4]):
        qnode = build_reuploading_qnode(architecture)
        x_fit = np.linspace(
            -0.5,
            0.5,
            8 * architecture.input_dimension,
            dtype=np.float64,
        ).reshape(8, architecture.input_dimension)
        x_stop = x_fit[:4].copy()
        y_stop = y_fit[:4].copy()
        checkpoint = Path(tmp_path) / f"{architecture.name}_seed.npz"
        first = runner.train_adam(
            qnode,
            architecture,
            x_fit,
            y_fit,
            0.01,
            17,
            checkpoint,
            x_stop=x_stop,
            y_stop=y_stop,
            max_epochs=1,
            patience=2,
            batch_size=4,
            resume=True,
        )
        second = runner.train_adam(
            qnode,
            architecture,
            x_fit,
            y_fit,
            0.01,
            17,
            checkpoint,
            x_stop=x_stop,
            y_stop=y_stop,
            max_epochs=1,
            patience=2,
            batch_size=4,
            resume=True,
        )
        assert first["status"] == "completed"
        assert first["best_epoch"] == 1
        np.testing.assert_array_equal(first["theta"], second["theta"])
