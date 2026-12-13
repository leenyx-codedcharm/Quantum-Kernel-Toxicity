import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_benchmark import _read_partition_labels
from qktox.classical_cv import (
    candidate_grid,
    grouped_folds,
    make_estimator,
    scaffold_group_ids,
)


def test_candidate_grid_has_approved_budget_and_stable_order():
    candidates = candidate_grid(
        {"C": [0.1, 1.0], "penalty": ["l1", "l2"], "weight": [None, "balanced"]}
    )
    assert len(candidates) == 8
    assert candidates[0] == {"C": 0.1, "penalty": "l1", "weight": None}
    assert candidates[-1] == {
        "C": 1.0,
        "penalty": "l2",
        "weight": "balanced",
    }


def test_configured_model_families_each_have_twelve_candidates():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs" / "classical_benchmark.yaml").read_text(encoding="utf-8")
    )
    for model_name, spec in config["models"].items():
        assert len(candidate_grid(spec)) == 12, model_name


def test_grouped_folds_keep_scaffolds_together_and_assign_each_row_once():
    labels = np.tile([0, 1], 20)
    groups = np.repeat([f"scaffold_{index}" for index in range(20)], 2)
    folds = grouped_folds(labels, groups, n_splits=5, seed=13)

    validation_rows = []
    for train_indices, validation_indices in folds:
        assert not set(groups[train_indices]) & set(groups[validation_indices])
        assert set(labels[train_indices]) == {0, 1}
        assert set(labels[validation_indices]) == {0, 1}
        validation_rows.extend(validation_indices.tolist())
    assert sorted(validation_rows) == list(range(len(labels)))


def test_missing_scaffolds_receive_molecule_specific_groups():
    groups = scaffold_group_ids(
        ["shared", np.nan, None],
        ["mol_a", "mol_b", "mol_c"],
    )
    assert groups.tolist() == [
        "shared",
        "__missing_scaffold__:mol_b",
        "__missing_scaffold__:mol_c",
    ]


def test_scaled_estimator_fits_preprocessing_on_fold_training_rows_only():
    estimator = make_estimator(
        "logistic_regression",
        {"C": 1.0, "l1_ratio": 0.0},
        seed=7,
    )
    assert isinstance(estimator, Pipeline)
    training = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    labels = np.array([0, 0, 1, 1])
    estimator.fit(training, labels)
    np.testing.assert_allclose(estimator.named_steps["scale"].mean_, training.mean(axis=0))
    assert not np.array_equal(
        estimator.named_steps["scale"].mean_,
        np.vstack([training, [[1000.0, -1000.0]]]).mean(axis=0),
    )


def test_sparse_logistic_pipeline_keeps_fold_fitted_scaler():
    estimator = make_estimator(
        "logistic_regression",
        {"C": 1.0, "l1_ratio": 0.0},
        seed=11,
        sparse_input=True,
    )
    training = csr_matrix(
        np.array([[0, 0], [1, 0], [2, 1], [3, 1]], dtype=np.float32)
    )
    estimator.fit(training, np.array([0, 0, 1, 1]))
    scaler = estimator.named_steps["scale"]
    np.testing.assert_allclose(scaler.mean_, np.asarray(training.mean(axis=0)).ravel())
    assert scaler.with_mean is False


def test_partition_label_reader_returns_only_requested_rows(tmp_path):
    source = tmp_path / "curated.csv"
    source.write_text(
        "smiles,label\nC,0\nCC,1\nCCC,0\nCCCC,1\n",
        encoding="utf-8",
    )
    np.testing.assert_array_equal(
        _read_partition_labels(source, [1, 3]),
        np.array([1, 1], dtype=np.int8),
    )


def test_configured_model_estimators_fit_small_training_only_inputs():
    rng = np.random.default_rng(42)
    dense = rng.integers(0, 2, size=(40, 16)).astype(np.float32)
    labels = np.tile([0, 1], 20)
    sparse = csr_matrix(dense)
    cases = [
        ("logistic_regression", {"C": 1.0, "l1_ratio": 0.0}, sparse, True),
        ("random_forest", {"n_estimators": 5, "max_features": "sqrt", "min_samples_leaf": 1}, dense, False),
        ("extra_trees", {"n_estimators": 5, "max_features": "sqrt", "min_samples_leaf": 1}, dense, False),
        ("lightgbm", {"n_estimators": 5, "num_leaves": 3, "learning_rate": 0.05}, dense, False),
        ("rbf_svm", {"C": 1.0, "gamma": "scale"}, sparse, True),
        ("mlp", {"hidden_layer_sizes": [8], "alpha": 0.001}, sparse, True),
    ]
    for model_name, params, matrix, sparse_input in cases:
        estimator = make_estimator(
            model_name,
            params,
            seed=42,
            sparse_input=sparse_input,
        )
        input_values = pd.DataFrame(matrix) if model_name == "lightgbm" else matrix
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            estimator.fit(input_values, labels)
            if model_name == "rbf_svm":
                assert estimator.decision_function(input_values).shape == (40,)
            else:
                assert estimator.predict_proba(input_values).shape == (40, 2)

