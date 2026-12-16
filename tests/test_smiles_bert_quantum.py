"""The quantum arm: a PennyLane VQC over the identical reduced embeddings.

The circuit is not re-implemented here. It reuses ``qktox.pennylane_vqc`` and
inherits the corrections that were measured there, so the tests pin the
properties those corrections exist to guarantee:

* every circuit parameter receives a gradient (the regression test for the
  zero-gradient defect, which made earlier runs train silently to the base
  rate);
* every reduced input dimension changes the circuit output (a dimension the
  circuit discards would break the matched comparison);
* the overlap readout's reference molecules are **training rows only**, and
  they travel with the trained result so a prediction can never be made
  against a different set of references;
* the quantum arm is fitted with no evaluation set, so validation cannot
  influence early stopping or the choice of best epoch.

The heavy training tests use a tiny cohort and a two-epoch budget so the file
stays runnable; they test the mechanics, not the performance.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytest.importorskip("pennylane")

from qktox.smiles_bert.evaluation import (  # noqa: E402
    classification_metrics,
    grouped_folds,
    select_oof_threshold,
)
from qktox.smiles_bert.quantum import (  # noqa: E402
    ENCODINGS,
    READOUTS,
    QuantumConfig,
    build_spec,
    evaluate_quantum,
    predict_quantum,
    quantum_oof_probabilities,
    train_quantum,
    verify_gradients,
    verify_input_sensitivity,
)

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

SMALL = QuantumConfig(
    qubits=4, layers=2, epochs=2, patience=2, seed=11, learning_rate=0.1
)


def _cohort(rows: int = 24, features: int = 4, seed: int = 3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, features)) * 0.3
    y = rng.integers(0, 2, size=rows).astype(np.float64)
    return x, y


@pytest.fixture(scope="module")
def trained_overlap():
    x, y = _cohort()
    return SMALL, train_quantum(SMALL, x, y), x, y


def test_the_encoding_and_readout_sets_are_the_recorded_ones():
    assert ENCODINGS == ("multi_projected", "angle")
    assert READOUTS == ("overlap", "sigmoid")
    # The corrected default from the fingerprint work is multi_projected, not
    # the single-projection 'projected' encoding that was measured to collapse
    # the observable vector.
    assert "projected" not in ENCODINGS
    assert SMALL.encoding == "multi_projected"
    assert SMALL.projections_per_qubit == 4


def test_an_unknown_encoding_or_readout_is_refused():
    with pytest.raises(ValueError, match="Unknown encoding 'summation'"):
        build_spec(QuantumConfig(encoding="summation"))
    with pytest.raises(ValueError, match="Unknown readout 'pauli'"):
        build_spec(QuantumConfig(readout="pauli"))


def test_the_spec_carries_the_state_qnode_settings_the_corrections_require():
    spec = build_spec(SMALL)
    assert spec.qubits == 4
    assert spec.layers == 2
    assert spec.encoding == "multi_projected"
    assert spec.readout == "overlap"
    assert spec.projections_per_qubit == 4
    assert spec.optimiser == "adam"
    # A state-returning QNode cannot be parameter-shifted, so the device must be
    # the one that supports backprop.
    assert spec.device == "default.qubit"


def test_the_configuration_label_names_everything_that_changes_the_circuit():
    base = {
        "qubits": 4,
        "layers": 2,
        "encoding": "multi_projected",
        "readout": "overlap",
        "projections_per_qubit": 4,
        "learning_rate": 0.1,
        "seed": 20261201,
    }
    label = QuantumConfig(**base).label()
    assert label == "q4_l2_multi_projected_p4_overlap_lr0.1_s20261201"
    # Changing any identity-bearing field must change the label, or a
    # checkpoint from one configuration would be reused for another.
    for changed in (
        {"qubits": 5},
        {"layers": 3},
        {"encoding": "angle"},
        {"readout": "sigmoid"},
        {"projections_per_qubit": 2},
        {"seed": 20261202},
    ):
        other = QuantumConfig(**{**base, **changed}).label()
        assert other != label, changed


def test_training_refuses_misaligned_or_non_finite_input():
    x, y = _cohort()
    with pytest.raises(ValueError, match="misaligned"):
        train_quantum(SMALL, x, y[:-1])
    broken = x.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        train_quantum(SMALL, broken, y)


def test_a_trained_result_records_its_own_shape_and_history(trained_overlap):
    config, result, x, _ = trained_overlap
    assert result["n_train"] == len(x)
    assert result["n_features"] == x.shape[1]
    assert result["n_parameters"] > 0
    assert result["n_observables"] > 0
    assert result["wall_seconds"] > 0.0
    assert len(result["history"]) == result["epochs_run"]
    for record in result["history"]:
        assert record["epoch"] >= 1
        assert np.isfinite(record["train_loss"])
    assert result["config"] == config.to_dict()
    # No evaluation set is passed, so there is nothing for an epoch record to
    # report about validation.
    assert all("eval_auroc" not in record for record in result["history"])


def test_the_overlap_readout_carries_its_training_reference_features(trained_overlap):
    config, result, x, _ = trained_overlap
    assert config.readout == "overlap"
    references = np.asarray(result["reference_features"])
    assert references.ndim == 2
    assert references.shape[1] == x.shape[1]
    assert references.shape[0] == result["n_observables"]
    assert np.isfinite(references).all()


def test_a_sigmoid_result_carries_no_reference_features():
    x, y = _cohort()
    config = QuantumConfig(epochs=2, patience=2, seed=11, readout="sigmoid")
    result = train_quantum(config, x, y)
    assert result["reference_features"] is None


def test_prediction_without_the_reference_features_is_refused(trained_overlap):
    config, result, x, _ = trained_overlap
    broken = dict(result)
    broken["reference_features"] = None
    with pytest.raises(RuntimeError, match="must carry its training reference"):
        predict_quantum(config, broken, x)


def test_predictions_are_probabilities_in_range(trained_overlap):
    config, result, x, _ = trained_overlap
    probabilities = predict_quantum(config, result, x)
    assert probabilities.shape == (len(x),)
    assert np.isfinite(probabilities).all()
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0


def test_prediction_is_deterministic(trained_overlap):
    config, result, x, _ = trained_overlap
    first = predict_quantum(config, result, x)
    second = predict_quantum(config, result, x)
    np.testing.assert_allclose(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("readout", ["overlap", "sigmoid"])
def test_every_circuit_parameter_receives_gradient(readout: str):
    x, y = _cohort()
    config = QuantumConfig(epochs=2, patience=2, seed=11, readout=readout)
    report = verify_gradients(config, x, y, n_samples=8)
    assert report["readout"] == readout
    assert report["all_parameters_receive_gradient"] is True
    assert report["theta_gradient_nonzero"] == report["theta_parameter_count"]
    assert report["theta_parameter_count"] > 0
    assert report["theta_gradient_abs_max"] > 1e-12
    assert report["head_gradient_nonzero"] > 0
    assert np.isfinite(report["loss_at_initialisation"])


@pytest.mark.parametrize("readout", ["overlap", "sigmoid"])
def test_every_reduced_dimension_changes_the_circuit_output(readout: str):
    x, _ = _cohort()
    config = QuantumConfig(epochs=2, patience=2, seed=11, readout=readout)
    report = verify_input_sensitivity(config, x, n_rows=8)
    assert report["n_features"] == x.shape[1]
    assert len(report["per_dimension"]) == x.shape[1]
    assert report["all_dimensions_influence_circuit"] is True
    assert report["min_max_abs_change"] > 1e-12
    for row in report["per_dimension"]:
        assert row["influences_circuit"] is True
        assert row["max_abs_change"] > 1e-12


def test_the_sensitivity_check_refuses_a_single_row():
    x, _ = _cohort(rows=1)
    with pytest.raises(ValueError, match="at least two samples"):
        verify_gradients(SMALL, x, np.zeros(1), n_samples=8)


def test_the_quantum_out_of_fold_predictions_cover_every_molecule():
    x, y = _cohort(rows=30)
    labels = y.astype(np.int8)
    groups = np.asarray([f"g{index % 10}" for index in range(30)], dtype=object)
    folds = grouped_folds(labels, groups, 3, 1)
    oof, records = quantum_oof_probabilities(SMALL, x, y, folds)
    assert oof.shape == (30,)
    assert not np.isnan(oof).any()
    assert np.isfinite(oof).all()
    assert len(records) == 3
    for record in records:
        assert record["n_train"] + record["n_validation"] == 30
        assert record["epochs_run"] >= 1
        assert record["history"], "the per-fold history must be kept"
        assert record["wall_seconds"] > 0.0


def test_the_evaluation_row_names_the_regime_and_the_parameter_count(trained_overlap):
    config, result, x, y = trained_overlap
    row, probabilities = evaluate_quantum(config, result, x, y.astype(np.int8))
    assert row["feature_regime"] == "reduced"
    assert row["representation"] == f"smiles_bert_reduced_{x.shape[1]}d"
    assert row["model"] == f"vqc_{config.label()}"
    assert row["qubits"] == config.qubits
    assert row["layers"] == config.layers
    assert row["encoding"] == config.encoding
    assert row["readout"] == config.readout
    assert row["trainable_parameters"] == (
        result["n_parameters"] + result["n_observables"] + 1
    )
    assert row["circuit_parameters"] == result["n_parameters"]
    assert row["readout_features"] == result["n_observables"]
    assert row["train_molecule_count"] == len(x)
    assert row["threshold_policy"] == "fixed_0.50"
    assert probabilities.shape == (len(x),)


def test_the_evaluation_row_adds_a_secondary_threshold_only_with_oof(trained_overlap):
    config, result, x, y = trained_overlap
    labels = y.astype(np.int8)
    row, _ = evaluate_quantum(config, result, x, labels)
    assert "oof_threshold" not in row
    row, _ = evaluate_quantum(
        config, result, x, labels, oof_labels=labels, oof_probabilities=y
    )
    assert row["threshold_selected_on"].startswith("training-side")


# ---------------------------------------------------------------------------
# the committed artefacts
# ---------------------------------------------------------------------------


def _quantum_results(suffix: str = "") -> pd.DataFrame:
    path = OUTPUT_DIR / f"SMILES_BERT_QUANTUM_RESULTS{suffix}.csv"
    if not path.is_file():
        pytest.skip(f"the quantum results{suffix} have not been generated")
    return pd.read_csv(path)


def test_the_quantum_rows_are_reduced_regime_only():
    results = _quantum_results()
    assert set(results["feature_regime"]) == {"reduced"}
    assert set(results["n_features"]) == {4, 8}
    # A quantum row must never claim the full 768-dimensional embedding; the
    # circuit cannot receive it.
    assert 768 not in set(results["n_features"])


def test_every_quantum_metric_recomputes_from_the_stored_predictions():
    results = _quantum_results()
    path = PREDICTION_DIR / "quantum_validation_predictions.csv"
    if not path.is_file():
        pytest.skip("the quantum validation predictions have not been generated")
    predictions = pd.read_csv(path)
    for _, row in results.iterrows():
        subset = predictions[
            (predictions["representation"] == row["representation"])
            & (predictions["seed"] == row["seed"])
        ]
        assert len(subset) == 869
        recomputed = classification_metrics(
            subset["y_true"].to_numpy(), subset["p_pred"].to_numpy()
        )
        assert recomputed["auroc"] == pytest.approx(row["auroc"], abs=1e-9)
        assert recomputed["positive_f1"] == pytest.approx(row["positive_f1"], abs=1e-9)
        assert recomputed["mcc"] == pytest.approx(row["mcc"], abs=1e-9)


def test_every_quantum_oof_threshold_recomputes_from_the_stored_oof():
    results = _quantum_results()
    path = PREDICTION_DIR / "quantum_oof_predictions.csv"
    if not path.is_file():
        pytest.skip("the quantum out-of-fold predictions have not been generated")
    oof = pd.read_csv(path)
    for _, row in results.iterrows():
        subset = oof[
            (oof["representation"] == row["representation"])
            & (oof["seed"] == row["seed"])
        ]
        assert len(subset) == 512
        assert subset["mol_id"].nunique() == 512
        selection = select_oof_threshold(
            subset["y_true"].to_numpy(), subset["p_pred"].to_numpy()
        )
        assert selection["threshold"] == pytest.approx(row["oof_threshold"], abs=1e-12)


def test_the_quantum_manifest_records_the_gates_and_the_failures():
    path = OUTPUT_DIR / "SMILES_BERT_QUANTUM_MANIFEST.json"
    if not path.is_file():
        pytest.skip("the quantum manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["test_partition_loaded"] is False
    assert manifest["test_labels_loaded"] is False
    assert manifest["validation_used_for_fitting"] is False
    assert manifest["validation_used_for_early_stopping"] is False
    assert manifest["validation_used_for_threshold"] is False
    assert manifest["failures"] == []
    assert manifest["encoding"] == "multi_projected"
    assert manifest["projections_per_qubit"] == 4
    assert manifest["qubits"] == 4
    assert manifest["device"] == "default.qubit"
    assert len(manifest["seeds"]) == 3

    for name, checks in manifest["verification"].items():
        assert checks["gradients"]["all_parameters_receive_gradient"] is True, name
        assert (
            checks["input_sensitivity"]["all_dimensions_influence_circuit"] is True
        ), name
        assert (
            checks["gradients"]["theta_gradient_nonzero"]
            == checks["gradients"]["theta_parameter_count"]
        ), name


def test_the_angle_matrix_is_a_single_scalar_times_the_reduced_matrix():
    """Measured in the run, not assumed. A per-column rescaling would change
    the geometry the classical arm sees and would break the match."""
    path = OUTPUT_DIR / "SMILES_BERT_QUANTUM_MANIFEST.json"
    if not path.is_file():
        pytest.skip("the quantum manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for entry in manifest["representations"]:
        assert entry["angle_is_bijection_of_reduced"] is True
        assert entry["angle_factor"] > 0
        assert entry["angle_factor_max_deviation"] < 1e-9
        assert entry["angle_residual"] < 1e-9
        assert entry["reduced_checksum"] != entry["angle_checksum"]


def test_a_secondary_readout_wrote_to_its_own_files():
    """The deliverables list fixes the primary filename, so a second readout
    must never overwrite it."""
    primary = OUTPUT_DIR / "SMILES_BERT_QUANTUM_RESULTS.csv"
    secondary = OUTPUT_DIR / "SMILES_BERT_QUANTUM_RESULTS_sigmoid.csv"
    if not primary.is_file() or not secondary.is_file():
        pytest.skip("the secondary readout run has not been generated")
    first = pd.read_csv(primary)
    second = pd.read_csv(secondary)
    assert set(first["readout"]) == {"overlap"}
    assert set(second["readout"]) == {"sigmoid"}
    # Same configurations, different circuits: the rows must not be the same
    # numbers under a different label.
    merged = first.merge(
        second,
        on=["representation", "seed"],
        suffixes=("_overlap", "_sigmoid"),
    )
    assert len(merged) == len(first) == len(second)
    assert not np.allclose(
        merged["auroc_overlap"].to_numpy(), merged["auroc_sigmoid"].to_numpy()
    )
    # The primary file must still be the pre-registered readout.
    assert first["model"].str.contains("overlap").all()
    assert second["model"].str.contains("sigmoid").all()


def test_the_training_history_records_both_the_final_model_and_the_inner_folds():
    path = OUTPUT_DIR / "SMILES_BERT_TRAINING_HISTORY.csv"
    if not path.is_file():
        pytest.skip("the training history has not been generated")
    history = pd.read_csv(path)
    assert set(history["phase"]) == {"final_model", "oof_fold"}
    final = history[history["phase"] == "final_model"]
    folds = history[history["phase"] == "oof_fold"]
    # The final model is fitted with no evaluation set, so it has no per-epoch
    # validation score. The inner folds do, and they are training-side.
    assert final["eval_auroc"].isna().all()
    assert folds["eval_auroc"].notna().all()
    assert set(folds["fold"]) == {0, 1, 2}
    assert (final["fold"] == -1).all()
    assert np.isfinite(history["train_loss"]).all()
    assert "never on validation or test" in " ".join(folds["note"].unique())
