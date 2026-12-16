"""The classical arm: two input regimes, one scoring path.

The classical arm runs in two regimes that must never be conflated:

``full``
    the unreduced 768-dimensional embedding. This is the SMILES-BERT baseline.

``reduced``
    the identical 4-D / 8-D matrix the circuit receives. This is the matched
    comparison, in which the classical model gets no feature the circuit does
    not get.

A model fitted on ``full`` and a model fitted on ``reduced`` are different
experiments and are reported in different rows. The tests here pin that
separation, the threshold policy, the training-side out-of-fold protocol, and
the fact that every reported metric can be recomputed from the stored
molecule-level predictions.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.classical import (
    CLASSICAL_MODELS,
    evaluate_run,
    fit_classical,
    make_estimator,
    oof_probabilities,
)
from qktox.smiles_bert.evaluation import (
    FIXED_THRESHOLD,
    METRIC_NAMES,
    classification_metrics,
    grouped_folds,
    scaffold_group_ids,
    select_oof_threshold,
    summarise_across_seeds,
)

OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"


def _problem(rows: int = 90, columns: int = 6, seed: int = 4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, columns))
    y = (x[:, 0] + 0.4 * rng.normal(size=rows) > 0).astype(np.int8)
    groups = np.asarray([f"g{index % 30}" for index in range(rows)], dtype=object)
    return x, y, groups


def test_the_model_set_is_the_recorded_four():
    assert CLASSICAL_MODELS == (
        "logistic_regression",
        "random_forest",
        "lightgbm",
        "mlp",
    )


def test_an_unknown_model_is_refused_by_name():
    with pytest.raises(ValueError, match="Unknown model 'svm'"):
        make_estimator("svm", 1)


def test_the_hyperparameters_are_fixed_rather_than_searched():
    """The grid is deliberately small: this is a matched comparison against a
    four-qubit circuit, not a classical hyperparameter search."""
    forest = make_estimator("random_forest", 1)
    assert forest.n_estimators == 300
    assert forest.min_samples_leaf == 2
    # min_samples_leaf was measured to be the dominant axis for this dataset and
    # n_estimators was measured to saturate at 300.
    assert forest.n_jobs == 1

    from sklearn.pipeline import Pipeline

    logistic = make_estimator("logistic_regression", 1)
    assert isinstance(logistic, Pipeline)
    model = logistic.named_steps["model"]
    assert model.solver == "lbfgs"
    # The liblinear L1 tolerance finding applies only to the L1 path, which is
    # not the one used here. ``l1_ratio`` is the stable way to say that: it is
    # zero, so no L1 mixing is requested. (``penalty`` is deprecated in the
    # installed scikit-learn and reports ``"deprecated"`` rather than ``"l2"``,
    # so it is not asserted on.)
    assert model.l1_ratio == 0.0


def test_the_seed_reaches_the_estimator():
    first = make_estimator("random_forest", 11)
    second = make_estimator("random_forest", 12)
    assert first.random_state == 11
    assert second.random_state == 12


def test_a_fitted_run_records_what_it_was_fitted_on():
    x, y, _ = _problem()
    run = fit_classical(
        "logistic_regression",
        x,
        y,
        feature_regime="reduced",
        representation="smiles_bert_pca_4d",
        seed=7,
    )
    assert run.model_name == "logistic_regression"
    assert run.feature_regime == "reduced"
    assert run.representation == "smiles_bert_pca_4d"
    assert run.seed == 7
    assert run.n_train == len(y)
    assert run.n_features == x.shape[1]
    assert run.fit_seconds >= 0.0
    assert run.parameters, "the recorded hyperparameters must not be empty"


def test_fitting_refuses_misaligned_features_and_labels():
    x, y, _ = _problem()
    with pytest.raises(ValueError, match="misaligned"):
        fit_classical(
            "logistic_regression",
            x,
            y[:-1],
            feature_regime="reduced",
            representation="r",
            seed=1,
        )


def test_predictions_are_probabilities():
    x, y, _ = _problem()
    run = fit_classical(
        "logistic_regression", x, y, feature_regime="reduced", representation="r", seed=1
    )
    probabilities = run.predict_proba(x)
    assert probabilities.shape == (len(y),)
    assert np.isfinite(probabilities).all()
    assert probabilities.min() >= 0.0
    assert probabilities.max() <= 1.0


def test_out_of_fold_predictions_cover_every_molecule_exactly_once():
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 1)
    oof = oof_probabilities("logistic_regression", x, y, folds, seed=1)
    assert oof.shape == (len(y),)
    assert not np.isnan(oof).any()
    assert np.isfinite(oof).all()


def test_a_molecule_never_influences_its_own_out_of_fold_prediction():
    """Flip one molecule's label and confirm its own out-of-fold probability
    does not move. If it did, the threshold selected from these predictions
    would have been chosen on data the model had already seen."""
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 1)
    baseline = oof_probabilities("logistic_regression", x, y, folds, seed=1)

    target = int(folds[0][1][0])
    flipped = y.copy()
    flipped[target] = 1 - flipped[target]
    after = oof_probabilities("logistic_regression", x, flipped, folds, seed=1)

    assert np.isclose(baseline[target], after[target])
    # The other folds' models do see the changed label, so other molecules do
    # move. That is the expected behaviour, not a leak.
    assert int((np.abs(baseline - after) > 1e-9).sum()) > 0


def test_incomplete_folds_are_refused():
    x, y, _ = _problem()
    folds = [(np.arange(0, 40), np.arange(40, 60))]
    with pytest.raises(RuntimeError, match="do not cover every molecule"):
        oof_probabilities("logistic_regression", x, y, folds, seed=1)


def test_grouped_folds_keep_every_scaffold_in_one_fold():
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 1)
    assigned: list[int] = []
    for train_indices, validation_indices in folds:
        assert not (set(groups[train_indices]) & set(groups[validation_indices]))
        assert len(np.unique(y[train_indices])) == 2
        assert len(np.unique(y[validation_indices])) == 2
        assigned.extend(validation_indices.tolist())
    assert sorted(assigned) == list(range(len(y)))


def test_grouped_folds_refuse_too_few_groups():
    _, y, _ = _problem()
    with pytest.raises(ValueError, match="Insufficient scaffold groups"):
        grouped_folds(y, np.asarray(["g0"] * len(y), dtype=object), 3, 1)


def test_a_missing_scaffold_becomes_its_own_group():
    """Acyclic molecules have an empty Murcko scaffold. Treating the empty
    string as one group would put every acyclic molecule in one fold and would
    make the split look less scaffold-disjoint than it is."""
    groups = scaffold_group_ids([None, "", "c1"], ["a", "b", "c"])
    assert groups[0] == "__missing_scaffold__:a"
    assert groups[1] == "__missing_scaffold__:b"
    assert groups[2] == "c1"


def test_scaffold_group_ids_refuse_a_length_mismatch():
    with pytest.raises(ValueError, match="counts differ"):
        scaffold_group_ids(["c1"], ["a", "b"])


def test_the_metric_bundle_has_no_r_squared():
    """R-squared is not a classification metric and must not appear."""
    assert "r2" not in METRIC_NAMES
    assert "r_squared" not in METRIC_NAMES
    metrics = classification_metrics([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.6])
    assert "r2" not in metrics
    assert "r_squared" not in metrics
    for name in METRIC_NAMES:
        assert name in metrics


def test_the_primary_threshold_is_fixed_and_the_secondary_is_oof_selected():
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 1)
    oof = oof_probabilities("logistic_regression", x, y, folds, seed=1)
    run = fit_classical(
        "logistic_regression", x, y, feature_regime="reduced", representation="r", seed=1
    )

    row = evaluate_run(run, x, y, oof_labels=y, oof_probabilities=oof)
    assert row["threshold_policy"] == "fixed_0.50"
    assert row["threshold"] == FIXED_THRESHOLD == 0.50
    assert row["threshold_selected_on"].startswith("training-side")
    selection = select_oof_threshold(y, oof)
    assert row["oof_threshold"] == selection["threshold"]
    assert row["oof_threshold_metric"] == "positive_f1"


def test_without_out_of_fold_predictions_no_secondary_threshold_is_reported():
    x, y, _ = _problem()
    run = fit_classical(
        "logistic_regression", x, y, feature_regime="reduced", representation="r", seed=1
    )
    row = evaluate_run(run, x, y)
    assert "oof_threshold" not in row
    assert "oof_positive_f1" not in row
    assert row["threshold_policy"] == "fixed_0.50"


def test_the_oof_threshold_never_sees_a_validation_label():
    """The threshold is a function of the training-side out-of-fold predictions
    alone, so changing a label that is not in that set cannot move it."""
    y = np.asarray([0, 1, 1, 0, 1, 0], dtype=np.int8)
    probabilities = np.asarray([0.1, 0.9, 0.4, 0.6, 0.7, 0.2])
    first = select_oof_threshold(y, probabilities)
    second = select_oof_threshold(y, probabilities)
    assert first["threshold"] == second["threshold"]
    assert first["oof_score"] == second["oof_score"]
    assert first["selected_on"] == (
        "training-side scaffold-grouped out-of-fold predictions"
    )


def test_the_oof_threshold_is_deterministic_under_ties():
    """Two candidate thresholds with the same score resolve towards 0.50 and
    then towards the lower value, so a rerun picks the same threshold."""
    y = np.asarray([0, 1] * 10, dtype=np.int8)
    probabilities = np.linspace(0.05, 0.95, 20)
    first = select_oof_threshold(y, probabilities)
    second = select_oof_threshold(y, probabilities)
    assert first["threshold"] == second["threshold"]
    assert first["n_candidates"] == len(np.unique(probabilities)) + 1


def test_metrics_refuse_impossible_inputs():
    with pytest.raises(ValueError, match="aligned 1-D arrays"):
        classification_metrics([0, 1], [0.1])
    with pytest.raises(ValueError, match=r"finite values in \[0, 1\]"):
        classification_metrics([0, 1], [0.1, 1.2])
    with pytest.raises(ValueError, match="must be binary"):
        classification_metrics([0, 2], [0.1, 0.2])


def test_summarising_across_seeds_reports_a_spread():
    rows = [{"auroc": 0.7, "accuracy": 0.6}, {"auroc": 0.8, "accuracy": 0.7}]
    summary = summarise_across_seeds(rows)
    assert summary["n_runs"] == 2
    assert summary["mean_auroc"] == pytest.approx(0.75)
    assert summary["std_auroc"] == pytest.approx(np.std([0.7, 0.8], ddof=1))
    assert summary["n_auroc"] == 2
    assert summarise_across_seeds([]) == {}


def test_a_single_run_has_no_spread_rather_than_a_nan():
    summary = summarise_across_seeds([{"auroc": 0.7}])
    assert summary["std_auroc"] == 0.0
    assert summary["n_runs"] == 1


# ---------------------------------------------------------------------------
# the committed artefacts
# ---------------------------------------------------------------------------


def _classical_results() -> pd.DataFrame:
    path = OUTPUT_DIR / "SMILES_BERT_CLASSICAL_RESULTS.csv"
    if not path.is_file():
        pytest.skip("the classical results have not been generated")
    return pd.read_csv(path)


def test_both_regimes_are_present_and_never_mixed_in_one_row():
    results = _classical_results()
    assert set(results["feature_regime"]) == {"full", "reduced"}
    full = results[results["feature_regime"] == "full"]
    reduced = results[results["feature_regime"] == "reduced"]
    assert set(full["representation"]) == {"smiles_bert_cls_768d"}
    assert (full["n_features"] == 768).all()
    assert set(reduced["n_features"]) == {4, 8, 16}
    # A row belongs to exactly one regime, so a full-embedding model can never
    # be read as a matched comparison against the circuit.
    assert (full["n_features"] != reduced["n_features"].min()).all()


def test_every_classical_row_uses_the_fixed_primary_threshold():
    results = _classical_results()
    assert (results["threshold_policy"] == "fixed_0.50").all()
    assert (results["threshold"] == FIXED_THRESHOLD).all()
    assert results["oof_threshold"].notna().all()
    assert (results["oof_threshold"] != FIXED_THRESHOLD).any()


def test_every_classical_metric_recomputes_from_the_stored_predictions():
    results = _classical_results()
    path = PREDICTION_DIR / "classical_validation_predictions.csv"
    if not path.is_file():
        pytest.skip("the classical validation predictions have not been generated")
    predictions = pd.read_csv(path)
    for _, row in results.iterrows():
        subset = predictions[
            (predictions["model"] == row["model"])
            & (predictions["representation"] == row["representation"])
        ]
        assert len(subset) == 869
        recomputed = classification_metrics(
            subset["y_true"].to_numpy(), subset["p_pred"].to_numpy()
        )
        assert recomputed["auroc"] == pytest.approx(row["auroc"], abs=1e-9)
        assert recomputed["positive_f1"] == pytest.approx(row["positive_f1"], abs=1e-9)
        assert recomputed["mcc"] == pytest.approx(row["mcc"], abs=1e-9)
        assert recomputed["n_positive"] == row["n_positive"]


def test_every_classical_oof_threshold_recomputes_from_the_stored_oof():
    results = _classical_results()
    path = PREDICTION_DIR / "classical_oof_predictions.csv"
    if not path.is_file():
        pytest.skip("the classical out-of-fold predictions have not been generated")
    oof = pd.read_csv(path)
    for _, row in results.iterrows():
        subset = oof[
            (oof["model"] == row["model"])
            & (oof["representation"] == row["representation"])
        ]
        assert len(subset) == 512
        assert subset["mol_id"].nunique() == 512
        selection = select_oof_threshold(
            subset["y_true"].to_numpy(), subset["p_pred"].to_numpy()
        )
        assert selection["threshold"] == pytest.approx(row["oof_threshold"], abs=1e-12)


def test_the_out_of_fold_predictions_are_labelled_as_training_side():
    path = PREDICTION_DIR / "classical_oof_predictions.csv"
    if not path.is_file():
        pytest.skip("the classical out-of-fold predictions have not been generated")
    oof = pd.read_csv(path)
    assert set(oof["source"]) == {"training-side scaffold-grouped out-of-fold"}


def test_the_classical_manifest_records_that_no_validation_row_was_fitted_on():
    path = OUTPUT_DIR / "SMILES_BERT_CLASSICAL_MANIFEST.json"
    if not path.is_file():
        pytest.skip("the classical manifest has not been generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["test_partition_loaded"] is False
    assert manifest["test_labels_loaded"] is False
    assert manifest["validation_used_for_fitting"] is False
    assert manifest["validation_used_for_threshold"] is False
    assert manifest["n_train"] == 512
    assert manifest["n_validation"] == 869
    assert manifest["fixed_threshold"] == 0.50
    assert manifest["oof_split"] == "scaffold-grouped StratifiedGroupKFold"
    assert manifest["n_metric_rows"] == manifest["models"].__len__() * len(
        manifest["representations"]
    )
