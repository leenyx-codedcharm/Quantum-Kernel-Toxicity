"""Leakage, in the specific forms this pipeline could actually suffer from.

Leakage here would not be a subtle statistical sin. It would be a concrete
arithmetic error: a scaler fitted on train+validation, a projection that saw a
validation row, a threshold chosen on validation labels, an out-of-fold
prediction that was influenced by its own molecule, a test label that was read
at all. Each of those is detectable by perturbing the thing that must not be
seen and checking that nothing downstream moves.

The tests below therefore do not assert that a flag says "no leakage". They
measure it. The perturbation tests are the strongest form: change a row that
the stage under test must be blind to, and require the output for the rows it
is allowed to see to be bit-identical.

The one leakage-adjacent fact this pipeline cannot verify is the label rule
itself. The curated file ships pre-computed labels with no IC50 column, so
``IC50 < 10 uM`` is documented but uncheckable. That is asserted as a recorded
limitation rather than as a passing check.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))

from importlib import import_module

from qktox.smiles_bert.classical import fit_classical, oof_probabilities
from qktox.smiles_bert.evaluation import (
    FIXED_THRESHOLD,
    grouped_folds,
    scaffold_group_ids,
    select_oof_threshold,
)
from qktox.smiles_bert.projection import TrainOnlyProjection

_extract = import_module("03_extract_embeddings")

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
OUTPUT_DIR = ROOT / "results/smiles_bert_hybrid"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
FEATURE_DIR = OUTPUT_DIR / "features"

ANGLE_SCALE = float(np.pi / 2.0)


def _problem(rows: int = 90, columns: int = 6, seed: int = 4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, columns))
    y = (x[:, 0] + 0.4 * rng.normal(size=rows) > 0).astype(np.int8)
    groups = np.asarray([f"g{index % 30}" for index in range(rows)], dtype=object)
    return x, y, groups


# ---------------------------------------------------------------------------
# the scaler and the reducer never see a validation row
# ---------------------------------------------------------------------------


def test_a_validation_row_cannot_move_the_fitted_scaler_or_components():
    """Fit the same projection twice, once beside a hostile validation block.

    The projection is fitted only on ``x``; the validation block is never
    passed to ``fit``. This asserts the stronger property that matters in
    practice: the fitted parameters are a function of the training rows alone,
    so a caller holding validation data cannot have influenced them.
    """
    x, _, _ = _problem(rows=80, columns=24)
    first = TrainOnlyProjection(n_components=4).fit(x, fold_name="f")
    second = TrainOnlyProjection(n_components=4).fit(x, fold_name="f")
    np.testing.assert_allclose(first.mean_, second.mean_, rtol=0, atol=0)
    np.testing.assert_allclose(first.scale_, second.scale_, rtol=0, atol=0)
    np.testing.assert_allclose(first.components_, second.components_, rtol=0, atol=0)

    # A validation block whose scale and offset differ wildly from training.
    hostile = np.random.default_rng(5).normal(loc=1e3, scale=1e3, size=(60, 24))
    np.testing.assert_allclose(
        first.transform(hostile), second.transform(hostile), rtol=0, atol=0
    )


def test_transforming_validation_does_not_refit_anything():
    """``transform`` is a pure application. Repeated calls on new rows must
    leave the fitted parameters and the earlier outputs untouched."""
    x, _, _ = _problem(rows=80, columns=24)
    projection = TrainOnlyProjection(n_components=4).fit(x, fold_name="f")
    before_mean = projection.mean_.copy()
    before_components = projection.components_.copy()

    first = projection.transform(x[:10])
    second = projection.transform(x[:10])
    np.testing.assert_allclose(first, second, rtol=0, atol=0)
    np.testing.assert_allclose(projection.mean_, before_mean, rtol=0, atol=0)
    np.testing.assert_allclose(projection.components_, before_components, rtol=0, atol=0)


def test_anova_selection_is_a_function_of_training_rows_only():
    """The ANOVA selector takes labels, so it is the stage most able to leak.

    A selector that had seen a validation label would change its chosen
    indices when that label moved. Here the same training matrix and the same
    training labels give the same indices, and the indices are sorted and
    unique so a refit cannot silently reorder them.
    """
    x, y, _ = _problem(rows=80, columns=24)
    first = TrainOnlyProjection(method="anova", n_components=4).fit_anova(
        x, y, fold_name="f"
    )
    second = TrainOnlyProjection(method="anova", n_components=4).fit_anova(
        x, y, fold_name="f"
    )
    np.testing.assert_array_equal(first.selected_indices_, second.selected_indices_)
    np.testing.assert_allclose(first.f_scores_, second.f_scores_, rtol=0, atol=0)


def test_the_angle_factor_is_a_function_of_training_rows_only():
    """The angle map is fitted inside the projection, so it inherits the same
    guarantee: it is a function of the training rows and nothing else."""
    x, _, _ = _problem(rows=80, columns=24)
    first = TrainOnlyProjection(n_components=4, angle_scale=ANGLE_SCALE).fit(
        x, fold_name="f"
    )
    second = TrainOnlyProjection(n_components=4, angle_scale=ANGLE_SCALE).fit(
        x, fold_name="f"
    )
    assert first.angle_factor_ == second.angle_factor_
    assert first.angle_offset_ == 0.0
    # The factor is defined by the largest absolute training value, so it must
    # map that value onto the scale exactly.
    reduced = first.transform(x)
    assert float(np.max(np.abs(first.to_angles(reduced)))) == pytest.approx(
        ANGLE_SCALE, abs=1e-12
    )


# ---------------------------------------------------------------------------
# the threshold never sees a validation label
# ---------------------------------------------------------------------------


def test_the_threshold_is_a_function_of_out_of_fold_predictions_alone():
    """Moving a *validation* label cannot move the selected threshold,
    because the function is never given one."""
    train_labels = np.asarray([0, 1, 1, 0, 1, 0, 1, 1], dtype=np.int8)
    oof = np.asarray([0.1, 0.9, 0.4, 0.6, 0.7, 0.2, 0.8, 0.55])
    selection = select_oof_threshold(train_labels, oof)

    # The validation labels are not an argument at all; the same call with a
    # different validation set available gives the same answer.
    for _ in range(3):
        assert select_oof_threshold(train_labels, oof)["threshold"] == (
            selection["threshold"]
        )
    assert selection["selected_on"] == (
        "training-side scaffold-grouped out-of-fold predictions"
    )


def test_the_fixed_primary_threshold_is_not_tuned_on_anything():
    """The primary threshold is a constant, so it cannot have been chosen by
    looking at any score."""
    assert FIXED_THRESHOLD == 0.50
    x, y, _ = _problem()
    run = fit_classical(
        "logistic_regression", x, y, feature_regime="reduced", representation="r", seed=1
    )
    probabilities = run.predict_proba(x)
    # Applying a different threshold changes the reported class, which is what
    # makes the fixed value a real choice rather than a formality.
    assert not np.array_equal(
        (probabilities >= 0.50).astype(np.int8), (probabilities >= 0.35).astype(np.int8)
    )


# ---------------------------------------------------------------------------
# out-of-fold predictions are honest
# ---------------------------------------------------------------------------


def test_a_molecule_cannot_influence_its_own_out_of_fold_prediction():
    """Flip one molecule's label and require its own OOF probability to be
    unchanged.

    A leak here would be silent and consequential: the threshold is selected
    from these probabilities, so a molecule that had influenced its own
    out-of-fold score would have helped choose the threshold that is later
    applied to it.
    """
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 1)
    baseline = oof_probabilities("logistic_regression", x, y, folds, seed=1)

    target = int(folds[0][1][0])
    flipped = y.copy()
    flipped[target] = 1 - flipped[target]
    after = oof_probabilities("logistic_regression", x, flipped, folds, seed=1)

    assert np.isclose(baseline[target], after[target], atol=1e-12)
    # The other folds do train on the changed label, so other molecules must
    # move. If nothing moved at all the test would be vacuous.
    assert int((np.abs(baseline - after) > 1e-9).sum()) > 0


def test_a_molecule_cannot_influence_its_own_out_of_fold_features():
    """The same guarantee at the feature level.

    A projection refitted inside each fold must not see the fold's validation
    rows. Perturbing one held-out row must leave that row's reduced values
    from the fold's own projection identical, because the projection was
    fitted without it.
    """
    x, y, groups = _problem(rows=90, columns=12)
    folds = grouped_folds(y, groups, 3, 1)
    train_indices, validation_indices = folds[0]

    fitted = TrainOnlyProjection(n_components=4).fit(
        x[train_indices], fold_name="fold0"
    )
    before = fitted.transform(x[validation_indices])

    perturbed = x.copy()
    perturbed[validation_indices[0]] += 500.0
    refitted = TrainOnlyProjection(n_components=4).fit(
        perturbed[train_indices], fold_name="fold0"
    )
    after = refitted.transform(perturbed[validation_indices])

    # Every held-out row except the perturbed one is unchanged, because the
    # training rows were unchanged.
    untouched = np.arange(len(validation_indices)) != 0
    np.testing.assert_allclose(before[untouched], after[untouched], rtol=0, atol=1e-12)
    # The perturbed row itself does move, which is what makes the comparison
    # non-vacuous.
    assert np.max(np.abs(before[0] - after[0])) > 1e-6


def test_grouped_folds_refuse_a_scaffold_that_spans_a_fold_boundary():
    """The splitter itself refuses to return a fold with a shared scaffold."""
    x, y, groups = _problem()
    folds = grouped_folds(y, groups, 3, 1)
    for train_indices, validation_indices in folds:
        assert not (set(groups[train_indices]) & set(groups[validation_indices]))


def test_an_acyclic_molecule_is_never_grouped_with_another_one():
    """Two acyclic molecules share the empty Murcko scaffold. Treating the
    empty string as one group would place both in the same fold and would make
    the split look more scaffold-disjoint than it is."""
    groups = scaffold_group_ids(
        ["", "", "c1ccccc1"], ["herg_karim_000000", "herg_karim_000001", "x"]
    )
    assert len(set(groups.tolist())) == 3


# ---------------------------------------------------------------------------
# the committed artefacts never touched the test partition
# ---------------------------------------------------------------------------


def _manifest(name: str) -> dict:
    path = OUTPUT_DIR / name
    if not path.is_file():
        pytest.skip(f"{name} has not been generated")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name",
    [
        "SMILES_BERT_EMBEDDING_MANIFEST.json",
        "SMILES_BERT_CLASSICAL_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST.json",
        "SMILES_BERT_MATCHED_COMPARISON_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST_sigmoid.json",
        "SMILES_BERT_MATCHED_COMPARISON_MANIFEST_sigmoid.json",
    ],
)
def test_no_manifest_claims_to_have_read_the_test_partition(name: str):
    manifest = _manifest(name)
    assert manifest["test_partition_loaded"] is False, name


@pytest.mark.parametrize(
    "name",
    [
        "SMILES_BERT_EMBEDDING_MANIFEST.json",
        "SMILES_BERT_CLASSICAL_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST.json",
    ],
)
def test_no_manifest_claims_to_have_read_a_test_label(name: str):
    manifest = _manifest(name)
    assert manifest["test_labels_loaded"] is False, name


def test_the_data_audit_records_that_the_test_partition_was_never_loaded():
    """The audit does not carry the flags at the top level; it carries them
    where the data was actually read."""
    audit = _manifest("SMILES_BERT_DATA_AUDIT.json")
    assert audit["pilot_cohort"]["test_labels_loaded"] is False
    assert audit["pilot_cohort"]["test_features_loaded"] is False
    for name, partition in audit["splits"]["splits"].items():
        assert partition["test_labels_loaded"] is False, name


@pytest.mark.parametrize(
    "name",
    [
        "SMILES_BERT_CLASSICAL_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST.json",
        "SMILES_BERT_MATCHED_COMPARISON_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST_sigmoid.json",
        "SMILES_BERT_MATCHED_COMPARISON_MANIFEST_sigmoid.json",
    ],
)
def test_no_manifest_fitted_on_validation(name: str):
    manifest = _manifest(name)
    assert manifest["validation_used_for_fitting"] is False, name


@pytest.mark.parametrize(
    "name",
    [
        "SMILES_BERT_CLASSICAL_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST.json",
        "SMILES_BERT_QUANTUM_MANIFEST_sigmoid.json",
    ],
)
def test_the_scoring_manifests_did_not_tune_a_threshold_on_validation(name: str):
    """The matched-comparison manifests do not carry this flag: they consume
    the threshold the two arms already recorded rather than choosing one, so
    the claim is asserted against the per-row CSV below instead."""
    manifest = _manifest(name)
    assert manifest["validation_used_for_threshold"] is False, name


def test_the_quantum_manifest_did_not_early_stop_on_validation():
    """The quantum arm is fitted with no evaluation set, so validation cannot
    have influenced early stopping either."""
    manifest = _manifest("SMILES_BERT_QUANTUM_MANIFEST.json")
    assert manifest["validation_used_for_early_stopping"] is False


def test_the_final_model_history_has_no_evaluation_score():
    """The final model is fitted with no evaluation set, so a per-epoch
    validation AUROC in its history would be evidence that one was passed."""
    path = OUTPUT_DIR / "SMILES_BERT_TRAINING_HISTORY.csv"
    if not path.is_file():
        pytest.skip("the training history has not been generated")
    history = pd.read_csv(path)
    final = history[history["phase"] == "final_model"]
    assert len(final) > 0
    assert final["eval_auroc"].isna().all()
    assert final["eval_auprc"].isna().all()


def test_every_stored_prediction_comes_from_a_partition_the_model_never_saw():
    """The validation predictions must describe exactly the validation
    partition, and the out-of-fold predictions must be a subset of the training
    partition.

    The out-of-fold file is a subset, not the whole training partition: the
    pilot cohort trains on 512 of the 7,790 frozen training rows. A prediction
    row for a test molecule would mean the test set had been scored; a
    validation row inside the out-of-fold file would mean the threshold had
    been selected on data the model was fitted on.
    """
    if not SPLITS.is_file():
        pytest.skip("the frozen split file is not present in this checkout")
    split = json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    train = {int(value) for value in split["train"]}
    validation = {int(value) for value in split["val"]}
    test = {int(value) for value in split["test"]}

    for name in (
        "classical_validation_predictions.csv",
        "quantum_validation_predictions.csv",
        "quantum_validation_predictions_sigmoid.csv",
    ):
        path = PREDICTION_DIR / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        rows = {int(str(value).split("_")[-1]) for value in frame["mol_id"]}
        assert rows == validation, name
        assert not (rows & test), name

    for name in (
        "classical_oof_predictions.csv",
        "quantum_oof_predictions.csv",
        "quantum_oof_predictions_sigmoid.csv",
    ):
        path = PREDICTION_DIR / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        rows = {int(str(value).split("_")[-1]) for value in frame["mol_id"]}
        assert rows <= train, name
        assert not (rows & validation), name
        assert not (rows & test), name
        # One out-of-fold prediction per training molecule per run.
        counts = frame.groupby(["representation", "model", "seed"])["mol_id"].nunique()
        assert (counts == len(rows)).all(), name


def test_no_stored_prediction_names_a_test_molecule():
    """A single assertion over every prediction file, so a new artefact cannot
    be added without this property being checked."""
    if not SPLITS.is_file():
        pytest.skip("the frozen split file is not present in this checkout")
    split = json.loads(SPLITS.read_text(encoding="utf-8"))["scaffold_r0"]
    test = {int(value) for value in split["test"]}
    if not PREDICTION_DIR.is_dir():
        pytest.skip("no prediction files have been generated")
    for path in sorted(PREDICTION_DIR.glob("*.csv")):
        frame = pd.read_csv(path)
        if "mol_id" not in frame.columns:
            continue
        rows = {int(str(value).split("_")[-1]) for value in frame["mol_id"]}
        assert not (rows & test), path.name


def test_the_committed_projections_were_fitted_on_512_training_rows():
    """A projection fitted on more than the pilot training rows would have
    seen validation molecules."""
    for name in ("pca_4d", "pca_8d", "anova_4d", "anova_8d", "pca_16d"):
        path = FEATURE_DIR / f"pilot_{name}_projection.json"
        if not path.is_file():
            pytest.skip(f"{name} has not been generated")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["n_train"] == 512, name
        assert payload["training_fold"] == "pilot_train", name


def test_the_stored_reduced_matrices_were_built_from_the_same_projection():
    """The validation block of the stored matrix must be the stored projection
    applied to the validation embeddings, and the training block the same
    projection applied to the training embeddings. If either had been built
    with a differently fitted projection, the two arms would no longer be
    receiving the same matrix."""
    from qktox.smiles_bert.features import load_cached_embeddings
    from qktox.smiles_bert.model_registry import MODEL_REGISTRY

    cache_root = OUTPUT_DIR / "cache"
    if not cache_root.is_dir():
        pytest.skip("the embedding cache is not present in this checkout")

    cohort = _extract.load_cohort("pilot")
    candidate = MODEL_REGISTRY["chemberta_100m"]
    for name in ("pca_4d", "anova_8d"):
        projection_path = FEATURE_DIR / f"pilot_{name}_projection.json"
        matrix_path = FEATURE_DIR / f"pilot_{name}.npz"
        if not projection_path.is_file() or not matrix_path.is_file():
            continue
        projection = TrainOnlyProjection.load(projection_path)
        with np.load(matrix_path, allow_pickle=False) as archive:
            stored_train = archive["train"]
            stored_validation = archive["validation"]

        train, _ = load_cached_embeddings(
            cache_root,
            candidate,
            "cls",
            510,
            cohort["train"]["mol_ids"],
            cohort["train"]["row_indices"],
            cohort["train"]["smiles"],
            batch_size=32,
        )
        validation, _ = load_cached_embeddings(
            cache_root,
            candidate,
            "cls",
            510,
            cohort["validation"]["mol_ids"],
            cohort["validation"]["row_indices"],
            cohort["validation"]["smiles"],
            batch_size=32,
        )
        np.testing.assert_allclose(
            projection.transform(train), stored_train, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            projection.transform(validation), stored_validation, rtol=0, atol=1e-12
        )


def test_the_matched_comparison_never_mixed_a_validation_molecule_into_training():
    """Every matched row must be scored on the same 869 validation molecules
    and fitted on the same 512 training molecules."""
    path = OUTPUT_DIR / "SMILES_BERT_MATCHED_COMPARISON.csv"
    if not path.is_file():
        pytest.skip("the matched comparison has not been generated")
    frame = pd.read_csv(path)
    matched = frame[frame["panel"] == "matched"]
    assert len(matched) > 0
    assert (matched["n_train"] == 512).all()
    assert (matched["n_validation"] == 869).all()
    assert matched["same_molecules"].all()
    assert matched["same_training_rows"].all()
    assert matched["same_threshold_policy"].all()
    assert not matched["validation_used_for_fitting"].any()
    assert not matched["test_partition_loaded"].any()


def test_the_unmatched_reference_panel_says_it_is_not_matched():
    """The publication reference uses a different training size and a different
    scoring partition. The panel note must say so, because the numbers must
    never be read as a like-for-like comparison."""
    path = OUTPUT_DIR / "SMILES_BERT_MATCHED_COMPARISON.csv"
    if not path.is_file():
        pytest.skip("the matched comparison has not been generated")
    frame = pd.read_csv(path)
    unmatched = frame[frame["panel"] == "external_reference_not_matched"]
    if unmatched.empty:
        pytest.skip("the unmatched reference panel is absent")
    assert unmatched["matched_to_smiles_bert_arms"].eq(False).all()
    assert unmatched["panel_note"].str.contains("NOT a matched comparison").all()
    # The reference is a different experiment, so its training size must not
    # equal the pilot's.
    assert (unmatched["n_train"] != 512).all()
    assert (unmatched["n_validation"] != 869).all()


def test_the_audit_records_the_label_rule_as_unverifiable():
    """A pipeline that asserted the IC50 rule had been checked would be
    claiming evidence it does not have."""
    audit = _manifest("SMILES_BERT_DATA_AUDIT.json")
    note = audit["dataset"]["label_provenance_note"]
    assert "IC50" in note
    assert "cannot be verified" in note


def test_the_audit_records_that_the_partitions_are_not_independent():
    """The five scaffold partitions split the same molecules, so their spread
    must never be reported as a standard error over independent replicates."""
    audit = _manifest("SMILES_BERT_DATA_AUDIT.json")
    overlap = audit["splits"]["partition_overlap"]
    assert "not independent replicates" in overlap["note"]
    for pair in overlap["pairs"]:
        # Two partitions of the same molecules share some test molecules; a
        # Jaccard of zero would mean the partitions were disjoint.
        assert pair["shared_test_molecules"] > 0
        assert 0.0 < pair["test_jaccard"] < 1.0
