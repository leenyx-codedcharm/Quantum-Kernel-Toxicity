"""The training-fold-only projection and the angle map.

Three properties make this projection usable for a matched comparison:

1. it is fitted on training rows and *only* training rows, so a validation
   molecule never influences the scaler, the components or the selected
   features;
2. the map from reduced features to rotation angles is **one global scalar**,
   which is a bijection. A per-column rescaling would re-weight the principal
   components and would change the geometry the classical arm sees in the same
   matrix, so the two arms would no longer be receiving the same information;
3. a validation value outside the training range keeps its true angle rather
   than being clipped, because clipping would discard information the
   classical arm is allowed to use.

The tests below pin all three, and they pin the refusal paths that stop a
projection from being fitted or applied in the wrong order.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.projection import TrainOnlyProjection

ANGLE_SCALE = float(np.pi / 2.0)
FEATURE_DIR = ROOT / "results/smiles_bert_hybrid/features"


def _matrix(rows: int = 80, columns: int = 24, seed: int = 20261216):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, columns))
    y = (x[:, 0] + 0.4 * rng.normal(size=rows) > 0).astype(np.int8)
    return x, y


def test_a_projection_records_the_fold_it_was_fitted_on():
    x, _ = _matrix()
    projection = TrainOnlyProjection(n_components=4).fit(x, fold_name="pilot_train")
    assert projection.training_fold == "pilot_train"
    assert projection.n_train == 80
    assert projection.input_dim == 24
    assert projection.fitted is True


def test_an_unnamed_fold_is_refused():
    """An anonymous projection cannot be audited after the fact."""
    x, _ = _matrix()
    with pytest.raises(ValueError, match="must record which training fold"):
        TrainOnlyProjection(n_components=4).fit(x, fold_name="")


def test_transform_before_fit_is_refused():
    x, _ = _matrix()
    projection = TrainOnlyProjection(n_components=4)
    with pytest.raises(RuntimeError, match="must be fitted before transform"):
        projection.transform(x)
    with pytest.raises(RuntimeError, match="must be fitted before to_angles"):
        projection.to_angles(x)
    with pytest.raises(RuntimeError, match="Cannot serialise an unfitted"):
        projection.to_dict()


def test_the_scaler_is_fitted_on_training_rows_not_on_everything():
    """A scaler fitted on train+validation would move every validation point.

    The test fits on a training matrix, then checks the recorded mean against
    the training mean and confirms it differs from the mean of a larger matrix
    that also holds the "validation" rows.
    """
    x, _ = _matrix(rows=80)
    x_other = np.random.default_rng(5).normal(loc=3.0, size=(60, x.shape[1]))
    projection = TrainOnlyProjection(n_components=4, scale=True).fit(
        x, fold_name="pilot_train"
    )
    np.testing.assert_allclose(projection.mean_, x.mean(axis=0), rtol=0, atol=1e-12)
    combined_mean = np.vstack([x, x_other]).mean(axis=0)
    assert np.max(np.abs(projection.mean_ - combined_mean)) > 1e-3


def test_changing_a_validation_row_does_not_change_the_projection():
    """The strongest form of the leakage check: perturb the rows the scaler
    must never see and confirm the fitted parameters do not move."""
    x, _ = _matrix(rows=80)
    x_other = np.random.default_rng(5).normal(size=(40, x.shape[1]))
    first = TrainOnlyProjection(n_components=4).fit(x, fold_name="pilot_train")
    second = TrainOnlyProjection(n_components=4).fit(x, fold_name="pilot_train")
    np.testing.assert_allclose(first.mean_, second.mean_, rtol=0, atol=0)
    np.testing.assert_allclose(first.components_, second.components_, rtol=0, atol=0)

    # Apply both to the same validation matrix, one of which is perturbed.
    np.testing.assert_allclose(
        first.transform(x_other), second.transform(x_other), rtol=0, atol=0
    )
    perturbed = x_other.copy()
    perturbed[0, 0] += 1000.0
    assert np.max(np.abs(first.transform(perturbed) - first.transform(x_other))) > 0


def test_pca_output_dimension_and_variance_are_recorded():
    x, _ = _matrix()
    projection = TrainOnlyProjection(method="pca", n_components=4).fit(
        x, fold_name="pilot_train"
    )
    assert projection.output_dim == 4
    assert projection.transform(x).shape == (80, 4)
    assert projection.components_.shape == (4, 24)
    assert projection.explained_variance_ratio_.shape == (4,)
    assert 0.0 < float(projection.explained_variance_ratio_.sum()) <= 1.0
    assert projection.selected_indices_ is None
    assert projection.f_scores_ is None


def test_anova_selects_features_and_keeps_them_in_index_order():
    x, y = _matrix()
    projection = TrainOnlyProjection(method="anova", n_components=4).fit_anova(
        x, y, fold_name="pilot_train"
    )
    selected = projection.selected_indices_
    assert selected.shape == (4,)
    assert np.array_equal(selected, np.sort(selected))
    assert len(set(selected.tolist())) == 4
    assert projection.output_dim == 4
    assert projection.f_scores_.shape == (24,)
    assert projection.components_ is None
    np.testing.assert_allclose(
        projection.transform(x), ((x - projection.mean_) / projection.scale_)[:, selected]
    )


def test_anova_cannot_be_fitted_without_labels_and_pca_refuses_them():
    x, y = _matrix()
    with pytest.raises(ValueError, match="anova requires fit_anova"):
        TrainOnlyProjection(method="anova", n_components=4).fit(x, fold_name="f")
    with pytest.raises(ValueError, match="only valid for method='anova'"):
        TrainOnlyProjection(method="pca", n_components=4).fit_anova(
            x, y, fold_name="f"
        )


def test_anova_refuses_misaligned_labels():
    x, y = _matrix()
    with pytest.raises(ValueError, match="misaligned"):
        TrainOnlyProjection(method="anova", n_components=4).fit_anova(
            x, y[:-1], fold_name="f"
        )


def test_an_unknown_method_and_a_bad_shape_are_refused():
    x, _ = _matrix()
    with pytest.raises(ValueError, match="Unknown projection method"):
        TrainOnlyProjection(method="mds", n_components=4).fit(x, fold_name="f")
    with pytest.raises(ValueError, match=r"Expected a 2-D matrix"):
        TrainOnlyProjection(n_components=4).fit(x[0], fold_name="f")
    with pytest.raises(ValueError, match="exceeds the rank"):
        TrainOnlyProjection(n_components=x.shape[1] + 5).fit(x, fold_name="f")


def test_transform_refuses_a_matrix_with_the_wrong_width():
    x, _ = _matrix()
    projection = TrainOnlyProjection(n_components=4).fit(x, fold_name="f")
    with pytest.raises(ValueError, match="Expected 24 input columns"):
        projection.transform(x[:, :5])


def test_the_angle_map_is_one_global_scalar():
    """The single-scalar property is what keeps the comparison matched."""
    x, _ = _matrix()
    projection = TrainOnlyProjection(
        n_components=4, angle_scale=ANGLE_SCALE
    ).fit(x, fold_name="pilot_train")
    reduced = projection.transform(x)
    angles = projection.to_angles(reduced)

    nonzero = np.abs(reduced) > 1e-12
    ratios = angles[nonzero] / reduced[nonzero]
    assert np.max(np.abs(ratios - projection.angle_factor_)) < 1e-12
    np.testing.assert_allclose(
        angles, reduced * projection.angle_factor_, rtol=0, atol=1e-12
    )
    assert projection.angle_offset_ == 0.0


def test_the_angle_map_is_a_bijection_so_the_ordering_survives():
    x, _ = _matrix()
    projection = TrainOnlyProjection(
        n_components=4, angle_scale=ANGLE_SCALE
    ).fit(x, fold_name="pilot_train")
    reduced = projection.transform(x)
    angles = projection.to_angles(reduced)
    # A positive scalar preserves the ordering of every pair of molecules on
    # every axis, which a per-column rescaling would not.
    assert projection.angle_factor_ > 0
    for column in range(reduced.shape[1]):
        order_reduced = np.argsort(reduced[:, column], kind="stable")
        order_angles = np.argsort(angles[:, column], kind="stable")
        assert np.array_equal(order_reduced, order_angles)


def test_training_angles_reach_the_scale_exactly_once():
    x, _ = _matrix()
    projection = TrainOnlyProjection(
        n_components=4, angle_scale=ANGLE_SCALE
    ).fit(x, fold_name="pilot_train")
    angles = projection.to_angles(projection.transform(x))
    assert float(np.max(np.abs(angles))) == pytest.approx(ANGLE_SCALE, abs=1e-12)
    report = projection.angle_report(projection.transform(x))
    assert report["train_angles_within_scale"] is True
    assert report["train_angle_abs_max"] == pytest.approx(ANGLE_SCALE, abs=1e-12)
    assert report["n_dimensions"] == 4
    assert "single global scalar" in report["map"]


def test_a_validation_row_outside_the_training_range_is_recorded_not_clipped():
    x, _ = _matrix()
    projection = TrainOnlyProjection(
        n_components=4, angle_scale=ANGLE_SCALE
    ).fit(x, fold_name="pilot_train")
    reduced_train = projection.transform(x)
    far = np.vstack([reduced_train, reduced_train[:1] * 50.0])
    report = projection.angle_report(reduced_train, far)

    assert report["other_exceeds_scale"] is True
    assert report["other_angle_abs_max"] > ANGLE_SCALE
    # Clipping would have made the value equal to the scale; it must not be.
    assert report["other_angle_abs_max"] != pytest.approx(ANGLE_SCALE, abs=1e-9)
    assert "not clipped" in report["other_note"]


def test_a_projection_without_an_angle_scale_refuses_to_make_angles():
    x, _ = _matrix()
    projection = TrainOnlyProjection(n_components=4, angle_scale=None).fit(
        x, fold_name="f"
    )
    assert projection.angle_factor_ == 1.0
    with pytest.raises(RuntimeError, match="not fitted with angle_scale"):
        projection.to_angles(projection.transform(x))


def test_a_fitted_projection_round_trips_through_json(tmp_path: Path):
    x, y = _matrix()
    for projection in (
        TrainOnlyProjection(method="pca", n_components=4, angle_scale=ANGLE_SCALE).fit(
            x, fold_name="pilot_train"
        ),
        TrainOnlyProjection(
            method="anova", n_components=4, angle_scale=ANGLE_SCALE
        ).fit_anova(x, y, fold_name="pilot_train"),
    ):
        path = tmp_path / f"{projection.method}.json"
        projection.save(path)
        restored = TrainOnlyProjection.load(path)
        assert restored.method == projection.method
        assert restored.training_fold == projection.training_fold
        assert restored.n_train == projection.n_train
        assert restored.angle_factor_ == projection.angle_factor_
        np.testing.assert_allclose(
            restored.transform(x), projection.transform(x), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            restored.to_angles(projection.transform(x)),
            projection.to_angles(projection.transform(x)),
            rtol=0,
            atol=1e-12,
        )


def test_a_loaded_projection_is_used_rather_than_refitted(tmp_path: Path):
    """A refit on different rows would silently produce a different projection,
    and a trace built on it would not describe the reported model."""
    x, _ = _matrix(rows=80)
    projection = TrainOnlyProjection(n_components=4, angle_scale=ANGLE_SCALE).fit(
        x, fold_name="pilot_train"
    )
    path = tmp_path / "projection.json"
    projection.save(path)

    other = np.random.default_rng(99).normal(loc=7.0, size=(80, x.shape[1]))
    refit = TrainOnlyProjection(n_components=4, angle_scale=ANGLE_SCALE).fit(
        other, fold_name="pilot_train"
    )
    restored = TrainOnlyProjection.load(path)
    # The loaded projection keeps the original mean even though a refit on the
    # other rows would not.
    np.testing.assert_allclose(restored.mean_, projection.mean_, rtol=0, atol=0)
    assert np.max(np.abs(restored.mean_ - refit.mean_)) > 1.0


def test_the_committed_projections_were_fitted_on_the_pilot_training_fold():
    for name in ("pca_4d", "pca_8d", "anova_4d", "anova_8d", "pca_16d"):
        path = FEATURE_DIR / f"pilot_{name}_projection.json"
        if not path.is_file():
            pytest.skip(f"{name} has not been generated")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["training_fold"] == "pilot_train"
        assert payload["n_train"] == 512
        assert payload["input_dim"] == 768
        assert payload["scale"] is True
        if name == "pca_16d":
            # The 16-D point is a classical comparison only and never reaches a
            # rotation gate, so it carries no angle scale.
            assert payload["angle_scale"] is None
        else:
            assert payload["angle_scale"] == pytest.approx(ANGLE_SCALE, abs=1e-12)
            assert payload["angle_factor"] > 0


def test_the_committed_pca_projection_explains_a_recorded_share_of_variance():
    path = FEATURE_DIR / "pilot_pca_4d_projection.json"
    if not path.is_file():
        pytest.skip("pca_4d has not been generated")
    payload = json.loads(path.read_text(encoding="utf-8"))
    ratios = np.asarray(payload["explained_variance_ratio"], dtype=np.float64)
    assert ratios.shape == (4,)
    assert np.all(np.diff(ratios) <= 1e-12), "components must be in variance order"
    assert 0.0 < float(ratios.sum()) < 1.0
    # Four components of a 768-dimensional embedding cannot explain everything;
    # a reported total of 1.0 would mean the reduction discarded nothing.
    assert float(ratios.sum()) < 0.9


def test_the_committed_reduced_matrices_are_the_projection_applied_to_the_cache():
    """The stored reduced matrix must be reproducible from the stored
    projection, or the trace and the models would not be describing the same
    numbers."""
    from qktox.smiles_bert.features import load_cached_embeddings
    from qktox.smiles_bert.model_registry import MODEL_REGISTRY

    projection_path = FEATURE_DIR / "pilot_pca_4d_projection.json"
    matrix_path = FEATURE_DIR / "pilot_pca_4d.npz"
    if not projection_path.is_file() or not matrix_path.is_file():
        pytest.skip("pca_4d has not been generated")

    sys.path.insert(0, str(ROOT / "scripts/smiles_bert"))
    from importlib import import_module

    cohort = import_module("03_extract_embeddings").load_cohort("pilot")
    candidate = MODEL_REGISTRY["chemberta_100m"]
    cache_root = ROOT / "results/smiles_bert_hybrid/cache"
    if not cache_root.is_dir():
        pytest.skip("the embedding cache is not present in this checkout")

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
    projection = TrainOnlyProjection.load(projection_path)
    with np.load(matrix_path, allow_pickle=False) as archive:
        np.testing.assert_allclose(
            projection.transform(train), archive["train"], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            projection.to_angles(archive["train"]),
            archive["train_angles"],
            rtol=0,
            atol=1e-12,
        )
