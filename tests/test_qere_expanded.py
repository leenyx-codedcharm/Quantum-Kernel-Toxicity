import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.qere_expanded import (
    build_training_cohorts,
    load_expanded_inputs,
    prepare_expanded_features,
)
from qktox.qere_herg import fit_train_only_projection


def test_nested_cohorts_are_reproducible_and_full_partition_exact():
    positions = list(range(3, 7793))
    positions = positions[:7790]
    cohorts_a = build_training_cohorts(positions, 20261119)
    cohorts_b = build_training_cohorts(positions, 20261119)
    assert len(cohorts_a["256"]) == 256
    assert set(cohorts_a["256"]).issubset(set(cohorts_a["512"]))
    assert set(cohorts_a["512"]).issubset(set(cohorts_a["1024"]))
    assert set(cohorts_a["1024"]).issubset(set(cohorts_a["full"]))
    for name in cohorts_a:
        np.testing.assert_array_equal(cohorts_a[name], cohorts_b[name])


def test_expanded_loader_verifies_full_cached_row_alignment():
    root = Path(__file__).resolve().parents[1]
    data = load_expanded_inputs(root)
    assert len(data["mol_ids"]) == 10824
    assert data["ecfp4"].shape == (10824, 2048)
    assert data["rdkit"].shape == (10824, 14)
    assert data["combined"].shape == (10824, 2062)


def test_projection_fitting_is_training_only():
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(80, 20))
    x_validation = rng.normal(size=(20, 20))
    y_train = np.tile(np.asarray([0, 1], dtype=np.int8), 40)
    train_pca, validation_pca, pca = fit_train_only_projection(
        x_train,
        x_validation,
        y_train,
        4,
        method="pca",
    )
    train_anova, validation_anova, anova = fit_train_only_projection(
        x_train,
        x_validation,
        y_train,
        4,
        method="anova",
    )
    assert train_pca.shape == (80, 4)
    assert validation_pca.shape == (20, 4)
    assert train_anova.shape == (80, 4)
    assert validation_anova.shape == (20, 4)
    assert pca["fit_partition"] == "train"
    assert anova["fit_partition"] == "train"
