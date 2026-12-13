import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_expanded_v2_512_cohort_is_nested_and_validation_matched():
    root = Path(__file__).resolve().parents[1]
    cohort_256 = np.load(
        root / "experiments/qere_herg/expanded_v1/data/cohort_256_scaffold_r0.npz",
        allow_pickle=False,
    )
    cohort_512 = np.load(
        root / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz",
        allow_pickle=False,
    )
    train_256 = cohort_256["train_mol_id"].astype(str)
    train_512 = cohort_512["train_mol_id"].astype(str)
    val_256 = cohort_256["validation_mol_id"].astype(str)
    val_512 = cohort_512["validation_mol_id"].astype(str)
    assert len(train_512) == 512
    assert len(set(train_512.tolist())) == 512
    assert set(train_256).issubset(set(train_512))
    assert len(val_512) == 869
    assert len(set(val_512.tolist())) == 869
    assert not set(train_512) & set(val_512)
    np.testing.assert_array_equal(val_256, val_512)
    np.testing.assert_array_equal(
        cohort_256["validation_y"],
        cohort_512["validation_y"],
    )


def test_expanded_v2_quantum_configurations_are_bounded():
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1] / "scripts/qere_herg"),
    )
    import importlib.util

    path = (
        Path(__file__).resolve().parents[1]
        / "scripts/qere_herg/09_run_expanded_v2_512.py"
    )
    spec = importlib.util.spec_from_file_location("qere_v2_runner", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert len(module.SEEDS) == 3
    assert module.QUANTUM_CONFIGS == (
        ("Q1", "ecfp4_rdkit_2d_14__anova__4d", 2, True),
        ("Q2", "ecfp4_rdkit_2d_14__anova__8d", 2, True),
        ("Q3", "ecfp4_rdkit_2d_14__anova__8d", 3, True),
        ("Q4", "ecfp4_rdkit_2d_14__pca__4d", 2, True),
    )
