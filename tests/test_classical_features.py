import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_features import calculate_structural_features


def test_structural_features_have_expected_shapes_and_stable_ids():
    fingerprints, descriptors, maccs, descriptor_names = calculate_structural_features(
        ["CCO", "c1ccccc1"],
        ["mol_000001", "mol_000002"],
    )
    assert fingerprints.shape == (2, 2048)
    assert maccs.shape == (2, 167)
    assert descriptors.shape == (2, len(descriptor_names))
    assert fingerprints.dtype == np.uint8
    assert maccs.dtype == np.uint8
    assert np.isfinite(descriptors).all()


def test_structural_feature_generation_rejects_invalid_smiles():
    with np.testing.assert_raises_regex(ValueError, "mol_bad"):
        calculate_structural_features(["not-a-smiles"], ["mol_bad"])

