import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.classical_locking import fit_platt_calibrator, probability_logits


def test_native_probability_logits_are_clipped_and_finite():
    logits = probability_logits(np.array([0.0, 0.25, 1.0]), epsilon=1e-6)
    assert np.isfinite(logits).all()
    assert logits[0] < logits[1] < logits[2]


def test_platt_calibration_fits_validation_scores_only():
    scores = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    calibrator, probabilities = fit_platt_calibrator(
        scores,
        labels,
        c_value=1.0,
        seed=42,
    )
    assert probabilities.shape == labels.shape
    assert np.all((probabilities > 0) & (probabilities < 1))
    assert calibrator.n_features_in_ == 1


def test_platt_calibration_rejects_single_class_validation():
    with np.testing.assert_raises_regex(ValueError, "both validation label classes"):
        fit_platt_calibrator(
            np.array([0.1, 0.2, 0.3]),
            np.array([0, 0, 0]),
            c_value=1.0,
            seed=42,
        )
