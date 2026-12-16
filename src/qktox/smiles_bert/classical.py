"""Classical classifiers over the SMILES-BERT embeddings.

Two input regimes are run and they must never be conflated:

``full``
    The unreduced 768-dimensional embedding. This is what a SMILES-BERT
    classical baseline actually looks like, and it is the number to compare
    against the existing ECFP4 + RDKit reference.

``reduced``
    The *exact same* 4-D or 8-D matrix that is handed to the quantum circuit.
    This is the matched comparison: the classical model receives no
    information the circuit does not receive.

A model fitted on ``full`` features and a model fitted on ``reduced`` features
are different experiments and are always reported in different rows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .evaluation import FIXED_THRESHOLD, classification_metrics, select_oof_threshold

CLASSICAL_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "lightgbm",
    "mlp",
)


@dataclass
class ClassicalRun:
    """One fitted classical model and everything needed to score it."""

    model_name: str
    feature_regime: str
    representation: str
    seed: int
    estimator: Any
    fit_seconds: float
    n_train: int
    n_features: int
    parameters: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(x)[:, 1], dtype=np.float64)


def make_estimator(model_name: str, seed: int) -> Any:
    """Build one classifier with fixed, recorded hyperparameters.

    The grid is deliberately small. The purpose here is a matched comparison
    against a four-qubit circuit, not a classical hyperparameter search, and
    the values are taken from what the existing qk-tox benchmark already
    measured on this dataset:

    * ``RandomForest`` with ``min_samples_leaf=2`` and 300 trees - the
      classical grid work in this repository found ``min_samples_leaf`` the
      dominant axis and ``n_estimators`` saturated at 300.
    * ``LogisticRegression`` uses the L2 ``lbfgs`` path, which converges in
      about a second; the ``liblinear`` L1 tolerance finding applies only to
      the L1 path and is not used here.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            class_weight="balanced",
            objective="binary",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    if model_name == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128,),
                        activation="relu",
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        max_iter=400,
                        early_stopping=True,
                        n_iter_no_change=20,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(
        f"Unknown model '{model_name}'. Known: {', '.join(CLASSICAL_MODELS)}"
    )


def fit_classical(
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    feature_regime: str,
    representation: str,
    seed: int,
) -> ClassicalRun:
    """Fit one classifier on training rows only."""
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.int8)
    if x.shape[0] != y.shape[0]:
        raise ValueError("Training features and labels are misaligned")
    estimator = make_estimator(model_name, seed)
    started = time.perf_counter()
    estimator.fit(x, y)
    elapsed = time.perf_counter() - started
    return ClassicalRun(
        model_name=model_name,
        feature_regime=feature_regime,
        representation=representation,
        seed=seed,
        estimator=estimator,
        fit_seconds=float(elapsed),
        n_train=int(x.shape[0]),
        n_features=int(x.shape[1]),
        parameters={
            key: value
            for key, value in estimator.get_params().items()
            if isinstance(value, (str, int, float, bool, type(None)))
        },
    )


def oof_probabilities(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
) -> np.ndarray:
    """Training-side out-of-fold probabilities, one per training molecule.

    Every fold's model is fitted on that fold's training rows only, so the
    returned probabilities are what a model that had never seen the molecule
    would have predicted.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    out = np.full(len(y), np.nan, dtype=np.float64)
    for train_indices, validation_indices in folds:
        estimator = make_estimator(model_name, seed)
        estimator.fit(x[train_indices], y[train_indices])
        out[validation_indices] = np.asarray(
            estimator.predict_proba(x[validation_indices])[:, 1], dtype=np.float64
        )
    if np.isnan(out).any():
        raise RuntimeError("Out-of-fold predictions do not cover every molecule")
    return out


def evaluate_run(
    run: ClassicalRun,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    oof_labels: np.ndarray | None = None,
    oof_probabilities: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one fitted model at the fixed and the OOF-selected thresholds."""
    probabilities = run.predict_proba(np.asarray(x_validation, dtype=np.float64))
    fixed = classification_metrics(
        y_validation, probabilities, threshold=FIXED_THRESHOLD
    )
    row: dict[str, Any] = {
        "model": run.model_name,
        "feature_regime": run.feature_regime,
        "representation": run.representation,
        "seed": run.seed,
        "fit_seconds": run.fit_seconds,
        "train_molecule_count": run.n_train,
        "validation_molecule_count": int(len(y_validation)),
        "n_features": run.n_features,
        "threshold_policy": "fixed_0.50",
        **{f"{key}": value for key, value in fixed.items() if key != "confusion_matrix"},
        "confusion_matrix": str(fixed["confusion_matrix"]),
    }

    if oof_labels is not None and oof_probabilities is not None:
        selection = select_oof_threshold(oof_labels, oof_probabilities)
        tuned = classification_metrics(
            y_validation, probabilities, threshold=selection["threshold"]
        )
        row.update(
            {
                "oof_threshold": selection["threshold"],
                "oof_threshold_metric": selection["threshold_metric"],
                "oof_threshold_score": selection["oof_score"],
                "threshold_selected_on": selection["selected_on"],
                "oof_positive_f1": tuned["positive_f1"],
                "oof_accuracy": tuned["accuracy"],
                "oof_precision": tuned["precision"],
                "oof_recall": tuned["recall"],
                "oof_macro_f1": tuned["macro_f1"],
                "oof_balanced_accuracy": tuned["balanced_accuracy"],
                "oof_mcc": tuned["mcc"],
            }
        )
    return row
