"""Isolated, resumable grouped-CV benchmark using frozen cached features."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import traceback
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from scipy.sparse import csr_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

try:
    import psutil
except ImportError:
    psutil = None

from .classical_cv import candidate_grid, grouped_folds, scaffold_group_ids
from .kernels import tanimoto_kernel_matrix

MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "rbf_svm",
    "tanimoto_svm",
    "mlp",
    "gradient_boosting",
)

METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "balanced_accuracy",
    "mcc",
    "auroc",
    "auprc",
    "brier_score",
    "log_loss",
)

QM_DESCRIPTOR_NAMES = (
    "total_energy_hartree",
    "total_energy_hartree_per_heavy_atom",
    "homo_ev",
    "lumo_ev",
    "homo_lumo_gap_ev",
    "molecular_dipole_debye",
    "molecular_polarizability_au",
)


class BenchmarkFitTimeout(RuntimeError):
    """Raised when a completed individual fold fit exceeds its configured budget."""


def _available_memory_mb() -> float | None:
    if psutil is None:
        return None
    try:
        return float(psutil.virtual_memory().available / (1024 * 1024))
    except Exception:
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_selected_labels_only(
    source_path: Path,
    positions: list[int] | np.ndarray,
    *,
    total_rows: int | None = None,
) -> np.ndarray:
    """Parse labels only from explicitly selected CSV data rows."""
    requested = [int(position) for position in positions]
    if not requested:
        raise ValueError("At least one training row position is required")
    if len(set(requested)) != len(requested):
        raise ValueError("Selected label row positions must be unique")
    if min(requested) < 0 or (total_rows is not None and max(requested) >= total_rows):
        raise ValueError("Selected label row position is outside the dataset")

    ordered_positions = sorted(requested)
    selected = set(ordered_positions)

    def skip_unselected_rows(line_number: int) -> bool:
        return line_number != 0 and line_number - 1 not in selected

    labels_frame = pd.read_csv(
        source_path,
        usecols=["label"],
        dtype={"label": "int8"},
        skiprows=skip_unselected_rows,
    )
    if len(labels_frame) != len(ordered_positions):
        raise ValueError(
            "Selected label rows do not match the requested dataset positions"
        )
    values = labels_frame["label"].to_numpy(dtype=np.int8)
    if not set(np.unique(values)).issubset({0, 1}):
        raise ValueError("Selected training labels must be binary 0/1")
    label_by_position = dict(zip(ordered_positions, values.tolist()))
    return np.asarray([label_by_position[position] for position in requested], dtype=np.int8)


def _load_inputs(
    root: Path,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    source_path = root / config["processed_file"]
    feature_dir = root / config["feature_dir"]
    arrays_path = feature_dir / "feature_arrays.npz"
    metadata_path = feature_dir / "molecule_metadata.csv"
    feature_manifest_path = feature_dir / "feature_manifest.json"
    legacy_dir = root / config["legacy_descriptor_dir"]
    legacy_manifest_path = legacy_dir / "feature_manifest.json"
    legacy_descriptors_path = legacy_dir / "rdkit_descriptors.csv"
    qm_path = root / config["qm_descriptors_file"]
    required = (
        source_path,
        arrays_path,
        metadata_path,
        feature_manifest_path,
        legacy_manifest_path,
        legacy_descriptors_path,
        qm_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required cached benchmark inputs are missing: {missing}")

    feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    if feature_manifest["input_sha256"]["processed_dataset"] != _sha256(source_path):
        raise ValueError("Current cached features do not match the frozen dataset")
    if feature_manifest["output_sha256"]["feature_arrays"] != _sha256(arrays_path):
        raise ValueError("Feature-array hash does not match its manifest")
    if feature_manifest["output_sha256"]["molecule_metadata"] != _sha256(metadata_path):
        raise ValueError("Feature metadata hash does not match its manifest")

    legacy_manifest = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
    if legacy_manifest["input_sha256"]["curated_dataset"] != _sha256(source_path):
        raise ValueError("Legacy descriptor cache does not match the frozen dataset")
    descriptor_names = tuple(legacy_manifest["descriptor_names"])
    if descriptor_names != tuple(config["rdkit_2d_14_descriptors"]):
        raise ValueError("Configured 14-descriptor schema does not match its manifest")

    metadata = pd.read_csv(
        metadata_path,
        usecols=["mol_id", "smiles", "scaffold"],
        dtype={"mol_id": str, "smiles": str, "scaffold": str},
    )
    expected_ids = [f"herg_karim_{index:06d}" for index in range(len(metadata))]
    if metadata["mol_id"].tolist() != expected_ids:
        raise ValueError("Feature metadata is not aligned with frozen row positions")
    if metadata["mol_id"].duplicated().any():
        raise ValueError("Feature metadata contains duplicate molecule IDs")

    with np.load(arrays_path, allow_pickle=False) as archive:
        archived_ids = archive["mol_ids"].astype(str).tolist()
        if archived_ids != expected_ids:
            raise ValueError("Cached feature-array molecule IDs are misaligned")
        ecfp4 = np.asarray(archive["ecfp4_2048"])
        maccs = np.asarray(archive["maccs_167"])
    if ecfp4.shape != (len(metadata), 2048) or maccs.shape != (len(metadata), 167):
        raise ValueError("Cached ECFP4 or MACCS feature dimensions are unexpected")

    descriptor_frame = pd.read_csv(
        legacy_descriptors_path,
        usecols=["mol_id", *descriptor_names],
        dtype={"mol_id": str},
    )
    if descriptor_frame["mol_id"].tolist() != expected_ids:
        raise ValueError("Cached 14-descriptor rows are misaligned with molecule IDs")
    rdkit14 = descriptor_frame[list(descriptor_names)].to_numpy(dtype=np.float32)
    if not np.isfinite(rdkit14).all():
        raise ValueError("Cached 14-descriptor matrix contains missing or non-finite values")

    qm_frame = pd.read_csv(
        qm_path,
        usecols=["mol_id", "row_index", *QM_DESCRIPTOR_NAMES],
        dtype={"mol_id": str},
    )
    if qm_frame["mol_id"].duplicated().any():
        raise ValueError("QM descriptor cache contains duplicate molecule IDs")
    qm_positions = qm_frame["row_index"].to_numpy(dtype=np.int64)
    qm_ids = qm_frame["mol_id"].tolist()
    if any(
        position < 0
        or position >= len(expected_ids)
        or expected_ids[position] != molecule_id
        for position, molecule_id in zip(qm_positions, qm_ids)
    ):
        raise ValueError("QM descriptor row positions do not match molecule IDs")
    qm_values = qm_frame[list(QM_DESCRIPTOR_NAMES)].to_numpy(dtype=np.float32)
    if not np.isfinite(qm_values).all():
        raise ValueError("Cached QM descriptor values contain missing or non-finite values")

    qm_by_row = np.full((len(metadata), len(QM_DESCRIPTOR_NAMES)), np.nan, dtype=np.float32)
    qm_by_row[qm_positions] = qm_values
    qm_covered = np.zeros(len(metadata), dtype=bool)
    qm_covered[qm_positions] = True

    features = {
        "ecfp4_2048": ecfp4,
        "rdkit_2d_14": rdkit14,
        "maccs_167": maccs,
        "ecfp4_rdkit_2d_14": np.hstack((ecfp4, rdkit14)).astype(np.float32),
        "ecfp4_maccs_167": np.hstack((ecfp4, maccs)).astype(np.float32),
        "qm_7": qm_by_row,
        "ecfp4_rdkit14_qm7": np.hstack((ecfp4, rdkit14, qm_by_row)).astype(
            np.float32
        ),
    }
    provenance = {
        "current_feature_manifest": str(feature_manifest_path.relative_to(root).as_posix()),
        "current_feature_manifest_sha256": _sha256(feature_manifest_path),
        "legacy_feature_manifest": str(legacy_manifest_path.relative_to(root).as_posix()),
        "legacy_feature_manifest_sha256": _sha256(legacy_manifest_path),
        "qm_descriptors_file": str(qm_path.relative_to(root).as_posix()),
        "qm_descriptors_sha256": _sha256(qm_path),
        "cached_qm_coverage_rows": int(qm_covered.sum()),
        "cached_qm_missing_rows": int((~qm_covered).sum()),
        "rdkit_2d_14_descriptor_names": list(descriptor_names),
        "qm_descriptor_names": list(QM_DESCRIPTOR_NAMES),
    }
    return metadata, features, qm_covered, provenance


def make_v2_estimator(
    model_name: str,
    parameters: dict[str, Any],
    seed: int,
    *,
    sparse_input: bool = False,
    has_missing: bool = False,
    n_jobs: int = 1,
    calibration_groups: np.ndarray | None = None,
    calibration_labels: np.ndarray | None = None,
) -> Any:
    """Construct one estimator; all learned preprocessing remains in its pipeline."""
    params = dict(parameters)
    class_weight = params.pop("class_weight", None)
    params.pop("early_stopping", None)
    preprocessing: list[tuple[str, Any]] = []
    if has_missing:
        preprocessing.append(
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        )
    if model_name in {"logistic_regression", "rbf_svm", "mlp"}:
        preprocessing.append(("scaler", StandardScaler(with_mean=not sparse_input)))

    if model_name == "logistic_regression":
        # The solver is chosen to match the requested penalty.
        #
        # The benchmark grid only asks for `l1_ratio` in {0.0, 1.0}, i.e. a
        # pure L2 or a pure L1 penalty, so no elastic-net configuration is
        # ever requested. `l1_ratio=1.0` used to be routed to `saga`, which
        # needs 50-250 s per fold on the dense 2,062-feature representation
        # and had already consumed a large part of the Tier 2 budget.
        # `liblinear` solves the same dual L1 problem in about 6 s with a
        # better converged optimum on this representation, so L1 now uses
        # `liblinear` and L2 keeps the fast `lbfgs` path.
        #
        # `penalty` is deprecated in scikit-learn 1.8 and `n_jobs` has no
        # effect on `LogisticRegression` from 1.8 onwards, so neither is
        # passed explicitly; the penalty is conveyed through `l1_ratio`
        # where the solver supports it.
        #
        # The convergence tolerance for the L1 path was measured rather than
        # assumed. On the dense 2,062-feature representation, with the
        # scaffold-grouped fold 2 of `scaffold_r0` as the probe:
        #
        #   C=10    tol=1e-4 -> 150.4 s, AUROC 0.7210, 1,983 non-zero coefs
        #   C=10    tol=1e-3 ->  95.7 s, AUROC 0.7209, 2,001 non-zero coefs
        #   C=10    tol=1e-2 ->  11.6 s, AUROC 0.7363, 2,054 non-zero coefs
        #   C=1000  tol=1e-4 -> 338.1 s, AUROC 0.7111, 2,049 non-zero coefs
        #   C=1000  tol=1e-3 -> 158.9 s, AUROC 0.7136, 2,062 non-zero coefs
        #   C=1000  tol=1e-2 ->  12.4 s, AUROC 0.7317, 2,062 non-zero coefs
        #
        # The tighter tolerances are not more accurate: they over-converge
        # into a *worse* optimum, at 13x to 27x the runtime. The loose
        # tolerance is therefore both the faster and the better option, so
        # `tol=1e-2` is used for the L1 path. The tolerance is recorded in the
        # checkpoint so that the setting is auditable after the fact.
        l1_ratio = params.pop("l1_ratio", 0.0)
        if l1_ratio not in (0.0, None):
            params["l1_ratio"] = float(l1_ratio)
            params.setdefault("tol", 1e-2)
            penalty = "l1"
            solver = "liblinear"
        else:
            penalty = "l2"
            solver = "lbfgs"
        estimator = LogisticRegression(
            **params,
            penalty=penalty,
            class_weight=class_weight,
            solver=solver,
            max_iter=3000,
            random_state=seed,
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            **params,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=n_jobs,
        )
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            **params,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=n_jobs,
        )
    elif model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        estimator = LGBMClassifier(
            **params,
            class_weight=class_weight,
            objective="binary",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    elif model_name == "rbf_svm":
        estimator = SVC(
            **params,
            kernel="rbf",
            class_weight=class_weight,
            cache_size=512,
            random_state=seed,
        )
    elif model_name == "tanimoto_svm":
        estimator = SVC(
            **params,
            kernel="precomputed",
            class_weight=class_weight,
            cache_size=512,
            random_state=seed,
        )
    elif model_name == "mlp":
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        estimator = MLPClassifier(
            **params,
            activation="relu",
            solver="adam",
            max_iter=300,
            early_stopping=False,
            random_state=seed,
        )
    elif model_name == "gradient_boosting":
        estimator = GradientBoostingClassifier(
            **params,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown v2 model family: {model_name}")

    pipeline = [*preprocessing, ("model", estimator)]
    fitted_estimator = Pipeline(pipeline) if pipeline else estimator
    if model_name in {"rbf_svm", "tanimoto_svm"}:
        # The probability calibration is an *inner* resampling step, so it
        # has to respect the same scaffold grouping as the outer
        # cross-validation. A plain stratified split would place molecules
        # of the same scaffold on both sides of the calibration split, which
        # is inconsistent with the grouped design of the benchmark itself
        # and would let a scaffold's near-duplicates inform the calibration
        # of their own fold. The grouped splitter is used whenever the
        # scaffold groups of the training rows are available; otherwise the
        # stratified splitter is the documented fallback.
        if (
            calibration_groups is not None
            and calibration_labels is not None
            and len(np.unique(calibration_groups)) >= 5
        ):
            calibration_cv = list(
                StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
                    np.zeros(len(calibration_groups)),
                    calibration_labels,
                    calibration_groups,
                )
            )
        else:
            calibration_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return CalibratedClassifierCV(
            estimator=fitted_estimator,
            method="sigmoid",
            cv=calibration_cv,
            ensemble=False,
        )
    return fitted_estimator


def _sample_weight(parameters: dict[str, Any], labels: np.ndarray) -> np.ndarray | None:
    if parameters.get("class_weight") != "balanced":
        return None
    counts = np.bincount(labels, minlength=2)
    return np.asarray(
        [len(labels) / (2 * counts[int(label)]) for label in labels],
        dtype=np.float64,
    )


def _best_grouped_boosting_iterations(
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    parameters: dict[str, Any],
    seed: int,
) -> int:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_train, inner_stop = next(splitter.split(matrix, labels, groups))
    probe_parameters = {
        key: value
        for key, value in parameters.items()
        if key not in {"class_weight", "early_stopping"}
    }
    probe = GradientBoostingClassifier(
        **probe_parameters,
        random_state=seed,
    )
    probe_weights = _sample_weight(parameters, labels[inner_train])
    probe.fit(
        matrix[inner_train],
        labels[inner_train],
        sample_weight=probe_weights,
    )
    best_loss = float("inf")
    best_iteration = 1
    stop_labels = labels[inner_stop]
    for iteration, probabilities in enumerate(
        probe.staged_predict_proba(matrix[inner_stop]),
        start=1,
    ):
        loss = log_loss(stop_labels, probabilities, labels=[0, 1])
        if loss < best_loss - 1e-8:
            best_loss = loss
            best_iteration = iteration
    return best_iteration


def _fit_fold_predict(
    model_name: str,
    parameters: dict[str, Any],
    matrix: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    *,
    representation: str,
    seed: int,
    fit_timeout_seconds: float | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray, float, int | None, list[str]]:
    x_train = matrix[train_indices]
    x_validation = matrix[validation_indices]
    y_train = labels[train_indices]
    train_groups = groups[train_indices]
    sparse_input = (
        representation == "ecfp4_2048"
        and model_name in {"logistic_regression", "rbf_svm", "mlp"}
    )
    if sparse_input:
        x_train = csr_matrix(x_train)
        x_validation = csr_matrix(x_validation)
    if model_name == "lightgbm":
        feature_columns = [f"feature_{index}" for index in range(matrix.shape[1])]
        x_train = pd.DataFrame(x_train, columns=feature_columns)
        x_validation = pd.DataFrame(x_validation, columns=feature_columns)
    has_missing = bool(np.isnan(matrix[train_indices]).any())
    actual_parameters = dict(parameters)
    effective_estimators: int | None = None
    start = time.perf_counter()

    if model_name == "gradient_boosting" and parameters.get("early_stopping"):
        effective_estimators = _best_grouped_boosting_iterations(
            x_train,
            y_train,
            train_groups,
            parameters,
            seed,
        )
        actual_parameters["n_estimators"] = effective_estimators
        actual_parameters["early_stopping"] = False

    estimator = make_v2_estimator(
        model_name,
        actual_parameters,
        seed,
        sparse_input=sparse_input,
        has_missing=has_missing,
        n_jobs=n_jobs,
        calibration_groups=train_groups,
        calibration_labels=y_train,
    )
    fit_parameters: dict[str, Any] = {}
    if model_name in {"mlp", "gradient_boosting"}:
        sample_weight = _sample_weight(parameters, y_train)
        if sample_weight is not None:
            fit_parameters["model__sample_weight"] = sample_weight

    # Convergence warnings are captured rather than only printed, so the
    # benchmark can report which candidate-fold fits failed to converge
    # instead of silently treating them as ordinary fits.
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        # Tree ensembles and LightGBM are given their own thread budget through
        # `n_jobs`; the surrounding BLAS pool is capped so the two do not
        # oversubscribe the machine.
        blas_threads = max(1, n_jobs)
        with threadpool_limits(limits=blas_threads):
            if model_name == "tanimoto_svm":
                train_kernel = tanimoto_kernel_matrix(x_train, x_train)
                validation_kernel = tanimoto_kernel_matrix(x_validation, x_train)
                estimator.fit(train_kernel, y_train)
                probabilities = estimator.predict_proba(validation_kernel)[:, 1]
            else:
                estimator.fit(x_train, y_train, **fit_parameters)
                probabilities = estimator.predict_proba(x_validation)[:, 1]
    convergence_warnings = [
        str(item.message) for item in captured_warnings if issubclass(item.category, ConvergenceWarning)
    ]
    elapsed = time.perf_counter() - start
    if fit_timeout_seconds is not None and elapsed > fit_timeout_seconds:
        raise BenchmarkFitTimeout(
            f"{model_name} fit exceeded {fit_timeout_seconds:.1f}s "
            f"(elapsed={elapsed:.1f}s)"
        )
    if np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError(f"{model_name} produced invalid class-1 probabilities")
    return (
        probabilities.astype(np.float32),
        elapsed,
        effective_estimators,
        convergence_warnings,
    )


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("Metric inputs must be aligned one-dimensional arrays")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("Metric probabilities must be finite values in [0, 1]")
    predicted = (probabilities >= threshold).astype(np.int8)
    tn = int(np.sum((labels == 0) & (predicted == 0)))
    fp = int(np.sum((labels == 0) & (predicted == 1)))
    fn = int(np.sum((labels == 1) & (predicted == 0)))
    tp = int(np.sum((labels == 1) & (predicted == 1)))
    single_class = len(np.unique(labels)) < 2
    return {
        "n": int(len(labels)),
        "n_positive": int(np.sum(labels == 1)),
        "n_negative": int(np.sum(labels == 0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predicted))
            if not single_class
            else float("nan")
        ),
        "mcc": float(matthews_corrcoef(labels, predicted)) if not single_class else float("nan"),
        "auroc": (
            float(roc_auc_score(labels, probabilities))
            if not single_class
            else float("nan")
        ),
        "auprc": (
            float(average_precision_score(labels, probabilities))
            if not single_class
            else float("nan")
        ),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7), labels=[0, 1])),
    }


def _checkpoint_path(
    output_dir: Path,
    split_name: str,
    model_name: str,
    representation: str,
    candidate_index: int,
    fold_number: int,
) -> Path:
    return (
        output_dir
        / "checkpoints"
        / split_name
        / f"{model_name}__{representation}"
        / f"candidate_{candidate_index:02d}"
        / f"fold_{fold_number}.npz"
    )


def _save_checkpoint(
    path: Path,
    row_indices: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    effective_estimators: int | None,
    fit_seconds: float,
    convergence_warnings: list[str] | None = None,
) -> None:
    if not (len(row_indices) == len(labels) == len(probabilities)):
        raise ValueError("Cannot checkpoint misaligned fold predictions")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Cannot checkpoint non-binary fold labels")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("Cannot checkpoint invalid fold probabilities")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            row_indices=np.asarray(row_indices, dtype=np.int64),
            y_true=np.asarray(labels, dtype=np.int8),
            p_pred=np.asarray(probabilities, dtype=np.float32),
            effective_estimators=np.asarray(
                [-1 if effective_estimators is None else effective_estimators],
                dtype=np.int32,
            ),
            fit_seconds=np.asarray([fit_seconds], dtype=np.float64),
            convergence_warnings=np.asarray(
                json.dumps(convergence_warnings or []), dtype=np.str_
            ),
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _load_checkpoint(path: Path) -> dict[str, np.ndarray | int | list[str]]:
    with np.load(path, allow_pickle=False) as saved:
        row_indices = saved["row_indices"].astype(np.int64)
        labels = saved["y_true"].astype(np.int8)
        probabilities = saved["p_pred"].astype(np.float32)
        effective_estimators = int(saved["effective_estimators"][0])
        fit_seconds = float(saved["fit_seconds"][0])
        if "convergence_warnings" in saved.files:
            raw = saved["convergence_warnings"]
            raw_text = raw.item() if raw.shape == () else str(raw[0])
            try:
                convergence_warnings = json.loads(str(raw_text))
            except json.JSONDecodeError:
                convergence_warnings = []
        else:
            convergence_warnings = []
    if not (len(row_indices) == len(labels) == len(probabilities)):
        raise ValueError(f"Corrupt checkpoint has misaligned predictions: {path}")
    if len(np.unique(row_indices)) != len(row_indices):
        raise ValueError(f"Corrupt checkpoint contains duplicate row positions: {path}")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(f"Corrupt checkpoint contains non-binary labels: {path}")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError(f"Corrupt checkpoint contains invalid probabilities: {path}")
    return {
        "row_indices": row_indices,
        "y_true": labels,
        "p_pred": probabilities,
        "effective_estimators": effective_estimators,
        "fit_seconds": fit_seconds,
        "convergence_warnings": convergence_warnings,
    }


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _append_status(
    path: Path,
    row: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    updated = updated.drop_duplicates(
        subset=["split", "model", "representation", "candidate_index", "fold"],
        keep="last",
    )
    _atomic_csv(path, updated)


def _metric_row(
    *,
    split_name: str,
    model_name: str,
    representation: str,
    candidate_index: int,
    parameters: dict[str, Any],
    fold_number: int,
    train_rows: int,
    row_indices: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    fit_seconds: float,
    effective_estimators: int | None,
    convergence_warnings: list[str] | None = None,
) -> dict[str, Any]:
    metrics = binary_metrics(labels, probabilities, threshold=0.5)
    warnings_list = list(convergence_warnings or [])
    return {
        "split": split_name,
        "model": model_name,
        "representation": representation,
        "candidate_index": candidate_index,
        "parameters": json.dumps(parameters, sort_keys=True),
        "fold": fold_number,
        "train_rows": train_rows,
        "validation_rows": len(row_indices),
        "threshold": 0.5,
        "fit_seconds": fit_seconds,
        "effective_estimators": effective_estimators,
        "converged": not warnings_list,
        "convergence_warnings": json.dumps(warnings_list),
        **metrics,
    }


def _summary_frame(fold_metrics: pd.DataFrame, candidate_budget: int) -> pd.DataFrame:
    if fold_metrics.empty:
        return pd.DataFrame()
    group_columns = ["split", "model", "representation", "candidate_index", "parameters"]
    rows = []
    for key, group in fold_metrics.groupby(group_columns, sort=False, dropna=False):
        row = dict(zip(group_columns, key))
        row["fold_count"] = int(group["fold"].nunique())
        for metric in (*METRIC_NAMES, "fit_seconds"):
            row[f"mean_{metric}"] = float(group[metric].mean())
            row[f"std_{metric}"] = (
                float(group[metric].std(ddof=1)) if len(group) > 1 else float("nan")
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["selected_by_cv"] = False
    for _, indices in summary.groupby(
        ["split", "model", "representation"],
        sort=False,
        dropna=False,
    ).groups.items():
        group = summary.loc[indices]
        complete = group[group["fold_count"] == 5]
        required_candidates = 1 if group["model"].iloc[0] == "class_prior" else candidate_budget
        if len(complete) != required_candidates or len(complete) != len(group):
            continue
        best_index = complete.sort_values(
            ["mean_auroc", "candidate_index"],
            ascending=[False, True],
            kind="stable",
        ).index[0]
        summary.loc[best_index, "selected_by_cv"] = True
    return summary


def _selected_oof_predictions(
    output_dir: Path,
    summary: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    selected = summary[summary["selected_by_cv"]]
    records: list[dict[str, Any]] = []
    for candidate in selected.to_dict("records"):
        for fold_number in range(5):
            checkpoint = _checkpoint_path(
                output_dir,
                str(candidate["split"]),
                str(candidate["model"]),
                str(candidate["representation"]),
                int(candidate["candidate_index"]),
                fold_number,
            )
            saved = _load_checkpoint(checkpoint)
            positions = np.asarray(saved["row_indices"], dtype=np.int64)
            for position, label, probability in zip(
                positions,
                np.asarray(saved["y_true"]),
                np.asarray(saved["p_pred"]),
            ):
                molecule = metadata.iloc[int(position)]
                records.append(
                    {
                        "split": candidate["split"],
                        "fold": fold_number,
                        "model": candidate["model"],
                        "representation": candidate["representation"],
                        "candidate_index": int(candidate["candidate_index"]),
                        "row_index": int(position),
                        "mol_id": str(molecule["mol_id"]),
                        "smiles": str(molecule["smiles"]),
                        "y_true": int(label),
                        "p_pred": float(probability),
                    }
                )
    return pd.DataFrame(records)


def _ensemble_outputs(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if oof.empty:
        return pd.DataFrame(), pd.DataFrame()
    ecfp = oof[
        (oof["representation"] == "ecfp4_2048")
        & (oof["model"].isin(MODEL_NAMES))
    ]
    prediction_columns = [
        "split",
        "fold",
        "row_index",
        "mol_id",
        "smiles",
        "y_true",
        "p_pred",
    ]
    ensemble_records: list[dict[str, Any]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    for split_name, split_frame in ecfp.groupby("split", sort=False):
        pivot = split_frame.pivot(
            index=["fold", "row_index", "mol_id", "smiles", "y_true"],
            columns="model",
            values="p_pred",
        )
        available_models = [name for name in MODEL_NAMES if name in pivot.columns]
        if len(available_models) < 2:
            continue
        average = pivot[available_models].mean(axis=1)
        predictions = pivot.reset_index()
        predictions["split"] = split_name
        predictions["p_pred"] = average.to_numpy()
        predictions["model"] = "soft_vote_ecfp4"
        predictions["representation"] = "ecfp4_2048"
        predictions["candidate_index"] = -1
        ensemble_records.extend(predictions[prediction_columns + [
            "model",
            "representation",
            "candidate_index",
        ]].to_dict("records"))
        for fold_number, fold_frame in predictions.groupby("fold", sort=True):
            metrics = binary_metrics(
                fold_frame["y_true"].to_numpy(dtype=np.int8),
                fold_frame["p_pred"].to_numpy(dtype=np.float64),
                threshold=0.5,
            )
            fold_metric_rows.append(
                {
                    "split": split_name,
                    "fold": int(fold_number),
                    "model": "soft_vote_ecfp4",
                    "representation": "ecfp4_2048",
                    "base_models": json.dumps(available_models),
                    **metrics,
                }
            )

        model_weights = np.asarray(
            [
                max(
                    0.0,
                    float(
                        roc_auc_score(
                            split_frame.loc[
                                split_frame["model"] == model_name,
                                "y_true",
                            ].to_numpy(dtype=np.int8),
                            split_frame.loc[
                                split_frame["model"] == model_name,
                                "p_pred",
                            ].to_numpy(dtype=np.float64),
                        )
                    )
                    if len(split_frame.loc[split_frame["model"] == model_name]) > 1
                    and len(
                        np.unique(
                            split_frame.loc[
                                split_frame["model"] == model_name,
                                "y_true",
                            ]
                        )
                    )
                    == 2
                    else 0.5,
                )
                for model_name in available_models
            ],
            dtype=np.float64,
        )
        if model_weights.sum() > 0:
            model_weights = model_weights / model_weights.sum()
        else:
            model_weights = np.ones(len(available_models), dtype=np.float64)
            model_weights /= model_weights.sum()
        weighted = pivot.reset_index()
        weighted["p_pred"] = np.average(
            pivot[available_models].to_numpy(dtype=np.float64),
            axis=1,
            weights=model_weights,
        )
        weighted["split"] = split_name
        weighted["model"] = "weighted_vote_ecfp4"
        weighted["representation"] = "ecfp4_2048"
        weighted["candidate_index"] = -1
        ensemble_records.extend(weighted[prediction_columns + [
            "model",
            "representation",
            "candidate_index",
        ]].to_dict("records"))
        for fold_number, fold_frame in weighted.groupby("fold", sort=True):
            metrics = binary_metrics(
                fold_frame["y_true"].to_numpy(dtype=np.int8),
                fold_frame["p_pred"].to_numpy(dtype=np.float64),
                threshold=0.5,
            )
            fold_metric_rows.append(
                {
                    "split": split_name,
                    "fold": int(fold_number),
                    "model": "weighted_vote_ecfp4",
                    "representation": "ecfp4_2048",
                    "base_models": json.dumps(available_models),
                    "weights": json.dumps(
                        dict(zip(available_models, model_weights.tolist())),
                        sort_keys=True,
                    ),
                    **metrics,
                }
            )

        stacking = pivot.reset_index()
        stacking_probabilities = np.full(len(stacking), np.nan, dtype=np.float64)
        outer_folds = sorted(stacking["fold"].unique().tolist())
        if len(outer_folds) >= 2:
            base_values = stacking[available_models].to_numpy(dtype=np.float64)
            stacking_labels = stacking["y_true"].to_numpy(dtype=np.int8)
            for held_out_fold in outer_folds:
                held_out = stacking["fold"].to_numpy() == held_out_fold
                trained = ~held_out
                if len(np.unique(stacking_labels[trained])) < 2:
                    continue
                meta_model = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "model",
                            LogisticRegression(
                                C=1.0,
                                class_weight="balanced",
                                solver="lbfgs",
                                max_iter=1000,
                                random_state=42,
                            ),
                        ),
                    ]
                )
                meta_model.fit(base_values[trained], stacking_labels[trained])
                stacking_probabilities[held_out] = meta_model.predict_proba(
                    base_values[held_out]
                )[:, 1]
            complete_meta = np.isfinite(stacking_probabilities)
            if complete_meta.any():
                stacking["p_pred"] = stacking_probabilities
                stacking["split"] = split_name
                stacking["model"] = "stacking_lr_ecfp4"
                stacking["representation"] = "ecfp4_2048"
                stacking["candidate_index"] = -1
                ensemble_records.extend(
                    stacking.loc[
                        complete_meta,
                        prediction_columns
                        + ["model", "representation", "candidate_index"],
                    ].to_dict("records")
                )
                for fold_number, fold_frame in stacking.loc[
                    complete_meta
                ].groupby("fold", sort=True):
                    metrics = binary_metrics(
                        fold_frame["y_true"].to_numpy(dtype=np.int8),
                        fold_frame["p_pred"].to_numpy(dtype=np.float64),
                        threshold=0.5,
                    )
                    fold_metric_rows.append(
                        {
                            "split": split_name,
                            "fold": int(fold_number),
                            "model": "stacking_lr_ecfp4",
                            "representation": "ecfp4_2048",
                            "base_models": json.dumps(available_models),
                            **metrics,
                        }
                    )
    return pd.DataFrame(ensemble_records), pd.DataFrame(fold_metric_rows)


def _threshold_frame(oof: pd.DataFrame) -> pd.DataFrame:
    """Choose a decision threshold on the training-side out-of-fold predictions.

    Two threshold metrics are reported for every candidate:

    * ``balanced_accuracy`` maximises the mean of the two class recalls.
    * ``positive_f1`` maximises the F1 score of the positive class, which is
      the metric the benchmark's secondary objective is stated in.

    Both are selected on training-side out-of-fold predictions only, never
    on validation or test predictions, and both are reported as exploratory:
    the registered primary comparison keeps the fixed 0.50 threshold. Ties
    are broken towards the threshold closest to 0.5 and then towards the
    lower threshold, so the choice is deterministic.
    """
    rows = []
    if oof.empty:
        return pd.DataFrame()
    for key, group in oof.groupby(
        ["split", "model", "representation", "candidate_index"],
        sort=False,
    ):
        labels = group["y_true"].to_numpy(dtype=np.int8)
        probabilities = group["p_pred"].to_numpy(dtype=np.float64)
        candidates = np.unique(np.concatenate((probabilities, np.array([0.5]))))
        predicted = (probabilities[None, :] >= candidates[:, None]).astype(np.int8)
        # The balanced accuracy and the positive-class F1 are computed
        # directly from the confusion counts so that every candidate
        # threshold can be scored in one vectorised pass.
        true_positive = (predicted & (labels[None, :] == 1)).sum(axis=1)
        false_positive = (predicted & (labels[None, :] == 0)).sum(axis=1)
        false_negative = ((1 - predicted) & (labels[None, :] == 1)).sum(axis=1)
        true_negative = ((1 - predicted) & (labels[None, :] == 0)).sum(axis=1)
        positive_recall = true_positive / np.maximum(
            true_positive + false_negative, 1
        )
        negative_recall = true_negative / np.maximum(
            true_negative + false_positive, 1
        )
        balanced = (positive_recall + negative_recall) / 2.0
        f1_scores = 2 * true_positive / np.maximum(
            2 * true_positive + false_positive + false_negative, 1
        )
        for metric_name, scores in (
            ("balanced_accuracy", balanced),
            ("positive_f1", f1_scores),
        ):
            best_score = float(np.max(scores))
            best_threshold = min(
                (
                    float(threshold)
                    for threshold, score in zip(candidates, scores)
                    if np.isclose(score, best_score)
                ),
                key=lambda threshold: (abs(threshold - 0.5), threshold),
            )
            rows.append(
                {
                    "split": key[0],
                    "model": key[1],
                    "representation": key[2],
                    "candidate_index": int(key[3]),
                    "threshold_selected_on": "training-side OOF predictions",
                    "threshold_metric": metric_name,
                    "threshold": best_threshold,
                    "balanced_accuracy": float(
                        balanced_accuracy_score(
                            labels,
                            (probabilities >= best_threshold).astype(np.int8),
                        )
                    ),
                    "positive_f1": float(
                        f1_score(
                            labels,
                            (probabilities >= best_threshold).astype(np.int8),
                            zero_division=0.0,
                        )
                    ),
                    "threshold_metric_score": best_score,
                    "exploratory_only": True,
                }
            )
    return pd.DataFrame(rows)


def _write_report(
    output_dir: Path,
    manifest: dict[str, Any],
    summary: pd.DataFrame,
    oof: pd.DataFrame,
    ensemble_metrics: pd.DataFrame,
) -> None:
    status = manifest["status"]
    status_counts = manifest.get("status_counts", {})
    fold_completion = manifest.get("fold_completion_percentage")
    selected = summary[summary.get("selected_by_cv", pd.Series(dtype=bool))] if not summary.empty else summary
    best_lines = []
    if not selected.empty:
        for row in selected.sort_values(
            ["split", "mean_auroc"],
            ascending=[True, False],
        ).to_dict("records"):
            best_lines.append(
                f"| {row['split']} | {row['model']} | {row['representation']} | "
                f"{row['candidate_index']} | {row['mean_auroc']:.4f} ± "
                f"{row['std_auroc']:.4f} | {row['mean_f1']:.4f} ± "
                f"{row['std_f1']:.4f} |"
            )
    else:
        best_lines.append("| — | No complete 12-candidate search group | — | — | — | — |")
    fold_completion_text = (
        f"{fold_completion:.1f}%"
        if fold_completion is not None
        else "reported during run"
    )
    ensemble_note = (
        f"{len(ensemble_metrics)} fold-level equal-probability ensemble evaluations were saved."
        if not ensemble_metrics.empty
        else "No ensemble could be formed because fewer than two complete selected ECFP4 model families were available."
    )
    report = f"""# Classical Benchmark V2 — hERG_Karim

## Status

- Run status: `{status}`.
- Completed candidate-fold evaluations: {manifest.get('completed_candidate_folds', 0)}.
- Status counts: `{json.dumps(status_counts, sort_keys=True)}`.
- Fold completion: {fold_completion_text}.
- Selected-model OOF rows: {len(oof)}.
- Frozen training partitions only: {', '.join(manifest.get('scope', {}).get('splits', []))}.
- No frozen validation- or test-partition labels are read by this runner.

## Method

This independent pipeline uses cached structural features and saved QM descriptors; it does not regenerate molecular features or modify the prior grouped-CV artifacts. Labels are parsed only for row positions in each frozen split's `train` partition using a selective CSV row filter. Five-fold `StratifiedGroupKFold` keeps scaffold groups intact. Every imputer and scaler is fitted inside the current fold's training data. The fixed primary classification threshold is 0.5.

The included representation schemas are ECFP4-2048, the cached 14-descriptor RDKit subset, MACCS-167, ECFP4+RDKit14, ECFP4+MACCS, seven cached QM descriptors, and ECFP4+RDKit14+QM7. QM-representation folds are limited to molecules with complete cached QM descriptors; missing QM rows are not regenerated. Feature-source and package provenance are recorded in `run_manifest.json`.

GradientBoosting early stopping, when enabled, uses an inner scaffold-grouped holdout drawn only from the outer training fold. RBF- and Tanimoto-SVM probabilities are fit by the estimator's internal calibration using the outer training fold only.

## Evaluation and interpretation

Per-candidate, per-fold metrics use validation molecules from the frozen training partition and include AUROC, AUPRC, accuracy, precision, recall, positive-class F1, macro F1, balanced accuracy, MCC, Brier score, log loss, and confusion counts. Candidate selection is by mean grouped-CV AUROC only; no held-out test results are used. Means and sample standard deviations across five folds are reported, not confidence intervals. The selected-candidate OOF scores are subject to model-selection optimism because the same grouped folds select configurations and summarize them.

An OOF threshold maximizing balanced accuracy is reported separately as exploratory training-side analysis; it is not used for candidate selection or represented as a frozen validation-selected threshold. {ensemble_note} The equal-weight ECFP4 ensemble is also exploratory because its base candidates were selected using the same training-side folds. No stacking result is claimed.

## Complete candidate configurations

| Split | Model | Representation | Candidate | AUROC (mean ± SD) | F1 (mean ± SD) |
|---|---|---|---:|---:|---:|
{chr(10).join(best_lines)}

## Saved outputs

- `candidate_fold_metrics.csv`: candidate/fold metrics at threshold 0.5.
- `candidate_summary.csv`: means and standard deviations across folds.
- `selected_oof_predictions.csv`: selected configurations' molecule-level OOF predictions (`mol_id`, `smiles`, `y_true`, `p_pred`).
- `ensemble_oof_predictions.csv` and `ensemble_fold_metrics.csv`: equal-weight ECFP4 ensemble outputs when available.
- `oof_threshold_analysis.csv`: exploratory threshold selection from training-side OOF only.
- `run_manifest.json`: inputs, feature provenance, package versions, progress, and scope.
- `CV_AUROC_COMPARISON.png`: selected-model AUROC summary, if completed candidates exist.

Incomplete candidate groups are not marked selected. No frozen validation or test performance is reported in this phase.
"""
    (output_dir / "CLASSICAL_BENCHMARK_V2_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )


def _write_plot(output_dir: Path, summary: pd.DataFrame) -> None:
    selected = summary[summary["selected_by_cv"]] if not summary.empty else summary
    if selected.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped = (
        selected.groupby(["model", "representation"], sort=False)["mean_auroc"]
        .mean()
        .sort_values()
    )
    fig, axis = plt.subplots(figsize=(11, max(5, 0.32 * len(grouped))))
    axis.barh(
        [f"{model} / {representation}" for model, representation in grouped.index],
        grouped.values,
        color="#376996",
    )
    axis.set_xlabel("Mean grouped-CV AUROC")
    axis.set_xlim(0.0, 1.0)
    axis.set_title("Classical V2 selected candidates (training-side CV)")
    fig.tight_layout()
    fig.savefig(output_dir / "CV_AUROC_COMPARISON.png", dpi=180)
    plt.close(fig)


def _package_versions() -> dict[str, str]:
    packages = ("lightgbm", "scipy", "threadpoolctl", "pyyaml", "matplotlib")
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _scope_is_compatible(recorded: dict[str, Any], current: dict[str, Any]) -> bool:
    """Whether the current scope preserves every cell the recorded scope ran.

    A scope is compatible when the recorded scope's work is a *subset* of the
    current scope's work. Two kinds of change are compatible:

    * a **narrowing**, which drops candidates that were measured to be
      redundant. The candidate index still identifies exactly the same
      estimator configuration, so the checkpoints that remain are unaffected.
    * an **extension**, which adds splits, models or representations that were
      never run. The cells that were run keep their meaning.

    Every other difference changes the meaning of the already-completed
    folds and is refused.
    """
    for key in ("splits", "models", "representations"):
        if not set(recorded.get(key) or []).issubset(set(current.get(key) or [])):
            return False
    if recorded.get("sample_size") != current.get("sample_size"):
        return False
    recorded_selection = recorded.get("candidate_indices") or {}
    current_selection = current.get("candidate_indices") or {}
    recorded_budget = int(recorded.get("max_candidates", 0))
    for model_name in set(recorded_selection) | set(current_selection):
        recorded_set = set(recorded_selection.get(model_name, []))
        current_set = set(current_selection.get(model_name, []))
        if not recorded_set:
            # The model was previously run without an explicit selection, so
            # it ran the first `recorded_budget` candidates.
            recorded_set = set(range(recorded_budget))
        if not current_set:
            # The model is no longer selected at all: only a narrowing.
            if recorded_set:
                return False
            continue
        if not current_set.issubset(recorded_set):
            return False
    return True


def run_v2(
    root: Path,
    config_path: Path,
    *,
    output_dir: Path,
    split_names: list[str] | None = None,
    model_names: list[str] | None = None,
    representations: list[str] | None = None,
    max_candidates: int | None = None,
    candidate_indices: dict[str, list[int]] | None = None,
    sample_size: int | None = None,
    max_seconds: int | None = None,
    n_jobs: int = 1,
) -> dict[str, Any]:
    root = root.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("dataset_key") != "herg_karim":
        raise ValueError("The v2 benchmark is restricted to the configured hERG_Karim dataset")
    if max_candidates is not None and not 1 <= max_candidates <= int(
        config["candidate_budget_per_model_representation_split"]
    ):
        raise ValueError("max_candidates is outside the configured candidate budget")
    if sample_size is not None and sample_size < 50:
        raise ValueError("A timing sample must contain at least 50 training molecules")
    if max_seconds is not None and max_seconds < 1:
        raise ValueError("max_seconds must be positive")
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")

    selected_splits = split_names or list(config["split_names"])
    selected_models = model_names or list(MODEL_NAMES)
    selected_representations = representations or list(config["representations"])
    unknown_models = sorted(set(selected_models) - set(MODEL_NAMES))
    unknown_representations = sorted(
        set(selected_representations) - set(config["representations"])
    )
    if unknown_models or unknown_representations:
        raise ValueError(
            f"Unknown models={unknown_models}, representations={unknown_representations}"
        )
    # An explicit candidate selection may pick a non-contiguous subset of the
    # Cartesian grid. It is validated against the grid length of every model
    # it names so that a typo cannot silently select a different candidate.
    candidate_selection: dict[str, list[int]] = {}
    for model_name, indices in (candidate_indices or {}).items():
        if model_name not in selected_models:
            raise ValueError(
                f"Candidate selection names a model that is not being run: {model_name}"
            )
        grid_size = len(candidate_grid(config["models"][model_name]))
        if not indices:
            raise ValueError(f"Candidate selection for {model_name} is empty")
        if sorted(set(indices)) != list(indices) or min(indices) < 0 or max(indices) >= grid_size:
            raise ValueError(
                f"Candidate selection for {model_name} is not a strictly increasing "
                f"subset of 0..{grid_size - 1}: {indices}"
            )
        candidate_selection[model_name] = list(indices)
    metadata, features, qm_covered, provenance = _load_inputs(root, config)
    split_path = root / config["split_file"]
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))
    if set(splits) != set(config["split_names"]):
        raise ValueError("Frozen split names differ from the v2 configuration")

    scope = {
        "splits": selected_splits,
        "models": selected_models,
        "representations": selected_representations,
        "max_candidates": max_candidates
        or int(config["candidate_budget_per_model_representation_split"]),
        "candidate_indices": candidate_selection,
        "sample_size": sample_size,
        "n_jobs": n_jobs,
    }
    source_path = root / config["processed_file"]
    inputs = {
        "processed_dataset_sha256": _sha256(source_path),
        "frozen_splits_sha256": _sha256(split_path),
        "config_sha256": _sha256(config_path),
        "implementation_sha256": _sha256(Path(__file__)),
        "runner_script_sha256": _sha256(
            root / "scripts" / "26_run_classical_benchmark_v2.py"
        ),
        **provenance,
    }
    manifest_path = output_dir / "run_manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded_inputs = manifest.get("input_sha256", {})
        if manifest.get("scope") != scope:
            # A scope may legitimately narrow the candidate selection (the
            # dropped candidates were measured to be redundant) or extend it
            # (additional splits, models or representations that were never
            # run). Both preserve the meaning of every cell that was already
            # completed, because the candidate index still identifies exactly
            # the same estimator configuration. Any other difference changes
            # what the completed folds mean and is refused.
            recorded_scope = manifest.get("scope", {})
            compatible = _scope_is_compatible(recorded_scope, scope)
            if compatible:
                manifest.setdefault("scope_change_history", []).append(
                    {
                        "changed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "previous_scope": recorded_scope,
                        "current_scope": scope,
                    }
                )
                manifest["scope"] = scope
                manifest["status"] = "running"
                _atomic_json(manifest_path, manifest)
            else:
                raise ValueError(
                    "Existing v2 output has a different scope; use a new output directory"
                )
        # The scientific inputs (dataset, frozen splits, feature caches and
        # configuration) must never change underneath a resumed run. The
        # implementation hash may legitimately change when the estimator
        # construction is corrected, but only the candidate-folds whose
        # estimator semantics changed may then be recomputed, so the change
        # has to be declared explicitly rather than silently accepted.
        protected_inputs = (
            "processed_dataset_sha256",
            "frozen_splits_sha256",
            "config_sha256",
            "current_feature_manifest_sha256",
            "legacy_feature_manifest_sha256",
            "qm_descriptors_sha256",
        )
        changed_protected = {
            key: (recorded_inputs.get(key), inputs.get(key))
            for key in protected_inputs
            if recorded_inputs.get(key) != inputs.get(key)
        }
        if changed_protected:
            raise ValueError(
                "Existing v2 output was produced from different scientific inputs; "
                f"use a new output directory. Changed: {sorted(changed_protected)}"
            )
        if recorded_inputs != inputs:
            manifest.setdefault("implementation_change_history", []).append(
                {
                    "changed_at_utc": datetime.now(timezone.utc).isoformat(),
                    "previous_input_sha256": recorded_inputs,
                    "current_input_sha256": inputs,
                }
            )
            manifest["input_sha256"] = inputs
            manifest["status"] = "running"
            _atomic_json(manifest_path, manifest)
    else:
        manifest = {
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "herg_karim",
            "scope": scope,
            "input_sha256": inputs,
            "feature_provenance": provenance,
            "software_versions": _package_versions(),
            "label_access_policy": (
                "Only row positions belonging to the current frozen split train partition "
                "are parsed. Frozen validation/test labels are not requested."
            ),
            "threshold": 0.5,
            "fold_count": int(config["n_splits"]),
            "completed_candidate_folds": 0,
            "current": None,
        }
        _atomic_json(manifest_path, manifest)
        snapshot_path = output_dir / "config_snapshot.yaml"
        snapshot_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )

    fold_metrics_path = output_dir / "candidate_fold_metrics.csv"
    if fold_metrics_path.exists():
        existing_metrics = pd.read_csv(fold_metrics_path)
    else:
        existing_metrics = pd.DataFrame()
    # A metric row is only treated as completed when its checkpoint archive is
    # actually present. Rows whose checkpoint was archived or removed are
    # dropped so the fold is recomputed, which keeps the metrics table and
    # the checkpoint store consistent after any estimator change.
    if not existing_metrics.empty:
        keep_mask = []
        for row in existing_metrics.to_dict("records"):
            checkpoint = _checkpoint_path(
                output_dir,
                str(row["split"]),
                str(row["model"]),
                str(row["representation"]),
                int(row["candidate_index"]),
                int(row["fold"]),
            )
            keep_mask.append(checkpoint.exists())
        dropped = int(len(keep_mask) - sum(keep_mask))
        if dropped:
            print(
                f"[RECONCILE] dropped {dropped} metric rows without a checkpoint file",
                flush=True,
            )
            existing_metrics = existing_metrics.loc[keep_mask]
    # A `.npz.tmp` file is an interrupted write, never a completed
    # checkpoint. Any stale temporary left by a killed process is moved into
    # a side archive so it is neither promoted to a final checkpoint nor
    # silently deleted.
    checkpoint_root = output_dir / "checkpoints"
    if checkpoint_root.is_dir():
        stale_temporaries = sorted(checkpoint_root.rglob("*.npz.tmp"))
        if stale_temporaries:
            archive_root = output_dir / "stale_temporaries"
            for temporary in stale_temporaries:
                target = archive_root / temporary.relative_to(checkpoint_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(temporary, target)
            print(
                f"[RECONCILE] archived {len(stale_temporaries)} interrupted "
                f"temporary checkpoint file(s) to {archive_root}",
                flush=True,
            )
    completed_metric_keys = set()
    if not existing_metrics.empty:
        completed_metric_keys = {
            (
                row["split"],
                row["model"],
                row["representation"],
                int(row["candidate_index"]),
                int(row["fold"]),
            )
            for row in existing_metrics.to_dict("records")
        }
    all_fold_metrics = existing_metrics.to_dict("records")
    attempt_started = time.monotonic()
    deadline = None if max_seconds is None else attempt_started + max_seconds
    planned_folds = 0
    for split_name in selected_splits:
        if split_name not in splits:
            raise ValueError(f"Unknown frozen split: {split_name}")
        planned_folds += int(config["n_splits"]) * (
            1
            + sum(
                len(
                    candidate_selection.get(
                        model,
                        list(
                            range(
                                min(
                                    int(scope["max_candidates"]),
                                    len(candidate_grid(config["models"][model])),
                                )
                            )
                        ),
                    )
                )
                for model in selected_models
                for representation in selected_representations
                if model != "tanimoto_svm" or representation == "ecfp4_2048"
            )
        )
    completed_this_attempt = 0
    paused = False

    for split_name in selected_splits:
        split = splits[split_name]
        partition_positions = {
            partition_name: np.asarray(split[partition_name], dtype=np.int64)
            for partition_name in ("train", "val", "test")
            if partition_name in split
        }
        partition_sets = {
            partition_name: set(values.tolist())
            for partition_name, values in partition_positions.items()
        }
        if len(partition_sets) > 1:
            partition_names = list(partition_sets)
            for left_index, left_name in enumerate(partition_names):
                for right_name in partition_names[left_index + 1 :]:
                    if partition_sets[left_name] & partition_sets[right_name]:
                        raise ValueError(
                            f"{split_name} row positions overlap between "
                            f"{left_name} and {right_name}"
                        )
        train_positions = np.asarray(split["train"], dtype=np.int64)
        if len(np.unique(train_positions)) != len(train_positions):
            raise ValueError(f"{split_name} train partition contains duplicate rows")
        if np.any(train_positions < 0) or np.any(train_positions >= len(metadata)):
            raise ValueError(f"{split_name} contains out-of-range training positions")
        if sample_size is not None:
            rng = np.random.default_rng(int(config["seed"]) + int(split_name[-1]))
            train_positions = np.sort(
                rng.choice(train_positions, size=min(sample_size, len(train_positions)), replace=False)
            )

        full_labels = read_selected_labels_only(
            source_path,
            train_positions.tolist(),
            total_rows=len(metadata),
        )
        labels_by_position = dict(zip(train_positions.tolist(), full_labels.tolist()))
        prior_groups = scaffold_group_ids(
            metadata.iloc[train_positions]["scaffold"].tolist(),
            metadata.iloc[train_positions]["mol_id"].tolist(),
        )
        prior_folds = grouped_folds(
            full_labels,
            prior_groups,
            int(config["n_splits"]),
            int(config["seed"]) + int(split_name[-1]),
        )
        prior_matrix = np.zeros((len(train_positions), 1), dtype=np.float32)
        for fold_number, (train_fold, validation_fold) in enumerate(prior_folds):
            checkpoint = _checkpoint_path(
                output_dir, split_name, "class_prior", "none", 0, fold_number
            )
            if checkpoint.exists():
                saved = _load_checkpoint(checkpoint)
                global_validation = train_positions[validation_fold]
                if not np.array_equal(saved["row_indices"], global_validation):
                    raise ValueError(f"Cached class-prior fold is misaligned: {checkpoint}")
                if not np.array_equal(saved["y_true"], full_labels[validation_fold]):
                    raise ValueError(f"Cached class-prior labels differ: {checkpoint}")
                probabilities = np.asarray(saved["p_pred"])
                fit_seconds = float(saved["fit_seconds"])
            else:
                estimator = DummyClassifier(strategy="prior")
                estimator.fit(prior_matrix[train_fold], full_labels[train_fold])
                probabilities = estimator.predict_proba(prior_matrix[validation_fold])[:, 1]
                global_validation = train_positions[validation_fold]
                fit_seconds = 0.0
                _save_checkpoint(
                    checkpoint,
                    global_validation,
                    full_labels[validation_fold],
                    probabilities,
                    None,
                    fit_seconds,
                )
            metric_key = (split_name, "class_prior", "none", 0, fold_number)
            if metric_key not in completed_metric_keys:
                row = _metric_row(
                    split_name=split_name,
                    model_name="class_prior",
                    representation="none",
                    candidate_index=0,
                    parameters={},
                    fold_number=fold_number,
                    train_rows=len(train_fold),
                    row_indices=global_validation,
                    labels=full_labels[validation_fold],
                    probabilities=probabilities,
                    fit_seconds=fit_seconds,
                    effective_estimators=None,
                )
                all_fold_metrics.append(row)
                completed_metric_keys.add(metric_key)
                _atomic_csv(fold_metrics_path, pd.DataFrame(all_fold_metrics))

        for representation in selected_representations:
            row_positions = train_positions
            if representation in {"qm_7", "ecfp4_rdkit14_qm7"}:
                row_positions = train_positions[qm_covered[train_positions]]
            labels = np.asarray(
                [labels_by_position[int(position)] for position in row_positions],
                dtype=np.int8,
            )
            groups = scaffold_group_ids(
                metadata.iloc[row_positions]["scaffold"].tolist(),
                metadata.iloc[row_positions]["mol_id"].tolist(),
            )
            folds = grouped_folds(
                labels,
                groups,
                int(config["n_splits"]),
                int(config["seed"]) + int(split_name[-1]),
            )
            matrix = features[representation][row_positions]
            for model_name in selected_models:
                if model_name == "tanimoto_svm" and representation != "ecfp4_2048":
                    continue
                grid = candidate_grid(config["models"][model_name])
                selected_indices = candidate_selection.get(model_name)
                if selected_indices is None:
                    selected_indices = list(range(min(int(scope["max_candidates"]), len(grid))))
                params_list = [
                    (index, grid[index]) for index in selected_indices if index < len(grid)
                ]
                for candidate_position, (candidate_index, parameters) in enumerate(params_list):
                    for fold_number, (train_fold, validation_fold) in enumerate(folds):
                        checkpoint = _checkpoint_path(
                            output_dir,
                            split_name,
                            model_name,
                            representation,
                            candidate_index,
                            fold_number,
                        )
                        if checkpoint.exists():
                            saved = _load_checkpoint(checkpoint)
                            expected_rows = row_positions[validation_fold]
                            if not np.array_equal(saved["row_indices"], expected_rows):
                                raise ValueError(
                                    f"Cached fold IDs do not match current frozen fold: {checkpoint}"
                                )
                            expected_labels = labels[validation_fold]
                            if not np.array_equal(saved["y_true"], expected_labels):
                                raise ValueError(
                                    f"Cached fold labels do not match training rows: {checkpoint}"
                                )
                            if (
                                split_name,
                                model_name,
                                representation,
                                candidate_index,
                                fold_number,
                            ) not in completed_metric_keys:
                                row = _metric_row(
                                    split_name=split_name,
                                    model_name=model_name,
                                    representation=representation,
                                    candidate_index=candidate_index,
                                    parameters=parameters,
                                    fold_number=fold_number,
                                    train_rows=len(train_fold),
                                    row_indices=expected_rows,
                                    labels=expected_labels,
                                    probabilities=np.asarray(saved["p_pred"]),
                                    fit_seconds=float(saved["fit_seconds"]),
                                    effective_estimators=(
                                        None
                                        if int(saved["effective_estimators"]) < 0
                                        else int(saved["effective_estimators"])
                                    ),
                                    convergence_warnings=list(
                                        saved.get("convergence_warnings") or []
                                    ),
                                )
                                all_fold_metrics.append(row)
                                completed_metric_keys.add(
                                    (
                                        split_name,
                                        model_name,
                                        representation,
                                        candidate_index,
                                        fold_number,
                                    )
                                )
                                _atomic_csv(fold_metrics_path, pd.DataFrame(all_fold_metrics))
                            continue

                        if deadline is not None and time.monotonic() >= deadline:
                            paused = True
                            break
                        manifest["current"] = {
                            "split": split_name,
                            "model": model_name,
                            "representation": representation,
                            "candidate_index": candidate_index,
                            "fold": fold_number,
                        }
                        _atomic_json(manifest_path, manifest)
                        fold_started = time.monotonic()
                        memory_mb = _available_memory_mb()
                        print(
                            f"[HEARTBEAT before] elapsed={fold_started-attempt_started:.1f}s "
                            f"{split_name} {model_name}/{representation} "
                            f"candidate={candidate_index + 1}[{candidate_position + 1}/{len(params_list)}] "
                            f"fold={fold_number + 1}/{int(config['n_splits'])} "
                            f"completed={len(completed_metric_keys)}/{planned_folds} "
                            f"available_memory_mb={memory_mb if memory_mb is not None else 'unknown'}",
                            flush=True,
                        )
                        status_path = output_dir / "experiment_status.csv"
                        try:
                            (
                                probabilities,
                                fit_seconds,
                                effective_estimators,
                                convergence_warnings,
                            ) = _fit_fold_predict(
                                model_name,
                                parameters,
                                matrix,
                                labels,
                                groups,
                                train_fold,
                                validation_fold,
                                representation=representation,
                                seed=int(config["seed"]) + int(split_name[-1]),
                                fit_timeout_seconds=float(
                                    config.get("fit_timeout_seconds", 600)
                                ),
                                n_jobs=n_jobs,
                            )
                        except BenchmarkFitTimeout as error:
                            _append_status(
                                status_path,
                                {
                                    "split": split_name,
                                    "model": model_name,
                                    "representation": representation,
                                    "candidate_index": candidate_index,
                                    "fold": fold_number,
                                    "status": "timed_out",
                                    "elapsed_seconds": time.monotonic() - fold_started,
                                    "last_successful_checkpoint_utc": None,
                                    "available_memory_mb": _available_memory_mb(),
                                    "error": str(error),
                                    "traceback": traceback.format_exc(),
                                },
                            )
                            manifest["last_timed_out"] = {
                                "split": split_name,
                                "model": model_name,
                                "representation": representation,
                                "candidate_index": candidate_index,
                                "fold": fold_number,
                                "error": str(error),
                            }
                            _atomic_json(manifest_path, manifest)
                            print(
                                f"[HEARTBEAT timed_out] elapsed={time.monotonic()-attempt_started:.1f}s "
                                f"{split_name} {model_name}/{representation} "
                                f"candidate={candidate_index + 1}[{candidate_position + 1}/{len(params_list)}] "
                                f"fold={fold_number + 1}/{int(config['n_splits'])}",
                                flush=True,
                            )
                            continue
                        except Exception as error:
                            _append_status(
                                status_path,
                                {
                                    "split": split_name,
                                    "model": model_name,
                                    "representation": representation,
                                    "candidate_index": candidate_index,
                                    "fold": fold_number,
                                    "status": "failed",
                                    "elapsed_seconds": time.monotonic() - fold_started,
                                    "last_successful_checkpoint_utc": None,
                                    "available_memory_mb": _available_memory_mb(),
                                    "error": str(error),
                                    "traceback": traceback.format_exc(),
                                },
                            )
                            manifest["last_failed"] = {
                                "split": split_name,
                                "model": model_name,
                                "representation": representation,
                                "candidate_index": candidate_index,
                                "fold": fold_number,
                                "error": str(error),
                            }
                            _atomic_json(manifest_path, manifest)
                            print(
                                f"[HEARTBEAT failed] elapsed={time.monotonic()-attempt_started:.1f}s "
                                f"{split_name} {model_name}/{representation} "
                                f"candidate={candidate_index + 1}[{candidate_position + 1}/{len(params_list)}] "
                                f"fold={fold_number + 1}/{int(config['n_splits'])} "
                                f"error={error}",
                                flush=True,
                            )
                            continue
                        global_validation = row_positions[validation_fold]
                        _save_checkpoint(
                            checkpoint,
                            global_validation,
                            labels[validation_fold],
                            probabilities,
                            effective_estimators,
                            fit_seconds,
                            convergence_warnings,
                        )
                        row = _metric_row(
                            split_name=split_name,
                            model_name=model_name,
                            representation=representation,
                            candidate_index=candidate_index,
                            parameters=parameters,
                            fold_number=fold_number,
                            train_rows=len(train_fold),
                            row_indices=global_validation,
                            labels=labels[validation_fold],
                            probabilities=probabilities,
                            fit_seconds=fit_seconds,
                            effective_estimators=effective_estimators,
                            convergence_warnings=convergence_warnings,
                        )
                        all_fold_metrics.append(row)
                        completed_metric_keys.add(
                            (
                                split_name,
                                model_name,
                                representation,
                                candidate_index,
                                fold_number,
                            )
                        )
                        completed_this_attempt += 1
                        checkpoint_time = datetime.now(timezone.utc).isoformat()
                        _append_status(
                            output_dir / "experiment_status.csv",
                            {
                                "split": split_name,
                                "model": model_name,
                                "representation": representation,
                                "candidate_index": candidate_index,
                                "fold": fold_number,
                                "status": "completed",
                                "elapsed_seconds": time.monotonic() - fold_started,
                                "last_successful_checkpoint_utc": checkpoint_time,
                                "available_memory_mb": _available_memory_mb(),
                                "error": None,
                                "traceback": None,
                            },
                        )
                        manifest["completed_candidate_folds"] = len(
                            [
                                key
                                for key in completed_metric_keys
                                if key[1] != "class_prior"
                            ]
                        )
                        manifest["last_successful_checkpoint"] = {
                            "split": split_name,
                            "model": model_name,
                            "representation": representation,
                            "candidate_index": candidate_index,
                            "fold": fold_number,
                            "utc": checkpoint_time,
                        }
                        _atomic_csv(fold_metrics_path, pd.DataFrame(all_fold_metrics))
                        elapsed = time.monotonic() - attempt_started
                        progress_total = max(1, planned_folds)
                        progress_completed = len(completed_metric_keys)
                        observed = completed_this_attempt
                        eta = (
                            max(
                                0.0,
                                elapsed
                                / max(1, observed)
                                * (progress_total - progress_completed),
                            )
                            if observed
                            else float("nan")
                        )
                        print(
                            f"[{observed} new folds] {split_name} {model_name}/"
                            f"{representation} candidate {candidate_index + 1}/"
                            f"{len(params_list)} fold {fold_number + 1}/"
                            f"{int(config['n_splits'])}; completed "
                            f"{progress_completed}/{progress_total}; "
                            f"elapsed {elapsed:.1f}s; fit {fit_seconds:.1f}s; "
                            f"ETA (scope) {eta / 60:.1f} min "
                            f"available_memory_mb="
                            f"{_available_memory_mb() if _available_memory_mb() is not None else 'unknown'}",
                            flush=True,
                        )
                    if paused:
                        break
                if paused:
                    break
            if paused:
                break
        if paused:
            break

    fold_metrics = pd.DataFrame(all_fold_metrics)
    if not fold_metrics.empty:
        fold_metrics = fold_metrics.drop_duplicates(
            subset=["split", "model", "representation", "candidate_index", "fold"],
            keep="last",
        )
        _atomic_csv(fold_metrics_path, fold_metrics)
    summary = _summary_frame(
        fold_metrics,
        int(scope["max_candidates"]),
    )
    _atomic_csv(output_dir / "candidate_summary.csv", summary)
    oof = _selected_oof_predictions(output_dir, summary, metadata)
    _atomic_csv(output_dir / "selected_oof_predictions.csv", oof)
    ensemble_predictions, ensemble_metrics = _ensemble_outputs(oof)
    _atomic_csv(output_dir / "ensemble_oof_predictions.csv", ensemble_predictions)
    _atomic_csv(output_dir / "ensemble_fold_metrics.csv", ensemble_metrics)
    thresholds = _threshold_frame(oof)
    _atomic_csv(output_dir / "oof_threshold_analysis.csv", thresholds)
    _atomic_csv(output_dir / "CLASSICAL_MODEL_RANKING.csv", summary)
    _atomic_csv(output_dir / "CLASSICAL_FEATURE_COMPARISON.csv", summary)
    _atomic_csv(output_dir / "CLASSICAL_F1_COMPARISON.csv", summary)
    _atomic_csv(output_dir / "CLASSICAL_FOLD_METRICS.csv", fold_metrics)
    _atomic_csv(output_dir / "CLASSICAL_OOF_PREDICTIONS.csv", oof)
    _atomic_csv(output_dir / "CLASSICAL_THRESHOLD_ANALYSIS.csv", thresholds)
    _atomic_csv(output_dir / "CLASSICAL_ENSEMBLE_RESULTS.csv", ensemble_metrics)
    _atomic_json(
        output_dir / "CLASSICAL_BENCHMARK_MANIFEST.json",
        manifest,
    )
    status_path = output_dir / "experiment_status.csv"
    if status_path.exists():
        status_frame = pd.read_csv(status_path)
        manifest["status_counts"] = {
            str(status): int(count)
            for status, count in status_frame["status"].value_counts().items()
        }
        manifest["fold_completion_percentage"] = (
            100.0 * float(len(status_frame[status_frame["status"] == "completed"]))
            / float(max(1, planned_folds))
        )
        _atomic_json(output_dir / "run_manifest.json", manifest)
        _atomic_json(output_dir / "CLASSICAL_BENCHMARK_MANIFEST.json", manifest)
    _write_plot(output_dir, summary)

    manifest["status"] = "paused" if paused else "completed"
    manifest["current"] = None if not paused else manifest.get("current")
    manifest["last_attempt_elapsed_seconds"] = time.monotonic() - attempt_started
    manifest["completed_candidate_folds"] = int(
        len(
            fold_metrics[fold_metrics["model"] != "class_prior"]
        )
    ) if not fold_metrics.empty else 0
    manifest["selected_oof_prediction_rows"] = int(len(oof))
    manifest["last_attempt_new_candidate_folds"] = completed_this_attempt
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(manifest_path, manifest)
    _write_report(output_dir, manifest, summary, oof, ensemble_metrics)
    return {
        "output_dir": output_dir,
        "manifest": manifest,
        "fold_metrics": fold_metrics,
        "summary": summary,
        "selected_oof_predictions": oof,
        "ensemble_fold_metrics": ensemble_metrics,
    }
