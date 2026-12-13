"""Fit validation-calibrated models after training-only CV settings are locked."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .baselines import select_threshold
from .benchmark_datasets import load_dataset_config
from .classical_benchmark import (
    _load_feature_store,
    _read_partition_labels,
)
from .classical_cv import (
    MODEL_NAMES,
    _package_versions,
    make_estimator,
)
from .kernels import tanimoto_kernel_matrix


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def probability_logits(probabilities: np.ndarray, epsilon: float) -> np.ndarray:
    """Convert native probabilities to clipped logits for Platt calibration."""
    if not 0 < epsilon < 0.5:
        raise ValueError("Calibration clipping epsilon must be between zero and 0.5")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("Native probabilities must be finite values in [0, 1]")
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped))


def fit_platt_calibrator(
    validation_scores: np.ndarray,
    validation_labels: np.ndarray,
    c_value: float,
    seed: int,
) -> tuple[LogisticRegression, np.ndarray]:
    """Fit sigmoid calibration on validation predictions and labels only."""
    if validation_scores.ndim != 1 or len(validation_scores) != len(validation_labels):
        raise ValueError("Validation scores and labels must be aligned 1-D arrays")
    if not np.isfinite(validation_scores).all():
        raise ValueError("Validation calibration scores must be finite")
    if len(np.unique(validation_labels)) != 2:
        raise ValueError("Platt calibration requires both validation label classes")
    calibrator = LogisticRegression(
        C=c_value,
        solver="lbfgs",
        max_iter=1000,
        random_state=seed,
    )
    calibrator.fit(validation_scores.reshape(-1, 1), validation_labels)
    probabilities = calibrator.predict_proba(validation_scores.reshape(-1, 1))[:, 1]
    return calibrator, probabilities


def _as_model_input(
    matrix: np.ndarray,
    model_name: str,
    representation: str,
) -> Any:
    if representation == "ecfp4_2048" and model_name in {
        "logistic_regression",
        "rbf_svm",
        "mlp",
    }:
        return csr_matrix(matrix)
    if model_name == "lightgbm":
        return pd.DataFrame(
            matrix,
            columns=[f"feature_{index}" for index in range(matrix.shape[1])],
        )
    return matrix


def lock_validation_models(
    root: Path,
    dataset_key: str = "herg_karim",
) -> dict[str, Any]:
    """Fit final train-only estimators, validation-only calibration, and thresholds."""
    root = root.resolve()
    config, config_path = load_dataset_config(root, dataset_key)
    source_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    cv_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "grouped_cv"
        / dataset_key
    )
    cv_manifest_path = cv_dir / "run_manifest.json"
    selected_path = cv_dir / "selected_configs.json"
    trials_path = cv_dir / "cv_trials.csv"
    if not cv_manifest_path.is_file() or not selected_path.is_file():
        raise FileNotFoundError("Complete training-only grouped-CV selection is required")
    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    selected_document = json.loads(selected_path.read_text(encoding="utf-8"))
    if cv_manifest["status"] != "completed":
        raise ValueError("Grouped-CV selection is not complete")
    if selected_document["status"] != "locked_for_validation_calibration":
        raise ValueError("Selected configurations are not locked")
    if selected_document["validation_or_test_rows_used"]:
        raise ValueError("CV selections unexpectedly used validation or test rows")
    selected_sha = _sha256(selected_path)
    metadata, features, feature_manifest = _load_feature_store(root, config)
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))
    trials = pd.read_csv(trials_path)
    output_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "validation_lock"
        / dataset_key
    )
    checkpoint_dir = output_dir / "models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "validation_lock_progress.json"
    final_path = output_dir / "locked_configuration.json"
    if final_path.is_file():
        existing = json.loads(final_path.read_text(encoding="utf-8"))
        if existing["input_sha256"]["selected_configs"] == selected_sha:
            return {"output_dir": output_dir, "lock": existing, "reused": True}
        raise FileExistsError("A different complete validation lock already exists")

    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["input_sha256"]["selected_configs"] != selected_sha:
            raise ValueError("Partial validation lock was created for other CV settings")
        entries = progress["entries"]
    else:
        entries = []
        progress = {
            "status": "in_progress",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset_key,
            "input_sha256": {
                "processed_dataset": _sha256(source_path),
                "frozen_splits": _sha256(split_path),
                "benchmark_config": _sha256(config_path),
                "feature_manifest": _sha256(
                    root / config["feature_dir"] / "feature_manifest.json"
                ),
                "selected_configs": selected_sha,
            },
            "entries": entries,
            "software_versions": _package_versions(),
            "test_rows_or_labels_used": False,
        }
        _write_json(progress_path, progress)

    existing_keys = {
        (entry["split"], entry["model"], entry["representation"])
        for entry in entries
    }
    seed = int(config["seed"])
    model_pairs = [("class_prior", "none")]
    model_pairs.extend(
        (model_name, representation)
        for model_name in MODEL_NAMES
        for representation in (
            ("ecfp4_2048",)
            if model_name == "tanimoto_svm"
            else tuple(config["representations"]["primary"])
        )
    )

    for split_name in config["split_names"]:
        split = splits[split_name]
        train_indices = [int(index) for index in split["train"]]
        validation_indices = [int(index) for index in split["val"]]
        train_labels = _read_partition_labels(source_path, train_indices)
        validation_labels = _read_partition_labels(source_path, validation_indices)
        for model_name, representation in model_pairs:
            key = (split_name, model_name, representation)
            if key in existing_keys:
                continue
            config_key = (
                "class_prior__none"
                if model_name == "class_prior"
                else f"{model_name}__{representation}"
            )
            selected = selected_document["selected"][split_name].get(config_key)
            if selected is None or selected["model"] != model_name:
                raise ValueError(f"Missing locked CV configuration for {split_name}/{config_key}")
            params = selected["parameters"]
            training_fingerprints = features["ecfp4_2048"][train_indices]
            if model_name == "class_prior":
                estimator = DummyClassifier(strategy="prior")
                estimator.fit(np.zeros((len(train_indices), 1)), train_labels)
                raw_validation = estimator.predict_proba(
                    np.zeros((len(validation_indices), 1))
                )[:, 1]
                calibrated_validation = raw_validation
                calibration_seconds = 0.0
                threshold = 0.5
                threshold_score = None
                calibrator = None
                score_source = "native_class_prior_probability"
            else:
                matrix = features[representation]
                has_missing = representation in {"rdkit_2d", "ecfp4_rdkit_2d"}
                train_matrix = _as_model_input(
                    matrix[train_indices],
                    model_name,
                    representation,
                )
                validation_matrix = _as_model_input(
                    matrix[validation_indices],
                    model_name,
                    representation,
                )
                estimator = make_estimator(
                    model_name,
                    params,
                    seed + int(split_name[-1]),
                    sparse_input=(
                        representation == "ecfp4_2048"
                        and model_name in {"logistic_regression", "rbf_svm", "mlp"}
                    ),
                    has_missing=has_missing,
                )
                fit_started = time.perf_counter()
                with threadpool_limits(limits=1):
                    if model_name == "tanimoto_svm":
                        train_kernel = tanimoto_kernel_matrix(
                            training_fingerprints,
                            training_fingerprints,
                        )
                        validation_kernel = tanimoto_kernel_matrix(
                            features["ecfp4_2048"][validation_indices],
                            training_fingerprints,
                        )
                        estimator.fit(train_kernel, train_labels)
                        raw_validation = estimator.decision_function(validation_kernel)
                    else:
                        estimator.fit(train_matrix, train_labels)
                        if model_name == "rbf_svm":
                            raw_validation = estimator.decision_function(validation_matrix)
                        else:
                            native_probabilities = estimator.predict_proba(
                                validation_matrix
                            )[:, 1]
                            epsilon = float(
                                config["validation"]["calibration_logit_epsilon"]
                            )
                            raw_validation = probability_logits(
                                native_probabilities,
                                epsilon,
                            )
                final_fit_seconds = time.perf_counter() - fit_started
                calibration_started = time.perf_counter()
                calibrator, calibrated_validation = fit_platt_calibrator(
                    raw_validation,
                    validation_labels,
                    float(config["validation"]["calibration_logistic_c"]),
                    seed + int(split_name[-1]),
                )
                calibration_seconds = time.perf_counter() - calibration_started
                threshold, threshold_score = select_threshold(
                    validation_labels,
                    calibrated_validation,
                )
                score_source = (
                    "decision_margin"
                    if model_name in {"rbf_svm", "tanimoto_svm"}
                    else "clipped_native_probability_logit"
                )

            checkpoint = {
                "estimator": estimator,
                "calibrator": calibrator,
                "model": model_name,
                "representation": representation,
                "split": split_name,
                "selected_parameters": params,
                "cv_mean_auroc": selected["mean_cv_auroc"],
                "decision_threshold": threshold,
                "training_mol_ids": metadata.iloc[train_indices]["mol_id"]
                .astype(str)
                .tolist(),
                "training_fingerprints": (
                    training_fingerprints
                    if model_name == "tanimoto_svm"
                    else None
                ),
                "score_source": score_source,
                "seed": seed + int(split_name[-1]),
                "feature_manifest_sha256": _sha256(
                    root / config["feature_dir"] / "feature_manifest.json"
                ),
            }
            model_name_file = f"{model_name}__{representation}.joblib"
            checkpoint_path = checkpoint_dir / split_name / model_name_file
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(checkpoint, checkpoint_path, compress=3)
            relevant_trials = trials[
                (trials["split"] == split_name)
                & (trials["model"] == model_name)
                & (trials["representation"] == representation)
            ]
            entry = {
                "split": split_name,
                "model": model_name,
                "representation": representation,
                "selected_parameters": params,
                "candidate_index": selected["candidate_index"],
                "cv_mean_auroc": selected["mean_cv_auroc"],
                "cv_std_auroc": selected["std_cv_auroc"],
                "decision_threshold": threshold,
                "validation_balanced_accuracy": threshold_score,
                "validation_rows": len(validation_indices),
                "validation_positive_rate": float(validation_labels.mean()),
                "calibration": (
                    "none"
                    if calibrator is None
                    else "Platt sigmoid fit to validation-only score"
                ),
                "score_source": score_source,
                "final_fit_seconds": (
                    0.0 if model_name == "class_prior" else final_fit_seconds
                ),
                "calibration_seconds": calibration_seconds,
                "checkpoint": checkpoint_path.relative_to(root).as_posix(),
                "checkpoint_sha256": _sha256(checkpoint_path),
                "tuning_trials": [
                    {
                        "candidate_index": int(row["candidate_index"]),
                        "parameters": json.loads(row["parameters"]),
                        "mean_cv_auroc": float(row["mean_cv_auroc"]),
                        "std_cv_auroc": float(row["std_cv_auroc"]),
                    }
                    for row in relevant_trials.to_dict("records")
                ],
            }
            entries.append(entry)
            existing_keys.add(key)
            progress["entries"] = entries
            progress["completed_models"] = len(entries)
            progress["current"] = {
                "split": split_name,
                "model": model_name,
                "representation": representation,
            }
            _write_json(progress_path, progress)
            print(
                f"Locked {split_name} {model_name}/{representation} "
                f"threshold={threshold:.6f}",
                flush=True,
            )

    expected_count = len(config["split_names"]) * len(model_pairs)
    if len(entries) != expected_count:
        raise RuntimeError(f"Expected {expected_count} validation locks, found {len(entries)}")
    lock = {
        "status": "complete",
        "dataset": dataset_key,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cv_selection": str(selected_path.relative_to(root).as_posix()),
        "test_rows_or_labels_used": False,
        "input_sha256": progress["input_sha256"],
        "software_versions": _package_versions(),
        "entries": entries,
    }
    _write_json(final_path, lock)
    progress["status"] = "complete"
    progress["locked_configuration"] = final_path.name
    _write_json(progress_path, progress)
    return {"output_dir": output_dir, "lock": lock, "reused": False}
