"""Evaluate validation-locked hERG_Karim models on frozen test partitions."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from .benchmark_datasets import load_dataset_config
from .classical_benchmark import _load_feature_store
from .classical_cv import _package_versions
from .classical_locking import _as_model_input, probability_logits
from .kernels import tanimoto_kernel_matrix

METRIC_NAMES = (
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "auroc",
    "auprc",
    "mcc",
    "balanced_accuracy",
    "brier_score",
    "log_loss",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def novelty_bin(values: np.ndarray) -> np.ndarray:
    """Apply the registered familiar/intermediate/novel boundaries."""
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Novelty values must be finite values in [0, 1]")
    return np.where(
        values <= 0.4,
        "familiar",
        np.where(values <= 0.6, "intermediate", "novel"),
    )


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Calculate benchmark metrics, marking AUROC/AUPRC undefined if unsupported."""
    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or len(labels) != len(probabilities):
        raise ValueError("Labels and probabilities must be aligned 1-D arrays")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("Predicted class-1 probabilities must be finite values in [0, 1]")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Evaluation labels must be binary 0/1")

    if len(labels) == 0:
        return {
            "n": 0,
            "n_positive": 0,
            "n_negative": 0,
            **{metric: math.nan for metric in METRIC_NAMES},
        }

    predicted = probabilities >= threshold
    tp = int(((labels == 1) & predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    specificity = tn / (tn + fp) if tn + fp else math.nan
    sensitivity = tp / (tp + fn) if tp + fn else math.nan
    has_both_classes = bool(positives and negatives)
    auroc = float(roc_auc_score(labels, probabilities)) if has_both_classes else math.nan
    auprc = float(average_precision_score(labels, probabilities)) if has_both_classes else math.nan
    return {
        "n": int(len(labels)),
        "n_positive": positives,
        "n_negative": negatives,
        "accuracy": float(accuracy_score(labels, predicted)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(
            tp / (tp + fp) if tp + fp else 0.0
        ),
        "recall": sensitivity,
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(
            f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0)
        ),
        "auroc": auroc,
        "auprc": auprc,
        "mcc": float(matthews_corrcoef(labels, predicted)) if has_both_classes else math.nan,
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predicted))
            if has_both_classes
            else math.nan
        ),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
    }


def _aggregate_repeats(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key_values, group in frame.groupby(keys, dropna=False, sort=False):
        if not isinstance(key_values, tuple):
            key_values = (key_values,)
        row = dict(zip(keys, key_values))
        for metric in METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean = float(np.mean(values)) if len(values) else math.nan
            std = float(np.std(values, ddof=1)) if len(values) > 1 else math.nan
            if len(values) > 1:
                half_width = float(
                    student_t.ppf(0.975, df=len(values) - 1)
                    * std
                    / math.sqrt(len(values))
                )
            else:
                half_width = math.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95_low"] = mean - half_width if math.isfinite(half_width) else math.nan
            row[f"{metric}_ci95_high"] = mean + half_width if math.isfinite(half_width) else math.nan
        row["n_repeats"] = int(len(group))
        row["n_valid_auroc_repeats"] = int(group["auroc"].notna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_locked_tests(
    root: Path,
    dataset_key: str = "herg_karim",
) -> dict[str, Any]:
    """Load complete validation locks, then produce test-only predictions and metrics."""
    root = root.resolve()
    config, config_path = load_dataset_config(root, dataset_key)
    source_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    lock_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "validation_lock"
        / dataset_key
    )
    lock_path = lock_dir / "locked_configuration.json"
    if not lock_path.is_file():
        raise FileNotFoundError("A completed validation lock is required before test evaluation")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["status"] != "complete" or lock["test_rows_or_labels_used"]:
        raise ValueError("Validation lock is incomplete or already used test data")
    lock_sha = _sha256(lock_path)
    metadata, features, _ = _load_feature_store(root, config)
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))

    output_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "test_evaluation"
        / dataset_key
        / lock_sha[:12]
    )
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "evaluation_progress.json"
    final_manifest_path = output_dir / "evaluation_manifest.json"
    if final_manifest_path.is_file():
        final_manifest = json.loads(final_manifest_path.read_text(encoding="utf-8"))
        if final_manifest["input_sha256"]["locked_configuration"] == lock_sha:
            return {
                "output_dir": output_dir,
                "manifest": final_manifest,
                "reused": True,
            }
        raise FileExistsError("Existing test evaluation uses another validation lock")
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress["input_sha256"]["locked_configuration"] != lock_sha:
            raise ValueError("Partial test evaluation uses a different validation lock")
        raise FileExistsError(
            "Partial test output exists; verify it before attempting any rerun"
        )
    if any(predictions_dir.iterdir()):
        raise FileExistsError("Untracked prediction files exist; refusing to overwrite them")

    progress = {
        "status": "in_progress",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": {
            "locked_configuration": lock_sha,
            "processed_dataset": _sha256(source_path),
            "frozen_splits": _sha256(split_path),
            "benchmark_config": _sha256(config_path),
        },
        "prediction_files": [],
        "test_labels_accessed": False,
    }
    progress_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    metric_rows = []
    prediction_records = []

    for split_name in config["split_names"]:
        split = splits[split_name]
        test_indices = [int(index) for index in split["test"]]
        test_labels = _read_test_labels(source_path, test_indices)
        novelty = np.asarray(split["test_novelty"], dtype=np.float64)
        if len(novelty) != len(test_indices):
            raise ValueError(f"{split_name}: test novelty is not aligned with test indices")
        bins = novelty_bin(novelty)
        for entry in lock["entries"]:
            if entry["split"] != split_name:
                continue
            model_name = entry["model"]
            representation = entry["representation"]
            checkpoint_path = root / entry["checkpoint"]
            if _sha256(checkpoint_path) != entry["checkpoint_sha256"]:
                raise ValueError(f"Model checkpoint hash mismatch: {checkpoint_path}")
            checkpoint = joblib.load(checkpoint_path)
            estimator = checkpoint["estimator"]
            matrix = (
                np.zeros((len(test_indices), 1), dtype=np.float32)
                if model_name == "class_prior"
                else features[representation][test_indices]
            )
            if model_name == "tanimoto_svm":
                test_kernel = tanimoto_kernel_matrix(
                    matrix,
                    checkpoint["training_fingerprints"],
                )
                raw_scores = estimator.decision_function(test_kernel)
                probabilities = checkpoint["calibrator"].predict_proba(
                    raw_scores.reshape(-1, 1)
                )[:, 1]
            elif model_name == "class_prior":
                probabilities = estimator.predict_proba(matrix)[:, 1]
            else:
                model_input = _as_model_input(matrix, model_name, representation)
                if model_name == "rbf_svm":
                    raw_scores = estimator.decision_function(model_input)
                    probabilities = checkpoint["calibrator"].predict_proba(
                        raw_scores.reshape(-1, 1)
                    )[:, 1]
                else:
                    native_probabilities = estimator.predict_proba(model_input)[:, 1]
                    raw_scores = probability_logits(
                        native_probabilities,
                        float(config["validation"]["calibration_logit_epsilon"]),
                    )
                    probabilities = checkpoint["calibrator"].predict_proba(
                        raw_scores.reshape(-1, 1)
                    )[:, 1]

            if not np.isfinite(probabilities).all() or (
                (probabilities < 0) | (probabilities > 1)
            ).any():
                raise ValueError(
                    f"{split_name}/{model_name}/{representation}: invalid class-1 probabilities"
                )
            prediction_frame = pd.DataFrame(
                {
                    "mol_id": metadata.iloc[test_indices]["mol_id"].astype(str).to_numpy(),
                    "smiles": metadata.iloc[test_indices]["smiles"].astype(str).to_numpy(),
                    "y_true": test_labels.astype(int),
                    "p_pred": probabilities.astype(float),
                }
            )
            if prediction_frame.columns.tolist() != [
                "mol_id",
                "smiles",
                "y_true",
                "p_pred",
            ]:
                raise ValueError("Prediction columns do not match the traceable output schema")
            stem = f"{model_name}__{representation}"
            prediction_path = predictions_dir / split_name / f"{stem}.csv"
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            if prediction_path.exists():
                raise FileExistsError(f"Refusing to overwrite prediction: {prediction_path}")
            prediction_frame.to_csv(prediction_path, index=False)
            sidecar_path = prediction_path.with_suffix(".json")
            sidecar = {
                "dataset": dataset_key,
                "split": split_name,
                "model": model_name,
                "representation": representation,
                "selected_parameters": entry["selected_parameters"],
                "tuning_trials": entry["tuning_trials"],
                "cv_mean_auroc": entry["cv_mean_auroc"],
                "decision_threshold": entry["decision_threshold"],
                "validation_balanced_accuracy": entry["validation_balanced_accuracy"],
                "calibration": entry["calibration"],
                "final_fit_seconds": entry["final_fit_seconds"],
                "calibration_seconds": entry["calibration_seconds"],
                "software_versions": lock["software_versions"],
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "prediction_sha256": _sha256(prediction_path),
                "test_rows": len(test_indices),
                "test_labels_used_for_model_selection": False,
            }
            if sidecar_path.exists():
                raise FileExistsError(f"Refusing to overwrite model sidecar: {sidecar_path}")
            sidecar_path.write_text(
                json.dumps(sidecar, indent=2) + "\n",
                encoding="utf-8",
            )
            record = {
                "split": split_name,
                "model": model_name,
                "representation": representation,
                "prediction_file": prediction_path.relative_to(root).as_posix(),
                "prediction_sha256": _sha256(prediction_path),
                "sidecar": sidecar_path.relative_to(root).as_posix(),
                "sidecar_sha256": _sha256(sidecar_path),
                "threshold": float(entry["decision_threshold"]),
                "test_novelty": novelty.tolist(),
            }
            prediction_records.append(record)
            full_metrics = binary_metrics(
                test_labels,
                probabilities,
                float(entry["decision_threshold"]),
            )
            metric_rows.append(
                {
                    "split": split_name,
                    "model": model_name,
                    "representation": representation,
                    "novelty_bin": "all",
                    **full_metrics,
                }
            )
            for bin_name in ("familiar", "intermediate", "novel"):
                selected_rows = bins == bin_name
                subset_metrics = binary_metrics(
                    test_labels[selected_rows],
                    probabilities[selected_rows],
                    float(entry["decision_threshold"]),
                )
                metric_rows.append(
                    {
                        "split": split_name,
                        "model": model_name,
                        "representation": representation,
                        "novelty_bin": bin_name,
                        **subset_metrics,
                    }
                )
            progress["prediction_files"] = prediction_records
            progress["test_labels_accessed"] = True
            progress["current"] = {
                "split": split_name,
                "model": model_name,
                "representation": representation,
            }
            progress_path.write_text(
                json.dumps(progress, indent=2) + "\n",
                encoding="utf-8",
            )

    per_split = pd.DataFrame(metric_rows)
    overall_aggregate = _aggregate_repeats(
        per_split[per_split["novelty_bin"] == "all"],
        ["model", "representation", "novelty_bin"],
    )
    novelty_aggregate = _aggregate_repeats(
        per_split[per_split["novelty_bin"] != "all"],
        ["model", "representation", "novelty_bin"],
    )
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    per_split.to_csv(metrics_dir / "test_metrics_by_split_and_novelty.csv", index=False)
    overall_aggregate.to_csv(metrics_dir / "test_metrics_aggregate.csv", index=False)
    novelty_aggregate.to_csv(metrics_dir / "novelty_metrics_aggregate.csv", index=False)

    manifest = {
        "status": "complete",
        "dataset": dataset_key,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": progress["input_sha256"],
        "software_versions": _package_versions(),
        "test_set_used_only_for_final_evaluation": True,
        "prediction_count": len(prediction_records),
        "prediction_records": prediction_records,
        "metrics": {
            "per_split_and_novelty": "metrics/test_metrics_by_split_and_novelty.csv",
            "aggregate": "metrics/test_metrics_aggregate.csv",
            "novelty_aggregate": "metrics/novelty_metrics_aggregate.csv",
        },
        "ci_interpretation": (
            "Descriptive t intervals over five repeated scaffold splits; "
            "repeats share molecules and do not establish superiority."
        ),
    }
    final_manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    progress["status"] = "complete"
    progress["evaluation_manifest"] = final_manifest_path.name
    progress_path.write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": output_dir, "manifest": manifest, "reused": False}


def _read_test_labels(source_path: Path, positions: list[int]) -> np.ndarray:
    from .classical_benchmark import _read_partition_labels

    return _read_partition_labels(source_path, positions)
