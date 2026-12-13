"""Fit lightweight classical references for the locked QERE train/validation pilot."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import (  # noqa: E402
    choose_threshold,
    classification_metrics,
    sha256_file,
)


def _estimator(name: str, params: dict[str, Any], seed: int) -> Any:
    params = dict(params)
    if "hidden_layer_sizes" in params:
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    if name == "logistic_regression":
        return LogisticRegression(random_state=seed, **params)
    if name == "rbf_svm":
        return SVC(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if name == "mlp":
        return MLPClassifier(random_state=seed, **params)
    raise ValueError(f"Unknown classical model: {name}")


def run() -> Path:
    pilot_dir = ROOT / "experiments/qere_herg"
    config = yaml.safe_load(
        (pilot_dir / "configs/qere_herg.yaml").read_text(encoding="utf-8")
    )
    feature_dir = ROOT / config["feature_output_dir"]
    archive_path = feature_dir / "locked_train_validation_features.npz"
    feature_manifest_path = feature_dir / "feature_manifest.json"
    if not archive_path.is_file() or not feature_manifest_path.is_file():
        raise FileNotFoundError(
            "Run 02_prepare_locked_features.py before the classical pilot"
        )
    output_dir = pilot_dir / "pilot/classical"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing classical pilot output: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    report_threshold = float(config["pilot"]["f1_report_threshold"])
    model_specs = {
        name: (name, dict(parameters))
        for name, parameters in config["classical_pilot"]["models"].items()
    }
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    train_ids = arrays["train_mol_id"].astype(str)
    validation_ids = arrays["validation_mol_id"].astype(str)
    train_smiles = arrays["train_smiles"].astype(str)
    validation_smiles = arrays["validation_smiles"].astype(str)
    y_train = arrays["train_y"].astype(np.int8)
    y_validation = arrays["validation_y"].astype(np.int8)
    if (
        len(set(train_ids)) != len(train_ids)
        or len(set(validation_ids)) != len(validation_ids)
        or set(train_ids) & set(validation_ids)
        or not all(
            len(values) == expected
            for values, expected in (
                (train_smiles, len(train_ids)),
                (validation_smiles, len(validation_ids)),
                (y_train, len(train_ids)),
                (y_validation, len(validation_ids)),
            )
        )
    ):
        raise ValueError("Prepared pilot IDs, labels, and SMILES are not aligned")
    if not set(np.unique(y_train)).issubset({0, 1}) or not set(
        np.unique(y_validation)
    ).issubset({0, 1}):
        raise ValueError("Pilot labels must be binary")

    projections = [
        key.removeprefix("train__")
        for key in arrays
        if key.startswith("train__")
    ]
    if not projections:
        raise ValueError("Prepared feature archive contains no projected inputs")
    expected_validation = {
        f"validation__{projection}" for projection in projections
    }
    if not expected_validation.issubset(arrays):
        raise ValueError("A projected input is missing its validation matrix")
    seed = int(config["seed"])

    fold_predictions: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    total_tasks = len(projections) * len(model_specs) + 1
    durations: list[float] = []
    started = time.monotonic()
    for projection in projections:
        x_train = np.asarray(arrays[f"train__{projection}"], dtype=np.float64)
        x_validation = np.asarray(
            arrays[f"validation__{projection}"], dtype=np.float64
        )
        if (
            x_train.shape != (len(train_ids), int(projection.rsplit("__", 1)[1][:-1]))
            or x_validation.shape
            != (
                len(validation_ids),
                int(projection.rsplit("__", 1)[1][:-1]),
            )
            or not np.isfinite(x_train).all()
            or not np.isfinite(x_validation).all()
        ):
            raise ValueError(f"Invalid projected matrix alignment for {projection}")

        for model_name, (family, params) in model_specs.items():
            task_started = time.monotonic()
            model = _estimator(family, params, seed)
            model.fit(x_train, y_train)
            probabilities = model.predict_proba(x_validation)[:, 1]
            if not np.isfinite(probabilities).all():
                raise ValueError(
                    f"{model_name} produced non-finite scores for {projection}"
                )
            probabilities = np.clip(probabilities, 0.0, 1.0)
            threshold, validation_balanced_accuracy = choose_threshold(
                y_validation, probabilities
            )
            fixed_metrics = classification_metrics(
                y_validation, probabilities, threshold=report_threshold
            )
            selected_metrics = classification_metrics(
                y_validation, probabilities, threshold=threshold
            )
            task_id = f"{model_name}__{projection}"
            elapsed = time.monotonic() - task_started
            durations.append(elapsed)
            metric_rows.append(
                {
                    "task_id": task_id,
                    "model": model_name,
                    "representation_projection": projection,
                    "training_rows": len(train_ids),
                    "validation_rows": len(validation_ids),
                    "train_positive_count": int(y_train.sum()),
                    "validation_positive_count": int(y_validation.sum()),
                    "fit_predict_seconds": elapsed,
                    "validation_selected_threshold": threshold,
                    "validation_balanced_accuracy_at_selected_threshold": (
                        validation_balanced_accuracy
                    ),
                    **{
                        f"validation_{metric}_at_{report_threshold:g}": value
                        for metric, value in fixed_metrics.items()
                    },
                    **{
                        f"validation_{metric}_at_selected_threshold": value
                        for metric, value in selected_metrics.items()
                    },
                    "validation_brier": float(
                        brier_score_loss(y_validation, probabilities)
                    ),
                    "validation_log_loss": float(
                        log_loss(y_validation, probabilities, labels=[0, 1])
                    ),
                    "parameters": json.dumps(params, sort_keys=True),
                }
            )
            fold_predictions.append(
                pd.DataFrame(
                    {
                        "task_id": task_id,
                        "model": model_name,
                        "representation_projection": projection,
                        "mol_id": validation_ids,
                        "smiles": validation_smiles,
                        "y_true": y_validation,
                        "p_pred": probabilities,
                    }
                )
            )
            completed = len(metric_rows)
            average = sum(durations) / len(durations)
            remaining = total_tasks - completed
            print(
                f"[{completed}/{total_tasks}] {task_id}: "
                f"{elapsed:.2f}s; ETA {remaining * average:.1f}s"
            )

    prior = float(y_train.mean())
    prior_scores = np.full(len(y_validation), prior, dtype=np.float64)
    prior_metrics = classification_metrics(
        y_validation, prior_scores, threshold=report_threshold
    )
    metric_rows.append(
        {
            "task_id": "class_prior",
            "model": "class_prior",
            "representation_projection": "none",
            "training_rows": len(train_ids),
            "validation_rows": len(validation_ids),
            "train_positive_count": int(y_train.sum()),
            "validation_positive_count": int(y_validation.sum()),
            "fit_predict_seconds": time.monotonic() - started,
            "validation_selected_threshold": 0.5,
            **{
                f"validation_{metric}_at_{report_threshold:g}": value
                for metric, value in prior_metrics.items()
            },
            **{
                f"validation_{metric}_at_selected_threshold": value
                for metric, value in prior_metrics.items()
            },
            "validation_brier": float(brier_score_loss(y_validation, prior_scores)),
            "validation_log_loss": float(
                log_loss(y_validation, prior_scores, labels=[0, 1])
            ),
            "parameters": json.dumps({"positive_probability": prior}),
        }
    )
    fold_predictions.append(
        pd.DataFrame(
            {
                "task_id": "class_prior",
                "model": "class_prior",
                "representation_projection": "none",
                "mol_id": validation_ids,
                "smiles": validation_smiles,
                "y_true": y_validation,
                "p_pred": prior_scores,
            }
        )
    )

    metrics_path = output_dir / "validation_metrics.csv"
    predictions_path = output_dir / "validation_predictions.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    predictions = pd.concat(fold_predictions, ignore_index=True)
    expected_rows = total_tasks * len(validation_ids)
    if len(predictions) != expected_rows:
        raise ValueError("Classical pilot prediction count is inconsistent")
    if predictions.duplicated(["task_id", "mol_id"]).any():
        raise ValueError("Classical pilot contains duplicate candidate/molecule rows")
    for task_id, rows in predictions.groupby("task_id", sort=False):
        if rows["mol_id"].tolist() != validation_ids.tolist():
            raise ValueError(f"Validation molecule order changed for {task_id}")
        if rows["y_true"].tolist() != y_validation.tolist():
            raise ValueError(f"Validation label alignment changed for {task_id}")
    predictions.to_csv(predictions_path, index=False)

    manifest = {
        "status": "classical_matched_input_pilot_completed",
        "dataset_key": "herg_karim",
        "split": "scaffold_r0",
        "training_molecules": int(len(train_ids)),
        "validation_molecules": int(len(validation_ids)),
        "test_labels_loaded": False,
        "test_predictions_created": False,
        "training_id_sha256": hashlib.sha256(
            "\n".join(train_ids).encode("utf-8")
        ).hexdigest(),
        "input_feature_manifest_sha256": sha256_file(feature_manifest_path),
        "input_archive_sha256": sha256_file(archive_path),
        "random_seed": seed,
        "threshold_policy": (
            f"Report positive F1 at fixed {report_threshold}; also report validation-selected "
            "threshold using balanced accuracy, ties closest to 0.5 then lower."
        ),
        "models": {
            name: {
                "family": family,
                "parameters": params,
            }
            for name, (family, params) in model_specs.items()
        },
        "class_prior_positive_probability": prior,
        "python_packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "outputs": {
            "metrics": {
                "path": metrics_path.name,
                "sha256": sha256_file(metrics_path),
            },
            "predictions": {
                "path": predictions_path.name,
                "sha256": sha256_file(predictions_path),
                "rows": int(len(predictions)),
            },
        },
        "elapsed_seconds": time.monotonic() - started,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Validation predictions: {predictions_path}")
    print(f"Manifest: {manifest_path}")
    return metrics_path


if __name__ == "__main__":
    run()
