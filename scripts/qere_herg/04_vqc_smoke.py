"""Run a fixed-epoch, training-only PennyLane VQC smoke on locked molecules."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pennylane as qml
import sklearn
from pennylane import numpy as pnp
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import (  # noqa: E402
    build_vqc_qnode,
    choose_threshold,
    classification_metrics,
    sha256_file,
)


def _readout_features(qnode: Any, inputs: Any, theta: Any) -> Any:
    return pnp.stack(qnode(inputs, theta), axis=-1)


def _binary_cross_entropy(
    qnode: Any,
    theta: Any,
    readout_weights: Any,
    bias: Any,
    inputs: Any,
    labels: Any,
) -> Any:
    readouts = _readout_features(qnode, inputs, theta)
    logits = readouts @ readout_weights + bias
    return pnp.mean(pnp.logaddexp(0.0, logits) - labels * logits)


def _predict_probabilities(
    qnode: Any,
    theta: Any,
    readout_weights: Any,
    bias: Any,
    inputs: np.ndarray,
) -> np.ndarray:
    readouts = _readout_features(qnode, pnp.asarray(inputs), theta)
    logits = np.asarray(readouts @ readout_weights + bias, dtype=np.float64)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    if not np.isfinite(probabilities).all():
        raise ValueError("VQC produced non-finite class probabilities")
    return np.clip(probabilities, 0.0, 1.0)


def _fit_case(
    case: dict[str, Any],
    arrays: dict[str, np.ndarray],
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device_name: str,
) -> tuple[dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    train_key = f"train__{case['projection']}"
    validation_key = f"validation__{case['projection']}"
    if train_key not in arrays or validation_key not in arrays:
        raise KeyError(f"Missing prepared projection {case['projection']}")
    x_train = np.asarray(arrays[train_key], dtype=np.float64)
    x_validation = np.asarray(arrays[validation_key], dtype=np.float64)
    y_train = np.asarray(arrays["train_y"], dtype=np.float64)
    y_validation = np.asarray(arrays["validation_y"], dtype=np.int8)
    if (
        x_train.shape != (len(y_train), case["wires"])
        or x_validation.shape[1] != case["wires"]
        or not np.isfinite(x_train).all()
        or not np.isfinite(x_validation).all()
    ):
        raise ValueError(f"Prepared data do not align with {case['name']}")

    qnode = build_vqc_qnode(
        case["wires"],
        case["layers"],
        reupload=case["reupload"],
        device_name=device_name,
    )
    rng = np.random.default_rng(seed)
    theta = pnp.array(
        rng.normal(0.0, 0.05, size=(case["layers"], case["wires"], 3)),
        requires_grad=True,
    )
    readout_width = 2 * case["wires"] - 1
    readout_weights = pnp.array(
        rng.normal(0.0, 0.05, size=readout_width),
        requires_grad=True,
    )
    bias = pnp.array(0.0, requires_grad=True)
    optimizer = qml.AdamOptimizer(stepsize=learning_rate)
    epoch_losses: list[float] = []
    started = time.monotonic()
    for _ in range(epochs):
        order = rng.permutation(len(y_train))
        batch_losses: list[float] = []
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            x_batch = pnp.asarray(x_train[batch_indices])
            y_batch = pnp.asarray(y_train[batch_indices])

            def objective(
                theta_value: Any,
                weights_value: Any,
                bias_value: Any,
            ) -> Any:
                return _binary_cross_entropy(
                    qnode,
                    theta_value,
                    weights_value,
                    bias_value,
                    x_batch,
                    y_batch,
                )

            theta, readout_weights, bias = optimizer.step(
                objective, theta, readout_weights, bias
            )
            batch_losses.append(
                float(
                    _binary_cross_entropy(
                        qnode,
                        theta,
                        readout_weights,
                        bias,
                        x_batch,
                        y_batch,
                    )
                )
            )
        epoch_losses.append(float(np.mean(batch_losses)))

    fit_seconds = time.monotonic() - started
    probabilities = _predict_probabilities(
        qnode,
        theta,
        readout_weights,
        bias,
        x_validation,
    )
    threshold, selected_balanced_accuracy = choose_threshold(
        y_validation, probabilities
    )
    fixed_metrics = classification_metrics(
        y_validation, probabilities, threshold=0.5
    )
    selected_metrics = classification_metrics(
        y_validation, probabilities, threshold=threshold
    )
    row: dict[str, Any] = {
        "model": case["name"],
        "projection": case["projection"],
        "wires": case["wires"],
        "layers": case["layers"],
        "data_reuploading": case["reupload"],
        "epochs": epochs,
        "batch_size": batch_size,
        "fit_seconds": fit_seconds,
        "epoch_training_loss": json.dumps(epoch_losses),
        "validation_selected_threshold": threshold,
        "validation_balanced_accuracy_at_selected_threshold": (
            selected_balanced_accuracy
        ),
        **{
            f"validation_{metric}_at_0_5": value
            for metric, value in fixed_metrics.items()
        },
        **{
            f"validation_{metric}_at_selected_threshold": value
            for metric, value in selected_metrics.items()
        },
        "validation_brier": float(brier_score_loss(y_validation, probabilities)),
        "validation_log_loss": float(
            log_loss(y_validation, probabilities, labels=[0, 1])
        ),
        "parameters": {
            "theta": np.asarray(theta, dtype=np.float64).tolist(),
            "readout_weights": np.asarray(readout_weights, dtype=np.float64).tolist(),
            "bias": float(bias),
        },
    }
    return row, probabilities, {
        "theta": np.asarray(theta, dtype=np.float64),
        "readout_weights": np.asarray(readout_weights, dtype=np.float64),
        "bias": np.asarray(float(bias), dtype=np.float64),
    }


def run() -> Path:
    if qml.__version__ != "0.45.1":
        raise RuntimeError(
            f"Expected PennyLane 0.45.1, found {qml.__version__}; no packages changed"
        )
    pilot_dir = ROOT / "experiments/qere_herg"
    feature_dir = pilot_dir / "features_v2"
    archive_path = feature_dir / "locked_train_validation_features.npz"
    feature_manifest_path = feature_dir / "feature_manifest.json"
    if not archive_path.is_file() or not feature_manifest_path.is_file():
        raise FileNotFoundError(
            "Run 02_prepare_locked_features.py before the VQC smoke"
        )
    feature_manifest = json.loads(
        feature_manifest_path.read_text(encoding="utf-8")
    )
    pilot_config = feature_manifest["pilot_config"]
    quantum_config = pilot_config["quantum"]
    cases = quantum_config["pilot_cases"]
    output_dir = pilot_dir / "pilot/quantum_vqc"
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing VQC smoke outputs: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    epochs = int(pilot_config["epochs"])
    batch_size = int(pilot_config["batch_size"])
    seed = int(pilot_config["seed"])
    learning_rate = float(quantum_config["learning_rate"])
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    validation_ids = arrays["validation_mol_id"].astype(str)
    validation_smiles = arrays["validation_smiles"].astype(str)
    y_validation = arrays["validation_y"].astype(np.int8)
    if len(set(validation_ids)) != len(validation_ids):
        raise ValueError("Locked validation molecule IDs are not unique")
    if not (
        len(validation_ids) == len(validation_smiles) == len(y_validation)
    ):
        raise ValueError("Locked validation IDs, SMILES, and labels are misaligned")

    metrics: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    checkpoints: dict[str, np.ndarray] = {}
    durations: list[float] = []
    for index, case in enumerate(cases, start=1):
        row, probabilities, parameters = _fit_case(
            case,
            arrays,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device_name=quantum_config["device"],
        )
        metrics.append(row)
        durations.append(float(row["fit_seconds"]))
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model": case["name"],
                    "mol_id": validation_ids,
                    "smiles": validation_smiles,
                    "y_true": y_validation,
                    "p_pred": probabilities,
                }
            )
        )
        for parameter_name, value in parameters.items():
            checkpoints[f"{case['name']}__{parameter_name}"] = value
        eta = (len(cases) - index) * (sum(durations) / len(durations))
        print(
            f"[{index}/{len(cases)}] {case['name']}: "
            f"{row['fit_seconds']:.2f}s; ETA {eta:.1f}s"
        )

    metrics_path = output_dir / "validation_metrics.csv"
    predictions_path = output_dir / "validation_predictions.csv"
    checkpoints_path = output_dir / "vqc_checkpoints.npz"
    pd.DataFrame(metrics).drop(columns=["parameters"]).to_csv(
        metrics_path, index=False
    )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    if predictions.duplicated(["model", "mol_id"]).any():
        raise ValueError("VQC validation output contains duplicate model/molecule IDs")
    for model_name, rows in predictions.groupby("model", sort=False):
        if rows["mol_id"].tolist() != validation_ids.tolist():
            raise ValueError(f"Validation molecule order changed for {model_name}")
        if rows["y_true"].tolist() != y_validation.tolist():
            raise ValueError(f"Validation labels changed order for {model_name}")
    predictions.to_csv(predictions_path, index=False)
    np.savez_compressed(checkpoints_path, **checkpoints)
    manifest = {
        "status": "vqc_smoke_completed",
        "dataset_key": "herg_karim",
        "split": "scaffold_r0",
        "train_count": int(len(arrays["train_mol_id"])),
        "validation_count": int(len(validation_ids)),
        "test_labels_loaded": False,
        "test_predictions_created": False,
        "pennylane_version": qml.__version__,
        "python_packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "device": quantum_config["device"],
        "shots": quantum_config["shots"],
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "architecture_cases": [
            {
                key: value
                for key, value in case.items()
            }
            for case in cases
        ],
        "selection_note": (
            "Smoke/timing only. The five single-seed validation metrics are "
            "descriptive and must not be used to select a final architecture."
        ),
        "input_sha256": {
            "feature_archive": sha256_file(archive_path),
            "feature_manifest": sha256_file(feature_manifest_path),
        },
        "outputs": {
            "metrics_sha256": sha256_file(metrics_path),
            "predictions_sha256": sha256_file(predictions_path),
            "checkpoints_sha256": sha256_file(checkpoints_path),
        },
        "elapsed_seconds": float(sum(durations)),
        "checkpoint_parameters": [
            "trainable RX/RY/RZ circuit angles",
            "linear readout weights and bias",
        ],
    }
    manifest_path = output_dir / "vqc_run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Manifest: {manifest_path}")
    return metrics_path


if __name__ == "__main__":
    run()
