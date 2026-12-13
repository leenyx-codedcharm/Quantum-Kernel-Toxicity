"""Build small exact PennyLane fidelity kernels for locked train/validation IDs."""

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
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import (  # noqa: E402
    build_fidelity_state_qnode,
    choose_threshold,
    classification_metrics,
    estimate_kernel_resources,
    fidelity_kernel_from_states,
    sha256_file,
)


def _states(state_map: Any, values: np.ndarray) -> np.ndarray:
    output = np.asarray([state_map(row) for row in values], dtype=np.complex128)
    if output.ndim != 2 or not np.isfinite(output).all():
        raise ValueError("PennyLane state map produced malformed statevectors")
    norms = np.linalg.norm(output, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-8):
        raise ValueError("PennyLane statevectors are not normalized")
    return output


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
            "Run 02_prepare_locked_features.py before the kernel pilot"
        )
    feature_manifest = json.loads(
        feature_manifest_path.read_text(encoding="utf-8")
    )
    pilot_config = feature_manifest["pilot_config"]
    kernel_config = pilot_config["kernel_pilot"]
    quantum_config = pilot_config["quantum"]
    cases = kernel_config["cases"]
    output_dir = pilot_dir / "pilot/quantum_kernel"
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing kernel pilot outputs: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    repetitions = int(kernel_config["feature_map_repetitions"])
    c_value = float(kernel_config["c_value"])
    max_bytes = int(kernel_config["maximum_kernel_bytes"])
    seed = int(pilot_config["seed"])
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    train_ids = arrays["train_mol_id"].astype(str)
    validation_ids = arrays["validation_mol_id"].astype(str)
    validation_smiles = arrays["validation_smiles"].astype(str)
    y_train = arrays["train_y"].astype(np.int8)
    y_validation = arrays["validation_y"].astype(np.int8)
    if (
        len(set(train_ids)) != len(train_ids)
        or len(set(validation_ids)) != len(validation_ids)
        or set(train_ids) & set(validation_ids)
    ):
        raise ValueError("Locked molecule IDs are duplicated or overlap")

    metrics: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    kernel_arrays: dict[str, np.ndarray] = {}
    durations: list[float] = []
    for index, case in enumerate(cases, start=1):
        x_train = np.asarray(
            arrays[f"train__{case['projection']}"], dtype=np.float64
        )
        x_validation = np.asarray(
            arrays[f"validation__{case['projection']}"], dtype=np.float64
        )
        if (
            x_train.shape != (len(train_ids), case["wires"])
            or x_validation.shape != (len(validation_ids), case["wires"])
            or not np.isfinite(x_train).all()
            or not np.isfinite(x_validation).all()
        ):
            raise ValueError(f"Kernel inputs are misaligned for {case['name']}")
        resources = estimate_kernel_resources(
            len(train_ids), len(validation_ids), case["wires"]
        )
        if max(resources["training_gram_bytes"], resources["validation_cross_bytes"]) > max_bytes:
            raise MemoryError(f"Kernel matrix for {case['name']} exceeds configured cap")

        started = time.monotonic()
        state_map = build_fidelity_state_qnode(
            case["wires"],
            repetitions=repetitions,
            device_name=quantum_config["device"],
        )
        train_states = _states(state_map, x_train)
        validation_states = _states(state_map, x_validation)
        training_kernel = fidelity_kernel_from_states(train_states, train_states)
        validation_kernel = fidelity_kernel_from_states(
            validation_states, train_states
        )
        training_kernel = (training_kernel + training_kernel.T) / 2.0
        if not np.allclose(np.diag(training_kernel), 1.0, atol=1e-8):
            raise ValueError(f"Training kernel has non-unit diagonal: {case['name']}")
        minimum_eigenvalue = float(np.linalg.eigvalsh(training_kernel).min())
        if minimum_eigenvalue < -1e-8:
            raise ValueError(
                f"Training fidelity kernel is not PSD: {minimum_eigenvalue}"
            )
        model = SVC(
            C=c_value,
            kernel="precomputed",
            class_weight="balanced",
            probability=True,
            random_state=seed,
        )
        model.fit(training_kernel, y_train)
        probabilities = np.clip(model.predict_proba(validation_kernel)[:, 1], 0, 1)
        threshold, selected_balanced_accuracy = choose_threshold(
            y_validation, probabilities
        )
        fixed_metrics = classification_metrics(
            y_validation, probabilities, threshold=0.5
        )
        selected_metrics = classification_metrics(
            y_validation, probabilities, threshold=threshold
        )
        elapsed = time.monotonic() - started
        durations.append(elapsed)
        metrics.append(
            {
                **case,
                "training_rows": len(train_ids),
                "validation_rows": len(validation_ids),
                "feature_map": "repeated AngleEmbedding Y + AngleEmbedding Z + linear CNOT chain",
                "feature_map_repetitions": repetitions,
                "c": c_value,
                "class_weight": "balanced",
                "construction_fit_predict_seconds": elapsed,
                "kernel_minimum_eigenvalue": minimum_eigenvalue,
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
                "validation_brier": float(
                    brier_score_loss(y_validation, probabilities)
                ),
                "validation_log_loss": float(
                    log_loss(y_validation, probabilities, labels=[0, 1])
                ),
                "resource_estimate_bytes": resources,
            }
        )
        predictions.append(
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
        kernel_arrays[f"{case['name']}__training_kernel"] = training_kernel.astype(
            np.float64
        )
        kernel_arrays[f"{case['name']}__validation_cross_kernel"] = (
            validation_kernel.astype(np.float64)
        )
        eta = (len(cases) - index) * (sum(durations) / len(durations))
        print(
            f"[{index}/{len(cases)}] {case['name']}: {elapsed:.2f}s; ETA {eta:.1f}s"
        )

    metrics_path = output_dir / "validation_metrics.csv"
    predictions_path = output_dir / "validation_predictions.csv"
    kernels_path = output_dir / "kernel_matrices.npz"
    pd.DataFrame(metrics).drop(columns=["resource_estimate_bytes"]).to_csv(
        metrics_path, index=False
    )
    pd.concat(predictions, ignore_index=True).to_csv(predictions_path, index=False)
    np.savez_compressed(kernels_path, **kernel_arrays)
    manifest = {
        "status": "fidelity_kernel_pilot_completed",
        "dataset_key": "herg_karim",
        "split": "scaffold_r0",
        "train_count": int(len(train_ids)),
        "validation_count": int(len(validation_ids)),
        "test_labels_loaded": False,
        "test_predictions_created": False,
        "pennylane_version": qml.__version__,
        "scikit_learn_version": sklearn.__version__,
        "device": quantum_config["device"],
        "shots": quantum_config["shots"],
        "seed": seed,
        "feature_map_repetitions": repetitions,
        "svm_c": c_value,
        "class_weight": "balanced",
        "kernel_bytes_cap": max_bytes,
        "selection_note": (
            "Fixed-C smoke/timing pilot. Validation metrics are descriptive and "
            "are not used to select a final model."
        ),
        "input_sha256": {
            "feature_archive": sha256_file(archive_path),
            "feature_manifest": sha256_file(feature_manifest_path),
        },
        "outputs": {
            "metrics_sha256": sha256_file(metrics_path),
            "predictions_sha256": sha256_file(predictions_path),
            "kernel_matrices_sha256": sha256_file(kernels_path),
        },
        "elapsed_seconds": float(sum(durations)),
        "individual_case_seconds": durations,
    }
    manifest_path = output_dir / "kernel_run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Kernel matrices: {kernels_path}")
    print(f"Manifest: {manifest_path}")
    return metrics_path


if __name__ == "__main__":
    run()
