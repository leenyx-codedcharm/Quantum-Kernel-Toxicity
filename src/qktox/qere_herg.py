"""Leakage-aware data and circuit utilities for the QERE-hERG pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_selected_labels(source: Path, row_positions: list[int]) -> np.ndarray:
    """Parse labels only for explicitly selected row positions."""
    positions = [int(position) for position in row_positions]
    if not positions or len(positions) != len(set(positions)) or min(positions) < 0:
        raise ValueError("Selected label row positions must be unique and non-negative")
    selected_rows = set(positions)

    def skip_unselected(line_number: int) -> bool:
        return line_number > 0 and line_number - 1 not in selected_rows

    frame = pd.read_csv(
        source,
        usecols=["label"],
        dtype={"label": "int8"},
        skiprows=skip_unselected,
    )
    sorted_positions = sorted(positions)
    if len(frame) != len(sorted_positions):
        raise ValueError("Dataset is missing one or more requested label rows")
    by_position = dict(
        zip(sorted_positions, frame["label"].to_numpy(dtype=np.int8))
    )
    labels = np.asarray([by_position[position] for position in positions], dtype=np.int8)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Selected labels must be binary 0/1")
    return labels


def row_index_from_molecule_id(molecule_id: str, dataset_key: str) -> int:
    prefix, row_text = molecule_id.rsplit("_", 1)
    if (
        prefix != dataset_key
        or len(row_text) != 6
        or not row_text.isdigit()
    ):
        raise ValueError(f"Unexpected molecule ID: {molecule_id}")
    return int(row_text)


def load_locked_pilot_inputs(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Load exact locked train/validation IDs and cached structures; omit test labels."""
    root = root.resolve()
    dataset_key = str(config["dataset_key"])
    processed_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    feature_dir = root / config["legacy_feature_dir"]
    lock_path = root / config["pilot_lock"]
    fingerprint_path = feature_dir / "ecfp4_2048.npz"
    descriptor_path = feature_dir / "rdkit_descriptors.csv"
    feature_manifest_path = feature_dir / "feature_manifest.json"
    metadata_path = feature_dir / "molecule_metadata.csv"
    required = (
        processed_path,
        split_path,
        lock_path,
        fingerprint_path,
        descriptor_path,
        feature_manifest_path,
        metadata_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required QERE input(s) missing: " + ", ".join(missing))

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("status") != "locked_for_test_evaluation":
        raise ValueError("The reference pilot molecule lock is not finalized")
    molecule_ids = lock.get("molecule_ids")
    if not isinstance(molecule_ids, dict):
        raise ValueError("The reference pilot lock has no molecule IDs")
    train_ids = [str(value) for value in molecule_ids.get("train", [])]
    validation_ids = [str(value) for value in molecule_ids.get("val", [])]
    if not train_ids or not validation_ids:
        raise ValueError("The locked pilot must contain train and validation IDs")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Locked training and validation molecule IDs overlap")

    train_positions = [
        row_index_from_molecule_id(value, dataset_key) for value in train_ids
    ]
    validation_positions = [
        row_index_from_molecule_id(value, dataset_key) for value in validation_ids
    ]
    split = json.loads(split_path.read_text(encoding="utf-8-sig"))[
        config["pilot"]["split"]
    ]
    for partition, positions in (
        ("train", train_positions),
        ("val", validation_positions),
    ):
        if not set(positions).issubset(set(split[partition])):
            raise ValueError(
                f"Locked {partition} IDs fall outside the frozen scaffold partition"
            )

    feature_manifest = json.loads(
        feature_manifest_path.read_text(encoding="utf-8")
    )
    processed_sha256 = sha256_file(processed_path)
    if feature_manifest["input_sha256"]["curated_dataset"] != processed_sha256:
        raise ValueError("Cached structural features do not match the processed dataset")

    with np.load(fingerprint_path, allow_pickle=False) as archive:
        fingerprints = archive["fingerprints"]
        fingerprint_ids = archive["mol_ids"].astype(str)
    descriptor_names = feature_manifest["descriptor_names"]
    descriptors_frame = pd.read_csv(
        descriptor_path,
        usecols=["mol_id", *descriptor_names],
        dtype={"mol_id": str},
    )
    descriptors = descriptors_frame.loc[:, descriptor_names].to_numpy(
        dtype=np.float64
    )
    descriptor_ids = descriptors_frame["mol_id"].to_numpy(dtype=str)
    metadata = pd.read_csv(
        processed_path,
        usecols=["smiles", "scaffold"],
        dtype={"smiles": str, "scaffold": str},
    )
    metadata_ids = pd.read_csv(
        metadata_path,
        usecols=["mol_id"],
        dtype={"mol_id": str},
    )["mol_id"].to_numpy(dtype=str)
    expected_ids = np.asarray(
        [f"{dataset_key}_{index:06d}" for index in range(len(metadata))]
    )
    if not np.array_equal(metadata_ids, expected_ids):
        raise ValueError("Cached molecule metadata does not preserve processed row IDs")
    if not np.array_equal(fingerprint_ids, expected_ids):
        raise ValueError("Fingerprint IDs are misaligned with processed row positions")
    if not np.array_equal(descriptor_ids, expected_ids):
        raise ValueError("Descriptor IDs are misaligned with fingerprint IDs")
    if fingerprints.shape != (len(expected_ids), 2048):
        raise ValueError("Expected the cached 2,048-bit ECFP4 matrix")
    if descriptors.shape != (len(expected_ids), len(descriptor_names)):
        raise ValueError("Cached RDKit descriptor matrix has an unexpected shape")
    if len(descriptor_names) != 14:
        raise ValueError(
            "The locked QERE pilot expects the existing 14-descriptor feature cache"
        )
    metadata.insert(0, "mol_id", expected_ids)

    feature_rows = {
        "ecfp4_2048": fingerprints.astype(np.float64),
        "rdkit_2d_14": descriptors,
    }
    feature_rows["ecfp4_rdkit_2d_14"] = np.hstack(
        (feature_rows["ecfp4_2048"], feature_rows["rdkit_2d_14"])
    )
    partitions: dict[str, dict[str, Any]] = {}
    for name, ids, positions in (
        ("train", train_ids, train_positions),
        ("val", validation_ids, validation_positions),
    ):
        requested = np.asarray(positions, dtype=np.int64)
        partitions[name] = {
            "mol_id": np.asarray(ids, dtype=str),
            "row_index": requested,
            "smiles": metadata.iloc[requested]["smiles"].astype(str).to_numpy(),
            "scaffold": metadata.iloc[requested]["scaffold"].to_numpy(),
            "features": {
                feature_name: values[requested]
                for feature_name, values in feature_rows.items()
            },
            "y": read_selected_labels(processed_path, positions),
        }

    input_hashes = {
        "processed_dataset": processed_sha256,
        "frozen_splits": sha256_file(split_path),
        "pilot_lock": sha256_file(lock_path),
        "feature_manifest": sha256_file(feature_manifest_path),
        "fingerprints": sha256_file(fingerprint_path),
        "descriptors": sha256_file(descriptor_path),
        "molecule_metadata": sha256_file(metadata_path),
    }
    return {
        "dataset_key": dataset_key,
        "split": str(config["pilot"]["split"]),
        "partitions": partitions,
        "descriptor_names": descriptor_names,
        "feature_source_rdkit": feature_manifest["versions"]["rdkit"],
        "input_sha256": input_hashes,
        "test_labels_loaded": False,
        "test_feature_rows_selected": False,
        "test_feature_values_used_for_fit_or_evaluation": False,
        "all_row_cached_feature_arrays_opened_for_alignment": True,
    }


def fit_train_only_projection(
    x_train: np.ndarray,
    x_validation: np.ndarray,
    y_train: np.ndarray,
    n_components: int,
    method: str = "pca",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit imputation, feature selection/PCA, and scaling on training rows only."""
    train = np.asarray(x_train, dtype=np.float64)
    validation = np.asarray(x_validation, dtype=np.float64)
    labels = np.asarray(y_train, dtype=np.int8)
    if train.ndim != 2 or validation.ndim != 2 or train.shape[1] != validation.shape[1]:
        raise ValueError("Training and validation features must have matching 2-D columns")
    if len(train) != len(labels) or not np.isfinite(train[~np.isnan(train)]).all():
        raise ValueError("Training features or labels are malformed")
    if n_components < 1 or n_components > min(train.shape):
        raise ValueError("Requested dimension exceeds the available training matrix")
    if not np.isfinite(validation[~np.isnan(validation)]).all():
        raise ValueError("Validation features contain infinite values")

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed_train = imputer.fit_transform(train)
    imputed_validation = imputer.transform(validation)
    details: dict[str, Any] = {
        "method": method,
        "n_components": int(n_components),
        "fit_rows": int(len(train)),
        "fit_partition": "train",
        "imputer_statistics": imputer.statistics_.tolist(),
    }
    if method == "pca":
        scaler = StandardScaler()
        scaled_train = scaler.fit_transform(imputed_train)
        scaled_validation = scaler.transform(imputed_validation)
        reducer = PCA(n_components=n_components, svd_solver="full")
        train_output = reducer.fit_transform(scaled_train)
        validation_output = reducer.transform(scaled_validation)
        details.update(
            {
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "components": reducer.components_.tolist(),
                "explained_variance_ratio": (
                    reducer.explained_variance_ratio_.tolist()
                ),
            }
        )
    elif method == "anova":
        selector = SelectKBest(score_func=f_classif, k=n_components)
        selected_train = selector.fit_transform(imputed_train, labels)
        selected_validation = selector.transform(imputed_validation)
        scaler = StandardScaler()
        train_output = scaler.fit_transform(selected_train)
        validation_output = scaler.transform(selected_validation)
        details.update(
            {
                "selected_feature_indices": selector.get_support(indices=True).tolist(),
                "training_f_scores": selector.scores_.tolist(),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            }
        )
    else:
        raise ValueError("method must be either 'pca' or 'anova'")
    if not np.isfinite(train_output).all() or not np.isfinite(validation_output).all():
        raise ValueError("Projected features contain non-finite values")
    return train_output, validation_output, details


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    """Select a validation threshold by balanced accuracy with protocol tie breaks."""
    labels = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != scores.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Threshold selection requires aligned binary labels and scores")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Threshold scores must be finite probabilities")
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    balanced = np.asarray(
        [balanced_accuracy_score(labels, scores >= value) for value in candidates]
    )
    best = max(
        range(len(candidates)),
        key=lambda index: (
            balanced[index],
            -abs(float(candidates[index]) - 0.5),
            -float(candidates[index]),
        ),
    )
    return float(candidates[best]), float(balanced[best])


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    labels = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != scores.shape or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Metrics require aligned binary labels and probabilities")
    predicted = scores >= threshold
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "positive_f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(
            f1_score(labels, predicted, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def fidelity_kernel_from_states(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return exact pure-state fidelities from state-vector rows."""
    left_states = np.asarray(left, dtype=np.complex128)
    right_states = np.asarray(right, dtype=np.complex128)
    if (
        left_states.ndim != 2
        or right_states.ndim != 2
        or left_states.shape[1] != right_states.shape[1]
    ):
        raise ValueError("State matrices must be 2-D with equal state-vector widths")
    if not np.isfinite(left_states).all() or not np.isfinite(right_states).all():
        raise ValueError("State vectors must be finite")
    kernel = np.abs(left_states.conj() @ right_states.T) ** 2
    if not np.isfinite(kernel).all():
        raise ValueError("Quantum fidelity kernel contains non-finite values")
    return kernel


def estimate_kernel_resources(
    n_train: int,
    n_validation: int,
    n_qubits: int,
    dtype_bytes: int = 8,
) -> dict[str, int]:
    if min(n_train, n_validation, n_qubits, dtype_bytes) <= 0:
        raise ValueError("Resource estimate arguments must be positive")
    return {
        "training_gram_bytes": int(n_train * n_train * dtype_bytes),
        "validation_cross_bytes": int(n_validation * n_train * dtype_bytes),
        "train_and_validation_statevector_bytes": int(
            (n_train + n_validation) * (2**n_qubits) * 16
        ),
    }


def build_vqc_qnode(
    n_qubits: int,
    n_layers: int,
    reupload: bool = True,
    device_name: str = "default.qubit",
) -> Any:
    """Build a batched analytic PennyLane VQC with trainable RX/RY/RZ gates."""
    import pennylane as qml

    if n_qubits not in (4, 6, 8) or n_layers < 1:
        raise ValueError("Supported wires are 4, 6, or 8 and layers must be positive")
    device = qml.device(device_name, wires=n_qubits, shots=None)

    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def circuit(inputs: Any, theta: Any) -> tuple[Any, ...]:
        if not reupload:
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        for layer in range(n_layers):
            if reupload:
                qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            for wire in range(n_qubits):
                qml.RX(theta[layer, wire, 0], wires=wire)
                qml.RY(theta[layer, wire, 1], wires=wire)
                qml.RZ(theta[layer, wire, 2], wires=wire)
            for wire in range(n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
        single = [qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits)]
        pairwise = [
            qml.expval(qml.PauliZ(wire) @ qml.PauliZ(wire + 1))
            for wire in range(n_qubits - 1)
        ]
        return tuple(single + pairwise)

    return circuit


def build_fidelity_state_qnode(
    n_qubits: int,
    repetitions: int = 2,
    device_name: str = "default.qubit",
) -> Any:
    """Build an analytic angle-embedding statevector map for a quantum kernel."""
    import pennylane as qml

    if n_qubits not in (4, 6, 8) or repetitions < 1:
        raise ValueError("Supported wires are 4, 6, or 8 and repetitions must be positive")
    device = qml.device(device_name, wires=n_qubits, shots=None)

    @qml.qnode(device, interface=None)
    def state_map(inputs: np.ndarray) -> np.ndarray:
        for _ in range(repetitions):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Z")
            for wire in range(n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
        return qml.state()

    return state_map
