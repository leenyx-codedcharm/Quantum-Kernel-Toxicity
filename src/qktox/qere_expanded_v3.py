"""Sequential data-reuploading circuits and experiment utilities for QERE-hERG v3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Architecture:
    name: str
    qubits: int
    input_dimension: int
    encodings: int
    sequential_chunks: bool = False


ARCHITECTURES = (
    Architecture("4q_4d_1enc", 4, 4, 1),
    Architecture("4q_4d_2enc", 4, 4, 2),
    Architecture("4q_4d_3enc", 4, 4, 3),
    Architecture("4q_8d_2seq", 4, 8, 2, sequential_chunks=True),
    Architecture("8q_8d_1enc", 8, 8, 1),
    Architecture("8q_8d_2enc", 8, 8, 2),
    Architecture("8q_8d_3enc", 8, 8, 3),
)


def build_reuploading_qnode(
    architecture: Architecture,
    device_name: str = "default.qubit",
) -> Any:
    """Create a broadcast-capable circuit with explicit feature-to-wire mapping."""
    import pennylane as qml

    if architecture.qubits not in (4, 8) or architecture.encodings < 1:
        raise ValueError("Supported qubit counts are 4 or 8 with at least one encoding")
    if architecture.sequential_chunks:
        if (
            architecture.qubits != 4
            or architecture.input_dimension != 8
            or architecture.encodings != 2
        ):
            raise ValueError(
                "Sequential feature chunks require 4 qubits, 8 inputs and 2 encodings"
            )
    elif architecture.input_dimension != architecture.qubits:
        raise ValueError("Every non-sequential input must map one-to-one onto wires")

    device = qml.device(device_name, wires=architecture.qubits, shots=None)
    wire_range = range(architecture.qubits)

    @qml.qnode(device, interface="autograd", diff_method="backprop")
    def circuit(inputs: Any, theta: Any) -> Any:
        features = inputs
        if len(features.shape) == 1:
            features = qml.math.expand_dims(features, axis=0)

        for layer in range(architecture.encodings):
            if architecture.sequential_chunks:
                start = layer * architecture.qubits
                chunk = features[:, start : start + architecture.qubits]
            else:
                chunk = features
            qml.AngleEmbedding(chunk, wires=wire_range, rotation="Y")

            for wire in wire_range:
                qml.RX(theta[layer, wire, 0], wires=wire)
                qml.RY(theta[layer, wire, 1], wires=wire)
                qml.RZ(theta[layer, wire, 2], wires=wire)
            for wire in range(architecture.qubits - 1):
                qml.CNOT(wires=(wire, wire + 1))

        measurements = [
            qml.expval(qml.PauliZ(wire)) for wire in wire_range
        ]
        measurements.extend(
            qml.expval(qml.PauliZ(wire) @ qml.PauliZ(wire + 1))
            for wire in range(architecture.qubits - 1)
        )
        return tuple(measurements)

    return circuit


def verify_feature_sensitivity(
    architecture: Architecture,
    seed: int = 1701,
    epsilon: float = 1e-4,
    minimum_sensitivity: float = 1e-7,
) -> dict[str, Any]:
    """Numerically verify that perturbing each input changes circuit readouts."""
    import pennylane as qml
    from pennylane import numpy as pnp

    qnode = build_reuploading_qnode(architecture)
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.7, 0.7, size=architecture.input_dimension)
    theta = pnp.array(
        rng.uniform(0.13, 0.71, size=(architecture.encodings, architecture.qubits, 3)),
        requires_grad=False,
    )
    base = np.asarray(qnode(pnp.asarray(values), theta), dtype=np.float64)
    sensitivities: list[float] = []
    for feature_index in range(architecture.input_dimension):
        perturbed = values.copy()
        perturbed[feature_index] += epsilon
        shifted = np.asarray(
            qnode(pnp.asarray(perturbed), theta), dtype=np.float64
        )
        sensitivities.append(float(np.max(np.abs(shifted - base))))
    if any(value <= minimum_sensitivity for value in sensitivities):
        raise AssertionError(
            f"{architecture.name} has insensitive feature(s): {sensitivities}"
        )
    return {
        "architecture": architecture.name,
        "input_dimension": architecture.input_dimension,
        "per_feature_max_abs_delta": sensitivities,
        "minimum_sensitivity": minimum_sensitivity,
        "epsilon": epsilon,
        "passed": True,
    }


def make_model_parameters(
    architecture: Architecture,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(
        0.0, 0.05, size=(architecture.encodings, architecture.qubits, 3)
    )
    readout = rng.normal(0.0, 0.05, size=2 * architecture.qubits - 1)
    return theta.astype(np.float64), readout.astype(np.float64), 0.0


def forward_logits(
    qnode: Any,
    x: np.ndarray,
    theta: np.ndarray,
    readout: np.ndarray,
    bias: float,
) -> np.ndarray:
    from pennylane import numpy as pnp

    outputs = qnode(pnp.asarray(x), pnp.asarray(theta))
    values = pnp.stack(outputs, axis=-1)
    if len(x.shape) == 1:
        values = values[0]
    return np.asarray(values @ readout + bias, dtype=np.float64)


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Labels and probabilities must be aligned and finite")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be binary")
    predicted = p >= threshold
    return {
        "positive_f1": float(f1_score(y, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, predicted)),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
    }
