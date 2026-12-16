"""Quantum arm: a PennyLane VQC over the identical reduced embeddings.

This module deliberately does **not** implement a new circuit. It reuses
``qktox.pennylane_vqc``, which is the corrected implementation in this
repository, and it inherits the corrections that were measured there:

* the ``multi_projected`` encoding (four independent random projections per
  qubit) instead of the single-projection ``projected`` encoding, which was
  measured to collapse the observable vector and floor the training loss at
  ln(2) for every learning rate and qubit count;
* the ``overlap`` readout, which reads out the squared fidelity against
  reference states prepared from **training** molecules only. It was measured
  to beat the PauliZ ``sigmoid`` readout on both AUROC and F1, and readouts
  must be ranked by validation AUROC rather than by training loss;
* ``diff_method="backprop"`` wherever a QNode returns the state, because
  PennyLane cannot parameter-shift a state-returning circuit.

The quantum arm receives exactly the matrix the reduced classical arm
receives. Nothing is added, and no dimension is dropped: with ``d`` reduced
features and ``q`` qubits the encoding divides the input over the qubit grid so
that every feature reaches at least one gate, and
:func:`verify_input_sensitivity` measures that rather than assuming it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .evaluation import FIXED_THRESHOLD, classification_metrics, select_oof_threshold

#: Encodings that are valid for a low-dimensional input.
#:
#: ``angle`` is legitimate here in a way it was not for a 2048-bit fingerprint:
#: with ``d`` reduced features and ``d`` qubits each qubit receives exactly one
#: feature, so no summation collapse can occur. ``multi_projected`` is the
#: corrected default from the fingerprint experiments and is kept as the
#: primary encoding.
ENCODINGS: tuple[str, ...] = ("multi_projected", "angle")

READOUTS: tuple[str, ...] = ("overlap", "sigmoid")


@dataclass(frozen=True)
class QuantumConfig:
    """One fully specified VQC configuration."""

    qubits: int = 4
    layers: int = 2
    encoding: str = "multi_projected"
    readout: str = "overlap"
    entanglement: str = "linear"
    gate: str = "RY"
    projections_per_qubit: int = 4
    learning_rate: float = 0.1
    epochs: int = 40
    patience: int = 12
    batch_size: int | None = None
    seed: int = 20261216
    device: str = "default.qubit"
    extra_observables: bool = True

    def label(self) -> str:
        return (
            f"q{self.qubits}_l{self.layers}_{self.encoding}"
            f"_p{self.projections_per_qubit}_{self.readout}"
            f"_lr{self.learning_rate:g}_s{self.seed}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "qubits": self.qubits,
            "layers": self.layers,
            "encoding": self.encoding,
            "readout": self.readout,
            "entanglement": self.entanglement,
            "gate": self.gate,
            "projections_per_qubit": self.projections_per_qubit,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "patience": self.patience,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "device": self.device,
            "extra_observables": self.extra_observables,
        }


def build_spec(config: QuantumConfig):
    """Turn a :class:`QuantumConfig` into the repository's ``VQCSpec``."""
    from qktox.pennylane_vqc import VQCSpec

    if config.encoding not in ENCODINGS:
        raise ValueError(
            f"Unknown encoding '{config.encoding}'. Known: {', '.join(ENCODINGS)}"
        )
    if config.readout not in READOUTS:
        raise ValueError(
            f"Unknown readout '{config.readout}'. Known: {', '.join(READOUTS)}"
        )
    return VQCSpec(
        qubits=config.qubits,
        layers=config.layers,
        reuploads=1,
        encoding=config.encoding,
        gate=config.gate,
        entanglement=config.entanglement,
        readout=config.readout,
        optimiser="adam",
        learning_rate=config.learning_rate,
        readout_regularisation=0.0,
        extra_observables=config.extra_observables,
        seed=config.seed,
        projections_per_qubit=config.projections_per_qubit,
        device=config.device,
    )


def train_quantum(
    config: QuantumConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    x_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    heartbeat: Any = None,
) -> dict[str, Any]:
    """Train one VQC on the reduced training features.

    ``x_eval``/``y_eval`` must be a validation partition or an inner
    cross-validation fold, never a test partition. The circuit is fitted on
    ``x_train`` only.
    """
    from qktox.pennylane_vqc import train_vqc

    spec = build_spec(config)
    x = np.asarray(x_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    if x.shape[0] != y.shape[0]:
        raise ValueError("Training features and labels are misaligned")
    if not np.isfinite(x).all():
        raise ValueError("Training features must be finite")

    started = time.perf_counter()
    result = train_vqc(
        spec,
        x,
        y,
        x_eval=None if x_eval is None else np.asarray(x_eval, dtype=np.float64),
        y_eval=None if y_eval is None else np.asarray(y_eval, dtype=np.float64),
        epochs=config.epochs,
        patience=config.patience,
        batch_size=config.batch_size,
        heartbeat=heartbeat,
    )
    result["wall_seconds"] = float(time.perf_counter() - started)
    result["config"] = config.to_dict()
    return result


def predict_quantum(
    config: QuantumConfig,
    result: dict[str, Any],
    x: np.ndarray,
) -> np.ndarray:
    """Predict class-1 probabilities for rows the circuit has not trained on."""
    import pennylane as qml
    from pennylane import numpy as pnp

    from qktox.pennylane_vqc import (
        build_circuit,
        build_state_circuit,
        initialise_parameters,
        observable_matrix,
        overlap_features,
        select_reference_states,
        sigmoid,
        _initial_theta,
    )

    spec = build_spec(config)
    matrix = np.asarray(x, dtype=np.float64)
    theta = result["parameters"]["theta"]
    head = result["parameters"]["head"]
    bias = result["parameters"]["bias"]

    if config.readout == "overlap":
        circuit, n_parameters, _, _ = build_state_circuit(spec, matrix.shape[1])
        reference_theta = _initial_theta(spec, n_parameters)
        reference_features = result.get("reference_features")
        if reference_features is None:
            raise RuntimeError(
                "An overlap-readout result must carry its training reference "
                "features so that predictions use the same references"
            )
        reference_rows = []
        for row in reference_features:
            prepared = circuit(
                np.asarray(row, dtype=np.float64)[None, :], reference_theta
            )
            reference_rows.append(
                np.asarray(prepared, dtype=np.complex128).reshape(-1)
            )
        reference_states = np.asarray(reference_rows, dtype=np.complex128)
        features = overlap_features(circuit, theta, matrix, reference_states)
    else:
        circuit, _, _, _ = build_circuit(spec, matrix.shape[1])
        features = observable_matrix(circuit, matrix, theta)

    logits = np.dot(np.asarray(features, dtype=np.float64), head) + float(bias)
    return np.asarray(sigmoid(logits), dtype=np.float64)


def verify_gradients(
    config: QuantumConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_samples: int = 32,
) -> dict[str, Any]:
    """Measure that the circuit parameters actually receive gradient.

    This is the regression test for the zero-gradient defect that was
    diagnosed in this repository's earlier VQC work. A circuit whose readout
    discards the input, or whose parameters are detached from the loss, would
    report an all-zero gradient and would silently train to the base rate.
    """
    import pennylane as qml
    from pennylane import numpy as pnp

    from qktox.pennylane_vqc import (
        build_circuit,
        build_state_circuit,
        initialise_parameters,
        observable_matrix,
        overlap_features,
        select_reference_states,
        sigmoid,
        _initial_theta,
    )

    spec = build_spec(config)
    x = np.asarray(x_train, dtype=np.float64)[:n_samples]
    y = np.asarray(y_train, dtype=np.float64)[:n_samples]
    if len(x) < 2:
        raise ValueError("Gradient check needs at least two samples")

    if config.readout == "overlap":
        circuit, n_parameters, _, _ = build_state_circuit(spec, x.shape[1])
        reference_theta = _initial_theta(spec, n_parameters)
        reference_features = select_reference_states(
            spec, x, y, n_references=8, theta=reference_theta
        )
        reference_rows = []
        for row in reference_features:
            prepared = circuit(
                np.asarray(row, dtype=np.float64)[None, :], reference_theta
            )
            reference_rows.append(
                np.asarray(prepared, dtype=np.complex128).reshape(-1)
            )
        reference_states = np.asarray(reference_rows, dtype=np.complex128)
        n_observables = int(reference_states.shape[0])
        feature_fn = lambda batch, th: overlap_features(
            circuit, th, batch, reference_states
        )
    else:
        circuit, n_parameters, n_observables, _ = build_circuit(spec, x.shape[1])
        feature_fn = lambda batch, th: observable_matrix(circuit, batch, th)

    theta, head, bias = initialise_parameters(spec, n_parameters, n_observables)

    def loss_fn(th: Any, hd: Any, bs: Any) -> Any:
        features = feature_fn(x, th)
        logits = pnp.dot(features, hd) + bs
        probabilities = sigmoid(logits)
        eps = 1e-7
        return -pnp.mean(
            y * pnp.log(probabilities + eps)
            + (1 - y) * pnp.log(1 - probabilities + eps)
        )

    loss_value = float(loss_fn(theta, head, bias))
    # PennyLane 0.45 dropped ``argnum`` in favour of ``argnums``, and its
    # ``grad`` transform only accepts a real scalar output. A scalar loss
    # differentiated with ``jacobian`` is the supported equivalent: the
    # Jacobian of a scalar is the gradient, with a leading axis of size one
    # that is squeezed away here.
    raw = qml.jacobian(loss_fn, argnums=[0, 1, 2])(theta, head, bias)
    theta_grad = np.asarray(raw[0], dtype=np.float64).reshape(theta.shape)
    head_grad = np.asarray(raw[1], dtype=np.float64).reshape(head.shape)
    bias_grad = np.asarray(raw[2], dtype=np.float64).reshape(-1)[0]

    nonzero_theta = int((np.abs(theta_grad) > 1e-12).sum())
    nonzero_head = int((np.abs(head_grad) > 1e-12).sum())
    return {
        "readout": config.readout,
        "encoding": config.encoding,
        "qubits": config.qubits,
        "layers": config.layers,
        "n_samples": int(len(x)),
        "loss_at_initialisation": loss_value,
        "theta_gradient_abs_max": float(np.abs(theta_grad).max()),
        "theta_gradient_nonzero": nonzero_theta,
        "theta_parameter_count": int(theta_grad.size),
        "head_gradient_abs_max": float(np.abs(head_grad).max()),
        "head_gradient_nonzero": nonzero_head,
        "bias_gradient": float(bias_grad),
        "all_parameters_receive_gradient": bool(
            nonzero_theta == theta_grad.size and nonzero_head == head_grad.size
        ),
    }


def verify_input_sensitivity(
    config: QuantumConfig,
    x_reference: np.ndarray,
    *,
    n_rows: int = 16,
    epsilon: float = 1e-3,
) -> dict[str, Any]:
    """Confirm that every reduced input dimension changes the circuit output.

    Each feature is perturbed in turn and the change in the readout features is
    measured. A dimension that produces no change is a dimension the circuit
    is silently discarding, which would break the matched comparison.
    """
    import pennylane as qml
    from pennylane import numpy as pnp

    from qktox.pennylane_vqc import (
        build_circuit,
        build_state_circuit,
        observable_matrix,
        overlap_features,
        _initial_theta,
    )

    spec = build_spec(config)
    x = np.asarray(x_reference, dtype=np.float64)[:n_rows]
    n_features = x.shape[1]

    if config.readout == "overlap":
        circuit, n_parameters, _, _ = build_state_circuit(spec, n_features)
        theta = _initial_theta(spec, n_parameters)
        base_states = np.asarray(
            circuit(pnp.array(x), theta), dtype=np.complex128
        ).reshape(len(x), -1)
        del base_states
        reference_states = np.asarray(
            circuit(pnp.array(x[: min(8, len(x))]), theta), dtype=np.complex128
        ).reshape(min(8, len(x)), -1)
        feature_fn = lambda batch: overlap_features(
            circuit, theta, batch, reference_states
        )
    else:
        circuit, _, _, _ = build_circuit(spec, n_features)
        theta = _initial_theta(spec, spec.layers * spec.qubits)
        feature_fn = lambda batch: observable_matrix(circuit, batch, theta)

    base = np.asarray(feature_fn(x), dtype=np.float64)
    per_dimension: list[dict[str, Any]] = []
    for column in range(n_features):
        perturbed = x.copy()
        perturbed[:, column] += epsilon
        moved = np.asarray(feature_fn(perturbed), dtype=np.float64)
        delta = float(np.abs(moved - base).max())
        per_dimension.append(
            {
                "dimension": int(column),
                "max_abs_change": delta,
                "influences_circuit": bool(delta > 1e-12),
            }
        )
    return {
        "n_features": int(n_features),
        "n_rows": int(len(x)),
        "epsilon": float(epsilon),
        "per_dimension": per_dimension,
        "all_dimensions_influence_circuit": all(
            row["influences_circuit"] for row in per_dimension
        ),
        "min_max_abs_change": float(
            min(row["max_abs_change"] for row in per_dimension)
        ),
    }


def quantum_oof_probabilities(
    config: QuantumConfig,
    x: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Training-side out-of-fold probabilities from the quantum model.

    Each fold fits its own circuit on that fold's training rows and selects
    its own reference states from those rows only, so no molecule ever
    influences the prediction made about itself.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    out = np.full(len(y), np.nan, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        result = train_quantum(
            config,
            x[train_indices],
            y[train_indices],
            x_eval=x[validation_indices],
            y_eval=y[validation_indices],
        )
        probabilities = predict_quantum(config, result, x[validation_indices])
        out[validation_indices] = probabilities
        fold_records.append(
            {
                "fold": int(fold_number),
                "n_train": int(len(train_indices)),
                "n_validation": int(len(validation_indices)),
                "epochs_run": int(result["epochs_run"]),
                "best_epoch": int(result["best_epoch"]),
                "final_train_loss": float(result["final_train_loss"]),
                "wall_seconds": float(result["wall_seconds"]),
                # The per-epoch record is kept so that the training-history
                # deliverable can show the inner-fold early-stopping curve, not
                # only the curve of the final model.
                "history": result["history"],
            }
        )
    if np.isnan(out).any():
        raise RuntimeError("Quantum OOF predictions do not cover every molecule")
    return out, fold_records


def evaluate_quantum(
    config: QuantumConfig,
    result: dict[str, Any],
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    oof_labels: np.ndarray | None = None,
    oof_probabilities: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Score one trained circuit at the fixed and OOF-selected thresholds.

    Returns the metric row and the validation probabilities it was scored on,
    so that a caller can write the predictions without recomputing them.
    """
    probabilities = predict_quantum(config, result, x_validation)
    fixed = classification_metrics(
        y_validation, probabilities, threshold=FIXED_THRESHOLD
    )
    row: dict[str, Any] = {
        "model": f"vqc_{config.label()}",
        "feature_regime": "reduced",
        "representation": f"smiles_bert_reduced_{x_validation.shape[1]}d",
        "seed": config.seed,
        "qubits": config.qubits,
        "layers": config.layers,
        "encoding": config.encoding,
        "readout": config.readout,
        "projections_per_qubit": config.projections_per_qubit,
        "optimizer": "adam",
        "learning_rate": config.learning_rate,
        "epochs_completed": int(result["epochs_run"]),
        "best_epoch": int(result["best_epoch"]),
        "batch_size": config.batch_size,
        "trainable_parameters": int(result["n_parameters"])
        + int(result["n_observables"])
        + 1,
        "circuit_parameters": int(result["n_parameters"]),
        "readout_features": int(result["n_observables"]),
        "fit_seconds": float(result["wall_seconds"]),
        "final_train_loss": float(result["final_train_loss"]),
        "train_molecule_count": int(result["n_train"]),
        "validation_molecule_count": int(len(y_validation)),
        "n_features": int(x_validation.shape[1]),
        "threshold_policy": "fixed_0.50",
        **{
            key: value
            for key, value in fixed.items()
            if key != "confusion_matrix"
        },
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
    return row, probabilities
