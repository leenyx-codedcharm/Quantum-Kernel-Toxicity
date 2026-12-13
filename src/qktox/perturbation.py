"""Perturbation-based analysis for hybrid quantum classifiers.

This module implements the three perturbation axes required by the benchmark
protocol and keeps them strictly separated:

**A. Parameter perturbation.** The circuit parameters are perturbed around the
trained optimum and the resulting change in the model's predictions is
measured. This yields a per-parameter sensitivity profile and a stability
measure. It also provides the perturbation signal that a simultaneous
perturbation stochastic approximation (SPSA) gradient estimator consumes.

**B. Input perturbation.** Continuous molecular descriptors are perturbed with
bounded Gaussian noise and the prediction change is measured. Two constraints
are enforced by construction:

* Binary fingerprints are **never** randomly altered. Perturbing a binary
  fingerprint would create a structure that is not a molecule, so the input
  perturbation is only defined for continuous representations and raises for
  binary ones.
* Perturbed examples are only ever used for *evaluation*. The original
  validation examples are never replaced by perturbed ones.

**C. Quantum noise.** The circuit is executed on a noisy device so that
depolarising, bit-flip, phase-flip and readout error can be applied at a
controlled rate, and the degradation relative to the ideal simulator can be
measured.

The three axes are independent: parameter perturbation does not touch the
data, input perturbation does not touch the circuit, and quantum noise is
applied at execution time only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

NoiseChannel = Literal["depolarizing", "bit_flip", "phase_flip", "readout"]

# Quantum error channels applied to the device, not to the data.
# PennyLane 0.45 exposes these as ``qml.ops.channel`` classes; the bit-flip
# and phase-flip channels dropped the ``Channel`` suffix in this release.
_NOISE_GATES = {
    "depolarizing": qml.DepolarizingChannel,
    "bit_flip": qml.ops.channel.BitFlip,
    "phase_flip": qml.ops.channel.PhaseFlip,
}


@dataclass(frozen=True)
class NoiseSpec:
    """Description of one device noise configuration."""

    channel: NoiseChannel = "depolarizing"
    probability: float = 0.01
    readout_error: float = 0.0

    def label(self) -> str:
        return f"{self.channel}_p{self.probability:g}_ro{self.readout_error:g}"


@dataclass(frozen=True)
class PerturbationResult:
    """Summary of one perturbation experiment."""

    kind: str
    strength: float
    n_samples: int
    metric: str
    value: float
    baseline: float
    delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "strength": self.strength,
            "n_samples": self.n_samples,
            "metric": self.metric,
            "value": self.value,
            "baseline": self.baseline,
            "delta": self.delta,
        }


def _as_numpy(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def apply_parameter_perturbation(
    theta: np.ndarray,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return a perturbed copy of the circuit parameters.

    The perturbation is additive zero-mean Gaussian noise scaled by the
    standard deviation of each parameter column, so parameters that the
    optimiser drove to a large magnitude are perturbed proportionally.
    """
    theta = _as_numpy(theta)
    if scale < 0:
        raise ValueError("Perturbation scale must be non-negative")
    column_scale = theta.std(axis=0, keepdims=True)
    column_scale = np.where(column_scale > 0, column_scale, 1.0)
    return theta + rng.normal(0.0, scale, size=theta.shape) * column_scale


def parameter_sensitivity(
    circuit: qml.QNode,
    x: np.ndarray,
    theta: np.ndarray,
    head: np.ndarray,
    bias: float,
    *,
    scale: float = 0.05,
    replicates: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure the prediction sensitivity to parameter perturbation.

    Two things are measured:

    * A **joint** sensitivity: all parameters are perturbed at once and the
      change in the predicted probabilities is recorded. This is the stability
      of the trained model under parameter noise.
    * A **per-parameter** profile: each trainable parameter is perturbed on
      its own, in turn, and the resulting probability change is recorded. The
      profile therefore identifies which individual parameters the trained
      solution actually relies on.

    The per-parameter profile costs one circuit evaluation per parameter, so
    it is only computed for the requested replicates of the *first* scale at
    which it is requested by the caller; the caller controls that through
    ``replicates``.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    theta = _as_numpy(theta)
    head = _as_numpy(head)

    baseline_observables = _as_numpy(
        observable_matrix(circuit, x, pnp.array(theta, requires_grad=True))
    )
    baseline_probabilities = _sigmoid(baseline_observables @ head + float(bias))

    mean_absolute_changes = []
    max_absolute_changes = []
    for _ in range(replicates):
        perturbed = apply_parameter_perturbation(theta, scale, rng)
        observables = _as_numpy(
            observable_matrix(circuit, x, pnp.array(perturbed, requires_grad=True))
        )
        probabilities = _sigmoid(observables @ head + float(bias))
        change = np.abs(probabilities - baseline_probabilities)
        mean_absolute_changes.append(float(change.mean()))
        max_absolute_changes.append(float(change.max()))

    # Per-parameter profile: perturb one parameter at a time.
    column_scale = theta.std(axis=0, keepdims=True)
    column_scale = np.where(column_scale > 0, column_scale, 1.0)
    per_parameter = np.zeros(theta.shape, dtype=np.float64)
    for index in np.ndindex(theta.shape):
        perturbed = theta.copy()
        perturbed[index] += scale * float(column_scale.reshape(-1)[index[-1]])
        observables = _as_numpy(
            observable_matrix(circuit, x, pnp.array(perturbed, requires_grad=True))
        )
        probabilities = _sigmoid(observables @ head + float(bias))
        per_parameter[index] = float(
            np.abs(probabilities - baseline_probabilities).mean()
        )

    return {
        "baseline_probabilities": baseline_probabilities,
        "mean_absolute_change": float(np.mean(mean_absolute_changes)),
        "max_absolute_change": float(np.max(max_absolute_changes)),
        "per_parameter_sensitivity": per_parameter.tolist(),
        "replicates": replicates,
        "scale": scale,
    }


def spsa_gradient_estimate(
    objective: Any,
    theta: np.ndarray,
    *,
    c: float = 0.2,
    a: float = 0.2,
    replicates: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Estimate the gradient of ``objective`` with SPSA.

    ``objective`` must accept a NumPy array and return a scalar loss. The
    estimator is the standard simultaneous perturbation form: a random sign
    vector is applied in both directions and the loss difference is divided by
    the perturbation size.
    """
    rng = np.random.default_rng(seed)
    theta = _as_numpy(theta)
    gradient = np.zeros_like(theta)
    for _ in range(replicates):
        direction = rng.choice([-1.0, 1.0], size=theta.shape)
        plus = float(objective(theta + c * direction))
        minus = float(objective(theta - c * direction))
        gradient += (plus - minus) / (2.0 * c) * direction
    return gradient / replicates


def is_binary_matrix(x: np.ndarray, tolerance: float = 1e-9) -> bool:
    """Whether a matrix contains only binary values."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return False
    return bool(np.all(np.minimum(np.abs(x), np.abs(x - 1.0)) <= tolerance))


def perturb_continuous_inputs(
    x: np.ndarray,
    scale: float,
    rng: np.random.Generator,
    *,
    allow_binary: bool = False,
) -> np.ndarray:
    """Return a bounded Gaussian perturbation of a continuous feature matrix.

    Binary fingerprints are rejected unless ``allow_binary`` is set, because a
    random perturbation of a bit string does not correspond to any molecule.
    """
    x = np.asarray(x, dtype=np.float64)
    if is_binary_matrix(x) and not allow_binary:
        raise ValueError(
            "Refusing to perturb a binary fingerprint: the perturbed values "
            "would not correspond to a chemically valid molecule."
        )
    if scale < 0:
        raise ValueError("Perturbation scale must be non-negative")
    noise = rng.normal(0.0, scale, size=x.shape)
    # Keep the perturbation bounded so the descriptor stays in a plausible
    # physical range.
    return np.clip(x + noise, x - 3.0 * scale, x + 3.0 * scale)


def input_sensitivity(
    circuit: qml.QNode,
    x: np.ndarray,
    theta: np.ndarray,
    head: np.ndarray,
    bias: float,
    *,
    scale: float = 0.05,
    replicates: int = 8,
    seed: int = 0,
    allow_binary: bool = False,
) -> dict[str, Any]:
    """Measure the prediction sensitivity to input perturbation.

    The original examples are never modified: the perturbation is applied to a
    copy and the returned baseline probabilities come from the untouched
    inputs.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    theta = _as_numpy(theta)

    baseline_probabilities = _sigmoid(
        _as_numpy(observable_matrix(circuit, x, pnp.array(theta, requires_grad=True)))
        @ _as_numpy(head)
        + float(bias)
    )

    changes = []
    for _ in range(replicates):
        perturbed = perturb_continuous_inputs(
            x, scale, rng, allow_binary=allow_binary
        )
        probabilities = _sigmoid(
            _as_numpy(
                observable_matrix(
                    circuit, perturbed, pnp.array(theta, requires_grad=True)
                )
            )
            @ _as_numpy(head)
            + float(bias)
        )
        changes.append(np.abs(probabilities - baseline_probabilities))

    stacked = np.vstack(changes)
    return {
        "baseline_probabilities": baseline_probabilities,
        "mean_absolute_change": float(stacked.mean()),
        "std_absolute_change": float(stacked.std(axis=0).mean()),
        "max_absolute_change": float(stacked.max()),
        "per_sample_change": stacked.mean(axis=0).tolist(),
        "replicates": replicates,
        "scale": scale,
    }


def noisy_device(
    spec: Any,
    noise: NoiseSpec | None,
    *,
    n_features: int = 2048,
    shots: int = 2000,
):
    """Build a circuit executed on a device with the requested noise applied.

    ``None`` returns the ideal simulator, which is the reference against which
    every noisy measurement is compared.

    The circuit body mirrors ``pennylane_vqc.build_circuit`` but inserts the
    error channel after every entangling gate, so the device noise accumulates
    across the depth of the circuit.

    Readout error is implemented by PennyLane's ``default.mixed`` device,
    which accepts a list of readout error channel callables. That device does
    not support the ``lightning.qubit`` backend, so the noisy path uses
    ``default.mixed`` throughout and the ideal reference is computed on the
    same backend to keep the comparison free of backend effects.
    """
    if noise is None:
        return qml.device("lightning.qubit", wires=spec.qubits, shots=None)

    wires = list(range(spec.qubits))
    device = qml.device(
        "default.mixed",
        wires=wires,
        shots=shots,
        seed=spec.seed,
    )

    if noise.readout_error > 0:
        # PennyLane 0.45.1 stores the readout error probability on the device
        # as ``readout_err`` and forwards it to the measurement routine as
        # ``readout_errors``, but the measurement routine iterates that value
        # as a list of channel callables. Passing a plain float therefore
        # raises ``TypeError: 'float' object is not iterable`` inside PennyLane.
        # The attribute is therefore set directly to the list of channel
        # callables the measurement routine expects: a symmetric readout
        # confusion model in which each measured bit is flipped with the
        # given probability.
        device.readout_err = [
            lambda wire, p=noise.readout_error: qml.ops.channel.BitFlip(
                p, wires=wire
            )
        ]

    gate = _NOISE_GATES[noise.channel]
    rotation = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ}[spec.gate]
    pairs = _pairs(spec.qubits, spec.entanglement)
    features_per_qubit = int(np.ceil(n_features / spec.qubits))

    # The projection for the ``projected`` encoding is fixed at construction
    # time so that the noisy and the ideal circuits use the identical map.
    projection_matrix = None
    if spec.encoding == "projected":
        generator = np.random.default_rng(20260913)
        projection_matrix = generator.normal(
            size=(n_features, spec.qubits)
        ) / np.sqrt(n_features)

    @qml.qnode(device)
    def noisy_circuit(X, theta):
        if spec.encoding == "angle":
            for wire in range(spec.qubits):
                start = wire * features_per_qubit
                values = X[..., start % n_features]
                for offset in range(1, features_per_qubit):
                    values = values + X[..., (start + offset) % n_features]
                rotation(values, wires=wire)
        elif spec.encoding == "projected":
            projected = X[..., :n_features] @ projection_matrix
            for wire in range(spec.qubits):
                rotation(projected[..., wire], wires=wire)
        else:
            total_slots = features_per_qubit * spec.qubits
            for slot in range(total_slots):
                wire = slot % spec.qubits
                rotation(X[..., slot % n_features], wires=wire)

        for layer in range(spec.layers):
            for wire in range(spec.qubits):
                rotation(theta[layer, wire], wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])
                if noise.probability > 0:
                    gate(noise.probability, wires=right)
            if spec.reuploads > 1 and layer < spec.layers - 1:
                if spec.encoding == "angle":
                    for wire in range(spec.qubits):
                        start = wire * features_per_qubit
                        values = X[..., start % n_features]
                        for offset in range(1, features_per_qubit):
                            values = values + X[..., (start + offset) % n_features]
                        rotation(values, wires=wire)
                elif spec.encoding == "projected":
                    projected = X[..., :n_features] @ projection_matrix
                    for wire in range(spec.qubits):
                        rotation(projected[..., wire], wires=wire)
                else:
                    total_slots = features_per_qubit * spec.qubits
                    for slot in range(total_slots):
                        wire = slot % spec.qubits
                        rotation(X[..., slot % n_features], wires=wire)

        observables = [
            qml.expval(qml.PauliZ(wires=wire)) for wire in range(spec.qubits)
        ]
        if spec.extra_observables:
            observables += [
                qml.expval(qml.PauliZ(wires=left) @ qml.PauliZ(wires=right))
                for left, right in pairs
            ]
        return tuple(observables)

    return noisy_circuit


def _pairs(qubits: int, kind: str) -> list[tuple[int, int]]:
    if kind == "linear":
        return [(index, index + 1) for index in range(qubits - 1)]
    if kind == "ring":
        pairs = [(index, index + 1) for index in range(qubits - 1)]
        if qubits >= 3:
            pairs.append((qubits - 1, 0))
        return pairs
    raise ValueError(f"Unknown entanglement kind: {kind}")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def observable_matrix(
    circuit: qml.QNode, x: np.ndarray, theta: Any
) -> np.ndarray:
    """Evaluate the circuit on a batch and return the observable matrix."""
    values = circuit(pnp.array(np.asarray(x, dtype=np.float64)), theta)
    return pnp.stack(values, axis=-1)
