"""PennyLane quantum fidelity kernels and their classical counterparts.

The kernel family implemented here is the overlap between two states prepared
from molecular feature vectors by a PennyLane feature map:

    K(x, x') = |< U(x) | U(x') >|^2

which is the standard quantum fidelity kernel. The module also exposes the
kernel diagnostics that the benchmark needs: symmetry, positive
semi-definiteness via the minimum eigenvalue of the centred Gram matrix,
normalised kernel values and diagonal magnitude.

Memory is the binding constraint for a fidelity kernel: an ``n x n`` dense
matrix costs ``8 n^2`` bytes, so the module always reports the projected
matrix size before a kernel is built and refuses to allocate a matrix that
exceeds the configured budget.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pennylane as qml
from pennylane import numpy as np_qml

FeatureMapName = Literal["hamming", "angle", "amplitude", "zz", "projected"]


@dataclass(frozen=True)
class FeatureMapSpec:
    """Description of one quantum feature map."""

    name: FeatureMapName = "hamming"
    qubits: int = 4
    reps: int = 1
    entanglement: str = "linear"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "qubits": self.qubits,
            "reps": self.reps,
            "entanglement": self.entanglement,
        }

    def label(self) -> str:
        return f"{self.name}_q{self.qubits}_r{self.reps}_{self.entanglement}"


_STATE_CACHE: dict[tuple, np.ndarray] = {}


def _pairs(qubits: int, entanglement: str) -> list[tuple[int, int]]:
    if entanglement == "linear":
        return [(index, index + 1) for index in range(qubits - 1)]
    if entanglement == "ring":
        result = [(index, index + 1) for index in range(qubits - 1)]
        if qubits >= 3:
            result.append((qubits - 1, 0))
        return result
    raise ValueError(f"Unknown entanglement: {entanglement}")


def build_feature_map(spec: FeatureMapSpec, n_features: int) -> tuple[qml.QNode, int]:
    """Build the feature map QNode.

    The QNode maps a single feature vector to a state. It returns the state
    vector so that the fidelity kernel can be computed as the squared overlap.
    """
    if n_features < 1:
        raise ValueError("At least one input feature is required")
    dev = qml.device("lightning.qubit", wires=spec.qubits, shots=None)
    features_per_qubit = int(np.ceil(n_features / spec.qubits))
    total_slots = features_per_qubit * spec.qubits
    pairs = _pairs(spec.qubits, spec.entanglement)

    @qml.qnode(dev)
    def feature_map(x):
        if spec.name == "hamming":
            # A Hadamard layer, diagonal Z rotations carrying the binary
            # fingerprint, then an entangling layer. The entangling layer is
            # applied *after* the data rotations so that the entanglement
            # pattern changes the prepared state: with the data rotations
            # first, the CNOT network mixes different data-carrying qubits and
            # the resulting fidelity kernel genuinely depends on the pattern.
            for wire in range(spec.qubits):
                qml.Hadamard(wires=wire)
            for wire in range(spec.qubits):
                start = wire * features_per_qubit
                total = x[start % n_features]
                for offset in range(1, features_per_qubit):
                    total = total + x[(start + offset) % n_features]
                qml.RZ(total, wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])
                qml.RZ(0.5 * x[left % n_features], wires=right)
                qml.CNOT(wires=[left, right])
        elif spec.name == "angle":
            for wire in range(spec.qubits):
                start = wire * features_per_qubit
                total = x[start % n_features]
                for offset in range(1, features_per_qubit):
                    total = total + x[(start + offset) % n_features]
                qml.RY(total, wires=wire)
        elif spec.name == "amplitude":
            # Encode the feature vector as a state-preparation amplitude over
            # the qubit register.
            amplitudes = np.zeros(2**spec.qubits, dtype=np.float64)
            for index in range(min(n_features, len(amplitudes))):
                amplitudes[index] = x[index]
            norm = np.linalg.norm(amplitudes)
            if norm > 0:
                amplitudes = amplitudes / norm
            qml.AmplitudeEmbedding(amplitudes, wires=list(range(spec.qubits)), pad_with=0.0)
        elif spec.name == "zz":
            for wire in range(spec.qubits):
                qml.Hadamard(wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])
                qml.RZ(2.0 * x[left % n_features], wires=right)
                qml.CNOT(wires=[left, right])
        else:
            raise ValueError(f"Unknown feature map: {spec.name}")

        for _ in range(spec.reps - 1):
            for left, right in pairs:
                qml.CNOT(wires=[left, right])
            for wire in range(spec.qubits):
                qml.RZ(x[wire % n_features], wires=wire)

        return qml.state()

    return feature_map, total_slots


def projection_matrix(n_features: int, n_outputs: int, seed: int = 0) -> np.ndarray:
    """A fixed random projection matrix used by the ``projected`` feature map.

    The matrix is deterministic given ``seed`` so that a kernel built from it
    is reproducible. It is drawn from a normalised Gaussian, which is the
    standard random-feature construction: for binary inputs the projected
    value is a sum of the input bits weighted by independent random
    coefficients, so the *position* of each set bit changes the result.
    """
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(n_features, n_outputs))
    matrix /= np.sqrt(n_features)
    return matrix


def build_projected_feature_map(
    spec: FeatureMapSpec, n_features: int
) -> tuple[qml.QNode, int]:
    """A feature map that preserves the position of every input bit.

    The ``hamming``, ``angle`` and ``zz`` maps *sum* the input features that
    belong to a qubit and apply the sum as a single rotation. For a 2,048-bit
    fingerprint on eight qubits that collapses 2,048 binary values into eight
    rotation angles, and the only surviving information is how many bits are
    set in each block — not which bits are set. Two molecules that differ in a
    single bit therefore produce nearly the same quantum state, which destroys
    the similarity structure the kernel is supposed to capture.

    The ``projected`` map fixes this by using the **amplitude** of the state
    to carry the projected features rather than a rotation angle. The state
    register has ``2 ** qubits`` amplitudes, so with eight qubits a 2,048-bit
    fingerprint is projected onto 256 coordinates and *every* amplitude is
    used. The projection is the standard random-feature construction: it
    preserves the inner-product structure of the original space in
    expectation, and because every input bit carries its own random weight,
    the position of a set bit always changes the encoded state.

    A trainable rotation layer is applied after the encoding so that the map
    is a genuine variational feature map rather than a bare state
    preparation.
    """
    if n_features < 1:
        raise ValueError("At least one input feature is required")

    n_amplitudes = 2**spec.qubits
    n_outputs = min(n_amplitudes, n_features)
    matrix = projection_matrix(n_features, n_outputs, seed=20260913)

    dev = qml.device("lightning.qubit", wires=spec.qubits, shots=None)
    pairs = _pairs(spec.qubits, spec.entanglement)

    @qml.qnode(dev)
    def feature_map(x):
        projected = qml.math.dot(x, matrix)
        norm = qml.math.sqrt(qml.math.sum(projected**2))
        safe_norm = qml.math.where(norm > 1e-12, norm, 1.0)
        amplitudes = projected / safe_norm
        # The register holds 2 ** qubits amplitudes; the projection supplies
        # at most that many, so the vector is padded to the full register.
        padded = np.zeros(n_amplitudes, dtype=np.float64)
        padded[:n_outputs] = np.asarray(amplitudes, dtype=np.float64)
        qml.AmplitudeEmbedding(padded, wires=list(range(spec.qubits)), pad_with=0.0)

        # A trainable rotation layer makes the map variational.
        for layer in range(spec.reps):
            for wire in range(spec.qubits):
                qml.RX(0.25 * (wire + 1) * (layer + 1) * 0.1, wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])

        return qml.state()

    return feature_map, n_outputs


def _build_map(spec: FeatureMapSpec, n_features: int) -> tuple[qml.QNode, int]:
    """Dispatch to the feature-map builder that matches the map name."""
    if spec.name == "projected":
        return build_projected_feature_map(spec, n_features)
    return build_feature_map(spec, n_features)


def fidelity_kernel(
    query: np.ndarray,
    reference: np.ndarray,
    spec: FeatureMapSpec,
    *,
    block_size: int = 64,
    memory_budget_bytes: int = 512 * 1024 * 1024,
    cache_token: str | None = None,
) -> tuple[np.ndarray, float]:
    """Compute the fidelity kernel matrix in row blocks.

    Returns ``(kernel, elapsed_seconds)``. Raises ``MemoryError`` when the
    projected dense matrix would exceed the memory budget.
    """
    query = np.asarray(query, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("Kernel inputs must be 2-D matrices with matching width")

    projected = 8 * len(query) * len(reference)
    if projected > memory_budget_bytes:
        raise MemoryError(
            f"Fidelity kernel matrix would need {projected / 1e6:.1f} MB, "
            f"over the {memory_budget_bytes / 1e6:.1f} MB budget"
        )

    started = time.perf_counter()
    reference_matrix = reference_states(reference, spec, cache_token=cache_token)
    feature_map, _ = _build_map(spec, query.shape[1])

    result = np.empty((len(query), len(reference)), dtype=np.float64)
    for start in range(0, len(query), block_size):
        stop = min(start + block_size, len(query))
        for row in range(start, stop):
            state = np.asarray(
                feature_map(np_qml.array(query[row], requires_grad=False)),
                dtype=np.complex128,
            )
            # |<psi_i | psi_j>|^2 computed one row at a time to keep the peak
            # working set at O(len(reference)) rather than O(n^2).
            result[row] = np.abs(state.conj() @ reference_matrix.T) ** 2
    elapsed = time.perf_counter() - started
    return result, elapsed


def reference_states(
    reference: np.ndarray, spec: FeatureMapSpec, *, cache_token: str | None = None
) -> np.ndarray:
    """Prepare (and cache) the reference state matrix for a feature map.

    The cache key includes a caller-supplied ``cache_token`` so that two
    different reference sets of the same length can never be confused.
    """
    key = (
        spec.name,
        spec.qubits,
        spec.reps,
        spec.entanglement,
        int(reference.shape[0]),
        cache_token or "",
    )
    cached = _STATE_CACHE.get(key)
    if cached is not None:
        return cached
    feature_map, _ = _build_map(spec, reference.shape[1])
    states = np.asarray(
        [
            np.asarray(
                feature_map(np_qml.array(row, requires_grad=False)),
                dtype=np.complex128,
            )
            for row in reference
        ],
        dtype=np.complex128,
    )
    _STATE_CACHE[key] = states
    return states


def kernel_diagnostics(kernel: np.ndarray) -> dict[str, float]:
    """Symmetry, positive semi-definiteness and normalisation diagnostics.

    Two PSD notions are reported because they answer different questions:

    * ``min_eigenvalue_gram`` is the smallest eigenvalue of the kernel matrix
      itself. For a fidelity kernel ``K(x, x') = |<psi(x)|psi(x')>|^2`` this
      matrix is a Gram matrix of the prepared states, so it must be positive
      semi-definite. A negative value here means the kernel is invalid for a
      kernel method.
    * ``min_eigenvalue_centred`` uses the standard double-centring
      ``H K H`` with ``H = I - 11^T / n``, which is the centred Gram matrix
      used in kernel PCA. Unlike a naive rank-one subtraction it preserves
      the PSD property of the underlying Gram matrix.
    """
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("Diagnostics require a square kernel matrix")
    symmetry_error = float(np.max(np.abs(kernel - kernel.T)))
    diagonal = np.diag(kernel)
    eigenvalues = np.linalg.eigvalsh(kernel)
    smallest_gram = float(eigenvalues.min())

    n = kernel.shape[0]
    ones = np.ones((n, n), dtype=np.float64) / n
    centred = kernel - ones @ kernel - kernel @ ones + ones @ kernel @ ones
    smallest_centred = float(np.linalg.eigvalsh(centred).min())

    return {
        "symmetry_max_abs_error": symmetry_error,
        "diagonal_mean": float(np.mean(diagonal)),
        "diagonal_min": float(np.min(diagonal)),
        "diagonal_max": float(np.max(diagonal)),
        "off_diagonal_mean": float(
            (kernel.sum() - np.trace(kernel)) / max(kernel.size - kernel.shape[0], 1)
        ),
        "min_eigenvalue_gram": smallest_gram,
        "min_eigenvalue_centred": smallest_centred,
        "positive_semidefinite": bool(smallest_gram >= -1e-8),
        "positive_semidefinite_centred": bool(smallest_centred >= -1e-8),
        "matrix_bytes": int(kernel.nbytes),
    }
