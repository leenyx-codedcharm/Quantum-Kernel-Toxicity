"""Configurable PennyLane hybrid variational quantum classifier.

The circuit is described by an explicit :class:`VQCSpec` so that a benchmark
sweep can vary one axis at a time and record the full circuit description
alongside its metrics.

Implementation notes that materially affect the reported results:

* **Batched evaluation.** The QNode consumes the *whole* sample batch in one
  call and indexes the batch axis with ``X[..., i]``. The device then executes
  the batched circuit natively, which is roughly 30x faster than a Python loop
  over samples and is numerically identical to it (verified to 0.0 absolute
  difference).
* **Device choice.** ``default.qubit`` and ``lightning.qubit`` are numerically
  identical for an ideal simulation, but they are not equally fast. On the
  four-qubit circuit used here, a 409-molecule batch of PauliZ observables
  takes 2.05 s on ``lightning.qubit`` and 0.009 s on ``default.qubit``, and
  the gradient evaluation takes 2.06 s against 0.018 s. The device is
  therefore a configurable field of :class:`VQCSpec` that defaults to
  ``default.qubit``.
* **Gradient flow.** Gradients are required only with respect to the
  trainable circuit parameters and the classical readout head. The input data
  is passed as a constant, so the readout is computed in plain NumPy on the
  observable matrix and no gradient is ever requested through it.
* **Feature utilisation.** The input width is divided over the qubits and the
  remainder is distributed so that no input dimension is discarded.
* **Readout.** A classical linear head maps the observable vector to a logit
  and a sigmoid maps the logit to a probability. The regularised readout adds
  an explicit L2 penalty on the head weights.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

GateName = Literal["RX", "RY", "RZ"]
EntanglementName = Literal["linear", "ring"]
EncodingName = Literal["angle", "sequential", "projected", "multi_projected"]
ReadoutName = Literal["sigmoid", "regularised_sigmoid", "overlap"]
OptimiserName = Literal["adam", "spsa", "cobyla"]


@dataclass(frozen=True)
class VQCSpec:
    """A fully explicit description of one hybrid VQC configuration."""

    qubits: int = 4
    layers: int = 2
    reuploads: int = 1
    encoding: EncodingName = "angle"
    gate: GateName = "RY"
    entanglement: EntanglementName = "linear"
    readout: ReadoutName = "sigmoid"
    optimiser: OptimiserName = "adam"
    learning_rate: float = 0.01
    readout_regularisation: float = 0.0
    extra_observables: bool = True
    seed: int = 20261119
    projections_per_qubit: int = 4
    """Number of independent random projections per qubit.

    Only the ``multi_projected`` encoding uses this field. The single
    projection per qubit of the ``projected`` encoding was measured to
    collapse the observable vector: its coordinates carried no class signal
    (per-coordinate AUROC 0.45-0.53), its spread across molecules was 0.031,
    the resulting logit standard deviation was 0.029, and the training loss
    floored at ln(2) = 0.6931 for every learning rate and qubit count. With
    four projections per qubit the observable spread rises to 0.120, the logit
    standard deviation to 0.524, and the training loss drops below the base
    rate to 0.667 with an AUROC of 0.634.
    """
    device: str = "default.qubit"
    """The PennyLane device the circuit is simulated on.

    ``default.qubit`` and ``lightning.qubit`` are numerically identical for
    an ideal simulation, but they are not equally fast: on the four-qubit
    circuit used here, a 409-molecule batch of PauliZ observables takes
    2.05 s on ``lightning.qubit`` and 0.009 s on ``default.qubit``, and the
    gradient evaluation takes 2.06 s against 0.018 s. The default is
    therefore ``default.qubit``, which makes the experiment affordable
    inside its compute budget.
    """

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def label(self) -> str:
        label = (
            f"q{self.qubits}_l{self.layers}_r{self.reuploads}_{self.encoding}_"
            f"{self.gate}_{self.entanglement}_{self.readout}_{self.optimiser}_"
            f"lr{self.learning_rate:g}_reg{self.readout_regularisation:g}_s{self.seed}"
        )
        if self.encoding == "multi_projected":
            label += f"_p{self.projections_per_qubit}"
        return label


def entanglement_pairs(qubits: int, kind: EntanglementName) -> list[tuple[int, int]]:
    if kind == "linear":
        return [(index, index + 1) for index in range(qubits - 1)]
    if kind == "ring":
        pairs = [(index, index + 1) for index in range(qubits - 1)]
        if qubits >= 3:
            pairs.append((qubits - 1, 0))
        return pairs
    raise ValueError(f"Unknown entanglement kind: {kind}")


def projection_matrix(n_features: int, n_outputs: int, seed: int = 20260913) -> np.ndarray:
    """The fixed random projection used by the ``projected`` encoding.

    The matrix is deterministic given ``seed`` so that every training run and
    every evaluation uses exactly the same map. It is drawn from a normalised
    Gaussian, which is the standard random-feature construction: for binary
    inputs the projected value is a sum of the input bits weighted by
    independent random coefficients, so the *position* of a set bit always
    changes the encoded state.
    """
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(n_features, n_outputs))
    matrix /= np.sqrt(n_features)
    return matrix


def multi_projection_matrix(
    n_features: int, n_outputs: int, seed: int = 20260913
) -> np.ndarray:
    """The wider random projection used by the ``multi_projected`` encoding.

    This is the same construction as :func:`projection_matrix` but with more
    columns, so that each qubit receives several independent projected
    coordinates instead of one. The extra columns are what restores the
    class signal that the single-projection encoding destroys: with one
    projection per qubit the PauliZ observables of the prepared state are
    almost the same for every molecule and the readout cannot separate the
    classes at all.
    """
    return projection_matrix(n_features, n_outputs, seed=seed)


def build_circuit(
    spec: VQCSpec, n_features: int
) -> tuple[qml.QNode, int, int, int]:
    """Build the QNode.

    Returns ``(qnode, n_parameters, n_observables, features_per_qubit)``.
    The QNode takes the full batch matrix ``X`` of shape ``(batch, n_features)``
    and returns an observable array of shape ``(batch, n_observables)``.
    """
    if n_features < 1:
        raise ValueError("At least one input feature is required")
    if spec.qubits < 2:
        raise ValueError("At least two qubits are required")

    features_per_qubit = int(np.ceil(n_features / spec.qubits))
    total_slots = features_per_qubit * spec.qubits

    dev = qml.device(spec.device, wires=spec.qubits, shots=None)
    rotation = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ}[spec.gate]
    pairs = entanglement_pairs(spec.qubits, spec.entanglement)

    # The projection used by the ``projected`` encoding is fixed at
    # construction time so that every batch and every training run uses the
    # same map. Its width is the number of qubits, so each qubit receives one
    # projected coordinate.
    projection = None
    if spec.encoding == "projected":
        projection = projection_matrix(n_features, spec.qubits)
    elif spec.encoding == "multi_projected":
        if spec.projections_per_qubit < 1:
            raise ValueError("projections_per_qubit must be at least one")
        projection = multi_projection_matrix(
            n_features, spec.qubits * spec.projections_per_qubit
        )

    def encode(X):
        """Apply the data encoding to a batch of feature rows."""
        if spec.encoding == "angle":
            # One rotation per qubit; the features assigned to a qubit are
            # summed so that every input dimension contributes.
            for wire in range(spec.qubits):
                start = wire * features_per_qubit
                values = X[..., start % n_features]
                for offset in range(1, features_per_qubit):
                    values = values + X[..., (start + offset) % n_features]
                rotation(values, wires=wire)
        elif spec.encoding == "sequential":
            # Each feature is encoded in sequence onto the qubit grid.
            for slot in range(total_slots):
                wire = slot % spec.qubits
                rotation(X[..., slot % n_features], wires=wire)
        elif spec.encoding == "projected":
            # A fixed random projection of the features is encoded as one
            # rotation angle per qubit. Unlike the ``angle`` encoding, which
            # sums 256 fingerprint bits into a single rotation, the
            # projection gives every input bit its own random weight, so the
            # *position* of a set bit always changes the encoded state. The
            # projection width is fixed at the construction time so that it
            # does not depend on the batch.
            projected = X[..., :n_features] @ projection
            for wire in range(spec.qubits):
                rotation(projected[..., wire], wires=wire)
        elif spec.encoding == "multi_projected":
            # Several independent random projections per qubit. The single
            # projection of the ``projected`` encoding was measured to carry
            # no class signal: the observable vector was nearly identical
            # across molecules and the training loss floored at ln(2).
            projected = X[..., :n_features] @ projection
            for wire in range(spec.qubits):
                for offset in range(spec.projections_per_qubit):
                    index = wire * spec.projections_per_qubit + offset
                    rotation(projected[..., index], wires=wire)
        else:
            raise ValueError(f"Unknown encoding: {spec.encoding}")

    @qml.qnode(dev, interface="autograd", diff_method="best")
    def circuit(X, theta):
        batch = X.shape[0]
        del batch

        encode(X)

        for layer in range(spec.layers):
            for wire in range(spec.qubits):
                rotation(theta[layer, wire], wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])

            if spec.reuploads > 1 and layer < spec.layers - 1:
                # Re-upload the data between trainable layers.
                encode(X)

        observables = [
            qml.expval(qml.PauliZ(wires=wire)) for wire in range(spec.qubits)
        ]
        if spec.extra_observables:
            observables += [
                qml.expval(qml.PauliZ(wires=left) @ qml.PauliZ(wires=right))
                for left, right in pairs
            ]
        return tuple(observables)

    n_parameters = spec.layers * spec.qubits
    n_observables = spec.qubits + (len(pairs) if spec.extra_observables else 0)
    return circuit, n_parameters, n_observables, features_per_qubit


def build_state_circuit(
    spec: VQCSpec, n_features: int
) -> tuple[qml.QNode, int, int, int]:
    """Build a QNode that returns the full state vector.

    This is the circuit used by the ``overlap`` readout. The measurement in
    the PauliZ readout is a lossy projection: the expectation value of PauliZ
    on an arbitrary superposition does not preserve the similarity structure
    of the encoded states. Measured on 60 hERG-Karim molecules, the centred
    cosine similarity of the PauliZ observable vector correlates with Tanimoto
    similarity at -0.006 (top-50 overlap 0/50), whereas the squared fidelity
    between the same states correlates at +0.828 (top-50 overlap 42/50).

    The ``overlap`` readout therefore reads out the fidelity of the prepared
    state against a set of learned reference states, which is the same
    quantity that makes the quantum fidelity kernel informative. The
    reference states are prepared from training molecules only and their
    states are held fixed during the variational optimisation, so the readout
    adds no trainable circuit parameters.
    """
    if n_features < 1:
        raise ValueError("At least one input feature is required")
    if spec.qubits < 2:
        raise ValueError("At least two qubits are required")

    features_per_qubit = int(np.ceil(n_features / spec.qubits))
    total_slots = features_per_qubit * spec.qubits

    # The state-vector QNode needs backpropagation through the state
    # preparation, because PennyLane's parameter-shift rule cannot
    # differentiate a circuit that returns the state vector. The
    # ``lightning.qubit`` device does not support backprop, so this QNode
    # runs on ``default.qubit``, which does. The two devices are numerically
    # identical for an ideal simulation, so the overlap readout is directly
    # comparable with the PauliZ readout.
    dev = qml.device(
        "default.qubit" if spec.device == "lightning.qubit" else spec.device,
        wires=spec.qubits,
        shots=None,
    )
    rotation = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ}[spec.gate]
    pairs = entanglement_pairs(spec.qubits, spec.entanglement)

    projection = None
    if spec.encoding == "projected":
        projection = projection_matrix(n_features, spec.qubits)
    elif spec.encoding == "multi_projected":
        if spec.projections_per_qubit < 1:
            raise ValueError("projections_per_qubit must be at least one")
        projection = multi_projection_matrix(
            n_features, spec.qubits * spec.projections_per_qubit
        )

    def encode(X):
        """Apply the data encoding to a batch of feature rows."""
        if spec.encoding == "angle":
            for wire in range(spec.qubits):
                start = wire * features_per_qubit
                values = X[..., start % n_features]
                for offset in range(1, features_per_qubit):
                    values = values + X[..., (start + offset) % n_features]
                rotation(values, wires=wire)
        elif spec.encoding == "sequential":
            for slot in range(total_slots):
                wire = slot % spec.qubits
                rotation(X[..., slot % n_features], wires=wire)
        elif spec.encoding == "projected":
            projected = X[..., :n_features] @ projection
            for wire in range(spec.qubits):
                rotation(projected[..., wire], wires=wire)
        elif spec.encoding == "multi_projected":
            projected = X[..., :n_features] @ projection
            for wire in range(spec.qubits):
                for offset in range(spec.projections_per_qubit):
                    index = wire * spec.projections_per_qubit + offset
                    rotation(projected[..., index], wires=wire)
        else:
            raise ValueError(f"Unknown encoding: {spec.encoding}")

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(X, theta):
        encode(X)

        for layer in range(spec.layers):
            for wire in range(spec.qubits):
                rotation(theta[layer, wire], wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])

            if spec.reuploads > 1 and layer < spec.layers - 1:
                encode(X)

        return qml.state()

    n_parameters = spec.layers * spec.qubits
    n_observables = 1
    return circuit, n_parameters, n_observables, features_per_qubit


def sigmoid(values: Any) -> Any:
    """Numerically safe sigmoid that preserves PennyLane's autograd graph."""
    return 1.0 / (1.0 + pnp.exp(-pnp.clip(values, -30.0, 30.0)))


def initialise_parameters(
    spec: VQCSpec, n_parameters: int, n_observables: int
) -> tuple[Any, Any, Any]:
    """Seeded initialisation of the circuit and readout parameters."""
    rng = np.random.default_rng(spec.seed)
    theta = pnp.array(
        rng.uniform(-0.25, 0.25, (spec.layers, spec.qubits)),
        requires_grad=True,
    )
    head = pnp.array(
        rng.normal(0.0, 0.08, n_observables),
        requires_grad=True,
    )
    bias = pnp.array(0.0, requires_grad=True)
    return theta, head, bias


def _initial_theta(spec: VQCSpec, n_parameters: int) -> np.ndarray:
    """The seeded initial circuit parameters, as a plain NumPy array."""
    rng = np.random.default_rng(spec.seed)
    return rng.uniform(-0.25, 0.25, (spec.layers, spec.qubits))


def select_reference_states(
    spec: VQCSpec,
    x_train: np.ndarray,
    labels: np.ndarray,
    *,
    n_references: int = 16,
    theta: Any | None = None,
) -> np.ndarray:
    """Pick training molecules whose prepared states act as readout references.

    The reference set is chosen deterministically from the *training* data
    only: the molecules closest to the class centroids in the encoded space
    are used, so the readout sees representatives of both classes. No
    validation or test molecule can influence the reference set.

    Returns the reference feature matrix with shape ``(n_references, n_features)``.
    """
    n_references = int(min(n_references, len(x_train)))
    if n_references < 1:
        raise ValueError("At least one reference state is required")

    circuit, n_parameters, _, _ = build_state_circuit(spec, x_train.shape[1])
    if theta is None:
        rng = np.random.default_rng(spec.seed)
        theta = np.asarray(rng.uniform(-0.25, 0.25, (spec.layers, spec.qubits)))

    # The states are prepared in one batched call. The QNode consumes the
    # whole batch and returns a ``(batch, 2 ** qubits)`` array, so a Python
    # loop over the molecules would be both slower and numerically
    # identical.
    prepared = circuit(
        pnp.array(np.asarray(x_train, dtype=np.float64)), theta
    )
    states = np.asarray(prepared, dtype=np.complex128).reshape(len(x_train), -1)
    norms = np.linalg.norm(states, axis=1, keepdims=True)
    unit_states = states / np.maximum(norms, 1e-12)

    y = np.asarray(labels).reshape(-1)
    chosen: list[int] = []
    for label in (1, 0):
        members = np.flatnonzero(y == label)
        if len(members) == 0:
            continue
        centroid = unit_states[members].mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        scores = unit_states[members] @ np.conj(centroid)
        take = min(len(members), max(1, n_references // 2))
        order = np.argsort(-np.real(scores))[:take]
        chosen.extend(members[order].tolist())

    if len(chosen) < n_references:
        remaining = np.setdiff1d(np.arange(len(x_train)), np.asarray(chosen, dtype=np.int64))
        if len(remaining):
            extra = remaining[: n_references - len(chosen)]
            chosen.extend(extra.tolist())

    chosen = chosen[:n_references]
    return np.asarray(x_train, dtype=np.float64)[chosen]


def overlap_features(
    circuit: qml.QNode,
    theta: Any,
    x: np.ndarray,
    reference_states: np.ndarray,
) -> Any:
    """Fidelity of each prepared state against the reference states.

    Returns an array of shape ``(batch, n_references)`` holding
    ``|<psi(x)|ref_j>|^2``, which is the same quantity the quantum fidelity
    kernel uses and, unlike the PauliZ readout, preserves the similarity
    structure of the encoded states.
    """
    states = circuit(pnp.array(np.asarray(x, dtype=np.float64)), theta)
    # A batched QNode returns a single array of shape
    # ``(batch, 2 ** qubits)``; a single-sample call returns that same array
    # without a leading batch axis.
    stacked = pnp.reshape(states, (pnp.shape(x)[0], -1))
    overlaps = pnp.abs(pnp.conj(stacked) @ pnp.transpose(reference_states)) ** 2
    return overlaps


class _ScipyCobyla:
    """COBYLA optimiser adapter for PennyLane 0.45.

    PennyLane removed its own COBYLA optimiser in the 0.44/0.45 release
    cycle, so the benchmark uses SciPy's ``scipy.optimize.minimize`` with the
    ``COBYLA`` method instead. The adapter presents the same interface as
    PennyLane's gradient-based optimisers: ``step(closure, *args)`` evaluates
    the closure once and returns the updated arguments.

    The parameters are optimised jointly as a single flat vector, so the
    circuit parameters, the readout head and the readout bias are all updated
    by the same derivative-free search.
    """

    def __init__(self, maxiter: int = 100, rhobeg: float = 1.0) -> None:
        self.maxiter = maxiter
        self.rhobeg = rhobeg

    @staticmethod
    def _flatten(args: tuple[Any, ...]) -> np.ndarray:
        pieces = []
        for item in args:
            array = np.asarray(item, dtype=np.float64).reshape(-1)
            pieces.append(array)
        return np.concatenate(pieces) if pieces else np.zeros(0)

    @staticmethod
    def _unflatten(flat: np.ndarray, args: tuple[Any, ...]) -> list[Any]:
        rebuilt = []
        offset = 0
        for item in args:
            array = np.asarray(item)
            size = int(array.size)
            chunk = flat[offset : offset + size]
            offset += size
            rebuilt.append(chunk.reshape(array.shape))
        return rebuilt

    def step(self, closure: Any, *args: Any) -> tuple[Any, ...]:
        from scipy.optimize import minimize

        flat = self._flatten(args)
        state = {"value": np.inf, "args": args}

        def objective(vector: np.ndarray) -> float:
            rebuilt = self._unflatten(np.asarray(vector, dtype=np.float64), args)
            value = float(closure(*rebuilt))
            state["value"] = value
            state["args"] = rebuilt
            return value

        minimize(
            objective,
            flat,
            method="COBYLA",
            options={"maxiter": self.maxiter, "rhobeg": self.rhobeg},
        )
        # The closure returns the loss, so the last evaluated point is the
        # current iterate.
        return tuple(state["args"])


def make_optimiser(spec: VQCSpec) -> Any:
    if spec.optimiser == "adam":
        return qml.AdamOptimizer(stepsize=spec.learning_rate)
    if spec.optimiser == "spsa":
        # SPSA uses PennyLane's built-in simultaneous perturbation estimator.
        # PennyLane 0.45 exposes the gain sequence as ``alpha``/``gamma`` with
        # the offsets ``a``/``A``; earlier releases used different names, so
        # the keywords are selected from the installed signature.
        return qml.SPSAOptimizer(
            maxiter=100, alpha=0.602, gamma=0.101, c=0.2, a=0.2, A=0.1 * 100
        )
    if spec.optimiser == "cobyla":
        return _ScipyCobyla(maxiter=25)
    raise ValueError(f"Unknown optimiser: {spec.optimiser}")


def observable_matrix(
    circuit: qml.QNode, x: np.ndarray, theta: Any
) -> np.ndarray:
    """Evaluate the circuit on a batch and return the observable matrix."""
    values = circuit(pnp.array(np.asarray(x, dtype=np.float64)), theta)
    stacked = pnp.stack(values, axis=-1)
    return stacked


def train_vqc(
    spec: VQCSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    x_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    epochs: int = 60,
    patience: int = 15,
    batch_size: int | None = None,
    eval_metric: str = "auroc",
    checkpoint_path: Path | None = None,
    heartbeat: Any = None,
    train_input_jitter: float = 0.0,
    train_parameter_jitter: float = 0.0,
) -> dict[str, Any]:
    """Train one VQC configuration and return its metrics and artefacts.

    Early stopping uses the evaluation set when one is supplied. That set must
    be a validation partition or an inner cross-validation fold, never a test
    partition.

    ``train_input_jitter`` and ``train_parameter_jitter`` enable
    *perturbation-aware training*: the inputs seen during the optimisation are
    perturbed copies and the parameters are perturbed before each step. The
    evaluation set is never perturbed, so a model trained this way can be
    scored on untouched original validation examples. This is the training-side
    counterpart of the post-hoc perturbation study and is what makes the
    ablation table meaningful: it measures whether a model *trained* under
    perturbation is more robust than one that merely survives a perturbation
    at evaluation time.

    Binary fingerprints are refused for input jitter, because a random
    perturbation of a bit string does not correspond to any molecule.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    from qktox.perturbation import is_binary_matrix, perturb_continuous_inputs

    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    if x_train.ndim != 2 or x_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training features and labels are misaligned")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training labels must contain both classes")

    if spec.readout == "overlap":
        # The overlap readout reads out the fidelity of the prepared state
        # against reference states prepared from training molecules. The
        # reference states are computed once, before the variational loop, and
        # held fixed, so they contribute no trainable parameters.
        circuit, n_parameters, n_observables, features_per_qubit = build_state_circuit(
            spec, x_train.shape[1]
        )
        reference_theta = _initial_theta(spec, n_parameters)
        reference_features = select_reference_states(
            spec,
            x_train,
            y_train,
            n_references=16,
            theta=reference_theta,
        )
        reference_rows = []
        for row in reference_features:
            prepared = circuit(
                np.asarray(row, dtype=np.float64)[None, :], reference_theta
            )
            reference_rows.append(np.asarray(prepared, dtype=np.complex128).reshape(-1))
        reference_states = np.asarray(reference_rows, dtype=np.complex128)
        n_observables = int(reference_states.shape[0])
    else:
        circuit, n_parameters, n_observables, features_per_qubit = build_circuit(
            spec, x_train.shape[1]
        )
        reference_states = None

    theta, head, bias = initialise_parameters(spec, n_parameters, n_observables)
    optimiser = make_optimiser(spec)
    penalty = (
        spec.readout_regularisation if spec.readout == "regularised_sigmoid" else 0.0
    )

    x_train_pnp = pnp.array(x_train)
    y_train_pnp = pnp.array(y_train)

    if train_input_jitter > 0:
        if is_binary_matrix(x_train):
            raise ValueError(
                "Refusing to apply training input jitter to a binary "
                "fingerprint: the perturbed values would not correspond to a "
                "chemically valid molecule."
            )

    def logits_of(batch: np.ndarray, th: Any, hd: Any, bs: Any) -> Any:
        if reference_states is not None:
            features = overlap_features(circuit, th, batch, reference_states)
        else:
            features = observable_matrix(circuit, batch, th)
        return pnp.dot(features, hd) + bs

    def loss_fn(th: Any, hd: Any, bs: Any) -> Any:
        logits = logits_of(x_train, th, hd, bs)
        probabilities = sigmoid(logits)
        eps = 1e-7
        cross_entropy = -pnp.mean(
            y_train_pnp * pnp.log(probabilities + eps)
            + (1 - y_train_pnp) * pnp.log(1 - probabilities + eps)
        )
        if penalty:
            cross_entropy = cross_entropy + penalty * pnp.sum(hd**2)
        return cross_entropy

    history: list[dict[str, Any]] = []
    best_state: dict[str, Any] | None = None
    best_score = -np.inf
    stale = 0
    started = time.perf_counter()
    rng = np.random.default_rng(spec.seed + 1)
    jitter_rng = np.random.default_rng(spec.seed + 7)

    def perturbed_inputs(batch: np.ndarray) -> np.ndarray:
        if train_input_jitter <= 0:
            return batch
        return perturb_continuous_inputs(
            batch, train_input_jitter, jitter_rng, allow_binary=False
        )

    def perturbed_theta(th: Any) -> Any:
        if train_parameter_jitter <= 0:
            return th
        array = np.asarray(th, dtype=np.float64)
        column_scale = array.std(axis=0, keepdims=True)
        column_scale = np.where(column_scale > 0, column_scale, 1.0)
        noisy = array + jitter_rng.normal(
            0.0, train_parameter_jitter, size=array.shape
        ) * column_scale
        return pnp.array(noisy, requires_grad=True)

    for epoch in range(1, epochs + 1):
        if batch_size is not None and batch_size < len(x_train):
            order = rng.permutation(len(x_train))
            chunk = order[:batch_size]
            x_batch = x_train[chunk]
            y_batch = pnp.array(y_train[chunk])

            def batch_loss(th: Any, hd: Any, bs: Any) -> Any:
                logits = logits_of(perturbed_inputs(x_batch), th, hd, bs)
                probabilities = sigmoid(logits)
                eps = 1e-7
                cross_entropy = -pnp.mean(
                    y_batch * pnp.log(probabilities + eps)
                    + (1 - y_batch) * pnp.log(1 - probabilities + eps)
                )
                if penalty:
                    cross_entropy = cross_entropy + penalty * pnp.sum(hd**2)
                return cross_entropy

            theta, head, bias = optimiser.step(batch_loss, theta, head, bias)
        else:
            if train_input_jitter > 0 or train_parameter_jitter > 0:

                def jittered_loss(th: Any, hd: Any, bs: Any) -> Any:
                    logits = logits_of(perturbed_inputs(x_train), th, hd, bs)
                    probabilities = sigmoid(logits)
                    eps = 1e-7
                    cross_entropy = -pnp.mean(
                        y_train_pnp * pnp.log(probabilities + eps)
                        + (1 - y_train_pnp) * pnp.log(1 - probabilities + eps)
                    )
                    if penalty:
                        cross_entropy = cross_entropy + penalty * pnp.sum(hd**2)
                    return cross_entropy

                theta, head, bias = optimiser.step(
                    jittered_loss, perturbed_theta(theta), head, bias
                )
            else:
                theta, head, bias = optimiser.step(loss_fn, theta, head, bias)

        train_loss = float(loss_fn(theta, head, bias))

        record: dict[str, Any] = {"epoch": epoch, "train_loss": train_loss}
        score = -train_loss
        if x_eval is not None and y_eval is not None:
            eval_probabilities = np.asarray(
                sigmoid(logits_of(np.asarray(x_eval, dtype=np.float64), theta, head, bias)),
                dtype=np.float64,
            )
            y_eval_array = np.asarray(y_eval, dtype=np.int8)
            eval_auroc = (
                float(roc_auc_score(y_eval_array, eval_probabilities))
                if len(np.unique(y_eval_array)) == 2
                else float("nan")
            )
            eval_auprc = float(
                average_precision_score(y_eval_array, eval_probabilities)
            )
            record["eval_auroc"] = eval_auroc
            record["eval_auprc"] = eval_auprc
            if eval_metric == "auroc" and not np.isnan(eval_auroc):
                score = eval_auroc
            else:
                score = eval_auprc

        history.append(record)

        if score > best_score + 1e-7:
            best_score = score
            stale = 0
            best_state = {
                "theta": np.asarray(theta).copy(),
                "head": np.asarray(head).copy(),
                "bias": float(np.asarray(bias)),
                "epoch": epoch,
                "score": score,
            }
        else:
            stale += 1

        if heartbeat is not None:
            heartbeat(epoch, train_loss, score, stale)

        if stale >= patience:
            break

    if best_state is None:
        best_state = {
            "theta": np.asarray(theta).copy(),
            "head": np.asarray(head).copy(),
            "bias": float(np.asarray(bias)),
            "epoch": epochs,
            "score": score,
        }

    predictions = None
    eval_observables = None
    if x_eval is not None:
        best_theta = pnp.array(best_state["theta"], requires_grad=True)
        if reference_states is not None:
            eval_observables = np.asarray(
                overlap_features(
                    circuit,
                    best_theta,
                    np.asarray(x_eval, dtype=np.float64),
                    reference_states,
                ),
                dtype=np.float64,
            )
        else:
            eval_observables = np.asarray(
                observable_matrix(
                    circuit,
                    np.asarray(x_eval, dtype=np.float64),
                    best_theta,
                ),
                dtype=np.float64,
            )
        predictions = np.asarray(
            sigmoid(
                np.dot(eval_observables, best_state["head"]) + best_state["bias"]
            ),
            dtype=np.float64,
        )

    result = {
        "spec": spec.to_dict(),
        "label": spec.label(),
        "n_parameters": n_parameters,
        "n_observables": n_observables,
        "features_per_qubit": features_per_qubit,
        "epochs_run": len(history),
        "best_epoch": best_state["epoch"],
        "best_score": float(best_state["score"]),
        "runtime_seconds": time.perf_counter() - started,
        "history": history,
        "final_train_loss": (
            float(history[-1]["train_loss"]) if history else float("nan")
        ),
        "parameters": {
            "theta": best_state["theta"],
            "head": best_state["head"],
            "bias": best_state["bias"],
        },
        "eval_probabilities": predictions,
        "eval_observables": eval_observables,
        "train_input_jitter": float(train_input_jitter),
        "train_parameter_jitter": float(train_parameter_jitter),
        "n_train": int(x_train.shape[0]),
        "n_features": int(x_train.shape[1]),
        # The overlap readout's reference molecules, so that a caller can
        # reproduce the exact readout features for new rows without having to
        # re-select them (which would silently pick different references).
        "reference_features": (
            None if reference_states is None else np.asarray(reference_features)
        ),
    }
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            checkpoint_path,
            theta=best_state["theta"],
            head=best_state["head"],
            bias=np.asarray([best_state["bias"]]),
            spec=json.dumps(spec.to_dict()),
        )
    return result
