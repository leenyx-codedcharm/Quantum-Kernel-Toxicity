"""Diagnostic for the VQC base-rate collapse.

The measured cause (see the project memory) is that the ``projected``
encoding maps 2,048 fingerprint bits to *one* random projection per qubit.
The observable vector is then nearly identical across molecules, the logit
standard deviation collapses to ~0.015, and Adam cannot move the readout, so
the training loss floors at ln(2) = 0.6931 regardless of learning rate.

The hypothesis tested here is that the projection *width per qubit* is the
problem, not the optimiser or the readout. With ``k`` projections per qubit
the observable vector carries ``qubits * k`` independent coordinates, each of
which is a random projection of the fingerprint and therefore carries class
signal, while the circuit still costs only ``k`` rotation gates per qubit.

For each candidate encoding the probe reports:
* the per-coordinate AUROC of the observable vector (the *class signal* that
  the readout could exploit, measured before any training),
* the standard deviation of the observable vector across molecules,
* the training loss trajectory and the final AUROC.

A 300-molecule subsample is used so that the whole probe runs in a couple of
minutes and does not compete with the classical workers for memory.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pennylane as qml
import pennylane.numpy as pnp
from sklearn.metrics import roc_auc_score

_spec = importlib.util.spec_from_file_location(
    "vqc_bench", ROOT / "scripts" / "32_benchmark_vqc.py"
)
vqc_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vqc_bench)

from qktox.pennylane_vqc import VQCSpec  # noqa: E402


def get_data(n=300, seed=0):
    features, labels, _groups = vqc_bench.load_split_molecules("scaffold_r0")
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(features), size=n, replace=False)
    return features[idx], labels[idx].astype(np.float64)


def multi_projection_matrix(n_features, n_outputs, seed=20260913):
    """A deterministic random projection with several columns per qubit."""
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(n_features, n_outputs))
    matrix /= np.sqrt(n_features)
    return matrix


def build_multiprojection_circuit(spec, n_features, projections_per_qubit):
    """A QNode whose encoding uses ``projections_per_qubit`` random projections.

    Each qubit receives ``projections_per_qubit`` independent rotation gates,
    one per random projection of the fingerprint. The observable vector then
    has ``qubits`` PauliZ coordinates, but the *state* that produces them is
    a function of all ``qubits * projections_per_qubit`` projections rather
    than of one.
    """
    from qktox.pennylane_vqc import entanglement_pairs

    dev = qml.device("lightning.qubit", wires=spec.qubits, shots=None)
    rotation = {"RX": qml.RX, "RY": qml.RY, "RZ": qml.RZ}[spec.gate]
    pairs = entanglement_pairs(spec.qubits, spec.entanglement)
    width = spec.qubits * projections_per_qubit
    projection = multi_projection_matrix(n_features, width)

    @qml.qnode(dev, interface="autograd", diff_method="best")
    def circuit(X, theta):
        projected = X[..., :n_features] @ projection
        for wire in range(spec.qubits):
            for k in range(projections_per_qubit):
                rotation(projected[..., wire * projections_per_qubit + k], wires=wire)
        for layer in range(spec.layers):
            for wire in range(spec.qubits):
                rotation(theta[layer, wire], wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])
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
    return circuit, n_parameters, n_observables


def coordinate_auroc(observables, labels):
    """AUROC of each individual observable coordinate."""
    scores = []
    for column in observables.T:
        if np.allclose(column, column[0]):
            scores.append(0.5)
        else:
            scores.append(float(roc_auc_score(labels, column)))
    return scores


def probe(spec, x, y, projections_per_qubit, epochs=30, lr=0.1):
    from qktox.pennylane_vqc import initialise_parameters, make_optimiser

    circuit, n_params, n_obs = build_multiprojection_circuit(
        spec, x.shape[1], projections_per_qubit
    )
    theta, head, bias = initialise_parameters(spec, n_params, n_obs)
    optimiser = make_optimiser(spec)
    x_pnp = pnp.array(x)
    y_pnp = pnp.array(y)

    def loss(th, hd, bs):
        stacked = pnp.stack(circuit(x_pnp, th), axis=-1)
        logits = pnp.dot(stacked, hd) + bs
        p = 1.0 / (1.0 + pnp.exp(-pnp.clip(logits, -30.0, 30.0)))
        eps = 1e-7
        return -pnp.mean(y_pnp * pnp.log(p + eps) + (1 - y_pnp) * pnp.log(1 - p + eps))

    stacked0 = np.asarray(pnp.stack(circuit(x_pnp, theta), axis=-1))
    signal = coordinate_auroc(stacked0, y)
    spread = float(stacked0.std(axis=0).mean())

    first = float(loss(theta, head, bias))
    t0 = time.perf_counter()
    for _ in range(epochs):
        theta, head, bias = optimiser.step(loss, theta, head, bias)
    last = float(loss(theta, head, bias))
    stacked = np.asarray(pnp.stack(circuit(x_pnp, theta), axis=-1))
    logits = stacked @ np.asarray(head) + float(np.asarray(bias))
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    return {
        "first": first,
        "last": last,
        "spread": spread,
        "coord_auroc": signal,
        "best_coord_auroc": max(signal),
        "logit_std": float(logits.std()),
        "auroc": float(roc_auc_score(y, probabilities)),
        "sec": time.perf_counter() - t0,
    }


def main():
    x, y = get_data()
    print(f"n={len(x)} balance={y.mean():.3f} ln2={np.log(2):.4f}\n")

    base = dict(
        qubits=4,
        layers=2,
        reuploads=1,
        encoding="projected",
        gate="RY",
        entanglement="linear",
        readout="sigmoid",
        optimiser="adam",
        learning_rate=0.1,
        readout_regularisation=0.0,
        extra_observables=True,
    )

    print("=== multi-projection width sweep (4 qubits) ===")
    for projections in (1, 2, 4, 8):
        spec = VQCSpec(**base)
        out = probe(spec, x, y, projections)
        print(
            f"  proj/qubit={projections} obs_spread={out['spread']:.4f} "
            f"best_coord_auroc={out['best_coord_auroc']:.4f} "
            f"coord_aurocs={[round(a, 3) for a in out['coord_auroc']]} "
            f"loss {out['first']:.4f}->{out['last']:.4f} "
            f"logit_std={out['logit_std']:.4f} auroc={out['auroc']:.4f} "
            f"{out['sec']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
