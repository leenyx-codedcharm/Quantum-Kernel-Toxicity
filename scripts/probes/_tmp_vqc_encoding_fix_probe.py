"""Temporary probe: VQC projected encoding via amplitude encoding.

Compares the current rotation-angle ``projected`` encoding against an
amplitude-encoding variant, measuring whether the encoded representation
preserves molecular similarity structure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

N_FEATURES = 256
QUBITS = 8
N_MOLECULES = 60


def build_amplitude_circuit(qubits: int, layers: int, projection_seed: int = 20260913):
    dev = qml.device("lightning.qubit", wires=qubits, shots=None)
    n_amplitudes = 2**qubits
    n_outputs = min(n_amplitudes, N_FEATURES)
    generator = np.random.default_rng(projection_seed)
    matrix = generator.normal(size=(N_FEATURES, n_outputs)) / np.sqrt(N_FEATURES)
    pairs = [(i, i + 1) for i in range(qubits - 1)]

    @qml.qnode(dev, interface="autograd", diff_method="best")
    def circuit(X, theta):
        projected = X[..., :N_FEATURES] @ matrix
        norm = np.sqrt(np.sum(projected**2, axis=-1, keepdims=True))
        safe = np.where(norm > 1e-12, norm, 1.0)
        amplitudes = projected / safe
        padded = np.zeros((len(X), n_amplitudes), dtype=np.float64)
        padded[:, :n_outputs] = np.asarray(amplitudes, dtype=np.float64)
        qml.AmplitudeEmbedding(padded, wires=list(range(qubits)), pad_with=0.0)
        for layer in range(layers):
            for wire in range(qubits):
                qml.RY(theta[layer, wire], wires=wire)
            for left, right in pairs:
                qml.CNOT(wires=[left, right])
        observables = [qml.expval(qml.PauliZ(wires=w)) for w in range(qubits)]
        observables += [
            qml.expval(qml.PauliZ(wires=l) @ qml.PauliZ(wires=r)) for l, r in pairs
        ]
        return tuple(observables)

    return circuit, matrix


with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
    ecfp4 = np.asarray(archive["ecfp4_2048"])

rng = np.random.default_rng(7)
indices = rng.choice(len(ecfp4), size=N_MOLECULES, replace=False)
features = ecfp4[indices][:, :N_FEATURES].astype(np.float64)

intersection = features @ features.T
norms = np.sqrt((features**2).sum(axis=1))
tanimoto = intersection / np.maximum(norms[:, None] * norms[None, :], 1e-12)
np.fill_diagonal(tanimoto, 0.0)
off = ~np.eye(N_MOLECULES, dtype=bool)
tanimoto_pairs = tanimoto[off]

circuit, _ = build_amplitude_circuit(QUBITS, 2)
theta = np.asarray(np.random.default_rng(0).uniform(-0.25, 0.25, (2, QUBITS)))
values = circuit(pnp.array(features), theta)
observables = np.asarray([np.asarray(v, dtype=np.float64).reshape(-1) for v in values]).reshape(
    len(features), -1
)

centred = observables - observables.mean(axis=0, keepdims=True)
gram = centred @ centred.T
gnorms = np.sqrt(np.diag(gram))
cosine = gram / np.maximum(gnorms[:, None] * gnorms[None, :], 1e-12)
np.fill_diagonal(cosine, 0.0)
cosine_pairs = cosine[off]

correlation = float(np.corrcoef(tanimoto_pairs, cosine_pairs)[0, 1])
top_t = set(np.argsort(tanimoto_pairs)[-50:].tolist())
top_c = set(np.argsort(cosine_pairs)[-50:].tolist())

print(
    f"amplitude-encoded VQC: corr(observable_cosine, tanimoto)={correlation:+.4f}  "
    f"top-50 overlap={len(top_t & top_c)}/50  "
    f"observable_std={cosine_pairs.std():.4f}"
)
