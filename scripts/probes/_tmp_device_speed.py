"""Temporary probe: default.qubit vs lightning.qubit speed for the state circuit."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.pennylane_vqc import VQCSpec, build_state_circuit

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)
with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
    ecfp4 = np.asarray(archive["ecfp4_2048"])

rng = np.random.default_rng(0)
batch = ecfp4[rng.choice(len(ecfp4), size=256, replace=False)].astype(np.float64)

for qubits in (4, 8):
    spec = VQCSpec(qubits=qubits, layers=2, encoding="projected", readout="overlap")
    circuit, n_parameters, _, _ = build_state_circuit(spec, ecfp4.shape[1])
    theta = pnp.array(
        np.random.default_rng(1).uniform(-0.25, 0.25, (spec.layers, spec.qubits)),
        requires_grad=True,
    )
    started = time.perf_counter()
    states = circuit(pnp.array(batch), theta)
    elapsed = time.perf_counter() - started
    print(f"q={qubits} forward  batch=256: {elapsed:6.2f}s  shape={np.shape(states)}")

    started = time.perf_counter()
    grads = qml.grad(lambda th: pnp.sum(pnp.abs(circuit(pnp.array(batch), th)) ** 2))(
        pnp.array(theta, requires_grad=True)
    )
    elapsed = time.perf_counter() - started
    print(f"q={qubits} backward batch=256: {elapsed:6.2f}s")
