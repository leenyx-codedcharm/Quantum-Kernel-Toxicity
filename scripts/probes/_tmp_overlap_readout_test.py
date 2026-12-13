"""Temporary probe: does the overlap readout preserve similarity structure?"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.pennylane_vqc import (
    VQCSpec,
    _initial_theta,
    build_state_circuit,
    overlap_features,
    select_reference_states,
)

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

N_FEATURES = 256
QUBITS = 8
N_MOLECULES = 60

with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
    ecfp4 = np.asarray(archive["ecfp4_2048"])

rng = np.random.default_rng(7)
indices = rng.choice(len(ecfp4), size=N_MOLECULES, replace=False)
features = ecfp4[indices][:, :N_FEATURES].astype(np.float64)
labels = (features.sum(axis=1) > features.sum(axis=1).mean()).astype(np.int8)

intersection = features @ features.T
norms = np.sqrt((features**2).sum(axis=1))
tanimoto = intersection / np.maximum(norms[:, None] * norms[None, :], 1e-12)
np.fill_diagonal(tanimoto, 0.0)
off = ~np.eye(N_MOLECULES, dtype=bool)
tanimoto_pairs = tanimoto[off]

spec = VQCSpec(qubits=QUBITS, layers=2, reuploads=1, encoding="projected", readout="overlap")
circuit, n_parameters, _, _ = build_state_circuit(spec, N_FEATURES)
theta = _initial_theta(spec, n_parameters)

reference_features = select_reference_states(spec, features, labels, n_references=16, theta=theta)
_ref_rows = []
for _row in reference_features:
    _state = circuit(np.asarray(_row, dtype=np.float64)[None, :], theta)
    _ref_rows.append(np.asarray(_state, dtype=np.complex128).reshape(-1))
reference_states = np.asarray(_ref_rows, dtype=np.complex128)

started = time.perf_counter()
overlaps = np.asarray(overlap_features(circuit, theta, features, reference_states), dtype=np.float64)
print(f"overlap feature matrix: {overlaps.shape}  ({time.perf_counter()-started:.2f}s)")

centred = overlaps - overlaps.mean(axis=0, keepdims=True)
gram = centred @ centred.T
gnorms = np.sqrt(np.diag(gram))
cosine = gram / np.maximum(gnorms[:, None] * gnorms[None, :], 1e-12)
np.fill_diagonal(cosine, 0.0)
pairs = cosine[off]

corr = float(np.corrcoef(tanimoto_pairs, pairs)[0, 1])
top_t = set(np.argsort(tanimoto_pairs)[-50:].tolist())
top_m = set(np.argsort(pairs)[-50:].tolist())
print(
    f"overlap readout: corr(fidelity_features, tanimoto)={corr:+.4f}  "
    f"top-50 overlap={len(top_t & top_m)}/50  std={pairs.std():.4f}"
)

# Does the overlap feature matrix itself correlate with tanimoto?
flat_t = np.array([tanimoto[i, j] for i, j in zip(*np.where(off))])
flat_o = np.array([overlaps[i].dot(overlaps[j]) for i, j in zip(*np.where(off))])
print(f"overlap self-similarity vs tanimoto: corr={np.corrcoef(flat_t, flat_o)[0, 1]:+.4f}")
