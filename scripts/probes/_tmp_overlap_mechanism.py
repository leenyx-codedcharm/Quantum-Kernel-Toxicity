"""Temporary probe: isolate the overlap readout mechanism.

Question: with reference states drawn from the *same* molecule set, does the
overlap feature matrix carry the similarity structure that the raw state
fidelity carries?
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.pennylane_vqc import (
    VQCSpec,
    _initial_theta,
    build_state_circuit,
    overlap_features,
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

intersection = features @ features.T
norms = np.sqrt((features**2).sum(axis=1))
tanimoto = intersection / np.maximum(norms[:, None] * norms[None, :], 1e-12)
np.fill_diagonal(tanimoto, 0.0)
off = ~np.eye(N_MOLECULES, dtype=bool)
tanimoto_pairs = tanimoto[off]

spec = VQCSpec(qubits=QUBITS, layers=2, reuploads=1, encoding="projected", readout="overlap")
circuit, n_parameters, _, _ = build_state_circuit(spec, N_FEATURES)
theta = _initial_theta(spec, n_parameters)

# All 60 molecules as references.
rows = []
for row in features:
    state = circuit(np.asarray(row, dtype=np.float64)[None, :], theta)
    rows.append(np.asarray(state, dtype=np.complex128).reshape(-1))
states = np.asarray(rows, dtype=np.complex128)
reference_states = states  # shape (n_refs, 2**qubits), rows are references

overlaps = np.asarray(
    overlap_features(circuit, theta, features, reference_states), dtype=np.float64
)
print(f"overlap matrix (self-similar): {overlaps.shape}")

# The overlap matrix IS the fidelity matrix when references == queries.
fidelity = np.abs(states.conj() @ states.T) ** 2
print(
    f"overlap vs fidelity max abs diff: {np.max(np.abs(overlaps - fidelity)):.3e}"
)

# Now the key check: does the fidelity matrix preserve tanimoto structure?
for name, matrix in (("state_fidelity", fidelity), ("overlap_self", overlaps)):
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    gram = centred @ centred.T
    gnorms = np.sqrt(np.diag(gram))
    cosine = gram / np.maximum(gnorms[:, None] * gnorms[None, :], 1e-12)
    np.fill_diagonal(cosine, 0.0)
    pairs = cosine[off]
    corr = float(np.corrcoef(tanimoto_pairs, pairs)[0, 1])
    top_t = set(np.argsort(tanimoto_pairs)[-50:].tolist())
    top_m = set(np.argsort(pairs)[-50:].tolist())
    print(f"{name:>15}: corr(cosine, tanimoto)={corr:+.4f} top-50={len(top_t & top_m)}/50")

# And with a reduced reference set of 16.
sub = np.sort(rng.choice(N_MOLECULES, size=16, replace=False))
sub_overlaps = overlaps[:, sub]
centred = sub_overlaps - sub_overlaps.mean(axis=0, keepdims=True)
gram = centred @ centred.T
gnorms = np.sqrt(np.diag(gram))
cosine = gram / np.maximum(gnorms[:, None] * gnorms[None, :], 1e-12)
np.fill_diagonal(cosine, 0.0)
pairs = cosine[off]
corr = float(np.corrcoef(tanimoto_pairs, pairs)[0, 1])
top_t = set(np.argsort(tanimoto_pairs)[-50:].tolist())
top_m = set(np.argsort(pairs)[-50:].tolist())
print(f"{'overlap_16ref':>15}: corr(cosine, tanimoto)={corr:+.4f} top-50={len(top_t & top_m)}/50")
