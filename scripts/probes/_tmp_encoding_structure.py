"""Temporary probe: does the encoding preserve molecular similarity structure?

Feature sensitivity alone is not sufficient. The benchmark protocol requires
that the encoding preserves *which* bits are set, so that two molecules with
similar fingerprints are closer in the encoded space than two dissimilar ones.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.pennylane_vqc import VQCSpec, build_circuit

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

N_FEATURES = 256
QUBITS = 8
N_MOLECULES = 60


def observable_vectors(spec: VQCSpec, x: np.ndarray) -> np.ndarray:
    circuit, n_parameters, n_observables, _ = build_circuit(spec, N_FEATURES)
    rng = np.random.default_rng(spec.seed)
    theta = np.asarray(rng.uniform(-0.25, 0.25, (spec.layers, spec.qubits)))
    values = circuit(np.asarray(x, dtype=np.float64), theta)
    return np.asarray(
        [np.asarray(v, dtype=np.float64).reshape(-1) for v in values]
    ).reshape(len(x), -1)


with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
    ecfp4 = np.asarray(archive["ecfp4_2048"])

rng = np.random.default_rng(7)
indices = rng.choice(len(ecfp4), size=N_MOLECULES, replace=False)
features = ecfp4[indices][:, :N_FEATURES].astype(np.float64)

# Tanimoto similarity on the same 256-bit slice.
intersection = features @ features.T
norms = np.sqrt((features**2).sum(axis=1))
tanimoto = intersection / np.maximum(norms[:, None] * norms[None, :], 1e-12)
np.fill_diagonal(tanimoto, 0.0)

off_diagonal = ~np.eye(N_MOLECULES, dtype=bool)
tanimoto_pairs = tanimoto[off_diagonal]

print(f"molecules={N_MOLECULES}  mean pairwise tanimoto={tanimoto_pairs.mean():.4f}")
print()

for encoding in ("angle", "sequential", "projected"):
    spec = VQCSpec(qubits=QUBITS, layers=2, reuploads=1, encoding=encoding)
    observables = observable_vectors(spec, features)
    centred = observables - observables.mean(axis=0, keepdims=True)
    gram = centred @ centred.T
    norms = np.sqrt(np.diag(gram))
    cosine = gram / np.maximum(norms[:, None] * norms[None, :], 1e-12)
    np.fill_diagonal(cosine, 0.0)
    cosine_pairs = cosine[off_diagonal]

    correlation = float(np.corrcoef(tanimoto_pairs, cosine_pairs)[0, 1])

    # Rank agreement: do the two orderings agree?
    tanimoto_order = np.argsort(tanimoto_pairs)
    cosine_order = np.argsort(cosine_pairs)
    top_tanimoto = set(tanimoto_order[-50:].tolist())
    top_cosine = set(cosine_order[-50:].tolist())
    overlap = len(top_tanimoto & top_cosine)

    print(
        f"{encoding:>11}: corr(encoded_cosine, tanimoto)={correlation:+.4f}  "
        f"top-50 overlap={overlap}/50  "
        f"encoded_cosine_std={cosine_pairs.std():.4f}",
        flush=True,
    )
