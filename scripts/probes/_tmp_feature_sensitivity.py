"""Temporary probe: numerical feature sensitivity of the VQC encodings.

The benchmark protocol requires that every intended molecular input feature
actually influences the circuit. This probe measures, for each encoding, how
much the observable vector changes when a single input bit is toggled.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.pennylane_vqc import VQCSpec, build_circuit

N_FEATURES = 256
QUBITS = 8


def observable_vector(spec: VQCSpec, x: np.ndarray) -> np.ndarray:
    circuit, n_parameters, n_observables, _ = build_circuit(spec, N_FEATURES)
    rng = np.random.default_rng(spec.seed)
    theta = np.asarray(rng.uniform(-0.25, 0.25, (spec.layers, spec.qubits)))
    values = circuit(np.asarray(x, dtype=np.float64)[None, :], theta)
    return np.asarray([np.asarray(v, dtype=np.float64).reshape(-1) for v in values]).reshape(-1)


for encoding in ("angle", "sequential", "projected"):
    spec = VQCSpec(qubits=QUBITS, layers=2, reuploads=1, encoding=encoding)
    base = np.zeros(N_FEATURES, dtype=np.float64)
    base[:64] = 1.0
    reference = observable_vector(spec, base)

    single_bit_effects = []
    for bit in range(N_FEATURES):
        toggled = base.copy()
        toggled[bit] = 1.0 - toggled[bit]
        shifted = observable_vector(spec, toggled)
        single_bit_effects.append(float(np.max(np.abs(shifted - reference))))

    single_bit_effects = np.asarray(single_bit_effects)
    dead = int(np.sum(single_bit_effects <= 1e-12))
    print(
        f"{encoding:>11}: bits with NO observable effect: {dead}/{N_FEATURES}  "
        f"max_effect={single_bit_effects.max():.3e}  "
        f"median_effect={np.median(single_bit_effects):.3e}",
        flush=True,
    )
