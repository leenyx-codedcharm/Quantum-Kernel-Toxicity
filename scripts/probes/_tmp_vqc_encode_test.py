"""Test whether a different encoding lets the VQC learn.

The projected encoding maps 2,048 fingerprint bits to one random projection
per qubit. The hypothesis is that this destroys the similarity structure the
readout needs, so no amount of training can separate the classes.

Three encodings are compared on the same 200 molecules:
* projected  - one random projection per qubit (the current anchor)
* sequential - every bit encoded in sequence, cycling over the qubit grid
* angle      - the features for a qubit are summed into one rotation

The diagnostic is the spread of the observable vector across molecules
relative to the head norm, and the final cross-entropy.
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pennylane as qml
import pennylane.numpy as pnp

from qktox.pennylane_vqc import (
    VQCSpec,
    build_circuit,
    initialise_parameters,
    make_optimiser,
)

sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "vqc_bench", ROOT / "scripts" / "32_benchmark_vqc.py"
)
vqc_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vqc_bench)


def get_data(n=200):
    features, labels, _groups = vqc_bench.load_split_molecules("scaffold_r0")
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(features), size=n, replace=False)
    return features[idx], labels[idx].astype(np.float64)


def diagnose(spec, x, y, epochs=40, lr=0.1):
    circuit, n_params, n_obs, fpq = build_circuit(spec, x.shape[1])
    theta, head, bias = initialise_parameters(spec, n_params, n_obs)
    optimiser = make_optimiser(spec)
    x_pnp = pnp.array(x)
    y_pnp = pnp.array(y)

    # Spread of the observable vector across molecules BEFORE training.
    stacked0 = np.asarray(pnp.stack(circuit(x_pnp, theta), axis=-1))
    spread = float(stacked0.std(axis=0).mean())

    def loss(th, hd, bs):
        stacked = pnp.stack(circuit(x_pnp, th), axis=-1)
        logits = pnp.dot(stacked, hd) + bs
        p = 1.0 / (1.0 + pnp.exp(-pnp.clip(logits, -30.0, 30.0)))
        eps = 1e-7
        return -pnp.mean(y_pnp * pnp.log(p + eps) + (1 - y_pnp) * pnp.log(1 - p + eps))

    first = float(loss(theta, head, bias))
    t0 = time.perf_counter()
    for _ in range(epochs):
        theta, head, bias = optimiser.step(loss, theta, head, bias)
    last = float(loss(theta, head, bias))
    stacked = np.asarray(pnp.stack(circuit(x_pnp, theta), axis=-1))
    logits = stacked @ np.asarray(head) + float(np.asarray(bias))
    return {
        "first": first,
        "last": last,
        "spread": spread,
        "logit_std": float(logits.std()),
        "head": float(np.linalg.norm(np.asarray(head))),
        "sec": time.perf_counter() - t0,
        "n_obs": n_obs,
        "fpq": fpq,
    }


def main():
    x, y = get_data()
    print(f"n={len(x)} balance={y.mean():.3f}  ln2={np.log(2):.4f}\n")

    base = dict(
        qubits=4,
        layers=2,
        reuploads=1,
        gate="RY",
        entanglement="linear",
        readout="sigmoid",
        optimiser="adam",
        learning_rate=0.1,
        readout_regularisation=0.0,
        extra_observables=True,
    )

    for encoding in ("projected", "sequential", "angle"):
        for qubits in (4, 8):
            spec = VQCSpec(**{**base, "encoding": encoding, "qubits": qubits})
            out = diagnose(spec, x, y, epochs=40)
            print(
                f"{encoding:<11} q={qubits} obs_spread={out['spread']:.4f} "
                f"loss {out['first']:.4f} -> {out['last']:.4f} "
                f"head|{out['head']:.3f} logit_std {out['logit_std']:.4f} "
                f"n_obs={out['n_obs']} fpq={out['fpq']} {out['sec']:.0f}s"
            )


if __name__ == "__main__":
    main()
