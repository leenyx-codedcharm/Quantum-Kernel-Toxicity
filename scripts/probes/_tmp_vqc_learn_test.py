"""Fast, small-scale test of whether the VQC can learn at all.

Uses a 200-molecule subsample so the whole probe runs in seconds. Compares
the readout options and quantifies the gradient magnitude on each parameter
group, which is what determines whether Adam can move the readout at all.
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


def run(spec, x, y, epochs=40, lr=None):
    if lr is not None:
        spec = VQCSpec(**{**spec.to_dict(), "learning_rate": lr})
    circuit, n_params, n_obs, _fpq = build_circuit(spec, x.shape[1])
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

    t0 = time.perf_counter()
    first = float(loss(theta, head, bias))
    losses = [first]
    for _ in range(epochs):
        theta, head, bias = optimiser.step(loss, theta, head, bias)
        losses.append(float(loss(theta, head, bias)))
    # final logits spread
    stacked = np.asarray(pnp.stack(circuit(x_pnp, theta), axis=-1))
    logits = stacked @ np.asarray(head) + float(np.asarray(bias))
    return {
        "first": first,
        "last": losses[-1],
        "min": min(losses),
        "head_norm": float(np.linalg.norm(np.asarray(head))),
        "theta_norm": float(np.linalg.norm(np.asarray(theta))),
        "logit_std": float(logits.std()),
        "prob_min": float((1 / (1 + np.exp(-logits))).min()),
        "prob_max": float((1 / (1 + np.exp(-logits))).max()),
        "seconds": time.perf_counter() - t0,
    }


def main():
    x, y = get_data()
    print(f"n={len(x)} balance={y.mean():.3f}\n")

    base = dict(
        qubits=4,
        layers=2,
        reuploads=1,
        encoding="projected",
        gate="RY",
        entanglement="linear",
        readout="sigmoid",
        optimiser="adam",
        learning_rate=0.01,
        readout_regularisation=0.0,
        extra_observables=True,
    )

    print("=== learning rate sweep (anchor, projected, 4 qubits) ===")
    for lr in (0.01, 0.05, 0.1, 0.3, 1.0):
        out = run(VQCSpec(**base), x, y, epochs=40, lr=lr)
        print(
            f"  lr={lr:<5} loss {out['first']:.4f} -> {out['last']:.4f} "
            f"(min {out['min']:.4f}) head|{out['head_norm']:.3f} "
            f"logit_std {out['logit_std']:.4f} "
            f"prob[{out['prob_min']:.3f},{out['prob_max']:.3f}] "
            f"{out['seconds']:.1f}s"
        )

    print("\n=== qubits sweep at lr=0.1 ===")
    for qubits in (4, 6, 8):
        out = run(VQCSpec(**{**base, "qubits": qubits}), x, y, epochs=40, lr=0.1)
        print(
            f"  q={qubits} loss {out['first']:.4f} -> {out['last']:.4f} "
            f"(min {out['min']:.4f}) head|{out['head_norm']:.3f} "
            f"logit_std {out['logit_std']:.4f} {out['seconds']:.1f}s"
        )

    print("\n=== extra_observables off at lr=0.1 ===")
    out = run(VQCSpec(**{**base, "extra_observables": False}), x, y, epochs=40, lr=0.1)
    print(
        f"  loss {out['first']:.4f} -> {out['last']:.4f} (min {out['min']:.4f}) "
        f"head|{out['head_norm']:.3f} logit_std {out['logit_std']:.4f} "
        f"{out['seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
