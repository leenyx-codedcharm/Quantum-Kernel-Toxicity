"""Diagnose why the VQC training loss stays at ln(2).

Three checks:
1. Does the gradient of the loss w.r.t. the circuit parameters exist and is it
   non-zero?
2. Do the projected encoding features actually vary between molecules and
   carry class signal?
3. Does a short training run reduce the loss at all?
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
    build_state_circuit,
    initialise_parameters,
    make_optimiser,
    projection_matrix,
)

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)


def load():
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "vqc_bench", ROOT / "scripts" / "32_benchmark_vqc.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    features, labels, groups = module.load_split_molecules("scaffold_r0")
    return np.asarray(features, dtype=np.float64), np.asarray(labels)


def main() -> None:
    features, labels = load()
    print(f"features {features.shape} dtype {features.dtype} density {features.mean():.4f}")
    print(f"label balance {labels.mean():.4f}")

    spec = VQCSpec(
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

    # --- Check 1: projected feature statistics and class separation ---
    projection = projection_matrix(features.shape[1], spec.qubits)
    projected = features @ projection
    print("\nprojected stats: min %.4f max %.4f mean %.4f std %.4f"
          % (projected.min(), projected.max(), projected.mean(), projected.std()))
    pos = projected[labels == 1].mean(axis=0)
    neg = projected[labels == 0].mean(axis=0)
    print("per-qubit mean diff:", np.round(pos - neg, 4))
    # AUROC of each projected coordinate
    from sklearn.metrics import roc_auc_score

    for q in range(spec.qubits):
        print(f"  projected q{q} raw AUROC {roc_auc_score(labels, projected[:, q]):.4f}")

    # --- Check 2: does the observable matrix vary across molecules? ---
    circuit, n_params, n_obs, fpq = build_circuit(spec, features.shape[1])
    theta, head, bias = initialise_parameters(spec, n_params, n_obs)
    obs = circuit(pnp.array(features[:64].astype(np.float64)), theta)
    obs = np.asarray(pnp.stack(obs, axis=-1))
    print(f"\nobservable matrix {obs.shape}  std across molecules: "
          f"{np.round(obs.std(axis=0), 6)}")
    print(f"head={np.asarray(head)}  bias={float(bias):.6f}")
    logits = obs @ np.asarray(head) + float(bias)
    print(f"initial logits: min {logits.min():.4f} max {logits.max():.4f} "
          f"std {logits.std():.6f}")
    probs = 1 / (1 + np.exp(-logits))
    print(f"initial probs: min {probs.min():.4f} max {probs.max():.4f} "
          f"mean {probs.mean():.4f}")

    # --- Check 3: gradient flow ---
    def loss(th, hd, bs):
        values = circuit(pnp.array(features.astype(np.float64)), th)
        stacked = pnp.stack(values, axis=-1)
        logits = pnp.dot(stacked, hd) + bs
        p = 1.0 / (1.0 + pnp.exp(-pnp.clip(logits, -30.0, 30.0)))
        y = pnp.array(labels.astype(np.float64))
        eps = 1e-7
        return -pnp.mean(y * pnp.log(p + eps) + (1 - y) * pnp.log(1 - p + eps))

    value = loss(theta, head, bias)
    print(f"\ninitial loss {float(value):.6f} (ln2 = {np.log(2):.6f})")

    grad_fn = qml.gradients.param_shift
    for name, obj in (("theta", 0), ("head", 1), ("bias", 2)):
        args = [theta, head, bias]
        try:
            grad = grad_fn(loss, argnum=obj)(*args)
        except Exception as error:  # noqa: BLE001
            print(f"grad {name}: FAILED ({error})")
            continue
        arr = np.asarray(grad)
        print(f"grad {name}: shape {arr.shape} absmax {np.abs(arr).max():.6e} "
              f"nonzero {np.count_nonzero(arr)}")

    # --- Check 4: short adam training run ---
    optimiser = make_optimiser(spec)
    t0 = time.perf_counter()
    for epoch in range(1, 21):
        theta, head, bias = optimiser.step(loss, theta, head, bias)
        if epoch in (1, 2, 5, 10, 20):
            print(f"  epoch {epoch}: loss {float(loss(theta, head, bias)):.6f} "
                  f"({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
