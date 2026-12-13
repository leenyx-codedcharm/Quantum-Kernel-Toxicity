from pathlib import Path
import json
import time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1"

COHORT = BASE / "cohorts/scaffold_r0/train_64/features.npz"
OUT = BASE / "batch_size_benchmark.json"

Q = 4
LAYERS = 2
SEED = 20261124
BATCH_SIZES = [8, 16, 32, 64]

dev = qml.device("lightning.qubit", wires=Q, shots=None)

@qml.qnode(dev, interface="autograd", diff_method="best")
def circuit(X, theta):
    for layer in range(LAYERS):
        for wire in range(Q):
            qml.RY(X[:, wire], wires=wire)
            qml.RZ(X[:, wire], wires=wire)
            qml.Rot(*theta[layer, wire], wires=wire)

        for wire in range(Q - 1):
            qml.CNOT(wires=[wire, wire + 1])

    obs = [qml.expval(qml.PauliZ(w)) for w in range(Q)]
    obs += [
        qml.expval(qml.PauliZ(w) @ qml.PauliZ(w + 1))
        for w in range(Q - 1)
    ]
    return tuple(obs)

def sigmoid(x):
    return 1 / (1 + pnp.exp(-pnp.clip(x, -30, 30)))

def main():
    with np.load(COHORT, allow_pickle=False) as z:
        datasets = {
            "structural": np.asarray(z["X_struct_train"], dtype=float),
            "qm_enhanced": np.asarray(z["X_qm_train"], dtype=float),
        }
        labels = np.asarray(z["y_train"], dtype=float)

    rng = np.random.default_rng(SEED)
    theta = pnp.array(
        rng.uniform(-0.25, 0.25, (LAYERS, Q, 3)),
        requires_grad=True,
    )
    head = pnp.array(
        rng.normal(0, 0.08, 7),
        requires_grad=True,
    )
    bias = pnp.array(0.0, requires_grad=True)

    results = []

    for name, X in datasets.items():
        print("\nREPRESENTATION:", name, flush=True)

        for size in BATCH_SIZES:
            Xb = pnp.array(X[:size])
            yb = pnp.array(labels[:size])

            def loss_fn(t, h, b):
                features = pnp.stack(circuit(Xb, t), axis=-1)
                probabilities = sigmoid(pnp.dot(features, h) + b)
                eps = 1e-7

                return -pnp.mean(
                    yb * pnp.log(probabilities + eps)
                    + (1-yb) * pnp.log(1-probabilities + eps)
                )

            grad_fn = qml.grad(loss_fn, argnums=(0, 1, 2))

            # Warm-up.
            grad_fn(theta, head, bias)

            times = []

            for _ in range(3):
                start = time.perf_counter()
                gradients = grad_fn(theta, head, bias)
                times.append(time.perf_counter() - start)

            record = {
                "representation": name,
                "batch_size": size,
                "mean_gradient_seconds": float(np.mean(times)),
                "std_gradient_seconds": float(np.std(times)),
                "loss": float(loss_fn(theta, head, bias)),
            }

            results.append(record)

            print(record, flush=True)

    report = {
        "status": "completed",
        "framework": "PennyLane Lightning",
        "qubits": Q,
        "layers": LAYERS,
        "repeats": 3,
        "results": results,
    }

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===== BATCH SIZE BENCHMARK COMPLETE =====")
    print(json.dumps(report, indent=2))
    print("Saved:", OUT)

if __name__ == "__main__":
    main()
