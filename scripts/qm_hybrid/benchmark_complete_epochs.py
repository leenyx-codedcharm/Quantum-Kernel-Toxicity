from pathlib import Path
import json
import time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1"

COHORT = BASE / "cohorts/scaffold_r0/train_64/features.npz"
OUT = BASE / "complete_epoch_batch_benchmark.json"

Q = 4
LAYERS = 2
BATCH_SIZES = [8, 16, 32, 64]
SEEDS = [20261119, 20261120]
LR = 0.025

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
        data = {
            "structural": {
                "train": np.asarray(z["X_struct_train"], dtype=float),
                "val": np.asarray(z["X_struct_val"], dtype=float),
            },
            "qm_enhanced": {
                "train": np.asarray(z["X_qm_train"], dtype=float),
                "val": np.asarray(z["X_qm_val"], dtype=float),
            },
        }
        y_train = np.asarray(z["y_train"], dtype=float)
        y_val = np.asarray(z["y_val"], dtype=int)

    results = []

    for representation, partitions in data.items():
        X = pnp.array(partitions["train"])
        X_val = pnp.array(partitions["val"])
        print("\nREPRESENTATION:", representation, flush=True)

        for seed in SEEDS:
            for batch_size in BATCH_SIZES:
                rng = np.random.default_rng(seed)
                permutation = rng.permutation(len(X))

                theta = pnp.array(
                    rng.uniform(-0.25, 0.25, (LAYERS, Q, 3)),
                    requires_grad=True,
                )
                head = pnp.array(
                    rng.normal(0, 0.08, 7),
                    requires_grad=True,
                )
                bias = pnp.array(0.0, requires_grad=True)

                optimizer = qml.AdamOptimizer(stepsize=LR)

                def batch_loss(t, h, b, xb, yb):
                    features = pnp.stack(circuit(xb, t), axis=-1)
                    probabilities = sigmoid(pnp.dot(features, h) + b)
                    eps = 1e-7

                    return -pnp.mean(
                        yb * pnp.log(probabilities + eps)
                        + (1-yb) * pnp.log(1-probabilities + eps)
                    )

                def full_loss(t, h, b):
                    return batch_loss(
                        t, h, b, X, pnp.array(y_train)
                    )

                initial_loss = float(full_loss(theta, head, bias))

                start = time.perf_counter()
                updates = 0

                for start_idx in range(0, len(X), batch_size):
                    idx = permutation[start_idx:start_idx + batch_size]

                    xb = X[idx]
                    yb = pnp.array(y_train[idx])

                    theta, head, bias = optimizer.step(
                        lambda t, h, b: batch_loss(t, h, b, xb, yb),
                        theta, head, bias,
                    )
                    updates += 1

                epoch_seconds = time.perf_counter() - start

                final_loss = float(full_loss(theta, head, bias))

                val_features = pnp.stack(
                    circuit(X_val, theta), axis=-1
                )
                val_prob = np.asarray(
                    sigmoid(pnp.dot(val_features, head) + bias),
                    dtype=float,
                )

                record = {
                    "representation": representation,
                    "seed": seed,
                    "batch_size": batch_size,
                    "updates_per_epoch": updates,
                    "epoch_seconds": epoch_seconds,
                    "initial_training_loss": initial_loss,
                    "final_training_loss": final_loss,
                    "validation_auroc": float(
                        roc_auc_score(y_val, val_prob)
                    ),
                }

                results.append(record)

                print(
                    f"seed={seed} batch={batch_size} "
                    f"updates={updates} "
                    f"time={epoch_seconds:.3f}s "
                    f"loss={initial_loss:.4f}->{final_loss:.4f} "
                    f"val_AUROC={record['validation_auroc']:.4f}",
                    flush=True,
                )

    report = {
        "status": "complete_epoch_benchmark_finished",
        "method": "one_epoch_mini_batch_comparison",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "training_size": 64,
        "batch_sizes": BATCH_SIZES,
        "seeds": SEEDS,
        "test_labels_accessed": False,
        "results": results,
    }

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===== AVERAGE EPOCH RUNTIME =====")

    for representation in ["structural", "qm_enhanced"]:
        for size in BATCH_SIZES:
            values = [
                r["epoch_seconds"] for r in results
                if r["representation"] == representation
                and r["batch_size"] == size
            ]
            print(
                representation,
                "batch", size,
                "average:", round(float(np.mean(values)), 4),
                "seconds",
            )

    print("\nSaved:", OUT)
    print("COMPLETE EPOCH BENCHMARK FINISHED")

if __name__ == "__main__":
    main()
