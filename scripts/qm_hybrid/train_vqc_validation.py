from pathlib import Path
import json
import time
import hashlib

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

COHORT = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/cohorts/scaffold_r0/train_64/features.npz"
)

OUT = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/validation_r0_train64"
)

SEEDS = [20261119, 20261120]
QUBITS = 4
LAYERS = 2
EPOCHS = 100
PATIENCE = 18
LEARNING_RATE = 0.025

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

def sigmoid(x):
    return 1.0 / (1.0 + pnp.exp(-pnp.clip(x, -30, 30)))

def select_threshold(y, probabilities):
    candidates = np.unique(
        np.concatenate(([0.0, 0.5, 1.0], probabilities))
    )
    scores = [
        balanced_accuracy_score(y, probabilities >= t)
        for t in candidates
    ]
    best = max(
        range(len(candidates)),
        key=lambda i: (
            scores[i],
            -abs(float(candidates[i]) - 0.5),
            -float(candidates[i]),
        ),
    )
    return float(candidates[best]), float(scores[best])

def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite validation experiment: {OUT}"
        )

    OUT.mkdir(parents=True)

    with np.load(COHORT, allow_pickle=False) as z:
        X = {
            "structural": {
                "train": np.asarray(z["X_struct_train"], dtype=np.float64),
                "val": np.asarray(z["X_struct_val"], dtype=np.float64),
            },
            "qm_enhanced": {
                "train": np.asarray(z["X_qm_train"], dtype=np.float64),
                "val": np.asarray(z["X_qm_val"], dtype=np.float64),
            },
        }

        y = {
            "train": np.asarray(z["y_train"], dtype=np.int64),
            "val": np.asarray(z["y_val"], dtype=np.int64),
        }

        ids = {
            "train": z["ids_train"].astype(str).tolist(),
            "val": z["ids_val"].astype(str).tolist(),
        }

    assert len(y["train"]) == 64
    assert len(y["val"]) == 869
    assert set(np.unique(y["train"])) == {0, 1}
    assert set(np.unique(y["val"])) == {0, 1}
    assert set(ids["train"]).isdisjoint(ids["val"])

    dev = qml.device("lightning.qubit", wires=QUBITS, shots=None)

    @qml.qnode(dev, interface="autograd", diff_method="best")
    def circuit(x, theta):
        for layer in range(LAYERS):
            for wire in range(QUBITS):
                qml.RY(x[wire], wires=wire)
                qml.RZ(x[wire], wires=wire)
                qml.Rot(
                    theta[layer, wire, 0],
                    theta[layer, wire, 1],
                    theta[layer, wire, 2],
                    wires=wire,
                )

            for wire in range(QUBITS - 1):
                qml.CNOT(wires=[wire, wire + 1])

        observables = [
            qml.expval(qml.PauliZ(wires=w))
            for w in range(QUBITS)
        ]
        observables += [
            qml.expval(
                qml.PauliZ(wires=w)
                @ qml.PauliZ(wires=w + 1)
            )
            for w in range(QUBITS - 1)
        ]
        return tuple(observables)

    def predict(X_batch, theta, head, bias):
        predictions = []
        for row in X_batch:
            features = pnp.stack(circuit(row, theta))
            predictions.append(
                sigmoid(pnp.dot(head, features) + bias)
            )
        return pnp.stack(predictions)

    y_train = pnp.array(y["train"], dtype=float)
    started = time.perf_counter()
    summary = {}

    for representation in ["structural", "qm_enhanced"]:
        print(f"\n===== {representation.upper()} =====", flush=True)

        x_train = pnp.array(X[representation]["train"])
        x_val = np.asarray(X[representation]["val"])

        best_global = None
        seed_results = []

        for seed in SEEDS:
            rng = np.random.default_rng(seed)

            theta = pnp.array(
                rng.uniform(-0.25, 0.25, (LAYERS, QUBITS, 3)),
                requires_grad=True,
            )
            head = pnp.array(
                rng.normal(0, 0.08, 2 * QUBITS - 1),
                requires_grad=True,
            )
            bias = pnp.array(0.0, requires_grad=True)

            # A NEW optimizer is created for every independent seed.
            optimizer = qml.AdamOptimizer(stepsize=LEARNING_RATE)

            def loss_fn(t, h, b):
                probabilities = predict(x_train, t, h, b)
                eps = 1e-7
                return -pnp.mean(
                    y_train * pnp.log(probabilities + eps)
                    + (1-y_train) * pnp.log(1-probabilities + eps)
                )

            best_seed = None
            best_auc = -np.inf
            stale = 0
            history = []
            seed_start = time.perf_counter()

            for epoch in range(1, EPOCHS + 1):
                theta, head, bias = optimizer.step(
                    loss_fn, theta, head, bias
                )

                val_prob = np.asarray(
                    predict(
                        pnp.array(x_val),
                        theta, head, bias
                    ),
                    dtype=float,
                )

                val_auc = float(roc_auc_score(y["val"], val_prob))
                val_loss = float(
                    -np.mean(
                        y["val"] * np.log(np.clip(val_prob, 1e-7, 1))
                        + (1-y["val"]) * np.log(
                            np.clip(1-val_prob, 1e-7, 1)
                        )
                    )
                )

                train_loss = float(loss_fn(theta, head, bias))

                history.append({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": val_loss,
                    "validation_auroc": val_auc,
                })

                if val_auc > best_auc + 1e-6:
                    best_auc = val_auc
                    stale = 0

                    best_seed = {
                        "theta": np.asarray(theta).copy(),
                        "head": np.asarray(head).copy(),
                        "bias": float(bias),
                        "epoch": epoch,
                        "validation_auroc": val_auc,
                        "validation_loss": val_loss,
                        "validation_probabilities": val_prob.copy(),
                    }
                else:
                    stale += 1

                if epoch == 1 or epoch % 10 == 0:
                    print(
                        f"seed={seed} epoch={epoch} "
                        f"loss={train_loss:.4f} "
                        f"val_AUROC={val_auc:.4f}",
                        flush=True,
                    )

                if stale >= PATIENCE:
                    break

            threshold, val_bacc = select_threshold(
                y["val"],
                best_seed["validation_probabilities"],
            )

            seed_record = {
                "seed": seed,
                "best_epoch": best_seed["epoch"],
                "epochs_run": len(history),
                "validation_auroc": best_seed["validation_auroc"],
                "validation_log_loss": best_seed["validation_loss"],
                "validation_threshold": threshold,
                "validation_balanced_accuracy": val_bacc,
                "runtime_seconds": time.perf_counter() - seed_start,
            }

            seed_results.append(seed_record)

            write_json(
                OUT / f"{representation}_history_{seed}.json",
                {"history": history, "summary": seed_record},
            )

            if (
                best_global is None
                or best_seed["validation_auroc"]
                > best_global["validation_auroc"]
            ):
                best_global = {
                    **best_seed,
                    "seed": seed,
                    "threshold": threshold,
                    "validation_balanced_accuracy": val_bacc,
                }

        model_path = OUT / f"{representation}_selected_model.npz"

        np.savez_compressed(
            model_path,
            theta=best_global["theta"],
            head=best_global["head"],
            bias=np.asarray(best_global["bias"]),
        )

        val_predictions = best_global["validation_probabilities"]

        pd.DataFrame({
            "mol_id": ids["val"],
            "y_true": y["val"],
            "p_pred": val_predictions,
        }).to_csv(
            OUT / f"{representation}_validation_predictions.csv",
            index=False,
        )

        lock = {
            "status": "validation_locked_test_not_evaluated",
            "representation": representation,
            "architecture": "PennyLane trainable data-reuploading Hybrid VQC",
            "dataset": "herg_karim",
            "split": "scaffold_r0",
            "training_size": 64,
            "validation_size": 869,
            "qubits": QUBITS,
            "layers": LAYERS,
            "entanglement": "linear CNOT",
            "observables": 7,
            "optimizer": "independent PennyLane Adam per seed",
            "learning_rate": LEARNING_RATE,
            "seed_results": seed_results,
            "selected_seed": best_global["seed"],
            "selected_epoch": best_global["epoch"],
            "validation_auroc": best_global["validation_auroc"],
            "validation_threshold": best_global["threshold"],
            "validation_balanced_accuracy": best_global[
                "validation_balanced_accuracy"
            ],
            "test_labels_accessed": False,
            "test_evaluated": False,
        }

        write_json(
            OUT / f"{representation}_selection_lock.json",
            lock,
        )

        summary[representation] = {
            "selected_seed": best_global["seed"],
            "selected_epoch": best_global["epoch"],
            "validation_auroc": best_global["validation_auroc"],
            "validation_balanced_accuracy": best_global[
                "validation_balanced_accuracy"
            ],
        }

        print(
            f"SELECTED {representation}: "
            f"AUROC={best_global['validation_auroc']:.4f}, "
            f"epoch={best_global['epoch']}",
            flush=True,
        )

    report = {
        "status": "both_representations_validation_locked",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "training_size": 64,
        "validation_size": 869,
        "test_labels_accessed": False,
        "test_evaluated": False,
        "results": summary,
        "runtime_seconds": time.perf_counter() - started,
    }

    write_json(OUT / "validation_summary.json", report)

    print("\n===== VALIDATION COMPLETE =====")
    print(json.dumps(report, indent=2))
    print("Output:", OUT)


if __name__ == "__main__":
    main()
