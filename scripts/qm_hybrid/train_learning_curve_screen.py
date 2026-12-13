from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1"

OUT = BASE / "learning_curve_screen_v1"

SIZES = [64, 128, 256, 512, 1024]
REPRESENTATIONS = ["structural", "qm_enhanced"]

SEED = 20261119
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 8
LR = 0.025

Q = 4
LAYERS = 2

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")

def select_threshold(y, p):
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    scores = [
        balanced_accuracy_score(y, p >= t)
        for t in candidates
    ]
    i = max(
        range(len(candidates)),
        key=lambda j: (
            scores[j],
            -abs(float(candidates[j]) - 0.5),
        ),
    )
    return float(candidates[i]), float(scores[i])

def main():
    OUT.mkdir(parents=True, exist_ok=True)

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

    def predict(X, theta, head, bias):
        features = pnp.stack(circuit(X, theta), axis=-1)
        return sigmoid(pnp.dot(features, head) + bias)

    records = []
    started = time.perf_counter()

    for size in SIZES:
        cohort = (
            BASE / "cohorts/scaffold_r0"
            / f"train_{size}" / "features.npz"
        )

        with np.load(cohort, allow_pickle=False) as z:
            y_train = np.asarray(z["y_train"], dtype=int)
            y_val = np.asarray(z["y_val"], dtype=int)

            X = {
                "structural": np.asarray(
                    z["X_struct_train"], dtype=float
                ),
                "qm_enhanced": np.asarray(
                    z["X_qm_train"], dtype=float
                ),
            }

            V = {
                "structural": np.asarray(
                    z["X_struct_val"], dtype=float
                ),
                "qm_enhanced": np.asarray(
                    z["X_qm_val"], dtype=float
                ),
            }

            ids_train = z["ids_train"].astype(str).tolist()
            ids_val = z["ids_val"].astype(str).tolist()

        print(f"\n===== TRAINING SIZE {size} =====", flush=True)

        manifest_path = (
            BASE / "cohorts/scaffold_r0"
            / f"train_{size}" / "cohort_manifest.json"
        )
        cohort_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if (
            cohort_manifest["requested_training_size"] != size
            or cohort_manifest["effective_training_size"] != len(y_train)
        ):
            raise ValueError(
                f"Training size does not match cohort manifest: {size}"
            )

        print(
            f"Requested={size}; effective QM-complete={len(y_train)}",
            flush=True,
        )

        if not set(np.unique(y_train)) == {0, 1}:
            raise ValueError("Training cohort lacks one class.")

        for representation in REPRESENTATIONS:
            xt = X[representation]
            xv = V[representation]

            # Classical baseline.
            classical = LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=SEED,
            )
            classical.fit(xt, y_train)

            classical_prob = classical.predict_proba(xv)[:, 1]

            classical_record = {
                "split": "scaffold_r0",
                "training_size": size,
                "representation": representation,
                "model": "classical_logistic_regression",
                "validation_auroc": float(
                    roc_auc_score(y_val, classical_prob)
                ),
                "seed": SEED,
            }
            records.append(classical_record)

            # Reuse completed quantum runs when resuming.
            model_name = f"{representation}_vqc"
            directory = OUT / f"train_{size}" / representation
            lock_path = directory / "selection_lock.json"

            if lock_path.exists():
                lock = json.loads(
                    lock_path.read_text(encoding="utf-8")
                )

                if (
                    lock.get("status")
                    != "validation_screen_only_test_not_evaluated"
                    or lock.get("training_size") != size
                    or lock.get("seed") != SEED
                ):
                    raise ValueError(
                        f"Existing selection lock does not match: {lock_path}"
                    )

                records.append({
                    "split": "scaffold_r0",
                    "training_size": size,
                    "representation": representation,
                    "model": "pennylane_hybrid_vqc",
                    "validation_auroc": lock["validation_auroc"],
                    "validation_balanced_accuracy":
                        lock["validation_balanced_accuracy"],
                    "selected_epoch": lock["selected_epoch"],
                    "seed": lock["seed"],
                    "resumed_from_existing_checkpoint": True,
                })

                print(
                    f"REUSED existing {representation} run "
                    f"at size={size}",
                    flush=True,
                )
                continue

            # Independent quantum initialisation and optimiser.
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

            optimizer = qml.AdamOptimizer(stepsize=LR)

            Xp = pnp.array(xt)
            yp = pnp.array(y_train, dtype=float)

            def batch_loss(t, h, b, xb, yb):
                prob = predict(xb, t, h, b)
                eps = 1e-7

                return -pnp.mean(
                    yb * pnp.log(prob + eps)
                    + (1-yb) * pnp.log(1-prob + eps)
                )

            def full_loss(t, h, b):
                return batch_loss(t, h, b, Xp, yp)

            best_auc = -np.inf
            best_state = None
            stale = 0
            history = []

            run_start = time.perf_counter()

            for epoch in range(1, MAX_EPOCHS + 1):
                permutation = rng.permutation(len(Xp))

                for start in range(0, len(Xp), BATCH_SIZE):
                    indices = permutation[start:start+BATCH_SIZE]

                    xb = Xp[indices]
                    yb = yp[indices]

                    theta, head, bias = optimizer.step(
                        lambda t, h, b: batch_loss(
                            t, h, b, xb, yb
                        ),
                        theta, head, bias,
                    )

                train_loss = float(full_loss(theta, head, bias))

                val_prob = np.asarray(
                    predict(pnp.array(xv), theta, head, bias),
                    dtype=float,
                )

                val_auc = float(roc_auc_score(y_val, val_prob))

                history.append({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_auroc": val_auc,
                })

                if val_auc > best_auc + 1e-6:
                    best_auc = val_auc
                    stale = 0

                    best_state = {
                        "theta": np.asarray(theta).copy(),
                        "head": np.asarray(head).copy(),
                        "bias": float(bias),
                        "epoch": epoch,
                        "probabilities": val_prob.copy(),
                    }
                else:
                    stale += 1

                if epoch == 1 or epoch % 5 == 0:
                    print(
                        f"{representation} | epoch={epoch} "
                        f"train_loss={train_loss:.4f} "
                        f"val_AUROC={val_auc:.4f}",
                        flush=True,
                    )

                if stale >= PATIENCE:
                    break

            threshold, bacc = select_threshold(
                y_val, best_state["probabilities"]
            )

            model_name = f"{representation}_vqc"

            directory = (
                OUT / f"train_{size}" / representation
            )
            directory.mkdir(parents=True, exist_ok=True)

            np.savez_compressed(
                directory / "selected_model.npz",
                theta=best_state["theta"],
                head=best_state["head"],
                bias=np.asarray(best_state["bias"]),
            )

            pd.DataFrame({
                "mol_id": ids_val,
                "y_true": y_val,
                "p_pred": best_state["probabilities"],
            }).to_csv(
                directory / "validation_predictions.csv",
                index=False,
            )

            write_json(
                directory / "training_history.json",
                {"history": history},
            )

            lock = {
                "status": "validation_screen_only_test_not_evaluated",
                "model": model_name,
                "dataset": "herg_karim",
                "split": "scaffold_r0",
                "training_size": size,
                "effective_training_size": len(xt),
                "validation_size": len(xv),
                "batch_size": BATCH_SIZE,
                "seed": SEED,
                "qubits": Q,
                "layers": LAYERS,
                "selected_epoch": best_state["epoch"],
                "validation_auroc": best_auc,
                "validation_threshold": threshold,
                "validation_balanced_accuracy": bacc,
                "test_labels_accessed": False,
            }

            write_json(directory / "selection_lock.json", lock)

            record = {
                "split": "scaffold_r0",
                "training_size": size,
                "representation": representation,
                "model": "pennylane_hybrid_vqc",
                "validation_auroc": best_auc,
                "validation_balanced_accuracy": bacc,
                "selected_epoch": best_state["epoch"],
                "epochs_run": len(history),
                "runtime_seconds": time.perf_counter() - run_start,
                "seed": SEED,
            }

            records.append(record)

            print(
                f"SELECTED {representation} | "
                f"size={size} | "
                f"AUROC={best_auc:.4f} | "
                f"epoch={best_state['epoch']}",
                flush=True,
            )

    summary = pd.DataFrame(records)

    summary.to_csv(
        OUT / "learning_curve_validation_metrics.csv",
        index=False,
    )

    report = {
        "status": "validation_learning_curve_screen_completed",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "training_sizes": SIZES,
        "representations": REPRESENTATIONS,
        "quantum_seeds": [SEED],
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "test_labels_accessed": False,
        "runtime_seconds": time.perf_counter() - started,
        "records": len(records),
    }

    write_json(OUT / "experiment_manifest.json", report)

    print("\n===== LEARNING CURVE RESULTS =====")
    print(summary.to_string(index=False))
    print("\n", json.dumps(report, indent=2))
    print("Output:", OUT)


if __name__ == "__main__":
    main()
