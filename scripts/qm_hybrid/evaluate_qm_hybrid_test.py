from pathlib import Path
import json
import hashlib
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1"

COHORT = BASE / "cohorts/scaffold_r0/train_64/features.npz"
LOCK_DIR = BASE / "validation_r0_train64"
OUT = BASE / "test_evaluation_r0_train64"

QUBITS = 4
LAYERS = 2

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(int)

    cm = confusion_matrix(y, pred, labels=[0, 1])

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "positive_f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "MCC": float(matthews_corrcoef(y, pred)),
        "AUROC": float(roc_auc_score(y, prob)),
        "AUPRC": float(average_precision_score(y, prob)),
        "brier_score": float(brier_score_loss(y, prob)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "confusion_matrix": {
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1]),
        },
    }

def sigmoid(x):
    return 1.0 / (1.0 + pnp.exp(-pnp.clip(x, -30, 30)))

def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite test evaluation: {OUT}"
        )

    OUT.mkdir(parents=True)

    print("Loading frozen test features...")

    with np.load(COHORT, allow_pickle=False) as z:
        X = {
            "structural": {
                "train": np.asarray(z["X_struct_train"], dtype=float),
                "test": np.asarray(z["X_struct_test"], dtype=float),
            },
            "qm_enhanced": {
                "train": np.asarray(z["X_qm_train"], dtype=float),
                "test": np.asarray(z["X_qm_test"], dtype=float),
            },
        }

        y_train = np.asarray(z["y_train"], dtype=int)
        ids = z["ids_test"].astype(str).tolist()

    # Test labels are accessed only now, after both validation locks exist.
    processed = pd.read_csv(
        ROOT / "data/processed/herg_karim.csv",
        usecols=["label"],
    )

    indices = np.array([
        int(mol_id.rsplit("_", 1)[1]) for mol_id in ids
    ])

    y_test = processed.iloc[indices]["label"].to_numpy(dtype=int)

    assert len(ids) == 2165
    assert len(set(ids)) == len(ids)
    assert set(np.unique(y_test)) == {0, 1}

    print("Test molecules:", len(ids))
    print("Negative:", int((y_test == 0).sum()))
    print("Positive:", int((y_test == 1).sum()))

    results = {}
    predictions = {}

    # Classical controls: fixed configuration, no test-based tuning.
    print("\n===== CLASSICAL MODELS =====")

    for representation in ["structural", "qm_enhanced"]:
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=20261124,
        )

        model.fit(X[representation]["train"], y_train)

        prob = model.predict_proba(
            X[representation]["test"]
        )[:, 1]

        results[f"classical_{representation}"] = metrics(
            y_test, prob, 0.5
        )

        predictions[f"classical_{representation}"] = prob

        print(
            representation,
            "AUROC:",
            round(results[f"classical_{representation}"]["AUROC"], 4),
        )

    # Exact PennyLane circuit used during validation.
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
        output = []

        for row in X_batch:
            features = pnp.stack(circuit(row, theta))
            output.append(
                sigmoid(pnp.dot(head, features) + bias)
            )

        return np.asarray(output, dtype=float)

    print("\n===== PENNYLANE HYBRID VQC =====")

    for representation in ["structural", "qm_enhanced"]:
        lock_path = LOCK_DIR / f"{representation}_selection_lock.json"
        model_path = LOCK_DIR / f"{representation}_selected_model.npz"

        if not lock_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                f"Missing selection artifacts for {representation}"
            )

        lock = json.loads(lock_path.read_text(encoding="utf-8"))

        if lock["status"] != "validation_locked_test_not_evaluated":
            raise ValueError("Invalid or previously evaluated selection lock.")

        model = np.load(model_path)

        theta = pnp.array(model["theta"])
        head = pnp.array(model["head"])
        bias = float(model["bias"])

        prob = predict(
            pnp.array(X[representation]["test"]),
            theta,
            head,
            bias,
        )

        threshold = float(lock["validation_threshold"])

        results[f"pennylane_{representation}"] = metrics(
            y_test, prob, threshold
        )

        predictions[f"pennylane_{representation}"] = prob

        print(
            representation,
            "AUROC:",
            round(results[f"pennylane_{representation}"]["AUROC"], 4),
        )

    # Save aligned predictions.
    for name, prob in predictions.items():
        pred = (prob >= results[name]["threshold"]).astype(int)

        pd.DataFrame({
            "mol_id": ids,
            "y_true": y_test,
            "p_pred": prob,
            "y_pred": pred,
        }).to_csv(OUT / f"{name}_predictions.csv", index=False)

        cm = confusion_matrix(y_test, pred, labels=[0, 1])

        pd.DataFrame(
            cm,
            index=["actual_negative", "actual_positive"],
            columns=["predicted_negative", "predicted_positive"],
        ).to_csv(OUT / f"{name}_confusion_matrix.csv")

    report = {
        "status": "completed_after_validation_lock",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "training_size": 64,
        "test_molecules": len(ids),
        "test_negative": int((y_test == 0).sum()),
        "test_positive": int((y_test == 1).sum()),
        "pennylane_version": qml.__version__,
        "test_evaluation_authorized_by_validation_locks": True,
        "models": results,
        "selection_lock_checksums": {
            name: sha256(
                LOCK_DIR / f"{name}_selection_lock.json"
            )
            for name in ["structural", "qm_enhanced"]
        },
        "runtime_seconds": None,
    }

    (OUT / "test_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== FINAL MATCHED TEST RESULTS =====")
    print(json.dumps(report, indent=2))
    print("\nOutput:", OUT)

if __name__ == "__main__":
    main()
