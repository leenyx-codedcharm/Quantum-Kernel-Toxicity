from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

COHORT = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/cohorts/scaffold_r0/train_64/features.npz"
)

OUT = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/smoke_test"
)

N_QUBITS = 4
LAYERS = 2
EPOCHS = 2
SEED = 20261124

def sigmoid(x):
    return 1.0 / (1.0 + pnp.exp(-pnp.clip(x, -30, 30)))

def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing smoke test: {OUT}"
        )

    OUT.mkdir(parents=True)

    start = time.perf_counter()

    with np.load(COHORT, allow_pickle=False) as z:
        xs_train = np.asarray(z["X_struct_train"], dtype=np.float64)
        xs_val = np.asarray(z["X_struct_val"], dtype=np.float64)
        xq_train = np.asarray(z["X_qm_train"], dtype=np.float64)
        xq_val = np.asarray(z["X_qm_val"], dtype=np.float64)
        y_train = np.asarray(z["y_train"], dtype=np.int64)
        y_val = np.asarray(z["y_val"], dtype=np.int64)

        train_ids = z["ids_train"].astype(str).tolist()
        val_ids = z["ids_val"].astype(str).tolist()

    representations = {
        "structural": (xs_train, xs_val),
        "qm_enhanced": (xq_train, xq_val),
    }

    for name, (xt, xv) in representations.items():
        assert xt.shape == (64, 4)
        assert xv.shape[1] == 4
        assert np.isfinite(xt).all()
        assert np.isfinite(xv).all()

    assert len(train_ids) == len(set(train_ids)) == 64
    assert len(val_ids) == len(set(val_ids))
    assert set(train_ids).isdisjoint(val_ids)
    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}

    print("Input and cohort alignment: PASS")

    results = {}

    # Classical controls.
    print("\n===== CLASSICAL CONTROLS =====")

    for name, (xt, xv) in representations.items():
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        )

        model.fit(xt, y_train)
        probabilities = model.predict_proba(xv)[:, 1]

        assert np.isfinite(probabilities).all()

        results[f"classical_{name}"] = {
            "status": "smoke_pass",
            "train_rows": len(xt),
            "validation_rows": len(xv),
            "validation_prediction_count": len(probabilities),
            "prediction_range": [
                float(probabilities.min()),
                float(probabilities.max()),
            ],
            "validation_auroc": float(
                roc_auc_score(y_val, probabilities)
            ),
        }

        print(name, "classical prediction: PASS")

    # PennyLane circuit.
    dev = qml.device(
        "lightning.qubit",
        wires=N_QUBITS,
        shots=None,
    )

    @qml.qnode(dev, interface="autograd", diff_method="best")
    def circuit(x, theta):
        for layer in range(LAYERS):
            for wire in range(N_QUBITS):
                qml.RY(x[wire], wires=wire)
                qml.RZ(x[wire], wires=wire)
                qml.Rot(
                    theta[layer, wire, 0],
                    theta[layer, wire, 1],
                    theta[layer, wire, 2],
                    wires=wire,
                )

            for wire in range(N_QUBITS - 1):
                qml.CNOT(wires=[wire, wire + 1])

        observables = [
            qml.expval(qml.PauliZ(wires=w))
            for w in range(N_QUBITS)
        ]

        observables += [
            qml.expval(
                qml.PauliZ(wires=w)
                @ qml.PauliZ(wires=w + 1)
            )
            for w in range(N_QUBITS - 1)
        ]

        return tuple(observables)

    def predict(X, theta, head, bias):
        output = []

        for row in X:
            features = pnp.stack(circuit(row, theta))
            output.append(sigmoid(pnp.dot(head, features) + bias))

        return pnp.stack(output)

    print("\n===== PENNYLANE HYBRID VQC =====")

    for representation_index, (name, (xt, xv)) in enumerate(
        representations.items()
    ):
        rng = np.random.default_rng(SEED + representation_index)

        theta = pnp.array(
            rng.uniform(-0.25, 0.25, (LAYERS, N_QUBITS, 3)),
            requires_grad=True,
        )

        head = pnp.array(
            rng.normal(0, 0.08, 2 * N_QUBITS - 1),
            requires_grad=True,
        )

        bias = pnp.array(0.0, requires_grad=True)

        x_train = pnp.array(xt, dtype=float)
        y = pnp.array(y_train, dtype=float)

        def loss_fn(t, h, b):
            probabilities = predict(x_train, t, h, b)
            eps = 1e-7

            return -pnp.mean(
                y * pnp.log(probabilities + eps)
                + (1-y) * pnp.log(1-probabilities + eps)
            )

        # Independent optimiser for each representation.
        optimizer = qml.AdamOptimizer(stepsize=0.025)

        initial_loss = float(loss_fn(theta, head, bias))

        for epoch in range(EPOCHS):
            theta, head, bias = optimizer.step(
                loss_fn, theta, head, bias
            )

        final_loss = float(loss_fn(theta, head, bias))

        val_prob = np.asarray(
            predict(
                pnp.array(xv[:16]),
                theta,
                head,
                bias,
            ),
            dtype=float,
        )

        assert val_prob.shape == (16,)
        assert np.isfinite(val_loss := final_loss)
        assert np.isfinite(val_prob).all()

        results[f"pennylane_{name}"] = {
            "status": "smoke_pass",
            "qubits": N_QUBITS,
            "layers": LAYERS,
            "observables": 7,
            "epochs": EPOCHS,
            "initial_training_loss": initial_loss,
            "final_training_loss": final_loss,
            "validation_smoke_predictions": len(val_prob),
            "validation_smoke_prediction_range": [
                float(val_prob.min()),
                float(val_prob.max()),
            ],
            "test_labels_accessed": False,
        }

        print(
            f"{name}: PASS | "
            f"loss {initial_loss:.4f} -> {final_loss:.4f}"
        )

    report = {
        "experiment": "QM-enhanced PennyLane Hybrid VQC smoke test",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "training_size": 64,
        "validation_size": len(val_ids),
        "qubits": N_QUBITS,
        "layers": LAYERS,
        "seed": SEED,
        "pennylane_version": qml.__version__,
        "lightning_backend": True,
        "test_labels_accessed": False,
        "test_evaluation_performed": False,
        "results": results,
        "runtime_seconds": time.perf_counter() - start,
    }

    (OUT / "smoke_test_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== FINAL SMOKE TEST =====")
    print(json.dumps(report, indent=2))
    print("\nReport:", OUT / "smoke_test_report.json")


if __name__ == "__main__":
    main()
