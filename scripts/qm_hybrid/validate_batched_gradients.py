from pathlib import Path
import json
import time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

ROOT = Path(__file__).resolve().parents[2]

COHORT = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/cohorts/scaffold_r0/train_64/features.npz"
)

OUT = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/batch_gradient_validation.json"
)

Q = 4
LAYERS = 2
N = 8
SEED = 20261124

dev = qml.device("lightning.qubit", wires=Q, shots=None)

@qml.qnode(dev, interface="autograd", diff_method="best")
def serial_circuit(x, theta):
    for layer in range(LAYERS):
        for wire in range(Q):
            qml.RY(x[wire], wires=wire)
            qml.RZ(x[wire], wires=wire)
            qml.Rot(*theta[layer, wire], wires=wire)

        for wire in range(Q - 1):
            qml.CNOT(wires=[wire, wire + 1])

    obs = [qml.expval(qml.PauliZ(w)) for w in range(Q)]
    obs += [
        qml.expval(qml.PauliZ(w) @ qml.PauliZ(w + 1))
        for w in range(Q - 1)
    ]
    return tuple(obs)


@qml.qnode(dev, interface="autograd", diff_method="best")
def batched_circuit(X, theta):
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
    return 1.0 / (
        1.0 + pnp.exp(-pnp.clip(x, -30.0, 30.0))
    )


def serial_predict(X, theta, head, bias):
    rows = []
    for x in X:
        features = pnp.stack(serial_circuit(x, theta))
        rows.append(sigmoid(pnp.dot(head, features) + bias))
    return pnp.stack(rows)


def batch_predict(X, theta, head, bias):
    outputs = batched_circuit(X, theta)
    features = pnp.stack(outputs, axis=-1)
    return sigmoid(pnp.dot(features, head) + bias)


def main():
    with np.load(COHORT, allow_pickle=False) as z:
        X = np.asarray(z["X_struct_train"][:N], dtype=float)
        y = np.asarray(z["y_train"][:N], dtype=float)

    rng = np.random.default_rng(SEED)

    theta0 = rng.uniform(-0.25, 0.25, (LAYERS, Q, 3))
    head0 = rng.normal(0, 0.08, 2 * Q - 1)
    bias0 = 0.0

    theta_s = pnp.array(theta0, requires_grad=True)
    head_s = pnp.array(head0, requires_grad=True)
    bias_s = pnp.array(bias0, requires_grad=True)

    theta_b = pnp.array(theta0, requires_grad=True)
    head_b = pnp.array(head0, requires_grad=True)
    bias_b = pnp.array(bias0, requires_grad=True)

    Xs = pnp.array(X)
    ys = pnp.array(y)

    eps = 1e-7

    def serial_loss(t, h, b):
        p = serial_predict(Xs, t, h, b)
        return -pnp.mean(
            ys * pnp.log(p + eps)
            + (1 - ys) * pnp.log(1 - p + eps)
        )

    def batch_loss(t, h, b):
        p = batch_predict(Xs, t, h, b)
        return -pnp.mean(
            ys * pnp.log(p + eps)
            + (1 - ys) * pnp.log(1 - p + eps)
        )

    print("\n===== 1. FORWARD EQUIVALENCE =====")

    ps = np.asarray(
        serial_predict(Xs, theta_s, head_s, bias_s)
    )
    pb = np.asarray(
        batch_predict(Xs, theta_b, head_b, bias_b)
    )

    prediction_error = float(np.max(np.abs(ps - pb)))

    print("Serial shape:", ps.shape)
    print("Batched shape:", pb.shape)
    print("Maximum prediction error:", prediction_error)

    if not np.allclose(ps, pb, atol=1e-9, rtol=0):
        raise RuntimeError("Prediction parity failed.")

    print("\n===== 2. LOSS EQUIVALENCE =====")

    loss_s = float(serial_loss(theta_s, head_s, bias_s))
    loss_b = float(batch_loss(theta_b, head_b, bias_b))

    loss_error = abs(loss_s - loss_b)

    print("Serial loss:", loss_s)
    print("Batched loss:", loss_b)
    print("Loss difference:", loss_error)

    print("\n===== 3. GRADIENT EQUIVALENCE =====")

    grad_s = qml.grad(serial_loss, argnums=(0, 1, 2))(
        theta_s, head_s, bias_s
    )

    grad_b = qml.grad(batch_loss, argnums=(0, 1, 2))(
        theta_b, head_b, bias_b
    )

    names = ["theta", "head", "bias"]
    gradient_errors = {}

    for name, gs, gb in zip(names, grad_s, grad_b):
        error = float(
            np.max(np.abs(np.asarray(gs) - np.asarray(gb)))
        )
        gradient_errors[name] = error
        print(name, "maximum gradient difference:", error)

    print("\n===== 4. ADAM UPDATE EQUIVALENCE =====")

    opt_s = qml.AdamOptimizer(stepsize=0.025)
    opt_b = qml.AdamOptimizer(stepsize=0.025)

    updated_s = opt_s.step(
        serial_loss, theta_s, head_s, bias_s
    )

    updated_b = opt_b.step(
        batch_loss, theta_b, head_b, bias_b
    )

    update_errors = {}

    for name, a, b in zip(names, updated_s, updated_b):
        error = float(
            np.max(np.abs(np.asarray(a) - np.asarray(b)))
        )
        update_errors[name] = error
        print(name, "maximum update difference:", error)

    print("\n===== 5. FORWARD/BACKWARD TIMING =====")

    # Warm-up both implementations.
    qml.grad(serial_loss, argnums=(0, 1, 2))(
        theta_s, head_s, bias_s
    )
    qml.grad(batch_loss, argnums=(0, 1, 2))(
        theta_b, head_b, bias_b
    )

    start = time.perf_counter()

    qml.grad(serial_loss, argnums=(0, 1, 2))(
        theta_s, head_s, bias_s
    )

    serial_seconds = time.perf_counter() - start

    start = time.perf_counter()

    qml.grad(batch_loss, argnums=(0, 1, 2))(
        theta_b, head_b, bias_b
    )

    batch_seconds = time.perf_counter() - start

    print("Serial seconds:", serial_seconds)
    print("Batched seconds:", batch_seconds)
    print("Speedup:", serial_seconds / max(batch_seconds, 1e-12))

    passed = (
        prediction_error < 1e-9
        and loss_error < 1e-9
        and all(v < 1e-8 for v in gradient_errors.values())
        and all(v < 1e-8 for v in update_errors.values())
    )

    report = {
        "status": "PASS" if passed else "FAIL",
        "method": "serial_vs_batched_gradient_validation",
        "pennylane_version": qml.__version__,
        "samples": N,
        "qubits": Q,
        "layers": LAYERS,
        "prediction_max_error": prediction_error,
        "loss_difference": loss_error,
        "gradient_max_errors": gradient_errors,
        "adam_update_max_errors": update_errors,
        "serial_gradient_seconds": serial_seconds,
        "batched_gradient_seconds": batch_seconds,
        "gradient_speedup": serial_seconds / max(batch_seconds, 1e-12),
    }

    OUT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n===== FINAL VERDICT =====")
    print(json.dumps(report, indent=2))
    print("Saved:", OUT)

    if not passed:
        raise SystemExit("Gradient equivalence failed.")


if __name__ == "__main__":
    main()
