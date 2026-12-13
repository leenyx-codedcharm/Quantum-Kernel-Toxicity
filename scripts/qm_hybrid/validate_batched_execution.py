from pathlib import Path
import time
import numpy as np
import pennylane as qml

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1"

COHORT = BASE / "cohorts/scaffold_r0/train_64/features.npz"
LOCK_DIR = BASE / "validation_r0_train64"

Q = 4
LAYERS = 2
N = 32

dev = qml.device("lightning.qubit", wires=Q, shots=None)

@qml.qnode(dev)
def single_circuit(x, theta):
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

@qml.qnode(dev)
def batch_circuit(X, theta):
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

with np.load(COHORT, allow_pickle=False) as z:
    datasets = {
        "structural": z["X_struct_val"][:N],
        "qm_enhanced": z["X_qm_val"][:N],
    }

results = {}

for name, X in datasets.items():
    lock = __import__("json").loads(
        (LOCK_DIR / f"{name}_selection_lock.json").read_text()
    )
    model = np.load(LOCK_DIR / f"{name}_selected_model.npz")

    theta = model["theta"]
    X = np.asarray(X, dtype=float)

    start = time.perf_counter()
    serial = np.stack([
        np.asarray(single_circuit(row, theta), dtype=float)
        for row in X
    ])
    serial_time = time.perf_counter() - start

    start = time.perf_counter()

    try:
        batched_raw = batch_circuit(X, theta)
        batched = np.stack(
            [np.asarray(v, dtype=float) for v in batched_raw],
            axis=-1,
        )

        batch_time = time.perf_counter() - start

        max_error = float(np.max(np.abs(serial - batched)))
        passed = bool(
            batched.shape == serial.shape
            and np.allclose(serial, batched, atol=1e-9, rtol=0)
        )

        results[name] = {
            "status": "PASS" if passed else "FAIL",
            "shape": list(batched.shape),
            "max_absolute_error": max_error,
            "serial_seconds": serial_time,
            "batched_seconds": batch_time,
            "speedup": serial_time / max(batch_time, 1e-12),
        }

    except Exception as exc:
        results[name] = {
            "status": "BATCH_UNSUPPORTED",
            "serial_seconds": serial_time,
            "error": str(exc),
        }

    print("\n", name)
    print(results[name])

print("\n===== FINAL BATCH VALIDATION =====")

for name, result in results.items():
    print(name, result["status"])

if any(r["status"] != "PASS" for r in results.values()):
    raise SystemExit("Batched circuit validation did not pass.")

out = BASE / "batch_execution_validation.json"
out.write_text(
    __import__("json").dumps(results, indent=2),
    encoding="utf-8",
)

print("\nSaved:", out)
print("BATCH VALIDATION PASSED")
