import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT / "results/quantum_benchmarks/herg_karim/"
    "qm_hybrid_v1/test_evaluation_r0_train64"
)

OUT = BASE / "statistical_analysis"
OUT.mkdir(parents=True, exist_ok=True)

names = [
    "classical_structural",
    "classical_qm_enhanced",
    "pennylane_structural",
    "pennylane_qm_enhanced",
]

frames = {}

for name in names:
    path = BASE / f"{name}_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df["mol_id"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {name}")

    frames[name] = df

reference = frames[names[0]]

for name in names[1:]:
    current = frames[name]

    if not reference["mol_id"].equals(current["mol_id"]):
        raise ValueError(f"Molecule order mismatch: {name}")

    if not reference["y_true"].equals(current["y_true"]):
        raise ValueError(f"Label mismatch: {name}")

y = reference["y_true"].to_numpy(dtype=int)

probabilities = {
    name: frames[name]["p_pred"].to_numpy(dtype=float)
    for name in names
}

for name, p in probabilities.items():
    if not np.isfinite(p).all():
        raise ValueError(f"Non-finite predictions: {name}")

    if ((p < 0) | (p > 1)).any():
        raise ValueError(f"Invalid probabilities: {name}")

print("Matched test IDs:", len(y))
print("Negative:", int((y == 0).sum()))
print("Positive:", int((y == 1).sum()))

observed = {}

for name, p in probabilities.items():
    observed[name] = {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
    }

# Stratified paired bootstrap: all models use identical resampled rows.
rng = np.random.default_rng(20261124)
N_BOOT = 5000

negative = np.flatnonzero(y == 0)
positive = np.flatnonzero(y == 1)

bootstrap_scores = {
    name: {"auroc": [], "auprc": []}
    for name in names
}

pairs = [
    ("classical_structural", "pennylane_structural"),
    ("classical_qm_enhanced", "pennylane_qm_enhanced"),
    ("classical_structural", "classical_qm_enhanced"),
    ("pennylane_structural", "pennylane_qm_enhanced"),
]

differences = {
    f"{a}_minus_{b}": {"auroc": [], "auprc": []}
    for a, b in pairs
}

for _ in range(N_BOOT):
    sample = np.concatenate([
        rng.choice(negative, size=len(negative), replace=True),
        rng.choice(positive, size=len(positive), replace=True),
    ])

    rng.shuffle(sample)
    ys = y[sample]

    scores = {}

    for name in names:
        p = probabilities[name][sample]

        scores[name] = {
            "auroc": roc_auc_score(ys, p),
            "auprc": average_precision_score(ys, p),
        }

        for metric in ["auroc", "auprc"]:
            bootstrap_scores[name][metric].append(
                scores[name][metric]
            )

    for a, b in pairs:
        key = f"{a}_minus_{b}"

        for metric in ["auroc", "auprc"]:
            differences[key][metric].append(
                scores[a][metric] - scores[b][metric]
            )

def interval(values):
    return [
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    ]

report = {
    "method": "paired stratified bootstrap",
    "bootstrap_replicates": N_BOOT,
    "seed": 20261124,
    "test_molecules": len(y),
    "models": {},
    "paired_differences": {},
    "test_data_used_for_model_selection": False,
}

for name in names:
    report["models"][name] = {
        metric: {
            "estimate": observed[name][metric],
            "ci_95": interval(bootstrap_scores[name][metric]),
        }
        for metric in ["auroc", "auprc"]
    }

for key, metric_samples in differences.items():
    report["paired_differences"][key] = {
        metric: {
            "mean_difference": float(np.mean(samples)),
            "ci_95": interval(samples),
            "bootstrap_probability_positive": float(
                np.mean(np.asarray(samples) > 0)
            ),
        }
        for metric, samples in metric_samples.items()
    }

path = OUT / "paired_bootstrap_comparison.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n===== MODEL CONFIDENCE INTERVALS =====")

for name, values in report["models"].items():
    print("\n", name)

    for metric, result in values.items():
        print(
            metric,
            round(result["estimate"], 4),
            result["ci_95"],
        )

print("\n===== PAIRED MODEL DIFFERENCES =====")

for name, values in report["paired_differences"].items():
    print("\n", name)

    for metric, result in values.items():
        print(
            metric,
            "difference:",
            round(result["mean_difference"], 4),
            "95% CI:",
            result["ci_95"],
        )

print("\nSaved:", path)
print("\nSTATISTICAL ANALYSIS COMPLETED")
