import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, balanced_accuracy_score,
    roc_auc_score, average_precision_score
)

ROOT = Path.cwd()
BASE = ROOT / "experiments/qere_herg/pilot"
OUT = ROOT / "results/qere_herg/f1_analysis"

OUT.mkdir(parents=True, exist_ok=True)

records = []
skipped = []

def metric_row(df, path, model):
    required = {"mol_id", "y_true", "p_pred"}

    if not required.issubset(df.columns):
        return None, "Missing required prediction columns"

    if df["mol_id"].duplicated().any():
        return None, "Duplicate molecule IDs"

    y = pd.to_numeric(df["y_true"], errors="coerce").to_numpy()
    p = pd.to_numeric(df["p_pred"], errors="coerce").to_numpy()

    if not np.isfinite(y).all() or not np.isfinite(p).all():
        return None, "Missing or non-finite values"

    if not set(np.unique(y)).issubset({0, 1}):
        return None, "Labels are not binary"

    if len(np.unique(y)) != 2:
        return None, "Only one class present"

    if np.any((p < 0) | (p > 1)):
        return None, "Prediction scores outside probability range"

    pred = (p >= 0.50).astype(int)

    result = {
        "source_file": str(path.relative_to(ROOT)),
        "model": str(model),
        "molecules": len(y),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
        "threshold": 0.50,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "positive_f1": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "auroc": roc_auc_score(y, p),
        "auprc": average_precision_score(y, p)
    }

    return result, None

print("\n===== QERE VALIDATION F1 SCORING =====")

files = list(BASE.rglob("*.csv"))

print("CSV files found:", len(files))

for path in files:

    path_text = str(path).lower()

    if any(word in path_text for word in [
        "test", "external", "holdout"
    ]):
        continue

    try:
        df = pd.read_csv(path)

        if not {"mol_id", "y_true", "p_pred"}.issubset(df.columns):
            skipped.append({
                "file": str(path.relative_to(ROOT)),
                "reason": "Not a molecule-level probability prediction file"
            })
            continue

        if "model" in df.columns:
            groups = df.groupby("model", sort=False)
        else:
            groups = [("unknown_model", df)]

        for model, part in groups:
            result, error = metric_row(part, path, model)

            if error:
                skipped.append({
                    "file": str(path.relative_to(ROOT)),
                    "model": str(model),
                    "reason": error
                })
                continue

            records.append(result)

            print(
                f"PASS: {model} | "
                f"N={result['molecules']} | "
                f"F1={result['positive_f1']:.4f} | "
                f"AUROC={result['auroc']:.4f}"
            )

    except Exception as e:
        skipped.append({
            "file": str(path.relative_to(ROOT)),
            "reason": str(e)
        })

if not records:
    print("\nNo valid prediction files found.")
    print("Check the prediction CSV locations and schemas.")
    raise SystemExit(1)

result_df = pd.DataFrame(records)
result_df = result_df.sort_values(
    "positive_f1", ascending=False
)

csv_path = OUT / "QERE_ALL_MODEL_F1_RESULTS.csv"
result_df.to_csv(csv_path, index=False)

skipped_path = OUT / "SKIPPED_FILES.csv"
pd.DataFrame(skipped).to_csv(skipped_path, index=False)

summary = {
    "status": "completed",
    "scored_model_groups": len(result_df),
    "prediction_files_found": len(files),
    "threshold": 0.50,
    "test_labels_accessed": False,
    "external_data_accessed": False,
    "results": result_df.to_dict(orient="records"),
    "skipped_files": skipped
}

(OUT / "QERE_F1_SUMMARY.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n===== FINAL MODEL RANKING =====")
print(result_df[[
    "model", "molecules",
    "positive_f1", "macro_f1",
    "precision", "recall",
    "mcc", "auroc", "auprc"
]].to_string(index=False))

print("\n===== OUTPUT FILES =====")
print(csv_path)
print(skipped_path)
print(OUT / "QERE_F1_SUMMARY.json")

print("\nF1 SCORING COMPLETED")
