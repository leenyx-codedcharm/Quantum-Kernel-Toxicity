from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(".")
BASE = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1"
DATA = ROOT / "data/processed/herg_karim.csv"

sizes = [64, 128, 256, 512, 1024]
splits = [f"scaffold_r{i}" for i in range(5)]

processed = pd.read_csv(DATA, usecols=["label"])
all_labels = processed["label"].to_numpy(dtype=int)

overall = pd.DataFrame([
    {
        "dataset": "Curated hERG-Karim",
        "negative": int((all_labels == 0).sum()),
        "positive": int((all_labels == 1).sum()),
        "total": len(all_labels),
    }
])

records = []

for split in splits:
    for size in sizes:
        p = (
            BASE / "cohorts" / split
            / f"train_{size}" / "features.npz"
        )

        with np.load(p, allow_pickle=False) as z:
            yt = z["y_train"].astype(int)
            yv = z["y_val"].astype(int)
            test_ids = z["ids_test"].astype(str)

        indices = np.array([
            int(x.rsplit("_", 1)[1]) for x in test_ids
        ])
        ytest = all_labels[indices]

        for partition, y in [
            ("Training", yt),
            ("Validation", yv),
            ("Test", ytest),
        ]:
            records.append({
                "scaffold": split,
                "training_size_requested": size,
                "partition": partition,
                "negative": int((y == 0).sum()),
                "positive": int((y == 1).sum()),
                "total": len(y),
                "positive_percentage": round(
                    100 * float((y == 1).mean()), 2
                ),
            })

distribution = pd.DataFrame(records)

OUT = ROOT / "results/reports/herg_karim"
OUT.mkdir(parents=True, exist_ok=True)

overall.to_csv(OUT / "overall_class_distribution.csv", index=False)
distribution.to_csv(
    OUT / "positive_negative_distribution_all_cohorts.csv",
    index=False,
)

print("\n===== OVERALL DATASET DISTRIBUTION =====")
print(overall.to_string(index=False))

print("\n===== SCAFFOLD R0: TRAINING DATA =====")
print(
    distribution[
        (distribution.scaffold == "scaffold_r0")
        & (distribution.partition == "Training")
    ].to_string(index=False)
)

print("\n===== SCAFFOLD R0: VALIDATION AND TEST =====")
print(
    distribution[
        (distribution.scaffold == "scaffold_r0")
        & (distribution.partition != "Training")
    ].to_string(index=False)
)

print("\n===== ALL FIVE SCAFFOLD SPLITS =====")
print(
    distribution.groupby(
        ["scaffold", "partition", "training_size_requested"]
    )[["negative", "positive", "total"]]
    .sum()
    .to_string()
)

print("\nSaved:")
print(OUT / "overall_class_distribution.csv")
print(OUT / "positive_negative_distribution_all_cohorts.csv")
