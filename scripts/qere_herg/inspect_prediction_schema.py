import pandas as pd
from pathlib import Path

root = Path.cwd()

print("\n===== QERE CSV FILE INSPECTION =====")

files = []

for folder in ["results", "experiments"]:
    base = root / folder
    if base.exists():
        files.extend([
            p for p in base.rglob("*.csv")
            if "qere" in str(p).lower()
            and "f1_analysis" not in str(p).lower()
        ])

print("CSV files found:", len(files))

for i, path in enumerate(files, 1):
    print("\n" + "=" * 75)
    print(f"FILE {i}: {path.relative_to(root)}")

    try:
        df = pd.read_csv(path, nrows=5)
        print("Columns:", df.columns.tolist())
        print("Shape:", pd.read_csv(path).shape)
        print("\nSample rows:")
        print(df.head(3).to_string(index=False))
    except Exception as e:
        print("READ ERROR:", e)

print("\n===== OTHER QERE OUTPUT FILES =====")

for folder in ["results", "experiments"]:
    base = root / folder
    if base.exists():
        for ext in ["*.npz", "*.json", "*.parquet"]:
            for p in base.rglob(ext):
                if "qere" in str(p).lower():
                    print(p.relative_to(root))

print("\nINSPECTION COMPLETE")
