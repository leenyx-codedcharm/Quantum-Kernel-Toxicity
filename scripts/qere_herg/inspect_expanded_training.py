import sys
import inspect
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

print("===== 1. QERE CONFIGURATION =====")

config = ROOT / "experiments/qere_herg/configs/qere_herg.yaml"
print(config.read_text(encoding="utf-8"))

print("\n===== 2. QERE MODULE FUNCTIONS =====")

import qktox.qere_herg as qere

for name, obj in vars(qere).items():
    if callable(obj) and not name.startswith("__"):
        try:
            print("\nFUNCTION:", name, inspect.signature(obj))
        except (ValueError, TypeError):
            pass

print("\n===== 3. COMPLETE VQC TRAINING FUNCTIONS =====")

vqc_path = ROOT / "scripts/qere_herg/04_vqc_smoke.py"
source = vqc_path.read_text(encoding="utf-8")
lines = source.splitlines()

for start, end in [(1, 85), (85, 205), (200, 340)]:
    print(f"\n--- LINES {start}-{min(end, len(lines))} ---")
    for i in range(start - 1, min(end, len(lines))):
        print(f"{i+1}: {lines[i]}")

print("\n===== 4. DATA PREPARATION FUNCTIONS =====")

prep_path = ROOT / "scripts/qere_herg/02_prepare_locked_features.py"
source = prep_path.read_text(encoding="utf-8")
lines = source.splitlines()

for i, line in enumerate(lines):
    if line.startswith("def "):
        print(f"\nFUNCTION AT LINE {i+1}: {line}")

print("\n===== 5. DATASET LOADER SOURCE =====")

for name in [
    "load_locked_pilot_inputs",
    "prepare_feature_representation",
    "load_feature_cache",
]:
    obj = getattr(qere, name, None)
    if obj is not None:
        print("\nFUNCTION:", name)
        print(inspect.getsource(obj))

print("\n===== INSPECTION COMPLETE =====")
