import sys
import inspect
import json
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import qktox.classical_cv as cv

print("\n===== 1. REQUIRED FUNCTION SIGNATURES =====")

names = [
    "candidate_grid",
    "grouped_folds",
    "make_estimator",
    "fingerprint_matrix",
    "scaffold_group_ids",
    "tanimoto_kernel_matrix",
]

for name in names:
    obj = getattr(cv, name)
    print(f"\n{name}{inspect.signature(obj)}")
    print(inspect.getsource(obj))

print("\n===== 2. FEATURE MANIFEST OUTPUTS =====")

p = (
    ROOT / "results/paper_replication/classical/features/"
    "herg_karim/rdkit_2026091_33d946db18/feature_manifest.json"
)

manifest = json.loads(p.read_text(encoding="utf-8"))

for name, value in manifest["outputs"].items():
    print("\n", name)
    print(json.dumps(value, indent=2)[:2500])

print("\n===== 3. CLASSICAL CONFIGURATION =====")

config = ROOT / "configs/classical_benchmark.yaml"

if config.exists():
    print(config.read_text(encoding="utf-8"))
else:
    print("Configuration file not found:", config)

print("\n===== 4. OTHER BENCHMARK MODULES =====")

for module_name in [
    "qktox.classical_benchmark",
    "qktox.classical_features",
    "qktox.classical_locking",
]:
    try:
        module = __import__(module_name, fromlist=["*"])
        print("\nMODULE:", module_name)

        for name, obj in vars(module).items():
            if callable(obj) and not name.startswith("_"):
                try:
                    print(name, inspect.signature(obj))
                except (ValueError, TypeError):
                    pass
    except Exception as e:
        print("MODULE ERROR:", module_name, str(e))

print("\n===== SOURCE INSPECTION COMPLETE =====")
