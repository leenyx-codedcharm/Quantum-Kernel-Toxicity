import sys
import inspect
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

import qktox.classical_cv as cv

for name in [
    "candidate_grid",
    "make_estimator",
    "grouped_folds",
    "run_grouped_cv_timing_pilot",
]:
    print("\n" + "=" * 70)
    print("FUNCTION:", name)
    obj = getattr(cv, name)
    print("SIGNATURE:", inspect.signature(obj))
    print(inspect.getsource(obj))

print("\n===== CURRENT CONFIGURATION =====")

for path in [
    Path("configs/classical_benchmark.yaml"),
]:
    if path.exists():
        print(path.read_text(encoding="utf-8"))

print("\n===== INSPECTION COMPLETE =====")
