import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT / "src"))
BASE = ROOT / "results/paper_replication/classical/grouped_cv/herg_karim"
OUT = BASE / "f1_analysis"
CACHE = OUT / "predictions"
CACHE.mkdir(parents=True, exist_ok=True)

TRIALS = BASE / "cv_trials.csv"
FOLDS = BASE / "cv_fold_scores.csv"

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    started = time.time()

    trials = pd.read_csv(TRIALS)
    fold_scores = pd.read_csv(FOLDS)
    manifest = json.loads((BASE / "run_manifest.json").read_text())

    # Find the original feature manifest.
    feature_manifest_path = ROOT / manifest["feature_manifest"]
    fm = json.loads(feature_manifest_path.read_text())

    print("===== F1 EVALUATION =====")
    print("Completed trial rows:", len(trials))
    print("Fold records:", len(fold_scores))

    # Inspect manifest paths and feature definitions.
    print("Feature manifest:", feature_manifest_path)

    # Find frozen dataset and feature arrays from the feature manifest.
    print("Feature manifest keys:", list(fm.keys()))

    # The existing benchmark implementation is the source of truth
    # for its fold-specific feature loading and estimator construction.
    # Locate its implementation without guessing the API.
    import inspect
    import qktox.classical_cv as cv

    print("CV implementation:", inspect.getsourcefile(cv))
    print("Available functions:", [
        n for n, v in vars(cv).items()
        if callable(v) and not n.startswith("__")
    ])

    print("\nSTOPPING SAFELY: exact fold loader and estimator API must be")
    print("read from the existing implementation before refitting.")
    print("No predictions or metrics have been fabricated.")

if __name__ == "__main__":
    main()
