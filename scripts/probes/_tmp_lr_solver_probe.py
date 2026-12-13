"""Temporary probe: compare logistic-regression solvers on one frozen fold."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_cv import grouped_folds, scaffold_group_ids
from qktox.classical_v2 import _load_inputs, read_selected_labels_only

config = yaml.safe_load((ROOT / "configs" / "classical_benchmark_v2.yaml").read_text())
metadata, features, _, _ = _load_inputs(ROOT, config)
splits = json.loads((ROOT / config["split_file"]).read_text(encoding="utf-8-sig"))
train_positions = np.asarray(splits["scaffold_r0"]["train"], dtype=np.int64)
labels = read_selected_labels_only(
    ROOT / config["processed_file"], train_positions.tolist(), total_rows=len(metadata)
)
groups = scaffold_group_ids(
    metadata.iloc[train_positions]["scaffold"].tolist(),
    metadata.iloc[train_positions]["mol_id"].tolist(),
)
folds = grouped_folds(labels, groups, 5, 42)
matrix = features["ecfp4_rdkit_2d_14"][train_positions]
train_fold, validation_fold = folds[2]
x_train, x_validation = matrix[train_fold], matrix[validation_fold]
y_train, y_validation = labels[train_fold], labels[validation_fold]

options = [
    ("lbfgs_l2_C0.1", dict(solver="lbfgs", C=0.1, max_iter=3000)),
    ("liblinear_l1_C0.1", dict(solver="liblinear", C=0.1, max_iter=3000, penalty="l1")),
    ("liblinear_l2_C0.1", dict(solver="liblinear", C=0.1, max_iter=3000, penalty="l2")),
    ("saga_l1_C0.1_tol1e-3", dict(solver="saga", C=0.1, max_iter=3000, tol=1e-3, penalty="l1")),
]

for name, kwargs in options:
    started = time.perf_counter()
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(**kwargs, random_state=42))]
    )
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_validation)[:, 1]
    elapsed = time.perf_counter() - started
    estimator = pipeline.named_steps["model"]
    print(
        f"{name}: {elapsed:6.1f}s "
        f"auroc={roc_auc_score(y_validation, probabilities):.4f} "
        f"f1={f1_score(y_validation, (probabilities >= 0.5).astype(int)):.4f} "
        f"n_iter={estimator.n_iter_}",
        flush=True,
    )
