"""Temporary probe: liblinear tolerance vs runtime and optimum quality."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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

for c_value in (10.0, 1000.0):
    for tol in (1e-4, 1e-3, 1e-2):
        started = time.perf_counter()
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        solver="liblinear",
                        penalty="l1",
                        C=c_value,
                        tol=tol,
                        max_iter=3000,
                        random_state=42,
                    ),
                ),
            ]
        )
        pipeline.fit(x_train, y_train)
        elapsed = time.perf_counter() - started
        probabilities = pipeline.predict_proba(x_validation)[:, 1]
        estimator = pipeline.named_steps["model"]
        n_nonzero = int(np.count_nonzero(estimator.coef_))
        print(
            f"C={c_value:<8g} tol={tol:<8g}: {elapsed:7.1f}s  "
            f"auroc={roc_auc_score(y_validation, probabilities):.4f}  "
            f"n_iter={estimator.n_iter_[0]:5d}  nonzero_coefs={n_nonzero}",
            flush=True,
        )
