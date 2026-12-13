"""Temporary probe: end-to-end VQC comparison of PauliZ vs overlap readout."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import StratifiedGroupKFold

from qktox.pennylane_vqc import VQCSpec, train_vqc


def scaffold_group_ids(scaffolds, molecule_ids):
    groups = []
    for scaffold, molecule_id in zip(scaffolds, molecule_ids):
        if isinstance(scaffold, str) and scaffold.strip():
            groups.append(f"scaffold_{scaffold}")
        else:
            groups.append(f"molecule_{molecule_id}")
    return np.asarray(groups)


def grouped_folds(labels, groups, n_splits, seed):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

import csv

with open(ROOT / "data" / "processed" / "herg_karim.csv", newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    labels_all = np.asarray([int(row["label"]) for row in reader], dtype=np.int8)

with open(FEATURE_ROOT / "molecule_metadata.csv", newline="", encoding="utf-8") as handle:
    reader = csv.DictReader(handle)
    scaffolds_all = [row["scaffold"] for row in reader]
with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
    ecfp4 = np.asarray(archive["ecfp4_2048"])

splits = json.loads(
    (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(encoding="utf-8-sig")
)

split_name = "scaffold_r0"
train_positions = np.asarray(splits[split_name]["train"], dtype=np.int64)
labels = labels_all[train_positions]
features = ecfp4[train_positions]
scaffolds = [scaffolds_all[int(i)] for i in train_positions]
groups = scaffold_group_ids(list(scaffolds), [f"m{i}" for i in range(len(train_positions))])

rng = np.random.default_rng(42)
sampled = np.sort(rng.choice(len(features), size=512, replace=False))
sf, sl, sg = features[sampled], labels[sampled], groups[sampled]
folds = grouped_folds(sl, sg, 5, 42)

for readout in ("sigmoid", "overlap"):
    spec = VQCSpec(
        qubits=8,
        layers=2,
        reuploads=1,
        encoding="projected",
        readout=readout,
        optimiser="adam",
        learning_rate=0.01,
    )
    aurocs, f1s = [], []
    started = time.perf_counter()
    for train_idx, valid_idx in folds:
        result = train_vqc(
            spec,
            sf[train_idx],
            sl[train_idx],
            x_eval=sf[valid_idx],
            y_eval=sl[valid_idx],
            epochs=30,
            patience=10,
        )
        probabilities = np.asarray(result["eval_probabilities"])
        from sklearn.metrics import f1_score, roc_auc_score

        aurocs.append(roc_auc_score(sl[valid_idx], probabilities))
        f1s.append(f1_score(sl[valid_idx], (probabilities >= 0.5).astype(int)))
    print(
        f"readout={readout:>8}: auroc={np.mean(aurocs):.4f}±{np.std(aurocs):.4f}  "
        f"f1={np.mean(f1s):.4f}±{np.std(f1s):.4f}  ({time.perf_counter()-started:.1f}s)",
        flush=True,
    )
