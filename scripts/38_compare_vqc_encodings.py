"""Controlled comparison of the VQC input encodings.

The quantum-kernel diagnostic showed that the summation encoding collapses a
2,048-bit fingerprint into a handful of rotation angles, destroying the
molecular similarity structure. The hybrid VQC uses the same summation in its
``angle`` encoding, so the same defect is expected there.

This script trains the same VQC configuration under each encoding on the
same inner cross-validation fold of the same frozen partition, so the only
difference between the runs is the encoding.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_cv import grouped_folds, scaffold_group_ids
from qktox.pennylane_vqc import VQCSpec, train_vqc

FEATURE_ROOT = (
    ROOT
    / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18"
)

OUT = ROOT / "results" / "publication_benchmark_v1" / "quantum_vqc" / "encoding_comparison"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="scaffold_r0")
    parser.add_argument("--sample-size", type=int, default=400)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--qubits", type=int, default=8)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encodings", nargs="*", default=["angle", "projected"])
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(FEATURE_ROOT / "molecule_metadata.csv")
    with np.load(FEATURE_ROOT / "feature_arrays.npz", allow_pickle=False) as archive:
        ecfp4 = np.asarray(archive["ecfp4_2048"], dtype=np.float64)

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(
            encoding="utf-8-sig"
        )
    )
    train_positions = np.asarray(splits[args.split]["train"], dtype=np.int64)
    labels_all = dataset["label"].to_numpy(dtype=np.int8)

    rng = np.random.default_rng(args.seed)
    subset = np.sort(rng.choice(len(train_positions), size=args.sample_size, replace=False))
    positions = train_positions[subset]
    features = ecfp4[positions]
    labels = labels_all[positions]
    groups = scaffold_group_ids(
        metadata.iloc[positions]["scaffold"].tolist(),
        metadata.iloc[positions]["mol_id"].tolist(),
    )

    folds = grouped_folds(labels, groups, args.folds, args.seed)

    rows: list[dict] = []
    for encoding in args.encodings:
        spec = VQCSpec(
            qubits=args.qubits,
            layers=args.layers,
            reuploads=1,
            encoding=encoding,
            gate="RY",
            entanglement="linear",
            readout="sigmoid",
            optimiser="adam",
            learning_rate=0.01,
            extra_observables=True,
            seed=20261119,
        )
        for fold_number, (train_indices, valid_indices) in enumerate(folds):
            started = time.perf_counter()
            result = train_vqc(
                spec,
                features[train_indices],
                labels[train_indices],
                x_eval=features[valid_indices],
                y_eval=labels[valid_indices],
                epochs=args.epochs,
                patience=12,
            )
            elapsed = time.perf_counter() - started
            probabilities = np.asarray(result["eval_probabilities"], dtype=np.float64)
            valid_labels = labels[valid_indices]
            predicted = (probabilities >= 0.5).astype(int)
            history = result["history"]
            best = max(history, key=lambda item: item.get("eval_auroc", -np.inf))
            row = {
                "split": args.split,
                "encoding": encoding,
                "fold": fold_number,
                "qubits": args.qubits,
                "layers": args.layers,
                "n_train": int(len(train_indices)),
                "n_valid": int(len(valid_indices)),
                "auroc": float(roc_auc_score(valid_labels, probabilities)),
                "auprc": float(average_precision_score(valid_labels, probabilities)),
                "f1": float(f1_score(valid_labels, predicted, zero_division=0)),
                "accuracy": float(accuracy_score(valid_labels, predicted)),
                "epochs_run": int(result["epochs_run"]),
                "best_epoch": int(result["best_epoch"]),
                "seconds": elapsed,
            }
            rows.append(row)
            print(
                f"{encoding:10s} fold={fold_number} auroc={row['auroc']:.4f} "
                f"auprc={row['auprc']:.4f} f1={row['f1']:.4f} "
                f"epochs={row['epochs_run']} ({elapsed:.1f}s)",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"encoding_comparison_{args.split}.csv", index=False)

    print("\n--- mean over folds ---")
    print(
        frame.groupby("encoding")[["auroc", "auprc", "f1", "seconds"]]
        .mean()
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
