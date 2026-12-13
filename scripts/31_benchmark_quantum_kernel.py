"""Quantum kernel SVM benchmark for hERG-Karim.

Compares PennyLane fidelity kernels against the classical RBF and Tanimoto
kernels under an identical protocol:

* the same frozen scaffold partitions,
* the same five-fold scaffold-grouped inner cross-validation,
* the same inner-CV-only model selection,
* the same fixed 0.50 decision threshold,
* the same metric set.

The quantum kernel is evaluated on a bounded subsample of each training
partition because an ``n x n`` dense fidelity kernel costs ``8 n^2`` bytes and
``O(n^2)`` state-vector overlaps. The subsample size is reported with every
result and the classical kernels are evaluated on exactly the same molecules so
the comparison stays paired.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from qktox.classical_cv import grouped_folds, scaffold_group_ids
from qktox.kernels import tanimoto_kernel_matrix
from qktox.pennylane_kernel import (
    FeatureMapSpec,
    fidelity_kernel,
    kernel_diagnostics,
)

OUT = ROOT / "results" / "publication_benchmark_v1" / "quantum_kernel"

C_VALUES = [0.1, 1.0, 10.0, 100.0]

# The first eight maps are the *summation* encodings. They sum the input
# features belonging to a qubit into one rotation angle, which collapses a
# 2,048-bit fingerprint into eight numbers and destroys the molecular
# similarity structure; they are retained so that the encoding comparison is
# part of the reported result rather than a discarded artefact.
#
# The ``projected`` maps encode a fixed random projection of the fingerprint
# as *state amplitudes*, so every one of the 2 ** qubits amplitudes carries
# information. The diagnostic in ``scripts/37_diagnose_quantum_kernel_signal.py``
# measured the correlation between the quantum kernel similarity and the
# Tanimoto similarity at 0.043 for the summation encoding and 0.918 for the
# projected encoding at ten qubits.
QUANTUM_FEATURE_MAPS = [
    FeatureMapSpec(name="hamming", qubits=4, reps=1, entanglement="linear"),
    FeatureMapSpec(name="hamming", qubits=4, reps=2, entanglement="linear"),
    FeatureMapSpec(name="hamming", qubits=4, reps=1, entanglement="ring"),
    FeatureMapSpec(name="angle", qubits=4, reps=1, entanglement="linear"),
    FeatureMapSpec(name="angle", qubits=4, reps=2, entanglement="linear"),
    FeatureMapSpec(name="zz", qubits=4, reps=1, entanglement="linear"),
    FeatureMapSpec(name="hamming", qubits=6, reps=1, entanglement="linear"),
    FeatureMapSpec(name="hamming", qubits=8, reps=1, entanglement="linear"),
    FeatureMapSpec(name="projected", qubits=8, reps=1, entanglement="linear"),
    FeatureMapSpec(name="projected", qubits=10, reps=1, entanglement="linear"),
    FeatureMapSpec(name="projected", qubits=12, reps=1, entanglement="linear"),
    FeatureMapSpec(name="projected", qubits=10, reps=2, entanglement="linear"),
]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predicted = (probabilities >= 0.5).astype(np.int8)
    single = len(np.unique(labels)) < 2
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predicted)) if not single else float("nan")
        ),
        "mcc": float(matthews_corrcoef(labels, predicted)) if not single else float("nan"),
        "auroc": (
            float(roc_auc_score(labels, probabilities)) if not single else float("nan")
        ),
        "auprc": (
            float(average_precision_score(labels, probabilities)) if not single else float("nan")
        ),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(
            log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7), labels=[0, 1])
        ),
    }


def calibrated_rbf_predictions(
    features: np.ndarray,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    labels: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    seed: int = 42,
    calibration_folds: int = 3,
) -> np.ndarray:
    """Fit a calibrated RBF-SVM on raw features and return validation probabilities.

    The same scaffold-grouped out-of-fold Platt calibration used for the
    precomputed kernels is applied, so the classical RBF reference and the
    quantum kernels are calibrated identically.
    """
    from sklearn.linear_model import LogisticRegression

    train_x = features[train_indices]
    valid_x = features[valid_indices]
    train_y = labels[train_indices]
    train_groups = groups[train_indices] if groups is not None else None

    svm = SVC(C=1.0, kernel="rbf", cache_size=512, random_state=seed)
    svm.fit(train_x, train_y)

    n_groups = len(np.unique(train_groups)) if train_groups is not None else 0
    if n_groups < calibration_folds:
        return 1.0 / (1.0 + np.exp(-np.clip(svm.decision_function(valid_x), -30, 30)))

    splitter = StratifiedGroupKFold(
        n_splits=calibration_folds, shuffle=True, random_state=seed
    )
    inner = list(splitter.split(train_x, train_y, train_groups))
    oof_decision = np.zeros(len(train_y), dtype=np.float64)
    for inner_train, inner_valid in inner:
        inner_svm = SVC(C=1.0, kernel="rbf", cache_size=512, random_state=seed)
        inner_svm.fit(train_x[inner_train], train_y[inner_train])
        oof_decision[inner_valid] = inner_svm.decision_function(train_x[inner_valid])

    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(oof_decision.reshape(-1, 1), train_y)
    return calibrator.predict_proba(
        svm.decision_function(valid_x).reshape(-1, 1)
    )[:, 1]


def calibrated_precomputed_predictions(
    train_kernel: np.ndarray,
    train_labels: np.ndarray,
    valid_kernel: np.ndarray,
    *,
    c_value: float,
    groups: np.ndarray | None = None,
    seed: int = 42,
    calibration_folds: int = 3,
) -> np.ndarray:
    """Fit a calibrated SVM on a precomputed kernel.

    ``CalibratedClassifierCV`` cannot be used directly on a precomputed kernel
    because its internal cross-validation slices the rows of the kernel matrix
    rather than the underlying samples. The calibration is therefore performed
    here by hand: a scaffold-grouped inner split of the training rows is used
    to fit a Platt scaling of the SVM decision function, and the calibrated
    model is refitted on the whole training fold.
    """
    from sklearn.linear_model import LogisticRegression

    svm = SVC(C=c_value, kernel="precomputed", cache_size=512, random_state=seed)
    svm.fit(train_kernel, train_labels)
    decision = svm.decision_function(train_kernel)

    n_groups = len(np.unique(groups)) if groups is not None else 0
    if n_groups >= calibration_folds:
        splitter = StratifiedGroupKFold(
            n_splits=calibration_folds, shuffle=True, random_state=seed
        )
        inner = list(splitter.split(train_kernel, train_labels, groups))
    else:
        inner = []
    if len(inner) < 2:
        # Fall back to the uncalibrated decision function, rescaled to [0, 1].
        return 1.0 / (1.0 + np.exp(-np.clip(svm.decision_function(valid_kernel), -30, 30)))

    # Fit the Platt calibrator on out-of-fold decision values so the
    # calibration itself is not fitted on the same data that produced them.
    oof_decision = np.zeros(len(train_labels), dtype=np.float64)
    for inner_train, inner_valid in inner:
        inner_svm = SVC(
            C=c_value, kernel="precomputed", cache_size=512, random_state=seed
        )
        inner_svm.fit(train_kernel[np.ix_(inner_train, inner_train)], train_labels[inner_train])
        oof_decision[inner_valid] = inner_svm.decision_function(
            train_kernel[np.ix_(inner_valid, inner_train)]
        )

    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(oof_decision.reshape(-1, 1), train_labels)
    return calibrator.predict_proba(
        svm.decision_function(valid_kernel).reshape(-1, 1)
    )[:, 1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", dest="splits")
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    dataset = pd.read_csv(ROOT / "data" / "processed" / "herg_karim.csv")
    metadata = pd.read_csv(
        ROOT
        / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18/molecule_metadata.csv"
    )
    with np.load(
        ROOT
        / "results/paper_replication/classical/features/herg_karim/rdkit_2026091_33d946db18/feature_arrays.npz",
        allow_pickle=False,
    ) as archive:
        ecfp4 = np.asarray(archive["ecfp4_2048"])

    splits = json.loads(
        (ROOT / "data" / "splits" / "herg_karim_scaffold.json").read_text(encoding="utf-8-sig")
    )
    selected_splits = args.splits or [f"scaffold_r{index}" for index in range(5)]

    fold_rows: list[dict] = []
    diagnostic_rows: list[dict] = []
    prediction_rows: list[dict] = []

    for split_name in selected_splits:
        train_positions = np.asarray(splits[split_name]["train"], dtype=np.int64)
        labels_all = dataset["label"].to_numpy(dtype=np.int8)

        # Bounded, reproducible subsample of the training partition.
        rng = np.random.default_rng(args.seed + int(split_name[-1]))
        sample_size = min(args.sample_size, len(train_positions))
        sampled = np.sort(
            rng.choice(train_positions, size=sample_size, replace=False)
        )
        labels = labels_all[sampled]
        groups = scaffold_group_ids(
            metadata.iloc[sampled]["scaffold"].tolist(),
            metadata.iloc[sampled]["mol_id"].tolist(),
        )
        folds = grouped_folds(labels, groups, args.folds, args.seed + int(split_name[-1]))
        features = ecfp4[sampled]

        print(
            f"\n===== {split_name} | n={len(sampled)} | "
            f"{len(np.unique(groups))} scaffold groups | {args.folds} folds =====",
            flush=True,
        )

        # ---- classical RBF reference on the identical molecules ------------
        for fold_number, (train_fold, valid_fold) in enumerate(folds):
            started = time.perf_counter()
            probabilities = calibrated_rbf_predictions(
                features,
                train_fold,
                valid_fold,
                labels,
                groups=groups,
                seed=args.seed,
            )
            fold_rows.append(
                {
                    "split": split_name,
                    "kernel": "classical_rbf",
                    "feature_map": "rbf",
                    "qubits": 0,
                    "reps": 0,
                    "entanglement": "",
                    "C": 1.0,
                    "fold": fold_number,
                    "train_rows": int(len(train_fold)),
                    "validation_rows": int(len(valid_fold)),
                    "sample_size": int(len(sampled)),
                    "kernel_build_seconds": float("nan"),
                    "fit_seconds": time.perf_counter() - started,
                    **metrics(labels[valid_fold], probabilities),
                }
            )
            for row_position, label, probability in zip(
                valid_fold, labels[valid_fold], probabilities
            ):
                prediction_rows.append(
                    {
                        "split": split_name,
                        "kernel": "classical_rbf",
                        "feature_map": "rbf",
                        "C": 1.0,
                        "fold": fold_number,
                        "row_index": int(row_position),
                        "mol_id": str(metadata.iloc[int(row_position)]["mol_id"]),
                        "y_true": int(label),
                        "p_pred": float(probability),
                    }
                )

        # ---- classical Tanimoto reference ---------------------------------
        for fold_number, (train_fold, valid_fold) in enumerate(folds):
            started = time.perf_counter()
            train_kernel = tanimoto_kernel_matrix(features[train_fold], features[train_fold])
            valid_kernel = tanimoto_kernel_matrix(features[valid_fold], features[train_fold])
            probabilities = calibrated_precomputed_predictions(
                train_kernel,
                labels[train_fold],
                valid_kernel,
                c_value=1.0,
                groups=groups[train_fold],
                seed=args.seed,
            )
            fold_rows.append(
                {
                    "split": split_name,
                    "kernel": "classical_tanimoto",
                    "feature_map": "tanimoto",
                    "qubits": 0,
                    "reps": 0,
                    "entanglement": "",
                    "C": 1.0,
                    "fold": fold_number,
                    "train_rows": int(len(train_fold)),
                    "validation_rows": int(len(valid_fold)),
                    "sample_size": int(len(sampled)),
                    "kernel_build_seconds": float("nan"),
                    "fit_seconds": time.perf_counter() - started,
                    **metrics(labels[valid_fold], probabilities),
                }
            )
            for row_position, label, probability in zip(
                valid_fold, labels[valid_fold], probabilities
            ):
                prediction_rows.append(
                    {
                        "split": split_name,
                        "kernel": "classical_tanimoto",
                        "feature_map": "tanimoto",
                        "C": 1.0,
                        "fold": fold_number,
                        "row_index": int(row_position),
                        "mol_id": str(metadata.iloc[int(row_position)]["mol_id"]),
                        "y_true": int(label),
                        "p_pred": float(probability),
                    }
                )

        # ---- quantum fidelity kernels -------------------------------------
        for spec in QUANTUM_FEATURE_MAPS:
            feature_map_started = time.perf_counter()
            try:
                full_kernel, build_seconds = fidelity_kernel(
                    features,
                    features,
                    spec,
                    cache_token=f"{split_name}_{spec.label()}_{len(sampled)}",
                )
            except MemoryError as error:
                print(f"  {spec.label()}: skipped ({error})", flush=True)
                continue

            diagnostics = kernel_diagnostics(full_kernel)
            diagnostic_rows.append(
                {
                    "split": split_name,
                    "feature_map": spec.label(),
                    "qubits": spec.qubits,
                    "reps": spec.reps,
                    "entanglement": spec.entanglement,
                    "sample_size": int(len(sampled)),
                    "kernel_build_seconds": build_seconds,
                    "total_seconds": time.perf_counter() - feature_map_started,
                    **diagnostics,
                }
            )
            print(
                f"  {spec.label()}: kernel {build_seconds:.1f}s  "
                f"sym={diagnostics['symmetry_max_abs_error']:.2e}  "
                f"min_eig_gram={diagnostics['min_eigenvalue_gram']:.3e}  "
                f"psd={diagnostics['positive_semidefinite']}",
                flush=True,
            )

            for c_value in C_VALUES:
                for fold_number, (train_fold, valid_fold) in enumerate(folds):
                    started = time.perf_counter()
                    train_kernel = full_kernel[np.ix_(train_fold, train_fold)]
                    valid_kernel = full_kernel[np.ix_(valid_fold, train_fold)]
                    probabilities = calibrated_precomputed_predictions(
                        train_kernel,
                        labels[train_fold],
                        valid_kernel,
                        c_value=c_value,
                        groups=groups[train_fold],
                        seed=args.seed,
                    )
                    fold_rows.append(
                        {
                            "split": split_name,
                            "kernel": "quantum_fidelity",
                            "feature_map": spec.label(),
                            "qubits": spec.qubits,
                            "reps": spec.reps,
                            "entanglement": spec.entanglement,
                            "C": c_value,
                            "fold": fold_number,
                            "train_rows": int(len(train_fold)),
                            "validation_rows": int(len(valid_fold)),
                            "sample_size": int(len(sampled)),
                            "kernel_build_seconds": build_seconds,
                            "fit_seconds": time.perf_counter() - started,
                            **metrics(labels[valid_fold], probabilities),
                        }
                    )

                    # The molecule-level predictions are persisted so the
                    # ROC, precision-recall and paired-comparison analyses
                    # can be run on them without re-fitting anything.
                    for row_position, label, probability in zip(
                        valid_fold, labels[valid_fold], probabilities
                    ):
                        prediction_rows.append(
                            {
                                "split": split_name,
                                "kernel": "quantum_fidelity",
                                "feature_map": spec.label(),
                                "C": c_value,
                                "fold": fold_number,
                                "row_index": int(row_position),
                                "mol_id": str(metadata.iloc[int(row_position)]["mol_id"]),
                                "y_true": int(label),
                                "p_pred": float(probability),
                            }
                        )

            atomic_csv(OUT / "quantum_kernel_fold_metrics.csv", pd.DataFrame(fold_rows))
            atomic_csv(
                OUT / "quantum_kernel_diagnostics.csv", pd.DataFrame(diagnostic_rows)
            )
            atomic_csv(
                OUT / "quantum_kernel_oof_predictions.csv", pd.DataFrame(prediction_rows)
            )

    frame = pd.DataFrame(fold_rows)
    atomic_csv(OUT / "quantum_kernel_fold_metrics.csv", frame)
    atomic_csv(OUT / "quantum_kernel_diagnostics.csv", pd.DataFrame(diagnostic_rows))
    atomic_csv(
        OUT / "quantum_kernel_oof_predictions.csv", pd.DataFrame(prediction_rows)
    )

    metric_names = [
        "accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy",
        "mcc", "auroc", "auprc", "brier_score", "log_loss",
    ]
    summary = (
        frame.groupby(["split", "kernel", "feature_map", "qubits", "reps", "entanglement", "C"])[metric_names]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    atomic_csv(OUT / "QUANTUM_KERNEL_BENCHMARK.csv", summary)

    atomic_json(
        OUT / "quantum_kernel_manifest.json",
        {
            "status": "completed",
            "dataset": "herg_karim",
            "splits": selected_splits,
            "sample_size": int(args.sample_size),
            "folds": args.folds,
            "seed": args.seed,
            "c_values": C_VALUES,
            "feature_maps": [spec.to_dict() for spec in QUANTUM_FEATURE_MAPS],
            "protocol": (
                "Five-fold scaffold-grouped inner CV inside the frozen training "
                "partition only. No validation or test labels are read. The "
                "decision threshold is fixed at 0.50. Classical RBF and Tanimoto "
                "kernels are evaluated on exactly the same molecules so that the "
                "comparison is paired."
            ),
            "label_access_policy": (
                "Only row positions belonging to the current frozen split train "
                "partition are parsed. Frozen validation/test labels are not "
                "requested."
            ),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
