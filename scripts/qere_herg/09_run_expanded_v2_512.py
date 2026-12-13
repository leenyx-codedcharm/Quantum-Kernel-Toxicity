"""Run isolated 512-molecule QERE-hERG expanded_v2 experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import build_vqc_qnode


SEEDS = (20261201, 20261202, 20261203)
QUANTUM_CONFIGS = (
    ("Q1", "ecfp4_rdkit_2d_14__anova__4d", 2, True),
    ("Q2", "ecfp4_rdkit_2d_14__anova__8d", 2, True),
    ("Q3", "ecfp4_rdkit_2d_14__anova__8d", 3, True),
    ("Q4", "ecfp4_rdkit_2d_14__pca__4d", 2, True),
)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _save_checkpoint(path: Path, probabilities: np.ndarray, history: list[dict[str, Any]], status: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            probabilities=np.asarray(probabilities, dtype=np.float64),
            history=np.asarray(json.dumps(history), dtype=str),
            status=np.asarray(json.dumps(status), dtype=str),
        )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def classification_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    if len(labels) != len(probabilities):
        raise ValueError("Metric arrays are misaligned")
    predicted = (probabilities >= 0.5).astype(np.int8)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    return {
        "threshold": 0.5,
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "positive_f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
    }


def verify_512_cohort(root: Path) -> dict[str, Any]:
    archive_path = root / "experiments/qere_herg/expanded_v1/data/cohort_512_scaffold_r0.npz"
    previous_archive = root / "experiments/qere_herg/expanded_v1/data/cohort_256_scaffold_r0.npz"
    if not archive_path.is_file() or not previous_archive.is_file():
        raise FileNotFoundError("Required nested expanded-v1 cohorts are missing")
    with np.load(archive_path, allow_pickle=False) as archive:
        train_ids = archive["train_mol_id"].astype(str)
        train_smiles = archive["train_smiles"].astype(str)
        train_labels = archive["train_y"].astype(np.int8)
        train_positions = archive["train_row_index"].astype(np.int64)
        val_ids = archive["validation_mol_id"].astype(str)
        val_smiles = archive["validation_smiles"].astype(str)
        val_labels = archive["validation_y"].astype(np.int8)
        val_positions = archive["validation_row_index"].astype(np.int64)
    with np.load(previous_archive, allow_pickle=False) as previous:
        previous_train_ids = previous["train_mol_id"].astype(str)
        previous_val_ids = previous["validation_mol_id"].astype(str)
        previous_val_labels = previous["validation_y"].astype(np.int8)
    if len(train_ids) != 512 or len(set(train_ids.tolist())) != 512:
        raise ValueError("512 training cohort is not unique")
    if len(val_ids) != 869 or len(set(val_ids.tolist())) != 869:
        raise ValueError("Validation cohort is not unique")
    if set(train_ids) & set(val_ids):
        raise ValueError("Training and validation molecule IDs overlap")
    if not set(previous_train_ids).issubset(set(train_ids)):
        raise ValueError("512 cohort is not nested inside the 256 cohort")
    if not np.array_equal(val_ids, previous_val_ids):
        raise ValueError("Validation IDs changed from the 256-molecule smoke")
    if not np.array_equal(val_labels, previous_val_labels):
        raise ValueError("Validation labels changed from the 256-molecule smoke")
    if not np.array_equal(
        train_ids,
        [f"herg_karim_{position:06d}" for position in train_positions],
    ):
        raise ValueError("Training IDs and row positions are misaligned")
    if not np.array_equal(
        val_ids,
        [f"herg_karim_{position:06d}" for position in val_positions],
    ):
        raise ValueError("Validation IDs and row positions are misaligned")
    if not set(np.unique(train_labels)).issubset({0, 1}) or not set(np.unique(val_labels)).issubset({0, 1}):
        raise ValueError("Labels are not binary")
    if len(train_smiles) != 512 or len(val_smiles) != 869:
        raise ValueError("SMILES arrays are misaligned")
    return {
        "archive_path": archive_path,
        "train_ids": train_ids,
        "train_smiles": train_smiles,
        "train_labels": train_labels,
        "train_positions": train_positions,
        "val_ids": val_ids,
        "val_smiles": val_smiles,
        "val_labels": val_labels,
        "val_positions": val_positions,
    }


def run_classical(output_dir: Path, data: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    archive = np.load(data["archive_path"], allow_pickle=False)
    predictions: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    train_ids = data["train_ids"]
    val_ids = data["val_ids"]
    train_labels = data["train_labels"]
    val_labels = data["val_labels"]
    representations = (
        "ecfp4_rdkit_2d_14",
        "ecfp4_rdkit_2d_14__anova__4d",
        "ecfp4_rdkit_2d_14__anova__8d",
        "ecfp4_rdkit_2d_14__pca__4d",
    )
    models = (
        ("random_forest", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=20261201,
            n_jobs=1,
        )),
        ("lightgbm", LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            class_weight="balanced",
            objective="binary",
            random_state=20261201,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )),
        ("logistic_regression", Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=1.0,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=1000,
                random_state=20261201,
            )),
        ])),
    )
    try:
        for representation in representations:
            train_key = f"train__{representation}"
            val_key = f"validation__{representation}"
            if train_key not in archive or val_key not in archive:
                continue
            if train_key is None or val_key is None:
                continue
            x_train = np.asarray(archive[train_key])
            x_val = np.asarray(archive[val_key])
            for model_name, estimator in models:
                checkpoint = output_dir / "checkpoints/classical" / f"{model_name}__{representation}.npz"
                if checkpoint.is_file():
                    with np.load(checkpoint, allow_pickle=False) as saved:
                        probabilities = saved["probabilities"].astype(np.float64)
                    elapsed = 0.0
                    metrics = classification_metrics(val_labels, probabilities)
                    row = {
                        "model": model_name,
                        "representation": representation,
                        "cohort": 512,
                        "seed": 20261201,
                        "fit_seconds": elapsed,
                        "train_molecule_count": len(train_ids),
                        "validation_molecule_count": len(val_ids),
                        "status": "completed",
                        **metrics,
                    }
                    metrics_rows.append(row)
                else:
                    started = time.monotonic()
                    estimator.fit(x_train, train_labels)
                    probabilities = estimator.predict_proba(x_val)[:, 1]
                    elapsed = time.monotonic() - started
                    metrics = classification_metrics(val_labels, probabilities)
                    row = {
                        "model": model_name,
                        "representation": representation,
                        "cohort": 512,
                        "seed": 20261201,
                        "fit_seconds": elapsed,
                        "train_molecule_count": len(train_ids),
                        "validation_molecule_count": len(val_ids),
                        "status": "completed",
                        **metrics,
                    }
                    metrics_rows.append(row)
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    temporary = checkpoint.with_suffix(".npz.tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, probabilities=probabilities)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, checkpoint)
                for mol_id, smiles, label, probability in zip(
                    val_ids,
                    data["val_smiles"],
                    val_labels,
                    probabilities,
                ):
                    predictions.append({
                        "model": model_name,
                        "representation": representation,
                        "cohort": 512,
                        "seed": 20261201,
                        "mol_id": str(mol_id),
                        "smiles": str(smiles),
                        "y_true": int(label),
                        "p_pred": float(probability),
                    })
    finally:
        archive.close()
    return pd.DataFrame(predictions), pd.DataFrame(metrics_rows)


def run_quantum(
    output_dir: Path,
    data: dict[str, Any],
    epochs: int,
    batch_size: int,
    max_seconds: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pennylane as qml
    from pennylane import numpy as pnp

    if qml.__version__ != "0.45.1":
        raise RuntimeError(f"PennyLane 0.45.1 required, found {qml.__version__}")

    archive = np.load(data["archive_path"], allow_pickle=False)
    prediction_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    deadline = time.monotonic() + max_seconds

    try:
        for name, projection, layers, reupload in QUANTUM_CONFIGS:
            train_key = f"train__{projection}"
            val_key = f"validation__{projection}"
            x_train = np.asarray(archive[train_key], dtype=np.float64)
            x_val = np.asarray(archive[val_key], dtype=np.float64)
            effective_input_dimension = int(x_train.shape[1])
            if effective_input_dimension > 4:
                x_train = x_train[:, :4]
                x_val = x_val[:, :4]
                effective_input_dimension = 4
            for seed in SEEDS:
                if time.monotonic() >= deadline:
                    status_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "status": "timed_out",
                        "elapsed_seconds": float(time.monotonic() - (deadline - max_seconds)),
                        "error": "run-level time budget reached",
                    })
                    continue
                checkpoint = output_dir / "checkpoints/quantum" / f"{name}__{seed}.npz"
                if checkpoint.is_file():
                    with np.load(checkpoint, allow_pickle=False) as saved:
                        probabilities = saved["probabilities"].astype(np.float64)
                        history = json.loads(str(saved["history"].tolist()))
                        checkpoint_status = json.loads(str(saved["status"].tolist()))
                    elapsed = float(checkpoint_status["elapsed_seconds"])
                    metrics = classification_metrics(data["val_labels"], probabilities)
                    metric_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "fit_seconds": elapsed,
                        "train_molecule_count": 512,
                        "validation_molecule_count": 869,
                        "status": "completed",
                        "qubits": 4,
                        "layers": layers,
                        "reupload": reupload,
                        "optimizer": "Adam",
                        "learning_rate": 0.02,
                        "epochs_completed": len(history),
                        "batch_size": batch_size,
                        "trainable_parameters": layers * 4 * 3 + 7 + 1,
                        "effective_input_dimension": effective_input_dimension,
                        **metrics,
                    })
                    for epoch_row in history:
                        history_rows.append({
                            "model": name,
                            "projection": projection,
                            "cohort": 512,
                            "seed": seed,
                            "epoch": epoch_row["epoch"],
                            "training_loss": epoch_row["training_loss"],
                        })
                    for mol_id, smiles, label, probability in zip(
                        data["val_ids"],
                        data["val_smiles"],
                        data["val_labels"],
                        probabilities,
                    ):
                        prediction_rows.append({
                            "model": name,
                            "projection": projection,
                            "cohort": 512,
                            "seed": seed,
                            "mol_id": str(mol_id),
                            "smiles": str(smiles),
                            "y_true": int(label),
                            "p_pred": float(probability),
                        })
                    status_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "status": "completed",
                        "elapsed_seconds": elapsed,
                        "error": None,
                    })
                    continue
                started = time.monotonic()
                try:
                    qnode = build_vqc_qnode(4, layers, reupload=reupload, device_name="default.qubit")
                    rng = np.random.default_rng(seed)
                    theta = pnp.array(rng.normal(0.0, 0.05, size=(layers, 4, 3)), requires_grad=True)
                    readout_weights = pnp.array(rng.normal(0.0, 0.05, size=7), requires_grad=True)
                    bias = pnp.array(0.0, requires_grad=True)
                    optimizer = qml.AdamOptimizer(stepsize=0.02)
                    history: list[dict[str, Any]] = []
                    best_loss = float("inf")
                    no_improvement = 0
                    for epoch in range(1, epochs + 1):
                        order = rng.permutation(len(x_train))
                        batch_losses = []
                        for start in range(0, len(order), batch_size):
                            batch = order[start:start + batch_size]
                            x_batch = pnp.asarray(x_train[batch])
                            y_batch = pnp.asarray(data["train_labels"][batch], dtype=np.float64)

                            def objective(theta_value: Any, weights_value: Any, bias_value: Any) -> Any:
                                readouts = pnp.stack([
                                    qnode(x_batch[index], theta_value)
                                    for index in range(len(x_batch))
                                ])
                                logits = readouts @ weights_value + bias_value
                                return pnp.mean(pnp.logaddexp(0.0, logits) - y_batch * logits)

                            theta, readout_weights, bias = optimizer.step(
                                objective,
                                theta,
                                readout_weights,
                                bias,
                            )
                            readouts = pnp.stack([
                                qnode(pnp.asarray(row), theta)
                                for row in x_batch
                            ])
                            logits = readouts @ readout_weights + bias
                            batch_losses.append(float(pnp.mean(
                                pnp.logaddexp(0.0, logits)
                                - y_batch * logits
                            )))
                        loss = float(np.mean(batch_losses))
                        history.append({"epoch": epoch, "training_loss": loss})
                        history_rows.append({
                            "model": name,
                            "projection": projection,
                            "cohort": 512,
                            "seed": seed,
                            "epoch": epoch,
                            "training_loss": loss,
                        })
                        if loss < best_loss - 1e-6:
                            best_loss = loss
                            no_improvement = 0
                        else:
                            no_improvement += 1
                        if no_improvement >= 2:
                            break
                        if time.monotonic() - started > 600:
                            raise TimeoutError("per-seed fit exceeded 600 seconds")

                    readouts = pnp.stack([
                        qnode(pnp.asarray(row), theta)
                        for row in x_val
                    ])
                    logits = np.asarray(readouts @ readout_weights + bias, dtype=np.float64)
                    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
                    elapsed = time.monotonic() - started
                    metrics = classification_metrics(data["val_labels"], probabilities)
                    metric_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "fit_seconds": elapsed,
                        "train_molecule_count": 512,
                        "validation_molecule_count": 869,
                        "status": "completed",
                        "qubits": 4,
                        "layers": layers,
                        "reupload": reupload,
                        "optimizer": "Adam",
                        "learning_rate": 0.02,
                        "epochs_completed": len(history),
                        "batch_size": batch_size,
                        "trainable_parameters": layers * 4 * 3 + 7 + 1,
                        "effective_input_dimension": effective_input_dimension,
                        **metrics,
                    })
                    for mol_id, smiles, label, probability in zip(
                        data["val_ids"],
                        data["val_smiles"],
                        data["val_labels"],
                        probabilities,
                    ):
                        prediction_rows.append({
                            "model": name,
                            "projection": projection,
                            "cohort": 512,
                            "seed": seed,
                            "mol_id": str(mol_id),
                            "smiles": str(smiles),
                            "y_true": int(label),
                            "p_pred": float(probability),
                        })
                    checkpoint_status = {
                        "status": "completed",
                        "elapsed_seconds": elapsed,
                        "history": history,
                    }
                    _save_checkpoint(checkpoint, probabilities, history, checkpoint_status)
                    status_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "status": "completed",
                        "elapsed_seconds": elapsed,
                        "error": None,
                    })
                    print(
                        f"[heartbeat] completed {name}/{projection} seed={seed} "
                        f"elapsed={elapsed:.1f}s epochs={len(history)}",
                        flush=True,
                    )
                except TimeoutError as error:
                    status_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "status": "timed_out",
                        "elapsed_seconds": time.monotonic() - started,
                        "error": str(error),
                    })
                except Exception as error:
                    status_rows.append({
                        "model": name,
                        "projection": projection,
                        "cohort": 512,
                        "seed": seed,
                        "status": "failed",
                        "elapsed_seconds": time.monotonic() - started,
                        "error": f"{error}\n{traceback.format_exc()}",
                    })
    finally:
        archive.close()
    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(metric_rows),
        pd.DataFrame(history_rows),
        pd.DataFrame(status_rows),
    )


def write_report(
    output_dir: Path,
    quantum_metrics: pd.DataFrame,
    classical_metrics: pd.DataFrame,
    status: pd.DataFrame,
    runtime: dict[str, Any],
) -> None:
    combined = pd.concat(
        [quantum_metrics, classical_metrics],
        ignore_index=True,
        sort=False,
    )
    if combined.empty:
        best_f1 = best_auroc = best_mcc = "N/A"
    else:
        best_f1_row = combined.sort_values(
            ["positive_f1", "auroc"],
            ascending=[False, False],
        ).iloc[0]
        best_auroc_row = combined.sort_values(
            ["auroc", "positive_f1"],
            ascending=[False, False],
        ).iloc[0]
        best_mcc_row = combined.sort_values(
            ["mcc", "positive_f1"],
            ascending=[False, False],
        ).iloc[0]
        def feature_label(row: pd.Series) -> str:
            for column in ("projection", "representation"):
                value = row.get(column)
                if isinstance(value, str) and value:
                    return value
            return "unknown"

        best_f1 = f"{best_f1_row['model']} / {feature_label(best_f1_row)}: {best_f1_row['positive_f1']:.4f}"
        best_auroc = f"{best_auroc_row['model']} / {feature_label(best_auroc_row)}: {best_auroc_row['auroc']:.4f}"
        best_mcc = f"{best_mcc_row['model']} / {feature_label(best_mcc_row)}: {best_mcc_row['mcc']:.4f}"

    failed = int(status["status"].eq("failed").sum()) if not status.empty else 0
    timed_out = int(status["status"].eq("timed_out").sum()) if not status.empty else 0
    report = f"""# QERE-hERG 512-Molecule Expanded Experiment

## Status

- Training molecules: 512
- Validation molecules: 869
- Frozen split: scaffold_r0
- Test data: not loaded
- Fixed threshold: 0.50
- Quantum seeds: 20261201, 20261202, 20261203
- Optimizer: Adam
- Runtime: {runtime['elapsed_seconds']:.1f} seconds
- Failed configurations: {failed}
- Timed-out configurations: {timed_out}

## Summary

- Best Positive F1: {best_f1}
- Best AUROC: {best_auroc}
- Best MCC: {best_mcc}

## Existing comparisons

- 256-molecule QERE smoke best Positive F1: 0.6825
- 256-molecule QERE smoke best AUROC: 0.7165
- Classical RF benchmark F1: 0.7630 ± 0.0158
- Classical RF benchmark AUROC: 0.8500 ± 0.0103

Differences in training size and evaluation procedure must be considered when comparing these results.

## Artifacts

- `expanded_v2_predictions.csv`
- `expanded_v2_fold_metrics.csv`
- `expanded_v2_model_summary.csv`
- `expanded_v2_training_history.csv`
- `expanded_v2_manifest.json`
- `expanded_v2_runtime_report.json`
"""
    (output_dir / "reports" / "QERE_HERG_512_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )
    (output_dir / "QERE_HERG_512_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )

    if combined.empty:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_frame = combined.dropna(subset=["positive_f1", "auroc"])
    if not plot_frame.empty:
        fig, axis = plt.subplots(figsize=(11, 6))
        labels = (
            plot_frame["model"].astype(str)
            + "/"
            + plot_frame.get("projection", plot_frame.get("representation", "")).astype(str)
        )
        axis.scatter(plot_frame["auroc"], plot_frame["positive_f1"])
        for label, x_value, y_value in zip(labels, plot_frame["auroc"], plot_frame["positive_f1"]):
            axis.annotate(label, (x_value, y_value), fontsize=7)
        axis.set_xlabel("AUROC")
        axis.set_ylabel("Positive F1")
        axis.set_title("QERE-hERG expanded_v2: classical and quantum comparison")
        fig.tight_layout()
        fig.savefig(output_dir / "figures" / "qere_vqc_comparison.png", dpi=180)
        fig.savefig(output_dir / "figures" / "qere_classical_quantum_comparison.png", dpi=180)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seconds", type=int, default=7200)
    args = parser.parse_args()

    output_dir = ROOT / "experiments/qere_herg/expanded_v2"
    for directory in (
        "configs",
        "features",
        "checkpoints",
        "predictions",
        "metrics",
        "figures",
        "reports",
        "manifests",
    ):
        (output_dir / directory).mkdir(parents=True, exist_ok=True)

    data = verify_512_cohort(ROOT)
    print(
        f"Preflight: train=512 unique={len(set(data['train_ids']))} "
        f"val=869 unique={len(set(data['val_ids']))} "
        f"overlap={len(set(data['train_ids']) & set(data['val_ids']))}",
        flush=True,
    )
    if args.preflight:
        return 0

    started = time.monotonic()
    classical_predictions, classical_metrics = run_classical(output_dir, data)
    quantum_predictions, quantum_metrics, quantum_history, quantum_status = run_quantum(
        output_dir,
        data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_seconds=args.max_seconds,
    )

    predictions = pd.concat(
        [classical_predictions, quantum_predictions],
        ignore_index=True,
        sort=False,
    )
    metrics = pd.concat(
        [classical_metrics, quantum_metrics],
        ignore_index=True,
        sort=False,
    )

    _atomic_csv(output_dir / "predictions/expanded_v2_predictions.csv", predictions)
    _atomic_csv(output_dir / "metrics/expanded_v2_fold_metrics.csv", metrics)
    summary = (
        metrics.groupby(
            ["model", "projection", "representation", "cohort", "seed"],
            dropna=False,
        ).mean(numeric_only=True).reset_index()
        if not metrics.empty
        else pd.DataFrame()
    )
    _atomic_csv(output_dir / "metrics/expanded_v2_model_summary.csv", summary)
    _atomic_csv(output_dir / "metrics/expanded_v2_training_history.csv", quantum_history)
    _atomic_csv(output_dir / "expanded_v2_predictions.csv", predictions)
    _atomic_csv(output_dir / "expanded_v2_fold_metrics.csv", metrics)
    _atomic_csv(output_dir / "expanded_v2_model_summary.csv", summary)
    _atomic_csv(output_dir / "expanded_v2_training_history.csv", quantum_history)

    runtime = {
        "status": "completed",
        "elapsed_seconds": time.monotonic() - started,
        "train_molecule_count": 512,
        "validation_molecule_count": 869,
        "test_labels_loaded": False,
        "test_features_loaded": False,
        "seeds": list(SEEDS),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "quantum_configs": [
            {"name": name, "projection": projection, "layers": layers, "reupload": reupload}
            for name, projection, layers, reupload in QUANTUM_CONFIGS
        ],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest = {
        "status": "expanded_v2_512_complete",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "train_molecule_count": 512,
        "validation_molecule_count": 869,
        "train_validation_overlap": 0,
        "test_labels_loaded": False,
        "test_features_loaded": False,
        "nested_cohort": True,
        "fixed_threshold": 0.5,
        "classical_models": ["random_forest", "lightgbm", "logistic_regression"],
        "quantum_configs": runtime["quantum_configs"],
        "software": {
            "python": sys.version.split()[0],
            "pennylane": "0.45.1",
        },
    }
    _atomic_json(output_dir / "manifests/expanded_v2_manifest.json", manifest)
    _atomic_json(output_dir / "manifests/expanded_v2_runtime_report.json", runtime)
    _atomic_json(output_dir / "expanded_v2_manifest.json", manifest)
    _atomic_json(output_dir / "expanded_v2_runtime_report.json", runtime)
    _atomic_json(output_dir / "manifests/expanded_v2_status.json", {
        "status": quantum_status.to_dict("records"),
    })
    write_report(output_dir, quantum_metrics, classical_metrics, quantum_status, runtime)

    print(
        f"Status: {runtime['status']} elapsed={runtime['elapsed_seconds']:.1f}s "
        f"classical={len(classical_metrics)} quantum={len(quantum_metrics)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
