"""Run a bounded expanded QERE-hERG smoke and classical controls."""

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
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import build_vqc_qnode, classification_metrics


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


def run_smoke(output_dir: Path) -> dict[str, Any]:
    archive_path = (
        output_dir / "data" / "cohort_256_scaffold_r0.npz"
    )
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Run 07_prepare_expanded_features.py first: {archive_path}"
        )
    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    training_history: list[dict[str, Any]] = []
    status: list[dict[str, Any]] = []
    started = time.monotonic()

    with np.load(archive_path, allow_pickle=False) as archive:
        train_ids = archive["train_mol_id"].astype(str)
        train_smiles = archive["train_smiles"].astype(str)
        train_labels = archive["train_y"].astype(np.int8)
        validation_ids = archive["validation_mol_id"].astype(str)
        validation_smiles = archive["validation_smiles"].astype(str)
        validation_labels = archive["validation_y"].astype(np.int8)
        cases = (
            "ecfp4_rdkit_2d_14__pca__4d",
            "ecfp4_rdkit_2d_14__anova__4d",
        )

        for projection in cases:
            x_train = archive[f"train__{projection}"].astype(np.float64)
            x_validation = archive[f"validation__{projection}"].astype(np.float64)

            classical_cases = (
                (
                    "random_forest",
                    RandomForestClassifier(
                        n_estimators=100,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=20261119,
                        n_jobs=1,
                    ),
                ),
                (
                    "lightgbm",
                    LGBMClassifier(
                        n_estimators=100,
                        learning_rate=0.05,
                        class_weight="balanced",
                        objective="binary",
                        random_state=20261119,
                        n_jobs=1,
                        verbosity=-1,
                        deterministic=True,
                        force_col_wise=True,
                    ),
                ),
            )
            for model_name, estimator in classical_cases:
                fit_started = time.monotonic()
                try:
                    with threadpool_limits(limits=1):
                        estimator.fit(x_train, train_labels)
                        probabilities = estimator.predict_proba(x_validation)[:, 1]
                    fit_seconds = time.monotonic() - fit_started
                    metrics = classification_metrics(
                        validation_labels,
                        probabilities,
                        threshold=0.5,
                    )
                    fold_metrics.append(
                        {
                            "model": model_name,
                            "projection": projection,
                            "cohort": "256",
                            "seed": 20261119,
                            "train_molecule_count": len(train_ids),
                            "validation_molecule_count": len(validation_ids),
                            "threshold": 0.5,
                            "fit_seconds": fit_seconds,
                            "status": "completed",
                            **metrics,
                        }
                    )
                    for mol_id, smiles, label, probability in zip(
                        validation_ids,
                        validation_smiles,
                        validation_labels,
                        probabilities,
                    ):
                        predictions.append(
                            {
                                "model": model_name,
                                "projection": projection,
                                "cohort": "256",
                                "seed": 20261119,
                                "mol_id": str(mol_id),
                                "smiles": str(smiles),
                                "y_true": int(label),
                                "p_pred": float(probability),
                            }
                        )
                    status.append(
                        {
                            "model": model_name,
                            "projection": projection,
                            "cohort": "256",
                            "status": "completed",
                            "elapsed_seconds": fit_seconds,
                            "error": None,
                        }
                    )
                except Exception as error:
                    status.append(
                        {
                            "model": model_name,
                            "projection": projection,
                            "cohort": "256",
                            "status": "failed",
                            "elapsed_seconds": time.monotonic() - fit_started,
                            "error": f"{error}\n{traceback.format_exc()}",
                        }
                    )

    try:
        import pennylane as qml
        from pennylane import numpy as pnp
        if qml.__version__ != "0.45.1":
            raise RuntimeError(
                f"Expected PennyLane 0.45.1, found {qml.__version__}"
            )
        for projection in cases:
            with np.load(archive_path, allow_pickle=False) as archive:
                x_train = archive[f"train__{projection}"].astype(np.float64)
                x_validation = archive[
                    f"validation__{projection}"
                ].astype(np.float64)
                train_labels = archive["train_y"].astype(np.float64)
                validation_labels = archive["validation_y"].astype(np.int8)
            quantum_cases = (
                ("Q2_4q_2layers", 2, False),
                ("Q4_4q_2layers_reupload", 2, True),
            )
            for name, layers, reupload in quantum_cases:
                fit_started = time.monotonic()
                try:
                    qnode = build_vqc_qnode(
                        4,
                        layers,
                        reupload=reupload,
                        device_name="default.qubit",
                    )
                    rng = np.random.default_rng(20261119)
                    theta = pnp.array(
                        rng.normal(
                            0.0,
                            0.05,
                            size=(layers, 4, 3),
                        ),
                        requires_grad=True,
                    )
                    readout_width = 7
                    readout_weights = pnp.array(
                        rng.normal(0.0, 0.05, size=readout_width),
                        requires_grad=True,
                    )
                    bias = pnp.array(0.0, requires_grad=True)
                    optimizer = qml.AdamOptimizer(stepsize=0.02)
                    epoch_losses: list[float] = []

                    for _ in range(1):
                        order = rng.permutation(len(train_labels))
                        batch_losses: list[float] = []
                        for start in range(0, len(order), 16):
                            batch = order[start:start + 16]
                            x_batch = pnp.asarray(x_train[batch])
                            y_batch = pnp.asarray(train_labels[batch])

                            def objective(
                                theta_value: Any,
                                weights_value: Any,
                                bias_value: Any,
                            ) -> Any:
                                readouts = pnp.stack(
                                    [
                                        qnode(x_batch[index], theta_value)
                                        for index in range(len(x_batch))
                                    ]
                                )
                                logits = readouts @ weights_value + bias_value
                                return pnp.mean(
                                    pnp.logaddexp(0.0, logits)
                                    - y_batch * logits
                                )

                            theta, readout_weights, bias = optimizer.step(
                                objective,
                                theta,
                                readout_weights,
                                bias,
                            )
                            readouts = pnp.stack(
                                [
                                    qnode(pnp.asarray(row), theta)
                                    for row in x_batch
                                ]
                            )
                            logits = readouts @ readout_weights + bias
                            batch_losses.append(
                                float(
                                    pnp.mean(
                                        pnp.logaddexp(0.0, logits)
                                        - y_batch * logits
                                    )
                                )
                            )
                        epoch_losses.append(float(np.mean(batch_losses)))

                    readouts = pnp.stack(
                        [
                            qnode(pnp.asarray(row), theta)
                            for row in x_validation
                        ]
                    )
                    logits = np.asarray(
                        readouts @ readout_weights + bias,
                        dtype=np.float64,
                    )
                    probabilities = 1.0 / (
                        1.0 + np.exp(-np.clip(logits, -40.0, 40.0))
                    )
                    fit_seconds = time.monotonic() - fit_started
                    metrics = classification_metrics(
                        validation_labels,
                        probabilities,
                        threshold=0.5,
                    )
                    fold_metrics.append(
                        {
                            "model": name,
                            "projection": projection,
                            "cohort": "256",
                            "seed": 20261119,
                            "train_molecule_count": len(x_train),
                            "validation_molecule_count": len(x_validation),
                            "threshold": 0.5,
                            "fit_seconds": fit_seconds,
                            "status": "completed",
                            **metrics,
                        }
                    )
                    training_history.append(
                        {
                            "model": name,
                            "projection": projection,
                            "cohort": "256",
                            "seed": 20261119,
                            "epoch": 1,
                            "training_loss": epoch_losses[0],
                        }
                    )
                    for mol_id, smiles, label, probability in zip(
                        validation_ids,
                        validation_smiles,
                        validation_labels,
                        probabilities,
                    ):
                        predictions.append(
                            {
                                "model": name,
                                "projection": projection,
                                "cohort": "256",
                                "seed": 20261119,
                                "mol_id": str(mol_id),
                                "smiles": str(smiles),
                                "y_true": int(label),
                                "p_pred": float(probability),
                            }
                        )
                    status.append(
                        {
                            "model": name,
                            "projection": projection,
                            "cohort": "256",
                            "status": "completed",
                            "elapsed_seconds": fit_seconds,
                            "error": None,
                        }
                    )
                except Exception as error:
                    status.append(
                        {
                            "model": name,
                            "projection": projection,
                            "cohort": "256",
                            "status": "failed",
                            "elapsed_seconds": time.monotonic() - fit_started,
                            "error": f"{error}\n{traceback.format_exc()}",
                        }
                    )
    except ImportError as error:
        status.append(
            {
                "model": "pennylane",
                "projection": "all",
                "cohort": "256",
                "status": "skipped",
                "elapsed_seconds": 0.0,
                "error": str(error),
            }
        )

    predictions_frame = pd.DataFrame(predictions)
    metrics_frame = pd.DataFrame(fold_metrics)
    history_frame = pd.DataFrame(training_history)
    status_frame = pd.DataFrame(status)
    _atomic_csv(output_dir / "expanded_validation_predictions.csv", predictions_frame)
    _atomic_csv(output_dir / "expanded_fold_metrics.csv", metrics_frame)
    _atomic_csv(output_dir / "training_history.csv", history_frame)
    _atomic_csv(output_dir / "experiment_status.csv", status_frame)
    summary = (
        metrics_frame.groupby(
            ["model", "projection", "cohort", "seed"],
            dropna=False,
        )
        .mean(numeric_only=True)
        .reset_index()
        if not metrics_frame.empty
        else pd.DataFrame()
    )
    _atomic_csv(output_dir / "expanded_model_summary.csv", summary)

    runtime = {
        "status": "smoke_completed" if metrics_frame.shape[0] else "partial",
        "elapsed_seconds": time.monotonic() - started,
        "cohort": "256",
        "pilot_epoch_count": 1,
        "pilot_completed_configurations": int(
            status_frame.loc[status_frame["status"] == "completed"].shape[0]
        ),
        "pilot_failed_configurations": int(
            status_frame.loc[status_frame["status"] == "failed"].shape[0]
        ),
        "pilot_skipped_configurations": int(
            status_frame.loc[status_frame["status"] == "skipped"].shape[0]
        ),
        "fit_timeout_seconds": 600,
        "scaled_estimates": {
            "256": "observed smoke configuration durations",
            "512": "requires smoke-based extrapolation",
            "1024": "requires smoke-based extrapolation",
            "full": "requires smoke-based extrapolation",
        },
        "test_labels_loaded": False,
        "test_features_loaded": False,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(output_dir / "runtime_estimates.json", runtime)

    if not metrics_frame.empty:
        metric_rows = []
        for row in metrics_frame.sort_values(
            ["positive_f1", "auroc"],
            ascending=[False, False],
        ).to_dict("records"):
            metric_rows.append(
                "| {model} | {projection} | {positive_f1:.4f} | "
                "{macro_f1:.4f} | {precision:.4f} | {recall:.4f} | "
                "{accuracy:.4f} | {mcc:.4f} | {auroc:.4f} | "
                "{auprc:.4f} |".format(**row)
            )
        metric_table = "\n".join(metric_rows)
    else:
        metric_table = "No completed smoke metrics."

    report = f"""# QERE-hERG Expanded Pilot

## Status

- Fixed threshold: 0.50.
- Scaffold: `scaffold_r0`.
- Smoke cohort: 256 training molecules.
- Validation partition: 869 frozen molecules.
- Test labels/features: not loaded.
- Smoke elapsed seconds: {runtime['elapsed_seconds']:.1f}.
- Completed configurations: {runtime['pilot_completed_configurations']}.
- Failed configurations: {runtime['pilot_failed_configurations']}.
- Skipped configurations: {runtime['pilot_skipped_configurations']}.

## Results

The 256-molecule smoke output is in `expanded_fold_metrics.csv`.
Actual molecule-level probabilities are in `expanded_validation_predictions.csv`.

| Model | Projection | Positive F1 | Macro F1 | Precision | Recall | Accuracy | MCC | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{metric_table}

## Remaining scope

No 512-, 1024-, or full-cohort runs were started automatically.
"""
    (output_dir / "QERE_EXPANDED_PILOT_REPORT.md").write_text(
        report,
        encoding="utf-8",
    )
    return runtime


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("--smoke is required for the first expanded phase")
    output_dir = (
        ROOT / "experiments" / "qere_herg" / "expanded_v1"
    )
    runtime = run_smoke(output_dir)
    print(json.dumps(runtime, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
