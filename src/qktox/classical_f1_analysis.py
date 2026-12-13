"""Reproduce grouped-CV out-of-fold predictions for a fixed-threshold F1 report."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .benchmark_datasets import load_dataset_config
from .classical_benchmark import (
    _load_feature_store,
    _read_partition_labels,
)
from .classical_cv import (
    _package_versions,
    grouped_folds,
    make_estimator,
    scaffold_group_ids,
)
from .kernels import tanimoto_kernel_matrix

THRESHOLD = 0.5
METRICS = (
    "precision",
    "recall",
    "positive_f1",
    "macro_f1",
    "balanced_accuracy",
    "mcc",
)
OOF_COLUMNS = (
    "split",
    "fold",
    "row_index",
    "mol_id",
    "model",
    "representation",
    "candidate_index",
    "parameters",
    "y_true",
    "p_pred",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    predicted = probabilities >= THRESHOLD
    has_both_classes = len(np.unique(labels)) == 2
    return {
        "n": int(len(labels)),
        "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "positive_f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(
            f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0)
        ),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predicted))
            if has_both_classes
            else math.nan
        ),
        "mcc": float(matthews_corrcoef(labels, predicted)) if has_both_classes else math.nan,
    }


def _aggregate_folds(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "representation", "candidate_index", "parameters"]
    rows = []
    for key_values, group in frame.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, key_values))
        row["split"] = group["split"].iloc[0]
        row["n_folds"] = int(group["fold"].nunique())
        row["n_oof_predictions"] = int(group["n"].sum())
        row["total_positive"] = int(group["n_positive"].sum())
        row["total_negative"] = int(group["n_negative"].sum())
        for metric in METRICS:
            values = group[metric].dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values)) if len(values) else math.nan
            row[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else math.nan
            )
            if len(values) > 1:
                half = float(
                    student_t.ppf(0.975, df=len(values) - 1)
                    * np.std(values, ddof=1)
                    / np.sqrt(len(values))
                )
                row[f"{metric}_ci95_low"] = row[f"{metric}_mean"] - half
                row[f"{metric}_ci95_high"] = row[f"{metric}_mean"] + half
            else:
                row[f"{metric}_ci95_low"] = math.nan
                row[f"{metric}_ci95_high"] = math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_f1_comparison(summary: pd.DataFrame, output_path: Path) -> None:
    if summary.empty:
        raise ValueError("Cannot plot F1 comparison without completed candidates")
    plotted = summary.copy()
    plotted["label"] = (
        plotted["model"]
        + " / "
        + plotted["representation"]
        + " / c"
        + plotted["candidate_index"].astype(str)
    )
    plotted = plotted.sort_values("positive_f1_mean", ascending=True)
    figure_height = max(6, min(30, 0.23 * len(plotted) + 2))
    figure, axis = plt.subplots(figsize=(12, figure_height))
    y = np.arange(len(plotted))
    errors = plotted["positive_f1_std"].fillna(0).to_numpy()
    axis.barh(y, plotted["positive_f1_mean"], xerr=errors, color="#4472C4", alpha=0.85)
    axis.set_yticks(y, plotted["label"].tolist(), fontsize=7)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Mean fold positive-class F1 (error bars: fold SD)")
    axis.set_title("Grouped-CV out-of-fold F1 by completed candidate")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def run_f1_analysis(root: Path) -> dict[str, Any]:
    """Re-fit completed candidates on registered folds and write separate F1 outputs."""
    root = root.resolve()
    config, config_path = load_dataset_config(root, "herg_karim")
    source_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    cv_dir = root / "results" / "paper_replication" / "classical" / "grouped_cv" / "herg_karim"
    manifest_path = cv_dir / "run_manifest.json"
    trials_path = cv_dir / "cv_trials.csv"
    fold_scores_path = cv_dir / "cv_fold_scores.csv"
    for path in (manifest_path, trials_path, fold_scores_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required grouped-CV artifact is missing: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {
        "processed_dataset": _sha256(source_path),
        "frozen_splits": _sha256(split_path),
        "benchmark_config": _sha256(config_path),
        "feature_manifest": _sha256(
            root / config["feature_dir"] / "feature_manifest.json"
        ),
    }
    if manifest["input_sha256"] != hashes:
        raise ValueError("Grouped-CV input hashes do not match the current frozen inputs")
    if manifest["validation_or_test_rows_used"]:
        raise ValueError("Grouped-CV manifest unexpectedly records held-out row use")

    output_dir = cv_dir / "f1_analysis"
    trials_sha = _sha256(trials_path)
    fold_scores_sha = _sha256(fold_scores_path)
    f1_input_hashes = {
        **hashes,
        "cv_trials": trials_sha,
        "cv_fold_scores": fold_scores_sha,
    }
    if output_dir.exists():
        existing_manifest_path = output_dir / "f1_manifest.json"
        if existing_manifest_path.is_file():
            existing_manifest = json.loads(
                existing_manifest_path.read_text(encoding="utf-8")
            )
            if (
                existing_manifest.get("status") == "complete"
                and existing_manifest.get("input_sha256") == f1_input_hashes
            ):
                return {
                    "output_dir": output_dir,
                    "manifest": existing_manifest,
                    "reused": True,
                }
            if (
                existing_manifest.get("status") != "in_progress"
                or existing_manifest.get("input_sha256") != f1_input_hashes
            ):
                raise FileExistsError(
                    f"F1 analysis output exists with different inputs: {output_dir}"
                )
        elif any(output_dir.iterdir()):
            raise FileExistsError(
                f"F1 analysis output exists without a resumable manifest: {output_dir}"
            )
    else:
        output_dir.mkdir(parents=False, exist_ok=False)

    trials = pd.read_csv(trials_path)
    fold_scores = pd.read_csv(fold_scores_path)
    complete_trials = trials[trials["fold_count"].eq(5)].copy()
    incomplete_trials = trials[~trials["fold_count"].eq(5)].copy()
    complete_keys = {
        (
            str(row.split),
            str(row.model),
            str(row.representation),
            int(row.candidate_index),
        )
        for row in complete_trials.itertuples(index=False)
    }

    expected_candidates = {
        (split, model, representation, candidate_index)
        for split in config["split_names"]
        for model, representation in manifest["model_representation_pairs"]
        for candidate_index in range(
            int(config["candidate_budget_per_model_representation_split"])
        )
    }
    expected_priors = {
        (split, "class_prior", "none", 0) for split in config["split_names"]
    }
    complete_model_keys = complete_keys - expected_priors
    missing_keys = expected_candidates - complete_model_keys
    partial_fold_counts = (
        fold_scores.groupby(
            ["split", "model", "representation", "candidate_index"]
        )["fold"]
        .nunique()
        .to_dict()
    )
    incomplete_rows = []
    for key in sorted(missing_keys | (expected_priors - complete_keys)):
        incomplete_rows.append(
            {
                "split": key[0],
                "model": key[1],
                "representation": key[2],
                "candidate_index": key[3],
                "completed_cv_folds": int(partial_fold_counts.get(key, 0)),
                "status": "incomplete_or_not_started",
            }
        )
    for row in incomplete_trials.itertuples(index=False):
        key = (
            str(row.split),
            str(row.model),
            str(row.representation),
            int(row.candidate_index),
        )
        incomplete_rows.append(
            {
                "split": key[0],
                "model": key[1],
                "representation": key[2],
                "candidate_index": key[3],
                "completed_cv_folds": int(partial_fold_counts.get(key, 0)),
                "status": "incomplete_trial_record",
            }
        )

    metadata, features, _ = _load_feature_store(root, config)
    split_data = json.loads(split_path.read_text(encoding="utf-8-sig"))
    oof_path = output_dir / "f1_oof_predictions.csv"
    fold_metrics_path = output_dir / "f1_fold_metrics.csv"
    summary_path = output_dir / "f1_summary.csv"
    incomplete_path = output_dir / "f1_incomplete_candidates.csv"
    report_path = output_dir / "F1_BENCHMARK_REPORT.md"
    plot_path = output_dir / "f1_comparison.png"
    alignment_path = output_dir / "f1_alignment_checks.csv"
    f1_manifest_path = output_dir / "f1_manifest.json"

    if f1_manifest_path.is_file():
        progress_manifest = json.loads(
            f1_manifest_path.read_text(encoding="utf-8")
        )
    else:
        progress_manifest = {
            "status": "in_progress",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "herg_karim",
            "fixed_threshold": THRESHOLD,
            "threshold_rule": "class 1 when out-of-fold probability >= 0.5",
            "model_selection_changed": False,
            "test_labels_or_rows_accessed": False,
            "input_sha256": f1_input_hashes,
            "completed_candidate_keys": [],
        }
        _write_json(f1_manifest_path, progress_manifest)

    prior_candidates = complete_trials[complete_trials["model"].eq("class_prior")]
    model_candidates = complete_trials[complete_trials["model"].ne("class_prior")]
    candidate_rows = pd.concat([prior_candidates, model_candidates], ignore_index=True)
    if candidate_rows.empty:
        raise ValueError("No complete grouped-CV candidates are available for F1 evaluation")

    oof_rows = []
    fold_metric_rows = []
    fold_alignment_records = []
    n_splits = int(config["pilot"]["n_splits"])
    base_seed = int(config["seed"])
    if oof_path.is_file() != fold_metrics_path.is_file():
        raise ValueError("Partial F1 output is missing one of its candidate tables")
    if oof_path.is_file():
        saved_oof = pd.read_csv(oof_path)
        saved_fold_metrics = pd.read_csv(fold_metrics_path)
        completed_f1_keys = {
            (
                str(row.split),
                str(row.model),
                str(row.representation),
                int(row.candidate_index),
            )
            for row in saved_fold_metrics[
                ["split", "model", "representation", "candidate_index"]
            ].drop_duplicates().itertuples(index=False)
        }
        for key in completed_f1_keys:
            candidate_oof = saved_oof[
                (saved_oof["split"] == key[0])
                & (saved_oof["model"] == key[1])
                & (saved_oof["representation"] == key[2])
                & (saved_oof["candidate_index"].astype(int) == key[3])
            ]
            candidate_fold_metrics = saved_fold_metrics[
                (saved_fold_metrics["split"] == key[0])
                & (saved_fold_metrics["model"] == key[1])
                & (saved_fold_metrics["representation"] == key[2])
                & (saved_fold_metrics["candidate_index"].astype(int) == key[3])
            ]
            expected_train_count = len(split_data[key[0]]["train"])
            if (
                len(candidate_oof) != expected_train_count
                or candidate_oof["mol_id"].nunique() != expected_train_count
                or len(candidate_fold_metrics) != n_splits
            ):
                raise ValueError(f"Existing partial F1 candidate is misaligned: {key}")
    else:
        saved_oof = pd.DataFrame(columns=OOF_COLUMNS)
        saved_fold_metrics = pd.DataFrame()
        completed_f1_keys = set()
    if alignment_path.is_file():
        saved_alignment = pd.read_csv(alignment_path)
    else:
        saved_alignment = pd.DataFrame()
    progress_manifest["completed_candidate_keys"] = [
        list(key) for key in sorted(completed_f1_keys)
    ]
    _write_json(f1_manifest_path, progress_manifest)
    for split_name in config["split_names"]:
        split = split_data[split_name]
        train_indices = [int(value) for value in split["train"]]
        labels = _read_partition_labels(source_path, train_indices)
        molecule_ids = metadata.iloc[train_indices]["mol_id"].astype(str).tolist()
        groups = scaffold_group_ids(
            metadata.iloc[train_indices]["scaffold"].tolist(),
            molecule_ids,
        )
        folds = grouped_folds(
            labels,
            groups,
            n_splits,
            base_seed + int(split_name[-1]),
        )
        for _, candidate in candidate_rows[
            candidate_rows["split"].eq(split_name)
        ].iterrows():
            model_name = str(candidate["model"])
            representation = str(candidate["representation"])
            candidate_index = int(candidate["candidate_index"])
            candidate_key = (
                split_name,
                model_name,
                representation,
                candidate_index,
            )
            if candidate_key in completed_f1_keys:
                continue
            parameters = str(candidate["parameters"])
            params = json.loads(parameters)
            cv_fold_rows = fold_scores[
                (fold_scores["split"] == split_name)
                & (fold_scores["model"] == model_name)
                & (fold_scores["representation"] == representation)
                & (fold_scores["candidate_index"].astype(int) == candidate_index)
            ]
            if len(cv_fold_rows) != n_splits:
                raise ValueError(
                    f"{split_name}/{model_name}/{representation}/candidate "
                    f"{candidate_index}: expected {n_splits} saved CV fold rows, "
                    f"found {len(cv_fold_rows)}"
                )

            for fold_number, (train_fold, validation_fold) in enumerate(folds):
                saved_fold = cv_fold_rows[cv_fold_rows["fold"].astype(int) == fold_number]
                if len(saved_fold) != 1:
                    raise ValueError(
                        f"CV fold artifact is missing or duplicates fold {fold_number}"
                    )
                recorded_validation_rows = int(saved_fold.iloc[0]["validation_rows"])
                if recorded_validation_rows != len(validation_fold):
                    raise ValueError(
                        f"{split_name} fold {fold_number}: validation row count mismatch"
                    )
                fold_labels = labels[validation_fold]
                if model_name == "class_prior":
                    estimator = DummyClassifier(strategy="prior")
                    estimator.fit(np.zeros((len(train_fold), 1)), labels[train_fold])
                    probabilities = estimator.predict_proba(
                        np.zeros((len(validation_fold), 1))
                    )[:, 1]
                else:
                    matrix = features[representation][train_indices]
                    sparse_input = representation == "ecfp4_2048" and model_name in {
                        "logistic_regression",
                        "rbf_svm",
                        "mlp",
                    }
                    input_matrix = csr_matrix(matrix) if sparse_input else matrix
                    train_values = input_matrix[train_fold]
                    validation_values = input_matrix[validation_fold]
                    if model_name == "lightgbm":
                        columns = [
                            f"feature_{index}" for index in range(matrix.shape[1])
                        ]
                        train_values = pd.DataFrame(train_values, columns=columns)
                        validation_values = pd.DataFrame(
                            validation_values,
                            columns=columns,
                        )
                    estimator = make_estimator(
                        model_name,
                        params,
                        base_seed + int(split_name[-1]),
                        sparse_input=sparse_input,
                        has_missing=representation in {
                            "rdkit_2d",
                            "ecfp4_rdkit_2d",
                        },
                    )
                    with threadpool_limits(limits=1):
                        if model_name == "tanimoto_svm":
                            training_fingerprints = features["ecfp4_2048"][
                                np.asarray(train_indices)[train_fold]
                            ]
                            validation_fingerprints = features["ecfp4_2048"][
                                np.asarray(train_indices)[validation_fold]
                            ]
                            training_kernel = tanimoto_kernel_matrix(
                                training_fingerprints,
                                training_fingerprints,
                            )
                            validation_kernel = tanimoto_kernel_matrix(
                                validation_fingerprints,
                                training_fingerprints,
                            )
                            estimator.fit(training_kernel, labels[train_fold])
                            probabilities = expit(
                                estimator.decision_function(validation_kernel)
                            )
                        else:
                            estimator.fit(train_values, labels[train_fold])
                            if model_name == "rbf_svm":
                                probabilities = expit(
                                    estimator.decision_function(validation_values)
                                )
                            else:
                                probabilities = estimator.predict_proba(
                                    validation_values
                                )[:, 1]
                probabilities = np.asarray(probabilities, dtype=np.float64)
                if probabilities.shape != fold_labels.shape or not np.isfinite(
                    probabilities
                ).all():
                    raise ValueError("OOF probabilities are invalid or misaligned")
                if ((probabilities < 0) | (probabilities > 1)).any():
                    raise ValueError("OOF probabilities must be in [0, 1]")

                validation_rows_global = np.asarray(train_indices)[validation_fold]
                observed_ids = metadata.iloc[validation_rows_global][
                    "mol_id"
                ].astype(str).tolist()
                expected_ids = [
                    f"herg_karim_{int(index):06d}" for index in validation_rows_global
                ]
                if observed_ids != expected_ids:
                    raise ValueError(
                        f"{split_name} fold {fold_number}: molecule IDs do not align"
                    )
                fold_alignment_records.append(
                    {
                        "split": split_name,
                        "fold": fold_number,
                        "candidate": f"{model_name}/{representation}/{candidate_index}",
                        "validation_rows": len(validation_fold),
                        "molecule_id_alignment": True,
                        "saved_fold_rows_alignment": True,
                    }
                )
                for position, global_row, molecule_id, label, probability in zip(
                    validation_fold,
                    validation_rows_global,
                    observed_ids,
                    fold_labels,
                    probabilities,
                    strict=True,
                ):
                    oof_rows.append(
                        {
                            "split": split_name,
                            "fold": fold_number,
                            "row_index": int(global_row),
                            "mol_id": molecule_id,
                            "model": model_name,
                            "representation": representation,
                            "candidate_index": candidate_index,
                            "parameters": parameters,
                            "y_true": int(label),
                            "p_pred": float(probability),
                        }
                    )
                fold_metric_rows.append(
                    {
                        "split": split_name,
                        "fold": fold_number,
                        "model": model_name,
                        "representation": representation,
                        "candidate_index": candidate_index,
                        "parameters": parameters,
                        "threshold": THRESHOLD,
                        **_metric_values(fold_labels, probabilities),
                    }
                )
                del estimator

            key_mask_oof = (
                (pd.DataFrame(oof_rows)["split"] == split_name)
                & (pd.DataFrame(oof_rows)["model"] == model_name)
                & (pd.DataFrame(oof_rows)["representation"] == representation)
                & (pd.DataFrame(oof_rows)["candidate_index"] == candidate_index)
            )
            candidate_oof = pd.DataFrame(oof_rows)[key_mask_oof]
            key_mask_metrics = (
                (pd.DataFrame(fold_metric_rows)["split"] == split_name)
                & (pd.DataFrame(fold_metric_rows)["model"] == model_name)
                & (pd.DataFrame(fold_metric_rows)["representation"] == representation)
                & (pd.DataFrame(fold_metric_rows)["candidate_index"] == candidate_index)
            )
            candidate_fold_metrics = pd.DataFrame(fold_metric_rows)[key_mask_metrics]
            expected_validation_count = len(train_indices)
            if (
                len(candidate_oof) != expected_validation_count
                or candidate_oof["mol_id"].nunique() != expected_validation_count
                or len(candidate_fold_metrics) != n_splits
            ):
                raise ValueError(
                    f"OOF rows, IDs, or fold metrics are incomplete for {candidate_key}"
                )

            saved_oof = pd.concat(
                [saved_oof, candidate_oof],
                ignore_index=True,
            )
            saved_fold_metrics = pd.concat(
                [saved_fold_metrics, candidate_fold_metrics],
                ignore_index=True,
            )
            saved_alignment = pd.concat(
                [saved_alignment, pd.DataFrame(fold_alignment_records[-n_splits:])],
                ignore_index=True,
            )
            _write_csv_atomic(saved_oof, oof_path)
            _write_csv_atomic(saved_fold_metrics, fold_metrics_path)
            _write_csv_atomic(saved_alignment, alignment_path)
            completed_f1_keys.add(candidate_key)
            progress_manifest["completed_candidate_keys"] = [
                list(key) for key in sorted(completed_f1_keys)
            ]
            progress_manifest["current_candidate"] = list(candidate_key)
            _write_json(f1_manifest_path, progress_manifest)

    predictions = pd.read_csv(oof_path, dtype={"mol_id": str})
    duplicate_identity = predictions.duplicated(
        ["split", "model", "representation", "candidate_index", "mol_id"]
    )
    if duplicate_identity.any():
        raise ValueError("OOF prediction table contains duplicate molecule identities")
    for (split_name, model_name, representation, candidate_index), group in predictions.groupby(
        ["split", "model", "representation", "candidate_index"],
        sort=False,
    ):
        expected_train_ids = set(
            metadata.iloc[
                [int(value) for value in split_data[split_name]["train"]]
            ]["mol_id"].astype(str)
        )
        if set(group["mol_id"]) != expected_train_ids:
            raise ValueError(
                f"OOF coverage does not match training IDs for {split_name}/"
                f"{model_name}/{representation}/{candidate_index}"
            )

    fold_metrics = pd.read_csv(fold_metrics_path)
    fold_alignment_records = (
        pd.read_csv(alignment_path).to_dict("records")
        if alignment_path.is_file()
        else []
    )
    summary = _aggregate_folds(fold_metrics)
    summary.to_csv(summary_path, index=False)
    pd.DataFrame(
        incomplete_rows,
        columns=(
            "split",
            "model",
            "representation",
            "candidate_index",
            "completed_cv_folds",
            "status",
        ),
    ).to_csv(incomplete_path, index=False)
    _plot_f1_comparison(summary, plot_path)

    if _sha256(trials_path) != trials_sha or _sha256(fold_scores_path) != fold_scores_sha:
        raise RuntimeError("The original grouped-CV files changed during F1 analysis")
    completion = {
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "herg_karim",
        "fixed_threshold": THRESHOLD,
        "threshold_rule": "class 1 when out-of-fold probability >= 0.5",
        "model_selection_changed": False,
        "test_labels_or_rows_accessed": False,
        "folds_reproduced": "StratifiedGroupKFold from the registered seed and scaffold groups",
        "probability_methods": {
            "native_probability_models": "estimator predict_proba class-1 probability",
            "rbf_svm_and_tanimoto_svm": (
                "expit(decision_function); monotonic score conversion, "
                "not separately calibrated probabilities"
            ),
            "class_prior": "training-fold class-prior probability",
        },
        "alignment_verified": True,
        "evaluated_complete_model_candidates": int(
            predictions[
                predictions["model"] != "class_prior"
            ][
                ["split", "model", "representation", "candidate_index"]
            ].drop_duplicates().shape[0]
        ),
        "evaluated_class_prior_splits": int(
            predictions[predictions["model"] == "class_prior"]["split"].nunique()
        ),
        "incomplete_candidate_rows": int(len(incomplete_rows)),
        "input_sha256": {
            **hashes,
            "cv_trials": trials_sha,
            "cv_fold_scores": fold_scores_sha,
        },
        "output_sha256": {
            "oof_predictions": _sha256(oof_path),
            "fold_metrics": _sha256(fold_metrics_path),
            "summary": _sha256(summary_path),
            "incomplete_candidates": _sha256(incomplete_path),
            "comparison_plot": _sha256(plot_path),
        },
        "software_versions": {
            **_package_versions(),
            "matplotlib": matplotlib.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "python": platform.python_version(),
        },
        "fold_alignment_record_count": len(fold_alignment_records),
        "oof_prediction_count": len(predictions),
        "files": {
            "oof_predictions": oof_path.name,
            "fold_metrics": fold_metrics_path.name,
            "summary": summary_path.name,
            "incomplete_candidates": incomplete_path.name,
            "plot": plot_path.name,
            "report": report_path.name,
        },
    }
    completion["input_sha256"] = f1_input_hashes
    completion["completed_candidate_keys"] = [
        list(key) for key in sorted(completed_f1_keys)
    ]
    completion["files"]["alignment_checks"] = alignment_path.name
    completion["output_sha256"]["alignment_checks"] = _sha256(alignment_path)
    _write_json(f1_manifest_path, completion)
    _write_report(
        report_path,
        completion,
        fold_metrics,
        summary,
        pd.DataFrame(incomplete_rows),
        fold_alignment_records,
    )
    completion["output_sha256"]["report"] = _sha256(report_path)
    _write_json(f1_manifest_path, completion)
    return {"output_dir": output_dir, "manifest": completion, "reused": False}


def _write_report(
    path: Path,
    manifest: dict[str, Any],
    fold_metrics: pd.DataFrame,
    summary: pd.DataFrame,
    incomplete: pd.DataFrame,
    alignment: list[dict[str, Any]],
) -> None:
    completed = summary[summary["model"] != "class_prior"]
    top = completed.sort_values("positive_f1_mean", ascending=False).head(10)
    rows = [
        "# Grouped-CV F1 Analysis",
        "",
        "Status: **complete for the candidates listed in the input CV artifacts; "
        "incomplete candidates are reported separately.**",
        "",
        "## Protocol",
        "",
        "- This is a separate, reproducible evaluation pass over the registered "
        "training-only grouped folds. It does not modify model selection.",
        "- The fixed classification threshold is **0.5**; predicted class 1 when "
        "`p_pred >= 0.5`.",
        "- Fold metrics are calculated on the fold's out-of-fold validation molecules. "
        "Means and sample standard deviations summarize the five folds.",
        "- SVM margins are transformed with the logistic sigmoid (`expit`) to obtain "
        "bounded monotonic scores. They are not separately calibrated probabilities.",
        "- Molecule IDs, row positions, fold IDs, and saved CV fold row counts were "
        "checked. Test rows and labels were not accessed.",
        "",
        "## Scope",
        "",
        f"- Completed non-prior candidates evaluated: "
        f"{manifest['evaluated_complete_model_candidates']}.",
        f"- Class-prior split controls evaluated: {manifest['evaluated_class_prior_splits']}.",
        f"- OOF predictions saved: {manifest['oof_prediction_count']}.",
        f"- Fold alignment checks: {manifest['fold_alignment_record_count']} passed.",
        f"- Incomplete/not-started model-candidate entries: {len(incomplete)} "
        "(see `f1_incomplete_candidates.csv`).",
        "- This report does not select a benchmark winner. Candidate-level F1 is "
        "descriptive and does not replace the registered AUROC-based selection.",
        "",
        "## Highest mean positive-class F1 candidates",
        "",
        "| Split | Model | Representation | Candidate | Mean F1 | SD | "
        "Mean macro-F1 | Mean balanced accuracy | Mean MCC |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in top.itertuples(index=False):
        rows.append(
            f"| {row.split} | {row.model} | {row.representation} | "
            f"{row.candidate_index} | {row.positive_f1_mean:.4f} | "
            f"{row.positive_f1_std:.4f} | {row.macro_f1_mean:.4f} | "
            f"{row.balanced_accuracy_mean:.4f} | {row.mcc_mean:.4f} |"
        )
    prior = summary[summary["model"] == "class_prior"]
    rows.extend(
        [
            "",
            "## Class-prior control",
            "",
            f"The fixed 0.5 threshold was applied to training-fold prior probabilities. "
            f"Control entries: {len(prior)} scaffold splits.",
            "",
            "| Split | Mean precision | Mean recall | Mean F1 | SD F1 | "
            "Mean macro-F1 | Mean balanced accuracy | Mean MCC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in prior.itertuples(index=False):
        rows.append(
            f"| {row.split} | {row.precision_mean:.4f} | {row.recall_mean:.4f} | "
            f"{row.positive_f1_mean:.4f} | {row.positive_f1_std:.4f} | "
            f"{row.macro_f1_mean:.4f} | {row.balanced_accuracy_mean:.4f} | "
            f"{row.mcc_mean:.4f} |"
        )
    rows.extend(
        [
            "",
            "## Provenance and outputs",
            "",
            f"- CV trials SHA-256: `{manifest['input_sha256']['cv_trials']}`",
            f"- CV fold scores SHA-256: `{manifest['input_sha256']['cv_fold_scores']}`",
            "- OOF rows include split, fold, processed row position, molecule ID, "
            "candidate parameters, true label, and predicted probability.",
            "- See `f1_manifest.json` for input/output checksums and software versions.",
            "",
            "No test-set predictions, test labels, model comparisons, or model selection "
            "were performed in this analysis.",
            "",
        ]
    )
    path.write_text("\n".join(rows), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
