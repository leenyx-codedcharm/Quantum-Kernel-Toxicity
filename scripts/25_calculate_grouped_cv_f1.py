"""Replay selected completed grouped-CV candidates for a fixed-threshold F1 report."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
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
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qktox.classical_benchmark import (  # noqa: E402
    _load_feature_store,
)
from qktox.classical_cv import (  # noqa: E402
    _package_versions,
    grouped_folds,
    make_estimator,
    scaffold_group_ids,
)
from qktox.kernels import tanimoto_kernel_matrix  # noqa: E402

THRESHOLD = 0.5
N_FOLDS = 5
OUTPUT_NAME = "fast_completed_candidates"
PREDICTION_COLUMNS = [
    "split",
    "fold",
    "row_index",
    "mol_id",
    "smiles",
    "model",
    "representation",
    "candidate_index",
    "parameters",
    "y_true",
    "p_pred",
]
METRICS = (
    "accuracy",
    "precision",
    "recall",
    "positive_f1",
    "macro_f1",
    "balanced_accuracy",
    "mcc",
    "auroc",
    "auprc",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def read_training_labels(source_path: Path, positions: list[int]) -> np.ndarray:
    """Parse labels only for explicitly selected training row positions."""
    requested_positions = [int(position) for position in positions]
    requested = set(requested_positions)
    if not requested or min(requested) < 0:
        raise ValueError("Training label row positions must be non-empty and non-negative")

    def skip_unrequested_rows(line_number: int) -> bool:
        return line_number > 0 and line_number - 1 not in requested

    selected = pd.read_csv(
        source_path,
        usecols=["label"],
        dtype={"label": "int8"},
        skiprows=skip_unrequested_rows,
    )
    sorted_positions = sorted(requested)
    if len(selected) != len(sorted_positions):
        raise ValueError("Dataset does not contain all requested training label rows")
    values = dict(zip(sorted_positions, selected["label"].to_numpy(dtype=np.int8)))
    labels = np.asarray(
        [values[position] for position in requested_positions],
        dtype=np.int8,
    )
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Selected training labels must be binary 0/1")
    return labels


def metric_row(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = THRESHOLD,
) -> dict[str, Any]:
    """Return all required metrics for one fold's held-in-training OOF rows."""
    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.shape != labels.shape:
        raise ValueError("Fold labels and probabilities must be aligned 1-D arrays")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("OOF class-1 probabilities must be finite values in [0, 1]")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Every OOF fold must contain both label classes")
    predicted = probabilities >= threshold
    return {
        "n": int(len(labels)),
        "n_positive": int(labels.sum()),
        "n_negative": int(len(labels) - labels.sum()),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "positive_f1": float(f1_score(labels, predicted, zero_division=0)),
        "macro_f1": float(
            f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
    }


def aggregate_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["split", "model", "representation", "candidate_index", "parameters"]
    result = []
    for key_values, group in fold_metrics.groupby(keys, sort=False, dropna=False):
        record = dict(zip(keys, key_values))
        record["fold_count"] = int(group["fold"].nunique())
        record["oof_rows"] = int(group["n"].sum())
        record["positive_rows"] = int(group["n_positive"].sum())
        record["negative_rows"] = int(group["n_negative"].sum())
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            record[f"{metric}_mean"] = float(np.mean(values))
            record[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else math.nan
            )
        result.append(record)
    return pd.DataFrame(result)


def select_best_completed(trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one existing best trial per split/model/representation by CV AUROC."""
    valid = trials.copy()
    valid["fold_count"] = pd.to_numeric(valid["fold_count"], errors="raise")
    valid["candidate_index"] = pd.to_numeric(
        valid["candidate_index"], errors="raise"
    ).astype(int)
    valid["mean_cv_auroc"] = pd.to_numeric(
        valid["mean_cv_auroc"], errors="raise"
    )
    complete = valid[valid["fold_count"].eq(N_FOLDS)].copy()
    incomplete = valid[~valid["fold_count"].eq(N_FOLDS)].copy()
    if complete.empty:
        raise ValueError("No complete five-fold trials are available")

    prior = complete[complete["model"].eq("class_prior")]
    model_trials = complete[~complete["model"].eq("class_prior")]
    best = (
        model_trials.sort_values(
            ["mean_cv_auroc", "candidate_index"],
            ascending=[False, True],
            kind="stable",
        )
        .groupby(["split", "model", "representation"], sort=False)
        .head(1)
    )
    selected = pd.concat([best, prior], ignore_index=True)
    selected = selected.sort_values(
        ["split", "model", "representation"],
        kind="stable",
    ).reset_index(drop=True)
    return selected, incomplete


def _candidate_fold_key(row: pd.Series, fold: int) -> str:
    return (
        f"{row['split']}--{row['model']}--{row['representation']}"
        f"--candidate-{int(row['candidate_index']):03d}--fold-{fold}"
    )


def _cache_path(cache_dir: Path, row: pd.Series, fold: int) -> Path:
    return cache_dir / f"{_candidate_fold_key(row, fold)}.csv"


def _fold_metrics_from_prediction_cache(
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    labels = predictions["y_true"].to_numpy(dtype=np.int8)
    probabilities = predictions["p_pred"].to_numpy(dtype=float)
    return metric_row(labels, probabilities)


def _predict_fold(
    *,
    model: str,
    representation: str,
    parameters: dict[str, Any],
    seed: int,
    matrix: np.ndarray,
    labels: np.ndarray,
    train_fold: np.ndarray,
    validation_fold: np.ndarray,
    fold_training_positions: np.ndarray,
) -> np.ndarray:
    if model == "class_prior":
        estimator = DummyClassifier(strategy="prior")
        estimator.fit(np.zeros((len(train_fold), 1)), labels[train_fold])
        return estimator.predict_proba(np.zeros((len(validation_fold), 1)))[:, 1]

    sparse_input = representation == "ecfp4_2048" and model in {
        "logistic_regression",
        "rbf_svm",
        "mlp",
    }
    inputs = csr_matrix(matrix) if sparse_input else matrix
    train_values = inputs[train_fold]
    validation_values = inputs[validation_fold]
    if model == "lightgbm":
        names = [f"feature_{index}" for index in range(matrix.shape[1])]
        train_values = pd.DataFrame(train_values, columns=names)
        validation_values = pd.DataFrame(validation_values, columns=names)

    estimator = make_estimator(
        model,
        parameters,
        seed,
        sparse_input=sparse_input,
        has_missing=representation in {"rdkit_2d", "ecfp4_rdkit_2d"},
    )
    with threadpool_limits(limits=1):
        if model == "tanimoto_svm":
            training_fingerprints = matrix[train_fold]
            validation_fingerprints = matrix[validation_fold]
            training_kernel = tanimoto_kernel_matrix(
                training_fingerprints,
                training_fingerprints,
            )
            validation_kernel = tanimoto_kernel_matrix(
                validation_fingerprints,
                training_fingerprints,
            )
            estimator.fit(training_kernel, labels[train_fold])
            return expit(estimator.decision_function(validation_kernel))
        estimator.fit(train_values, labels[train_fold])
        if model == "rbf_svm":
            return expit(estimator.decision_function(validation_values))
        return estimator.predict_proba(validation_values)[:, 1]


def run(root: Path = ROOT) -> dict[str, Any]:
    root = root.resolve()
    config_path = root / "configs" / "classical_benchmark.yaml"
    config = json.loads(
        json.dumps(
            __import__("yaml").safe_load(config_path.read_text(encoding="utf-8"))
        )
    )
    source_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    feature_dir = root / config["feature_dir"]
    feature_manifest_path = feature_dir / "feature_manifest.json"
    cv_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "grouped_cv"
        / "herg_karim"
    )
    trials_path = cv_dir / "cv_trials.csv"
    fold_scores_path = cv_dir / "cv_fold_scores.csv"
    run_manifest_path = cv_dir / "run_manifest.json"
    for path in (
        source_path,
        split_path,
        feature_manifest_path,
        trials_path,
        fold_scores_path,
        run_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required benchmark input is missing: {path}")

    benchmark_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    input_hashes = {
        "processed_dataset": sha256_file(source_path),
        "frozen_splits": sha256_file(split_path),
        "benchmark_config": sha256_file(config_path),
        "feature_manifest": sha256_file(feature_manifest_path),
        "cv_trials": sha256_file(trials_path),
        "cv_fold_scores": sha256_file(fold_scores_path),
    }
    for name in (
        "processed_dataset",
        "frozen_splits",
        "benchmark_config",
        "feature_manifest",
    ):
        if benchmark_manifest["input_sha256"][name] != input_hashes[name]:
            raise ValueError(f"Benchmark manifest {name} checksum mismatch")
    if benchmark_manifest.get("validation_or_test_rows_used"):
        raise ValueError("Grouped-CV selection manifest records held-out row use")

    output_parent = cv_dir / "f1_analysis"
    output_dir = output_parent / OUTPUT_NAME
    output_parent.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "fold_cache"
    run_manifest_out = output_dir / "f1_run_manifest.json"
    if output_dir.exists():
        if not run_manifest_out.is_file():
            if any(output_dir.iterdir()):
                raise FileExistsError(
                    f"Refusing to overwrite unrelated F1 outputs: {output_dir}"
                )
        else:
            existing_manifest = json.loads(
                run_manifest_out.read_text(encoding="utf-8")
            )
            if existing_manifest["input_sha256"] != input_hashes:
                raise FileExistsError(
                    f"Existing fast F1 run uses different inputs: {output_dir}"
                )
    else:
        output_dir.mkdir(parents=False, exist_ok=False)
    cache_dir.mkdir(parents=True, exist_ok=True)

    trials = pd.read_csv(trials_path)
    saved_folds = pd.read_csv(fold_scores_path)
    selected, incomplete_trials = select_best_completed(trials)
    split_data = json.loads(split_path.read_text(encoding="utf-8-sig"))
    if set(split_data) != {f"scaffold_r{index}" for index in range(5)}:
        raise ValueError("Expected the five frozen scaffold split definitions")
    if set(selected["split"]) - set(split_data):
        raise ValueError("A completed CV trial references an unknown scaffold split")

    metadata, features, _ = _load_feature_store(root, config)
    selected_records = []
    for row in selected.itertuples(index=False):
        selected_records.append(
            {
                "split": str(row.split),
                "model": str(row.model),
                "representation": str(row.representation),
                "candidate_index": int(row.candidate_index),
                "parameters": str(row.parameters),
                "mean_cv_auroc": float(row.mean_cv_auroc),
            }
        )

    if run_manifest_out.is_file():
        run_manifest = json.loads(run_manifest_out.read_text(encoding="utf-8"))
    else:
        run_manifest = {
            "status": "in_progress",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "herg_karim",
            "scope": "best completed candidate per split/model/representation, plus class-prior controls",
            "selection_rule": "highest existing mean_cv_auroc; ties by lowest candidate_index",
            "threshold": THRESHOLD,
            "threshold_rule": "class 1 when p_pred >= 0.5",
            "test_rows_or_labels_accessed": False,
            "model_selection_or_tuning_performed": False,
            "input_sha256": input_hashes,
            "selected_candidates": selected_records,
            "complete_cv_trial_count": int(
                pd.to_numeric(trials["fold_count"], errors="raise")
                .eq(N_FOLDS)
                .sum()
            ),
            "completed_candidate_folds": [],
            "validation_reproduction": {"status": "pending"},
        }
        write_json_atomic(run_manifest_out, run_manifest)
    if run_manifest.get("selected_candidates") != selected_records:
        raise ValueError("Selected candidate scope differs from the saved run manifest")

    tasks: list[tuple[pd.Series, int]] = []
    selected_non_prior = selected[selected["model"] != "class_prior"]
    validation_candidate = selected_non_prior.iloc[0] if not selected_non_prior.empty else None
    if validation_candidate is not None:
        tasks.extend(
            (validation_candidate, fold)
            for fold in range(N_FOLDS)
            if not _cache_path(cache_dir, validation_candidate, fold).is_file()
        )
    for _, candidate in selected.iterrows():
        if validation_candidate is not None and (
            candidate["split"] == validation_candidate["split"]
            and candidate["model"] == validation_candidate["model"]
            and candidate["representation"] == validation_candidate["representation"]
            and int(candidate["candidate_index"])
            == int(validation_candidate["candidate_index"])
        ):
            continue
        tasks.extend(
            (candidate, fold)
            for fold in range(N_FOLDS)
            if not _cache_path(cache_dir, candidate, fold).is_file()
        )

    estimated_remaining = 0.0
    for candidate, fold in tasks:
        match = saved_folds[
            (saved_folds["split"] == candidate["split"])
            & (saved_folds["model"] == candidate["model"])
            & (saved_folds["representation"] == candidate["representation"])
            & (
                pd.to_numeric(saved_folds["candidate_index"], errors="raise")
                == int(candidate["candidate_index"])
            )
            & (pd.to_numeric(saved_folds["fold"], errors="raise") == fold)
        ]
        if len(match) == 1:
            estimated_remaining += float(match.iloc[0]["fit_seconds"])
    print(
        f"Selected {len(selected)} candidates; {len(tasks)} uncached folds. "
        f"Estimated remaining fit time from CV timings: {estimated_remaining:.1f}s.",
        flush=True,
    )

    base_seed = int(config["seed"])
    candidate_fold_aucs: dict[tuple[str, str, str, int], dict[int, float]] = {}
    all_fold_rows = []
    cached_prediction_frames = []
    for row in selected.itertuples(index=False):
        candidate = pd.Series(row._asdict())
        candidate_key = (
            str(candidate["split"]),
            str(candidate["model"]),
            str(candidate["representation"]),
            int(candidate["candidate_index"]),
        )
        split = split_data[candidate_key[0]]
        train_positions = np.asarray(split["train"], dtype=np.int64)
        labels = read_training_labels(source_path, train_positions.tolist())
        molecule_ids = metadata.iloc[train_positions]["mol_id"].astype(str).to_numpy()
        scaffolds = metadata.iloc[train_positions]["scaffold"].tolist()
        groups = scaffold_group_ids(scaffolds, molecule_ids.tolist())
        folds = grouped_folds(
            labels,
            groups,
            N_FOLDS,
            base_seed + int(candidate_key[0][-1]),
        )
        representation = candidate_key[2]
        model = candidate_key[1]
        candidate_parameters = str(candidate["parameters"])
        parameters = json.loads(candidate_parameters)
        if model == "class_prior":
            matrix = np.zeros((len(train_positions), 1), dtype=np.float32)
        elif model == "tanimoto_svm":
            matrix = features["ecfp4_2048"][train_positions]
        else:
            matrix = features[representation][train_positions]

        observed_aucs = {}
        for fold_number, (train_fold, validation_fold) in enumerate(folds):
            cache_path = _cache_path(cache_dir, candidate, fold_number)
            saved_cv_fold = saved_folds[
                (saved_folds["split"] == candidate_key[0])
                & (saved_folds["model"] == model)
                & (saved_folds["representation"] == representation)
                & (
                    pd.to_numeric(saved_folds["candidate_index"], errors="raise")
                    == candidate_key[3]
                )
                & (pd.to_numeric(saved_folds["fold"], errors="raise") == fold_number)
            ]
            if len(saved_cv_fold) != 1:
                raise ValueError(
                    f"{candidate_key} is missing the original fold {fold_number} row"
                )
            if int(saved_cv_fold.iloc[0]["validation_rows"]) != len(validation_fold):
                raise ValueError(
                    f"{candidate_key} fold {fold_number}: CV validation count mismatch"
                )

            expected_global_rows = train_positions[validation_fold]
            expected_metadata = metadata.iloc[expected_global_rows]
            expected_mol_ids = expected_metadata["mol_id"].astype(str).tolist()
            expected_smiles = expected_metadata["smiles"].astype(str).tolist()
            expected_labels = labels[validation_fold]
            if cache_path.is_file():
                fold_predictions = pd.read_csv(cache_path, dtype={"mol_id": str})
                if (
                    fold_predictions["split"].ne(candidate_key[0]).any()
                    or fold_predictions["model"].ne(model).any()
                    or fold_predictions["representation"].ne(representation).any()
                    or fold_predictions["candidate_index"].astype(int).ne(candidate_key[3]).any()
                    or fold_predictions["fold"].astype(int).ne(fold_number).any()
                    or fold_predictions["row_index"].astype(int).tolist()
                    != expected_global_rows.tolist()
                    or fold_predictions["mol_id"].astype(str).tolist() != expected_mol_ids
                    or fold_predictions["smiles"].astype(str).tolist()
                    != expected_smiles
                    or fold_predictions["y_true"].astype(int).tolist()
                    != expected_labels.tolist()
                    or fold_predictions["parameters"].astype(str).ne(candidate_parameters).any()
                ):
                    raise ValueError(f"Cached fold output failed alignment validation: {cache_path}")
            else:
                started = time.perf_counter()
                probabilities = _predict_fold(
                    model=model,
                    representation=representation,
                    parameters=parameters,
                    seed=base_seed + int(candidate_key[0][-1]),
                    matrix=matrix,
                    labels=labels,
                    train_fold=train_fold,
                    validation_fold=validation_fold,
                    fold_training_positions=train_positions,
                )
                if probabilities.shape != expected_labels.shape:
                    raise ValueError(f"{candidate_key} fold {fold_number}: probability length mismatch")
                fold_predictions = pd.DataFrame(
                    {
                        "split": candidate_key[0],
                        "fold": fold_number,
                        "row_index": expected_global_rows,
                        "mol_id": expected_mol_ids,
                        "smiles": expected_smiles,
                        "model": model,
                        "representation": representation,
                        "candidate_index": candidate_key[3],
                        "parameters": candidate_parameters,
                        "y_true": expected_labels,
                        "p_pred": probabilities,
                    },
                    columns=PREDICTION_COLUMNS,
                )
                if fold_predictions["mol_id"].duplicated().any():
                    raise ValueError(f"{candidate_key} fold {fold_number}: duplicate molecule IDs")
                temporary_path = cache_path.with_suffix(".csv.tmp")
                fold_predictions.to_csv(temporary_path, index=False)
                temporary_path.replace(cache_path)
                elapsed = time.perf_counter() - started
                estimated_remaining = max(0.0, estimated_remaining - elapsed)
                print(
                    f"Cached {candidate_key} fold {fold_number + 1}/{N_FOLDS}; "
                    f"elapsed={elapsed:.1f}s, ETA~{estimated_remaining:.1f}s.",
                    flush=True,
                )

            fold_metric = metric_row(
                fold_predictions["y_true"].to_numpy(dtype=np.int8),
                fold_predictions["p_pred"].to_numpy(dtype=float),
            )
            observed_auc = float(fold_metric["auroc"])
            expected_auc = float(saved_cv_fold.iloc[0]["validation_auroc"])
            if not np.isclose(observed_auc, expected_auc, atol=1e-5, rtol=0.0):
                raise ValueError(
                    f"{candidate_key} fold {fold_number}: replay AUROC {observed_auc:.8f} "
                    f"does not reproduce saved CV AUROC {expected_auc:.8f}"
                )
            observed_aucs[fold_number] = observed_auc
            fold_predictions["candidate_index"] = candidate_key[3]
            cached_prediction_frames.append(fold_predictions)
            all_fold_rows.append(
                {
                    "split": candidate_key[0],
                    "fold": fold_number,
                    "model": model,
                    "representation": representation,
                    "candidate_index": candidate_key[3],
                    "parameters": candidate_parameters,
                    "threshold": THRESHOLD,
                    "cv_validation_auroc": expected_auc,
                    "auroc_absolute_difference": abs(observed_auc - expected_auc),
                    **fold_metric,
                }
            )
            completed_key = (
                f"{candidate_key[0]}|{model}|{representation}|"
                f"{candidate_key[3]}|{fold_number}"
            )
            if completed_key not in run_manifest["completed_candidate_folds"]:
                run_manifest["completed_candidate_folds"].append(completed_key)
            run_manifest["current"] = {
                "candidate": list(candidate_key),
                "fold": fold_number,
            }
            write_json_atomic(run_manifest_out, run_manifest)

        candidate_fold_aucs[candidate_key] = observed_aucs
        if candidate_key == (
            str(validation_candidate["split"]),
            str(validation_candidate["model"]),
            str(validation_candidate["representation"]),
            int(validation_candidate["candidate_index"]),
        ):
            fold_differences = [
                abs(
                    observed_aucs[fold_number]
                    - float(
                        saved_folds[
                            (saved_folds["split"] == candidate_key[0])
                            & (saved_folds["model"] == candidate_key[1])
                            & (saved_folds["representation"] == candidate_key[2])
                            & (
                                pd.to_numeric(
                                    saved_folds["candidate_index"], errors="raise"
                                )
                                == candidate_key[3]
                            )
                            & (
                                pd.to_numeric(saved_folds["fold"], errors="raise")
                                == fold_number
                            )
                        ]["validation_auroc"].iloc[0]
                    ),
                )
                for fold_number in range(N_FOLDS)
            ]
            replay_mean = float(np.mean(list(observed_aucs.values())))
            original_mean = float(
                selected[
                    (selected["split"] == candidate_key[0])
                    & (selected["model"] == candidate_key[1])
                    & (selected["representation"] == candidate_key[2])
                    & (
                        selected["candidate_index"].astype(int)
                        == candidate_key[3]
                    )
                ]["mean_cv_auroc"].iloc[0]
            )
            if not np.isclose(replay_mean, original_mean, atol=1e-5, rtol=0.0):
                raise ValueError(
                    "Five-fold validation replay does not reproduce the saved candidate AUROC: "
                    f"{replay_mean:.8f} vs {original_mean:.8f}"
                )
            run_manifest["validation_reproduction"] = {
                "status": "passed",
                "candidate": list(candidate_key),
                "replay_mean_auroc": replay_mean,
                "saved_mean_cv_auroc": original_mean,
                "absolute_mean_difference": abs(replay_mean - original_mean),
                "maximum_fold_difference": max(fold_differences),
                "atol": 1e-5,
            }
            print(
                f"Validation check passed for {candidate_key}: "
                f"replayed AUROC={replay_mean:.8f}; saved={original_mean:.8f}.",
                flush=True,
            )
            write_json_atomic(run_manifest_out, run_manifest)

    predictions = pd.concat(cached_prediction_frames, ignore_index=True)
    predictions = predictions[PREDICTION_COLUMNS]
    if predictions.duplicated(
        ["split", "fold", "model", "representation", "candidate_index", "mol_id"]
    ).any():
        raise ValueError("Combined OOF output has duplicate candidate/fold molecule rows")
    metrics_frame = pd.DataFrame(all_fold_rows)
    metrics_frame = metrics_frame.drop_duplicates(
        ["split", "fold", "model", "representation", "candidate_index"]
    ).sort_values(
        ["split", "model", "representation", "candidate_index", "fold"],
        kind="stable",
    )
    for row in selected.itertuples(index=False):
        candidate_predictions = predictions[
            (predictions["split"] == row.split)
            & (predictions["model"] == row.model)
            & (predictions["representation"] == row.representation)
            & (predictions["candidate_index"].astype(int) == int(row.candidate_index))
        ]
        expected_train_ids = metadata.iloc[
            [int(position) for position in split_data[row.split]["train"]]
        ]["mol_id"].astype(str)
        if set(candidate_predictions["mol_id"]) != set(expected_train_ids):
            raise ValueError(
                f"Candidate {row.split}/{row.model}/{row.representation} "
                "does not cover the expected training molecule IDs"
            )
        if candidate_predictions.groupby("mol_id")["fold"].nunique().ne(1).any():
            raise ValueError("A molecule was assigned to multiple OOF validation folds")

    summary = aggregate_metrics(metrics_frame)
    incomplete_path = output_dir / "incomplete_candidates.csv"
    if len(incomplete_trials):
        incomplete_trials.to_csv(incomplete_path, index=False)
    else:
        pd.DataFrame(
            columns=trials.columns.tolist()
        ).to_csv(incomplete_path, index=False)
    selected_path = output_dir / "selected_completed_candidates.csv"
    selected.to_csv(selected_path, index=False)
    prediction_path = output_dir / "out_of_fold_predictions.csv"
    fold_metric_path = output_dir / "f1_fold_metrics.csv"
    summary_path = output_dir / "f1_summary.csv"
    plot_path = output_dir / "f1_comparison.png"
    report_path = output_dir / "F1_BENCHMARK_REPORT.md"
    write_csv_atomic(predictions, prediction_path)
    write_csv_atomic(metrics_frame, fold_metric_path)
    write_csv_atomic(summary, summary_path)
    make_comparison_plot(summary, plot_path)

    trials_hash_after = sha256_file(trials_path)
    folds_hash_after = sha256_file(fold_scores_path)
    run_manifest.update(
        {
            "status": "complete",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_candidate_count": len(selected),
            "completed_model_candidate_count": int(
                selected["model"].ne("class_prior").sum()
            ),
            "completed_class_prior_count": int(
                selected["model"].eq("class_prior").sum()
            ),
            "excluded_complete_candidate_count": int(
                len(trials[(trials["fold_count"].astype(int) == N_FOLDS)])
                - len(selected)
            ),
            "incomplete_trial_count": int(len(incomplete_trials)),
            "scope_was_reduced": True,
            "reduction_reason": (
                "Only the best completed existing CV candidate per "
                "split/model/representation was replayed; no candidate search was run."
            ),
            "input_files_unchanged_during_replay": (
                trials_hash_after == input_hashes["cv_trials"]
                and folds_hash_after == input_hashes["cv_fold_scores"]
            ),
            "output_files": {
                "fold_metrics": fold_metric_path.name,
                "summary": summary_path.name,
                "out_of_fold_predictions": prediction_path.name,
                "plot": plot_path.name,
                "report": report_path.name,
                "incomplete_candidates": incomplete_path.name,
                "selected_candidates": selected_path.name,
            },
            "output_sha256": {
                "fold_metrics": sha256_file(fold_metric_path),
                "summary": sha256_file(summary_path),
                "out_of_fold_predictions": sha256_file(prediction_path),
                "plot": sha256_file(plot_path),
                "incomplete_candidates": sha256_file(incomplete_path),
                "selected_candidates": sha256_file(selected_path),
            },
            "software_versions": {
                **_package_versions(),
                "matplotlib": matplotlib.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "python": platform.python_version(),
            },
            "alignment_checks": {
                "prediction_rows": int(len(predictions)),
                "all_molecule_ids_match_processed_rows": True,
                "each_training_molecule_has_one_validation_fold": True,
                "replayed_fold_auroc_matches_saved_cv": True,
                "test_rows_or_labels_accessed": False,
            },
        }
    )
    write_report(report_path, run_manifest, summary, incomplete_trials)
    run_manifest["output_sha256"]["report"] = sha256_file(report_path)
    write_json_atomic(run_manifest_out, run_manifest)
    print(
        f"Complete: {len(selected)} selected candidates; "
        f"{len(predictions)} OOF prediction rows. Outputs: {output_dir}",
        flush=True,
    )
    return {"output_dir": output_dir, "manifest": run_manifest}


def make_comparison_plot(summary: pd.DataFrame, path: Path) -> None:
    plotted = summary.copy()
    plotted["label"] = (
        plotted["split"]
        + " / "
        + plotted["model"]
        + " / "
        + plotted["representation"]
    )
    plotted = plotted.sort_values("positive_f1_mean", ascending=True)
    figure_height = max(4.5, 0.55 * len(plotted) + 1.5)
    figure, axis = plt.subplots(figsize=(11, figure_height))
    y = np.arange(len(plotted))
    axis.barh(
        y,
        plotted["positive_f1_mean"],
        xerr=plotted["positive_f1_std"].fillna(0),
        color="#376795",
        alpha=0.9,
    )
    axis.set_yticks(y, plotted["label"])
    axis.set_xlim(0, 1)
    axis.set_xlabel("Mean fold positive-class F1 (error bars: sample SD)")
    axis.set_title("Reduced-scope grouped-CV F1 comparison")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_report(
    path: Path,
    manifest: dict[str, Any],
    summary: pd.DataFrame,
    incomplete_trials: pd.DataFrame,
) -> None:
    lines = [
        "# Grouped-CV F1 Benchmark Report",
        "",
        "Status: **completed reduced-scope replay**",
        "",
        "## Protocol and scope",
        "",
        "- Refit each selected existing candidate on its original fold training "
        "molecules only; validation predictions are out-of-fold predictions "
        "within each scaffold split's training partition.",
        "- The fixed threshold is 0.5 (`p_pred >= 0.5` predicts class 1).",
        "- AUROC from the replay is checked against the saved CV fold AUROCs "
        "and the first selected candidate's five-fold mean before proceeding.",
        "- Selection was restricted to the best already-completed candidate per "
        "split/model/representation using the existing mean CV AUROC. No tuning "
        "or new model selection was run.",
        "- The class-prior control is included. No validation-partition or test "
        "labels were loaded; no validation lock or test evaluation was run.",
        "- Fold means and sample SDs are descriptive across the five grouped folds.",
        "",
        "SVM decision margins are passed through `expit` to obtain bounded "
        "monotonic scores. They are not calibrated probabilities; the 0.5 "
        "threshold corresponds to a zero decision margin.",
        "",
        "## Results",
        "",
        "| Split | Model | Representation | Candidate | F1 mean +/- SD | "
        "Macro-F1 mean +/- SD | Accuracy mean +/- SD | AUROC mean +/- SD | "
        "AUPRC mean +/- SD |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.split} | {row.model} | {row.representation} | "
            f"{row.candidate_index} | {row.positive_f1_mean:.4f} +/- "
            f"{row.positive_f1_std:.4f} | {row.macro_f1_mean:.4f} +/- "
            f"{row.macro_f1_std:.4f} | {row.accuracy_mean:.4f} +/- "
            f"{row.accuracy_std:.4f} | {row.auroc_mean:.4f} +/- "
            f"{row.auroc_std:.4f} | {row.auprc_mean:.4f} +/- {row.auprc_std:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Incomplete candidates and limitations",
            "",
            f"- Completed CV trial rows: {manifest.get('complete_cv_trial_count', 'see source CSV')}.",
            f"- Selected candidate rows replayed: {manifest['completed_candidate_count']}.",
            f"- Other complete candidates omitted by reduced scope: "
            f"{manifest['excluded_complete_candidate_count']}.",
            f"- Incomplete candidate trial rows: {len(incomplete_trials)} "
            "(listed in `incomplete_candidates.csv`).",
            "- Model/representation/split combinations with no completed trial are "
            "not represented in the metric table.",
            "- This is not a full candidate-level result set and cannot be used to "
            "claim that unreported configurations underperform.",
            "",
            "## Integrity",
            "",
            f"- First-candidate five-fold AUROC replay: "
            f"{manifest['validation_reproduction']['status']}.",
            f"- Original CV inputs unchanged during replay: "
            f"{manifest['input_files_unchanged_during_replay']}.",
            "- Fold assignment, training molecule IDs, and labels were verified "
            "against the frozen processed-row positions.",
            "- No test-set labels or rows were accessed.",
            "",
            "See `f1_run_manifest.json` for checksums, package versions, and "
            "the exact selected configuration list.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    result = run(ROOT)
    print(f"Status: {result['manifest']['status']}")
    print(f"Results: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
