"""Training-only grouped-CV selection for the hERG_Karim benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .classical_cv import (
    MODEL_NAMES,
    _git_commit,
    _package_versions,
    candidate_grid,
    grouped_folds,
    make_estimator,
    scaffold_group_ids,
)
from .kernels import tanimoto_kernel_matrix

REPRESENTATIONS = ("ecfp4_2048", "rdkit_2d", "maccs_167", "ecfp4_rdkit_2d")
TRIAL_FIELDS = (
    "split",
    "model",
    "representation",
    "candidate_index",
    "parameters",
    "fold_count",
    "mean_cv_auroc",
    "std_cv_auroc",
    "fit_seconds",
    "kernel_seconds",
    "attempt_id",
)
FOLD_FIELDS = (
    "split",
    "model",
    "representation",
    "candidate_index",
    "fold",
    "parameters",
    "train_rows",
    "validation_rows",
    "validation_auroc",
    "fit_seconds",
    "kernel_seconds",
    "attempt_id",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_partition_labels(source_path: Path, positions: list[int]) -> np.ndarray:
    """Read and retain only explicitly requested row-position labels."""
    requested = set(int(position) for position in positions)
    values: dict[int, int] = {}
    offset = 0
    for chunk in pd.read_csv(
        source_path,
        usecols=["label"],
        dtype={"label": "int8"},
        chunksize=2048,
    ):
        end = offset + len(chunk)
        local_positions = [position for position in requested if offset <= position < end]
        for position in local_positions:
            values[position] = int(chunk.iloc[position - offset, 0])
        offset = end
    missing = requested - values.keys()
    if missing:
        raise ValueError(f"Dataset does not contain requested label rows: {sorted(missing)}")
    labels = np.asarray([values[int(position)] for position in positions], dtype=np.int8)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Selected training labels must be binary 0/1")
    return labels


def _load_feature_store(root: Path, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    feature_dir = root / config["feature_dir"]
    metadata_path = feature_dir / "molecule_metadata.csv"
    arrays_path = feature_dir / "feature_arrays.npz"
    manifest_path = feature_dir / "feature_manifest.json"
    for path in (metadata_path, arrays_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required benchmark feature input is missing: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_path = root / config["processed_file"]
    if manifest["input_sha256"]["processed_dataset"] != _sha256(source_path):
        raise ValueError("Feature manifest does not match the frozen processed dataset")
    if manifest["output_sha256"]["feature_arrays"] != _sha256(arrays_path):
        raise ValueError("Feature-array hash does not match the feature manifest")
    if manifest["output_sha256"]["molecule_metadata"] != _sha256(metadata_path):
        raise ValueError("Feature metadata hash does not match the feature manifest")
    metadata = pd.read_csv(metadata_path, dtype={"mol_id": str, "smiles": str})
    with np.load(arrays_path, allow_pickle=False) as archive:
        if archive["mol_ids"].astype(str).tolist() != metadata["mol_id"].tolist():
            raise ValueError("Feature IDs do not align with the molecule metadata")
        features = {
            "ecfp4_2048": archive["ecfp4_2048"],
            "rdkit_2d": archive["rdkit_2d"],
            "maccs_167": archive["maccs_167"],
        }
    if len(metadata) != manifest["row_count"]:
        raise ValueError("Feature metadata row count disagrees with the manifest")
    if any(values.shape[0] != len(metadata) for values in features.values()):
        raise ValueError("Feature row counts do not match the molecule metadata")
    features["ecfp4_rdkit_2d"] = np.hstack(
        (features["ecfp4_2048"], features["rdkit_2d"])
    ).astype(np.float32, copy=False)
    return metadata, features, manifest


def _representation_models(config: dict[str, Any]) -> list[tuple[str, str]]:
    pairs = []
    for model_name in MODEL_NAMES:
        representations = (
            ("ecfp4_2048",)
            if model_name == "tanimoto_svm"
            else tuple(config["representations"]["primary"])
        )
        pairs.extend((model_name, representation) for representation in representations)
    return pairs


def _trial_key(row: dict[str, Any]) -> tuple[str, str, str, int]:
    return (
        row["split"],
        row["model"],
        row["representation"],
        int(row["candidate_index"]),
    )


def _append_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
        stream.flush()


def _save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(path, manifest)


def _score_regular_candidate(
    *,
    split_name: str,
    model_name: str,
    representation: str,
    candidate_index: int,
    params: dict[str, Any],
    matrix: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    has_missing: bool,
    attempt_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fold_rows = []
    scores = []
    fit_seconds = 0.0
    parameters = json.dumps(params, sort_keys=True)
    sparse_input = representation == "ecfp4_2048" and model_name in {
        "logistic_regression",
        "rbf_svm",
        "mlp",
    }
    input_matrix = csr_matrix(matrix) if sparse_input else matrix

    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        estimator = make_estimator(
            model_name,
            params,
            seed,
            sparse_input=sparse_input,
            has_missing=has_missing,
        )
        training_values = input_matrix[train_indices]
        validation_values = input_matrix[validation_indices]
        if model_name == "lightgbm":
            feature_names = [f"feature_{index}" for index in range(matrix.shape[1])]
            training_values = pd.DataFrame(training_values, columns=feature_names)
            validation_values = pd.DataFrame(validation_values, columns=feature_names)
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            estimator.fit(training_values, labels[train_indices])
            if model_name == "rbf_svm":
                fold_scores = estimator.decision_function(validation_values)
            else:
                fold_scores = estimator.predict_proba(validation_values)[:, 1]
        elapsed = time.perf_counter() - started
        fit_seconds += elapsed
        auc = float(roc_auc_score(labels[validation_indices], fold_scores))
        scores.append(auc)
        fold_rows.append(
            {
                "split": split_name,
                "model": model_name,
                "representation": representation,
                "candidate_index": candidate_index,
                "fold": fold_number,
                "parameters": parameters,
                "train_rows": len(train_indices),
                "validation_rows": len(validation_indices),
                "validation_auroc": auc,
                "fit_seconds": elapsed,
                "kernel_seconds": 0.0,
                "attempt_id": attempt_id,
            }
        )
        print(
            f"{split_name} {model_name}/{representation} candidate "
            f"{candidate_index + 1} fold {fold_number + 1}/{len(folds)} "
            f"AUROC={auc:.4f}",
            flush=True,
        )
        del estimator
    trial = {
        "split": split_name,
        "model": model_name,
        "representation": representation,
        "candidate_index": candidate_index,
        "parameters": parameters,
        "fold_count": len(scores),
        "mean_cv_auroc": float(np.mean(scores)),
        "std_cv_auroc": float(np.std(scores, ddof=1)),
        "fit_seconds": fit_seconds,
        "kernel_seconds": 0.0,
        "attempt_id": attempt_id,
    }
    return trial, fold_rows


def _score_tanimoto_candidates(
    *,
    split_name: str,
    candidates: list[dict[str, Any]],
    matrix: np.ndarray,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    attempt_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    score_rows: list[list[float]] = [[] for _ in candidates]
    fit_times = [0.0 for _ in candidates]
    kernel_times = [0.0 for _ in candidates]
    fold_rows: list[dict[str, Any]] = []

    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        train_fingerprints = matrix[train_indices]
        validation_fingerprints = matrix[validation_indices]
        kernel_started = time.perf_counter()
        train_kernel = tanimoto_kernel_matrix(train_fingerprints, train_fingerprints)
        validation_kernel = tanimoto_kernel_matrix(
            validation_fingerprints,
            train_fingerprints,
        )
        kernel_seconds = time.perf_counter() - kernel_started
        for candidate_index, params in enumerate(candidates):
            estimator = make_estimator("tanimoto_svm", params, seed)
            fit_started = time.perf_counter()
            with threadpool_limits(limits=1):
                estimator.fit(train_kernel, labels[train_indices])
                fold_scores = estimator.decision_function(validation_kernel)
            elapsed = time.perf_counter() - fit_started
            auc = float(roc_auc_score(labels[validation_indices], fold_scores))
            score_rows[candidate_index].append(auc)
            fit_times[candidate_index] += elapsed
            kernel_times[candidate_index] += kernel_seconds / len(candidates)
            fold_rows.append(
                {
                    "split": split_name,
                    "model": "tanimoto_svm",
                    "representation": "ecfp4_2048",
                    "candidate_index": candidate_index,
                    "fold": fold_number,
                    "parameters": json.dumps(params, sort_keys=True),
                    "train_rows": len(train_indices),
                    "validation_rows": len(validation_indices),
                    "validation_auroc": auc,
                    "fit_seconds": elapsed,
                    "kernel_seconds": kernel_seconds,
                    "attempt_id": attempt_id,
                }
            )
            print(
                f"{split_name} tanimoto_svm/ecfp4_2048 candidate "
                f"{candidate_index + 1}/{len(candidates)} fold "
                f"{fold_number + 1}/{len(folds)} AUROC={auc:.4f}",
                flush=True,
            )
        del train_kernel, validation_kernel

    trials = []
    for candidate_index, params in enumerate(candidates):
        scores = score_rows[candidate_index]
        trials.append(
            {
                "split": split_name,
                "model": "tanimoto_svm",
                "representation": "ecfp4_2048",
                "candidate_index": candidate_index,
                "parameters": json.dumps(params, sort_keys=True),
                "fold_count": len(scores),
                "mean_cv_auroc": float(np.mean(scores)),
                "std_cv_auroc": float(np.std(scores, ddof=1)),
                "fit_seconds": fit_times[candidate_index],
                "kernel_seconds": kernel_times[candidate_index],
                "attempt_id": attempt_id,
            }
        )
    return trials, fold_rows


def _score_class_prior(
    split_name: str,
    labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    attempt_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores = []
    fold_rows = []
    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        estimator = DummyClassifier(strategy="prior")
        estimator.fit(np.zeros((len(train_indices), 1)), labels[train_indices])
        probabilities = estimator.predict_proba(
            np.zeros((len(validation_indices), 1))
        )[:, 1]
        auc = float(roc_auc_score(labels[validation_indices], probabilities))
        scores.append(auc)
        fold_rows.append(
            {
                "split": split_name,
                "model": "class_prior",
                "representation": "none",
                "candidate_index": 0,
                "fold": fold_number,
                "parameters": "{}",
                "train_rows": len(train_indices),
                "validation_rows": len(validation_indices),
                "validation_auroc": auc,
                "fit_seconds": 0.0,
                "kernel_seconds": 0.0,
                "attempt_id": attempt_id,
            }
        )
    return (
        {
            "split": split_name,
            "model": "class_prior",
            "representation": "none",
            "candidate_index": 0,
            "parameters": "{}",
            "fold_count": len(scores),
            "mean_cv_auroc": float(np.mean(scores)),
            "std_cv_auroc": float(np.std(scores, ddof=1)),
            "fit_seconds": 0.0,
            "kernel_seconds": 0.0,
            "attempt_id": attempt_id,
        },
        fold_rows,
    )


def _selected_configs(trials: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    for split_name in config["split_names"]:
        selected[split_name] = {}
        for model_name, representation in _representation_models(config):
            subset = trials[
                (trials["split"] == split_name)
                & (trials["model"] == model_name)
                & (trials["representation"] == representation)
            ]
            if len(subset) != 12 or not (subset["fold_count"] == 5).all():
                continue
            subset = subset.sort_values(
                ["mean_cv_auroc", "candidate_index"],
                ascending=[False, True],
                kind="stable",
            )
            row = subset.iloc[0]
            selected[split_name][f"{model_name}__{representation}"] = {
                "model": model_name,
                "representation": representation,
                "candidate_index": int(row["candidate_index"]),
                "parameters": json.loads(row["parameters"]),
                "mean_cv_auroc": float(row["mean_cv_auroc"]),
                "std_cv_auroc": float(row["std_cv_auroc"]),
            }
        prior = trials[
            (trials["split"] == split_name) & (trials["model"] == "class_prior")
        ]
        if len(prior):
            row = prior.iloc[-1]
            selected[split_name]["class_prior__none"] = {
                "model": "class_prior",
                "representation": "none",
                "candidate_index": 0,
                "parameters": {},
                "mean_cv_auroc": float(row["mean_cv_auroc"]),
                "std_cv_auroc": float(row["std_cv_auroc"]),
            }
    return selected


def run_grouped_cv_selection(root: Path) -> dict[str, Any]:
    """Select all hERG_Karim settings using training rows and scaffold CV only."""
    root = root.resolve()
    config_path = root / "configs" / "classical_benchmark.yaml"
    config = json.loads(json.dumps(__import__("yaml").safe_load(config_path.read_text(encoding="utf-8"))))
    if config.get("dataset_key") != "herg_karim":
        raise ValueError("This runner is limited to the primary hERG_Karim dataset")
    if int(config["candidate_budget_per_model_representation_split"]) != 12:
        raise ValueError("The approved candidate budget is exactly 12")
    if tuple(config["representations"]["primary"]) != REPRESENTATIONS:
        raise ValueError("The configured primary representation list changed")
    config["split_names"] = [f"scaffold_r{index}" for index in range(5)]
    source_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    feature_dir = root / config["feature_dir"]
    feature_manifest_path = feature_dir / "feature_manifest.json"
    feature_manifest = json.loads(feature_manifest_path.read_text(encoding="utf-8"))
    metadata, features, feature_manifest = _load_feature_store(root, config)
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))
    if set(splits) != set(config["split_names"]):
        raise ValueError("Frozen split names do not match the configured five repeats")

    config_sha = _sha256(config_path)
    feature_sha = _sha256(feature_manifest_path)
    output_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "grouped_cv"
        / "herg_karim"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["input_sha256"]["benchmark_config"] != config_sha:
            raise ValueError("Existing grouped-CV output uses a different config")
        if manifest["input_sha256"]["feature_manifest"] != feature_sha:
            raise ValueError("Existing grouped-CV output uses different features")
        if manifest["status"] == "completed":
            return {"output_dir": output_dir, "manifest": manifest, "reused": True}
    else:
        existing_outputs = [
            output_dir / "cv_trials.csv",
            output_dir / "cv_fold_scores.csv",
            output_dir / "selected_configs_partial.json",
        ]
        if any(path.exists() for path in existing_outputs):
            raise FileExistsError(
                f"Grouped-CV artifacts exist without a run manifest: {output_dir}"
            )
        manifest = {
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "herg_karim",
            "method": "five-fold StratifiedGroupKFold on training rows only",
            "representations": list(REPRESENTATIONS),
            "candidate_budget_per_model_representation_split": 12,
            "model_representation_pairs": _representation_models(config),
            "input_sha256": {
                "processed_dataset": _sha256(source_path),
                "frozen_splits": _sha256(split_path),
                "benchmark_config": config_sha,
                "feature_manifest": feature_sha,
            },
            "feature_manifest": str(feature_manifest_path.relative_to(root).as_posix()),
            "git_commit": _git_commit(root),
            "software_versions": _package_versions(),
            "validation_or_test_rows_used": False,
            "completed_candidates": 0,
        }
        _save_manifest(manifest_path, manifest)

    trials_path = output_dir / "cv_trials.csv"
    folds_path = output_dir / "cv_fold_scores.csv"
    if trials_path.exists():
        existing_trials = pd.read_csv(trials_path)
        completed_keys = {_trial_key(row) for row in existing_trials.to_dict("records")}
    else:
        existing_trials = pd.DataFrame(columns=TRIAL_FIELDS)
        completed_keys = set()
    attempt_id = uuid.uuid4().hex

    try:
        for split_name in config["split_names"]:
            split = splits[split_name]
            train_indices = [int(index) for index in split["train"]]
            labels = _read_partition_labels(source_path, train_indices)
            molecule_ids = metadata.iloc[train_indices]["mol_id"].astype(str).tolist()
            groups = scaffold_group_ids(
                metadata.iloc[train_indices]["scaffold"].tolist(),
                molecule_ids,
            )
            folds = grouped_folds(
                labels,
                groups,
                int(config["pilot"]["n_splits"]),
                int(config["seed"]) + int(split_name[-1]),
            )

            prior_key = (split_name, "class_prior", "none", 0)
            if prior_key not in completed_keys:
                prior_trial, prior_folds = _score_class_prior(
                    split_name,
                    labels,
                    folds,
                    attempt_id,
                )
                _append_rows(trials_path, TRIAL_FIELDS, [prior_trial])
                _append_rows(folds_path, FOLD_FIELDS, prior_folds)
                existing_trials = pd.concat(
                    [existing_trials, pd.DataFrame([prior_trial])],
                    ignore_index=True,
                )
                completed_keys.add(prior_key)

            for model_name, representation in _representation_models(config):
                manifest["current"] = {
                    "split": split_name,
                    "model": model_name,
                    "representation": representation,
                }
                _save_manifest(manifest_path, manifest)
                matrix = features[representation][train_indices]
                has_missing = representation in {"rdkit_2d", "ecfp4_rdkit_2d"}
                candidates = candidate_grid(config["models"][model_name])
                if len(candidates) != 12:
                    raise ValueError(
                        f"{model_name} candidate grid contains {len(candidates)}, expected 12"
                    )

                if model_name == "tanimoto_svm":
                    missing_candidates = [
                        (candidate_index, params)
                        for candidate_index, params in enumerate(candidates)
                        if (
                            split_name,
                            model_name,
                            representation,
                            candidate_index,
                        )
                        not in completed_keys
                    ]
                    if missing_candidates:
                        trials, fold_rows = _score_tanimoto_candidates(
                            split_name=split_name,
                            candidates=candidates,
                            matrix=matrix,
                            labels=labels,
                            folds=folds,
                            seed=int(config["seed"]) + int(split_name[-1]),
                            attempt_id=attempt_id,
                        )
                        new_trials = [
                            row
                            for row in trials
                            if _trial_key(row) not in completed_keys
                        ]
                        new_candidate_indices = {
                            int(row["candidate_index"]) for row in new_trials
                        }
                        _append_rows(trials_path, TRIAL_FIELDS, new_trials)
                        _append_rows(
                            folds_path,
                            FOLD_FIELDS,
                            [
                                row
                                for row in fold_rows
                                if int(row["candidate_index"]) in new_candidate_indices
                            ],
                        )
                        existing_trials = pd.concat(
                            [existing_trials, pd.DataFrame(new_trials)],
                            ignore_index=True,
                        )
                        completed_keys.update(_trial_key(row) for row in new_trials)
                else:
                    for candidate_index, params in enumerate(candidates):
                        key = (
                            split_name,
                            model_name,
                            representation,
                            candidate_index,
                        )
                        if key in completed_keys:
                            continue
                        trial, fold_rows = _score_regular_candidate(
                            split_name=split_name,
                            model_name=model_name,
                            representation=representation,
                            candidate_index=candidate_index,
                            params=params,
                            matrix=matrix,
                            labels=labels,
                            folds=folds,
                            seed=int(config["seed"]) + int(split_name[-1]),
                            has_missing=has_missing,
                            attempt_id=attempt_id,
                        )
                        _append_rows(trials_path, TRIAL_FIELDS, [trial])
                        _append_rows(folds_path, FOLD_FIELDS, fold_rows)
                        existing_trials = pd.concat(
                            [existing_trials, pd.DataFrame([trial])],
                            ignore_index=True,
                        )
                        completed_keys.add(key)
                        manifest["completed_candidates"] = len(completed_keys)
                        _save_manifest(manifest_path, manifest)

                selected = _selected_configs(existing_trials, config)
                _write_json(
                    output_dir / "selected_configs_partial.json",
                    {
                        "status": "partial",
                        "selected": selected,
                    },
                )

        expected = 0
        for split_name in config["split_names"]:
            expected += 1
            for model_name, representation in _representation_models(config):
                expected += 12
                available = existing_trials[
                    (existing_trials["split"] == split_name)
                    & (existing_trials["model"] == model_name)
                    & (existing_trials["representation"] == representation)
                ]
                if len(available) != 12 or not (available["fold_count"] == 5).all():
                    raise RuntimeError(
                        f"Incomplete CV candidate set for {split_name}/{model_name}/{representation}"
                    )
        if len(completed_keys) != expected:
            raise RuntimeError(
                f"Expected {expected} complete trials, found {len(completed_keys)}"
            )
        selected = _selected_configs(existing_trials, config)
        selected_path = output_dir / "selected_configs.json"
        _write_json(
            selected_path,
            {
                "status": "locked_for_validation_calibration",
                "selection_metric": "mean grouped-CV AUROC on training partition",
                "tie_break": "earliest configured candidate",
                "validation_or_test_rows_used": False,
                "selected": selected,
            },
        )
        manifest["status"] = "completed"
        manifest["completed_candidates"] = len(completed_keys)
        manifest["selected_configs"] = selected_path.name
        _save_manifest(manifest_path, manifest)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["completed_candidates"] = len(completed_keys)
        _save_manifest(manifest_path, manifest)
        raise

    return {"output_dir": output_dir, "manifest": manifest, "reused": False}
