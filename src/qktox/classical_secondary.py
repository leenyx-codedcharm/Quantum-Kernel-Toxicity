"""Grouped-CV selection for the frozen secondary hERG and DILI datasets."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .benchmark_datasets import load_dataset_config
from .classical_benchmark import (
    FOLD_FIELDS,
    TRIAL_FIELDS,
    _append_rows,
    _load_feature_store,
    _read_partition_labels,
    _representation_models,
    _save_manifest,
    _score_class_prior,
    _score_regular_candidate,
    _score_tanimoto_candidates,
    _selected_configs,
    _trial_key,
)
from .classical_cv import (
    _git_commit,
    _package_versions,
    candidate_grid,
    grouped_folds,
    scaffold_group_ids,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_secondary_grouped_cv(root: Path, dataset_key: str) -> dict[str, Any]:
    """Select models on training-only grouped CV for `herg` or `dili`."""
    if dataset_key not in {"herg", "dili"}:
        raise ValueError("Secondary grouped-CV runner accepts only 'herg' or 'dili'")
    root = root.resolve()
    config, config_path = load_dataset_config(root, dataset_key)
    if int(config["candidate_budget_per_model_representation_split"]) != 12:
        raise ValueError("The approved candidate budget is exactly 12")
    if not config["representations"]["primary"]:
        raise ValueError("At least one primary representation is required")

    source_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    feature_manifest_path = root / config["feature_dir"] / "feature_manifest.json"
    metadata, features, _ = _load_feature_store(root, config)
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))
    pairs = _representation_models(config)
    output_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "grouped_cv"
        / dataset_key
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    config_sha = _sha256(config_path)
    feature_sha = _sha256(feature_manifest_path)
    source_sha = _sha256(source_path)
    split_sha = _sha256(split_path)

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for input_name, expected_hash in (
            ("processed_dataset", source_sha),
            ("frozen_splits", split_sha),
            ("benchmark_config", config_sha),
            ("feature_manifest", feature_sha),
        ):
            if manifest["input_sha256"][input_name] != expected_hash:
                raise ValueError(
                    f"Existing {dataset_key} grouped-CV output has a different "
                    f"{input_name} hash"
                )
        if manifest["status"] == "completed":
            return {"output_dir": output_dir, "manifest": manifest, "reused": True}
    else:
        for name in (
            "cv_trials.csv",
            "cv_fold_scores.csv",
            "selected_configs_partial.json",
        ):
            if (output_dir / name).exists():
                raise FileExistsError(
                    f"Grouped-CV artifact exists without a run manifest: {output_dir / name}"
                )
        manifest = {
            "status": "running",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset_key,
            "method": "five-fold StratifiedGroupKFold on training rows only",
            "representations": list(config["representations"]["primary"]),
            "candidate_budget_per_model_representation_split": 12,
            "model_representation_pairs": pairs,
            "expected_candidate_configurations": len(config["split_names"])
            * len(pairs)
            * 12,
            "expected_class_prior_splits": len(config["split_names"]),
            "input_sha256": {
                "processed_dataset": source_sha,
                "frozen_splits": split_sha,
                "benchmark_config": config_sha,
                "feature_manifest": feature_sha,
            },
            "feature_manifest": feature_manifest_path.relative_to(root).as_posix(),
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
        completed_keys = {
            _trial_key(row) for row in existing_trials.to_dict("records")
        }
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

            for model_name, representation in pairs:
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
                    missing = [
                        index
                        for index in range(len(candidates))
                        if (split_name, model_name, representation, index)
                        not in completed_keys
                    ]
                    if missing:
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
                        new_indices = {
                            int(row["candidate_index"]) for row in new_trials
                        }
                        _append_rows(trials_path, TRIAL_FIELDS, new_trials)
                        _append_rows(
                            folds_path,
                            FOLD_FIELDS,
                            [
                                row
                                for row in fold_rows
                                if int(row["candidate_index"]) in new_indices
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

                _write_json(
                    output_dir / "selected_configs_partial.json",
                    {"status": "partial", "selected": _selected_configs(existing_trials, config)},
                )
                manifest["completed_candidates"] = sum(
                    key[1] != "class_prior" for key in completed_keys
                )
                manifest["completed_class_prior_splits"] = sum(
                    key[1] == "class_prior" for key in completed_keys
                )
                manifest["completed_trials"] = len(completed_keys)
                _save_manifest(manifest_path, manifest)

        expected = len(config["split_names"]) * (1 + len(pairs) * 12)
        if len(completed_keys) != expected:
            raise RuntimeError(
                f"Expected {expected} complete trials, found {len(completed_keys)}"
            )
        expected_candidates = len(config["split_names"]) * len(pairs) * 12
        completed_candidates = sum(
            key[1] != "class_prior" for key in completed_keys
        )
        if completed_candidates != expected_candidates:
            raise RuntimeError(
                f"Expected {expected_candidates} model candidates, "
                f"found {completed_candidates}"
            )
        for split_name in config["split_names"]:
            for model_name, representation in pairs:
                selected_rows = existing_trials[
                    (existing_trials["split"] == split_name)
                    & (existing_trials["model"] == model_name)
                    & (existing_trials["representation"] == representation)
                ]
                if len(selected_rows) != 12 or not (
                    selected_rows["fold_count"] == 5
                ).all():
                    raise RuntimeError(
                        f"Incomplete CV grid for {split_name}/{model_name}/{representation}"
                    )
        selected_path = output_dir / "selected_configs.json"
        _write_json(
            selected_path,
            {
                "status": "locked_for_validation_calibration",
                "selection_metric": "mean grouped-CV AUROC on training partition",
                "tie_break": "earliest configured candidate",
                "validation_or_test_rows_used": False,
                "selected": _selected_configs(existing_trials, config),
            },
        )
        manifest["status"] = "completed"
        manifest["completed_candidates"] = completed_candidates
        manifest["completed_class_prior_splits"] = len(config["split_names"])
        manifest["completed_trials"] = len(completed_keys)
        manifest["selected_configs"] = selected_path.name
        _save_manifest(manifest_path, manifest)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["completed_candidates"] = sum(
            key[1] != "class_prior" for key in completed_keys
        )
        manifest["completed_class_prior_splits"] = sum(
            key[1] == "class_prior" for key in completed_keys
        )
        manifest["completed_trials"] = len(completed_keys)
        _save_manifest(manifest_path, manifest)
        raise

    return {"output_dir": output_dir, "manifest": manifest, "reused": False}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
