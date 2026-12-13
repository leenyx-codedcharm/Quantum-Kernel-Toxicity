"""Scaffold-grouped CV utilities for the expanded classical benchmark."""

from __future__ import annotations

import itertools
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .kernels import tanimoto_kernel_matrix

PILOT_HARD_LIMIT_SECONDS = 1200
MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "extra_trees",
    "lightgbm",
    "rbf_svm",
    "tanimoto_svm",
    "mlp",
)


class PilotTimeBudgetReached(Exception):
    """Raised between candidate/fold fits when the pilot budget is exhausted."""


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_grid(spec: dict[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Expand a deterministic Cartesian parameter grid."""
    keys = list(spec)
    if not keys or any(not spec[key] for key in keys):
        raise ValueError("Every model candidate grid needs non-empty parameter values")
    return [
        dict(zip(keys, values))
        for values in itertools.product(*(spec[key] for key in keys))
    ]


def scaffold_group_ids(
    scaffolds: Sequence[Any],
    molecule_ids: Sequence[str],
) -> np.ndarray:
    """Give each missing-scaffold molecule its own group."""
    if len(scaffolds) != len(molecule_ids):
        raise ValueError("Scaffold and molecule-ID counts differ")
    groups = []
    for scaffold, molecule_id in zip(scaffolds, molecule_ids):
        if pd.isna(scaffold) or not str(scaffold).strip():
            groups.append(f"__missing_scaffold__:{molecule_id}")
        else:
            groups.append(str(scaffold))
    return np.asarray(groups, dtype=object)


def grouped_folds(
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified folds while keeping each scaffold in one fold."""
    if len(labels) != len(groups):
        raise ValueError("Labels and scaffold groups have different lengths")
    if n_splits < 2 or len(np.unique(groups)) < n_splits:
        raise ValueError("Insufficient scaffold groups for the requested CV folds")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))
    validation_indices = []
    for fold_number, (train_indices, validation_indices_fold) in enumerate(folds):
        if set(groups[train_indices]) & set(groups[validation_indices_fold]):
            raise ValueError(f"Scaffold group leakage in CV fold {fold_number}")
        if len(np.unique(labels[train_indices])) != 2 or len(
            np.unique(labels[validation_indices_fold])
        ) != 2:
            raise ValueError(f"Both classes must occur in every CV fold ({fold_number})")
        validation_indices.extend(validation_indices_fold.tolist())
    if sorted(validation_indices) != list(range(len(labels))):
        raise ValueError("CV folds do not assign each training molecule once")
    return folds


def make_estimator(
    model_name: str,
    params: dict[str, Any],
    seed: int,
    sparse_input: bool = False,
    has_missing: bool = False,
) -> Any:
    """Build deterministic estimators; learned scaling stays inside each CV fold."""
    preprocessing = []
    if has_missing:
        preprocessing.append(
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
        )
    preprocessing.append(
        ("scale", StandardScaler(with_mean=not sparse_input))
    )

    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            **params,
            class_weight="balanced",
            solver="saga",
            max_iter=3000,
            random_state=seed,
        )
        return Pipeline([*preprocessing, ("model", estimator)])
    if model_name == "random_forest":
        estimator = RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        return (
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("model", estimator),
                ]
            )
            if has_missing
            else estimator
        )
    if model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
        return (
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("model", estimator),
                ]
            )
            if has_missing
            else estimator
        )
    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("The verified benchmark environment requires LightGBM.") from exc
        return LGBMClassifier(
            **params,
            class_weight="balanced",
            objective="binary",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
    if model_name == "rbf_svm":
        estimator = SVC(
            **params,
            kernel="rbf",
            class_weight="balanced",
            cache_size=512,
            random_state=seed,
        )
        return Pipeline([*preprocessing, ("model", estimator)])
    if model_name == "tanimoto_svm":
        return SVC(
            **params,
            kernel="precomputed",
            cache_size=512,
            random_state=seed,
        )
    if model_name == "mlp":
        hidden_layers = tuple(params["hidden_layer_sizes"])
        estimator = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            alpha=params["alpha"],
            activation="relu",
            solver="adam",
            max_iter=300,
            early_stopping=False,
            random_state=seed,
        )
        return Pipeline([*preprocessing, ("model", estimator)])
    raise ValueError(f"Unknown classical model family: {model_name}")


def _package_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    # RDKit is only used to record its version in the run metadata, and the
    # PennyLane environment does not install it, so its absence is recorded
    # rather than raised.
    try:
        from rdkit import rdBase

        versions["rdkit"] = rdBase.rdkitVersion
    except ImportError:
        versions["rdkit"] = "not-installed"
    for package in ("lightgbm", "scipy", "threadpoolctl", "pyyaml"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _git_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def run_grouped_cv_timing_pilot(
    root: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run a bounded grouped-CV timing pilot on hERG_Karim training rows only."""
    root = root.resolve()
    config_file = config_path or root / "configs" / "classical_benchmark.yaml"
    if not config_file.is_absolute():
        config_file = root / config_file
    # PyYAML is imported lazily here rather than at module level: the quantum
    # benchmark scripts import ``grouped_folds`` and ``scaffold_group_ids``
    # from this module, and they run in the PennyLane environment, which does
    # not install PyYAML. Only this configuration-reading path needs it.
    import yaml

    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("dataset_key") != "herg_karim":
        raise ValueError("The grouped-CV pilot must use the hERG_Karim configuration")

    pilot = config["pilot"]
    max_seconds = int(pilot["max_seconds"])
    if max_seconds <= 0 or max_seconds > PILOT_HARD_LIMIT_SECONDS:
        raise ValueError(f"Pilot time budget must be in [1, {PILOT_HARD_LIMIT_SECONDS}] seconds")
    if int(config["candidate_budget_per_model_representation_split"]) != 12:
        raise ValueError("The approved candidate budget is 12 per model/representation/split")
    if pilot["representation"] != "ecfp4_2048":
        raise ValueError("This timing pilot is predeclared for ECFP4-2048 only")

    data_path = root / config["processed_file"]
    split_path = root / config["split_file"]
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))
    split = splits[pilot["split"]]
    if pilot["source_partition"] != "train":
        raise ValueError("The timing pilot may sample only from the training partition")
    source_indices = np.asarray(split["train"], dtype=np.int64)
    started = time.monotonic()
    deadline = started + max_seconds * 0.95
    seed = int(config["seed"])

    dataset = pd.read_csv(
        data_path,
        usecols=["smiles", "label", "scaffold"],
        dtype={"smiles": str, "scaffold": str},
    )
    sample_size = min(int(pilot["sample_size"]), len(source_indices))
    rng = np.random.default_rng(seed)
    selected_indices = np.sort(
        rng.choice(source_indices, size=sample_size, replace=False)
    )
    training = dataset.iloc[selected_indices].copy()
    if training["smiles"].isna().any() or training["label"].isna().any():
        raise ValueError("Selected training rows contain missing SMILES or labels")
    labels = training["label"].to_numpy(dtype=np.int8)
    if not set(np.unique(labels)).issubset({0, 1}) or len(np.unique(labels)) != 2:
        raise ValueError("Selected training rows must contain both binary label classes")
    molecule_ids = [f"herg_karim_{index:06d}" for index in selected_indices]
    groups = scaffold_group_ids(training["scaffold"].tolist(), molecule_ids)
    folds = grouped_folds(labels, groups, int(pilot["n_splits"]), seed)

    from rdkit import Chem

    molecules = [Chem.MolFromSmiles(smiles) for smiles in training["smiles"]]
    if any(molecule is None for molecule in molecules):
        bad_ids = [
            molecule_ids[index]
            for index, molecule in enumerate(molecules)
            if molecule is None
        ]
        raise ValueError(f"Invalid curated training SMILES for molecule IDs: {bad_ids}")
    # RDKit is needed only on this path, so it is imported here rather than
    # at module level: the quantum benchmark scripts import the fold helpers
    # from this module inside the PennyLane environment, which does not
    # install RDKit.
    from .feature_generation import fingerprint_matrix

    fingerprints = fingerprint_matrix(molecules, radius=2, n_bits=2048, use_chirality=True)
    fold_assignments = np.full(len(training), -1, dtype=np.int8)
    for fold_number, (_, validation_indices) in enumerate(folds):
        fold_assignments[validation_indices] = fold_number

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "timing_pilot"
        / f"{pilot['split']}_ecfp4_{run_stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    sample_frame = pd.DataFrame(
        {
            "mol_id": molecule_ids,
            "smiles": training["smiles"].astype(str).to_numpy(),
            "y_train": labels,
            "scaffold_group": groups,
            "cv_fold": fold_assignments,
        }
    )
    sample_frame.to_csv(output_dir / "training_sample_and_folds.csv", index=False)

    fold_path = output_dir / "fold_scores.csv"
    trial_path = output_dir / "trial_scores.csv"
    fold_columns = [
        "model",
        "representation",
        "candidate_index",
        "fold",
        "parameters",
        "train_rows",
        "validation_rows",
        "validation_auroc",
        "fit_and_score_seconds",
        "kernel_seconds",
    ]
    trial_columns = [
        "model",
        "representation",
        "candidate_index",
        "parameters",
        "completed_folds",
        "mean_cv_auroc",
        "std_cv_auroc",
        "fit_and_score_seconds",
        "kernel_seconds",
        "selected_by_cv",
    ]
    pd.DataFrame(columns=fold_columns).to_csv(fold_path, index=False)
    pd.DataFrame(columns=trial_columns).to_csv(trial_path, index=False)

    fold_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    def save_fold(row: dict[str, Any]) -> None:
        pd.DataFrame([row], columns=fold_columns).to_csv(
            fold_path, mode="a", header=False, index=False
        )
        fold_rows.append(row)

    def score_candidate(
        model_name: str,
        candidate_index: int,
        params: dict[str, Any],
    ) -> None:
        started_candidate = time.monotonic()
        scores: list[float] = []
        kernel_seconds = 0.0
        for fold_number, (train_indices, validation_indices) in enumerate(folds):
            if time.monotonic() >= deadline:
                raise PilotTimeBudgetReached
            x_train = fingerprints[train_indices]
            x_validation = fingerprints[validation_indices]
            y_train = labels[train_indices]
            y_validation = labels[validation_indices]
            if model_name == "tanimoto_svm":
                kernel_started = time.monotonic()
                train_kernel = tanimoto_kernel_matrix(x_train, x_train)
                validation_kernel = tanimoto_kernel_matrix(x_validation, x_train)
                kernel_seconds += time.monotonic() - kernel_started
                estimator = make_estimator(model_name, params, seed)
                fit_started = time.monotonic()
                with threadpool_limits(limits=1):
                    estimator.fit(train_kernel, y_train)
                    validation_scores = estimator.decision_function(validation_kernel)
            else:
                estimator = make_estimator(model_name, params, seed)
                fit_started = time.monotonic()
                with threadpool_limits(limits=1):
                    estimator.fit(x_train, y_train)
                    if model_name in {"rbf_svm", "tanimoto_svm"}:
                        validation_scores = estimator.decision_function(x_validation)
                    else:
                        validation_scores = estimator.predict_proba(x_validation)[:, 1]
            fit_seconds = time.monotonic() - fit_started
            score = float(roc_auc_score(y_validation, validation_scores))
            scores.append(score)
            save_fold(
                {
                    "model": model_name,
                    "representation": pilot["representation"],
                    "candidate_index": candidate_index,
                    "fold": fold_number,
                    "parameters": json.dumps(params, sort_keys=True),
                    "train_rows": len(train_indices),
                    "validation_rows": len(validation_indices),
                    "validation_auroc": score,
                    "fit_and_score_seconds": fit_seconds,
                    "kernel_seconds": kernel_seconds,
                }
            )
        trial = {
            "model": model_name,
            "representation": pilot["representation"],
            "candidate_index": candidate_index,
            "parameters": json.dumps(params, sort_keys=True),
            "completed_folds": len(scores),
            "mean_cv_auroc": float(np.mean(scores)),
            "std_cv_auroc": float(np.std(scores, ddof=1)),
            "fit_and_score_seconds": time.monotonic() - started_candidate - kernel_seconds,
            "kernel_seconds": kernel_seconds,
            "selected_by_cv": False,
        }
        trial_rows.append(trial)
        pd.DataFrame([trial], columns=trial_columns).to_csv(
            trial_path, mode="a", header=False, index=False
        )

    status = "completed"
    try:
        prior_scores = []
        prior_started = time.monotonic()
        for fold_number, (train_indices, validation_indices) in enumerate(folds):
            if time.monotonic() >= deadline:
                raise PilotTimeBudgetReached
            estimator = DummyClassifier(strategy="prior")
            with threadpool_limits(limits=1):
                estimator.fit(fingerprints[train_indices], labels[train_indices])
                prior_probabilities = estimator.predict_proba(
                    fingerprints[validation_indices]
                )[:, 1]
            score = float(roc_auc_score(labels[validation_indices], prior_probabilities))
            prior_scores.append(score)
            save_fold(
                {
                    "model": "class_prior",
                    "representation": pilot["representation"],
                    "candidate_index": 0,
                    "fold": fold_number,
                    "parameters": "{}",
                    "train_rows": len(train_indices),
                    "validation_rows": len(validation_indices),
                    "validation_auroc": score,
                    "fit_and_score_seconds": 0.0,
                    "kernel_seconds": 0.0,
                }
            )
        prior_row = {
            "model": "class_prior",
            "representation": pilot["representation"],
            "candidate_index": 0,
            "parameters": "{}",
            "completed_folds": len(prior_scores),
            "mean_cv_auroc": float(np.mean(prior_scores)),
            "std_cv_auroc": float(np.std(prior_scores, ddof=1)),
            "fit_and_score_seconds": time.monotonic() - prior_started,
            "kernel_seconds": 0.0,
            "selected_by_cv": False,
        }
        trial_rows.append(prior_row)
        pd.DataFrame([prior_row], columns=trial_columns).to_csv(
            trial_path, mode="a", header=False, index=False
        )

        model_specs = config["models"]
        for model_name in MODEL_NAMES:
            candidates = candidate_grid(model_specs[model_name])
            if len(candidates) != 12:
                raise ValueError(
                    f"{model_name} has {len(candidates)} candidates; expected exactly 12"
                )
            for candidate_index, params in enumerate(candidates):
                if time.monotonic() >= deadline:
                    raise PilotTimeBudgetReached
                score_candidate(model_name, candidate_index, params)
            model_trials = [
                row for row in trial_rows if row["model"] == model_name
            ]
            selected = max(
                model_trials,
                key=lambda row: (row["mean_cv_auroc"], -row["candidate_index"]),
            )
            selected["selected_by_cv"] = True
            updated_trials = pd.DataFrame(trial_rows, columns=trial_columns)
            updated_trials.to_csv(trial_path, index=False)
    except PilotTimeBudgetReached:
        status = "time_budget_exhausted"

    elapsed = time.monotonic() - started
    manifest = {
        "status": status,
        "run_started_at_utc": run_stamp,
        "elapsed_seconds": elapsed,
        "time_budget_seconds": max_seconds,
        "dataset": "herg_karim",
        "split": pilot["split"],
        "source_partition": "train",
        "sample_rows": len(training),
        "cv_folds": int(pilot["n_splits"]),
        "candidate_budget_per_model_representation_split": 12,
        "representation": {
            "name": pilot["representation"],
            "type": "Morgan/ECFP4",
            "radius": 2,
            "bits": 2048,
            "use_chirality": True,
            "generated_with_rdkit": _package_versions()["rdkit"],
        },
        "model_families": list(MODEL_NAMES),
        "completed_model_candidates": sum(
            row["model"] != "class_prior" for row in trial_rows
        ),
        "expected_model_candidates": len(MODEL_NAMES) * 12,
        "completed_fold_scores": len(fold_rows),
        "model_selection_metric": "mean grouped-CV AUROC on training rows",
        "validation_or_test_rows_used": False,
        "preprocessing": (
            "StandardScaler is inside LogisticRegression, RBF-SVM, and MLP "
            "pipelines and is fitted separately within each CV training fold; "
            "tree models and Tanimoto-SVM use unscaled ECFP4."
        ),
        "seed": seed,
        "scaffold_group_missing_policy": (
            "each missing-scaffold training molecule receives a unique group ID"
        ),
        "input_sha256": {
            "processed_dataset": _sha256(data_path),
            "frozen_splits": _sha256(split_path),
            "benchmark_config": _sha256(config_file),
        },
        "git_commit": _git_commit(root),
        "software_versions": _package_versions(),
        "outputs": {
            "training_sample_and_folds": "training_sample_and_folds.csv",
            "fold_scores": "fold_scores.csv",
            "trial_scores": "trial_scores.csv",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"output_dir": output_dir, "manifest": manifest, "trials": trial_rows}
