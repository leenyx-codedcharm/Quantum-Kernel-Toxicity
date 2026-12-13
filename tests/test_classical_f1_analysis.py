import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qktox.classical_f1_analysis as f1_analysis
from qktox.classical_f1_analysis import _aggregate_folds, _metric_values


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_f1_fixture(root: Path):
    row_count = 70
    labels = [index % 2 for index in range(row_count)]
    source_path = root / "data" / "processed" / "herg_karim.csv"
    source_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "smiles": ["CCO"] * row_count,
            "label": labels,
        }
    ).to_csv(source_path, index=False)

    split_names = [f"scaffold_r{index}" for index in range(5)]
    split_path = root / "data" / "splits" / "herg_karim_scaffold.json"
    split_path.parent.mkdir(parents=True)
    split_data = {
        split_name: {
            "train": list(range(40)),
            "val": list(range(40, 55)),
            "test": list(range(55, 70)),
            "test_novelty": [0.7] * 15,
        }
        for split_name in split_names
    }
    split_path.write_text(json.dumps(split_data), encoding="utf-8")

    feature_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "features"
        / "herg_karim"
        / "rdkit_test"
    )
    feature_dir.mkdir(parents=True)
    metadata_path = feature_dir / "molecule_metadata.csv"
    metadata = pd.DataFrame(
        {
            "mol_id": [f"herg_karim_{index:06d}" for index in range(row_count)],
            "smiles": ["CCO"] * row_count,
            "scaffold": [f"scaffold_{index}" for index in range(row_count)],
        }
    )
    metadata.to_csv(metadata_path, index=False)
    arrays_path = feature_dir / "feature_arrays.npz"
    np.savez_compressed(
        arrays_path,
        mol_ids=metadata["mol_id"].to_numpy(dtype=str),
        ecfp4_2048=np.arange(row_count * 8, dtype=np.uint8).reshape(row_count, 8) % 2,
        rdkit_2d=np.arange(row_count * 3, dtype=np.float32).reshape(row_count, 3),
        maccs_167=np.zeros((row_count, 167), dtype=np.uint8),
    )
    feature_manifest_path = feature_dir / "feature_manifest.json"
    feature_manifest_path.write_text(
        json.dumps(
            {
                "input_sha256": {"processed_dataset": _sha256(source_path)},
                "output_sha256": {
                    "feature_arrays": _sha256(arrays_path),
                    "molecule_metadata": _sha256(metadata_path),
                },
                "row_count": row_count,
            }
        ),
        encoding="utf-8",
    )

    config_path = root / "configs" / "classical_benchmark.yaml"
    config_path.parent.mkdir(parents=True)
    config = {
        "dataset_key": "herg_karim",
        "processed_file": "data/processed/herg_karim.csv",
        "split_file": "data/splits/herg_karim_scaffold.json",
        "feature_dir": feature_dir.relative_to(root).as_posix(),
        "seed": 42,
        "pilot": {"n_splits": 5},
        "candidate_budget_per_model_representation_split": 12,
        "representations": {"primary": ["ecfp4_2048"]},
        "models": {
            "logistic_regression": {
                "C": [0.01, 0.1, 1, 10, 100, 1000],
                "l1_ratio": [0.0, 1.0],
            }
        },
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    cv_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "grouped_cv"
        / "herg_karim"
    )
    cv_dir.mkdir(parents=True)
    trials = []
    fold_scores = []
    for split_name in split_names:
        for model, representation, candidate_index in (
            ("class_prior", "none", 0),
            ("logistic_regression", "ecfp4_2048", 0),
        ):
            trials.append(
                {
                    "split": split_name,
                    "model": model,
                    "representation": representation,
                    "candidate_index": candidate_index,
                    "parameters": "{}",
                    "fold_count": 5,
                    "mean_cv_auroc": 0.5,
                    "std_cv_auroc": 0.0,
                    "fit_seconds": 0.0,
                    "kernel_seconds": 0.0,
                    "attempt_id": "test",
                }
            )
            for fold in range(5):
                fold_scores.append(
                    {
                        "split": split_name,
                        "model": model,
                        "representation": representation,
                        "candidate_index": candidate_index,
                        "fold": fold,
                        "parameters": "{}",
                        "train_rows": 32,
                        "validation_rows": 8,
                        "validation_auroc": 0.5,
                        "fit_seconds": 0.0,
                        "kernel_seconds": 0.0,
                        "attempt_id": "test",
                    }
                )
    trials_path = cv_dir / "cv_trials.csv"
    fold_scores_path = cv_dir / "cv_fold_scores.csv"
    pd.DataFrame(trials).to_csv(trials_path, index=False)
    pd.DataFrame(fold_scores).to_csv(fold_scores_path, index=False)
    benchmark_manifest = {
        "status": "running",
        "model_representation_pairs": [["logistic_regression", "ecfp4_2048"]],
        "input_sha256": {
            "processed_dataset": _sha256(source_path),
            "frozen_splits": _sha256(split_path),
            "benchmark_config": _sha256(config_path),
            "feature_manifest": _sha256(feature_manifest_path),
        },
        "validation_or_test_rows_used": False,
    }
    (cv_dir / "run_manifest.json").write_text(
        json.dumps(benchmark_manifest),
        encoding="utf-8",
    )
    return source_path, split_data


def test_fixed_threshold_metrics_and_fold_aggregate():
    metrics = _metric_values(
        np.array([0, 0, 1, 1]),
        np.array([0.49, 0.5, 0.5, 0.9]),
    )
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1.0
    assert metrics["positive_f1"] == 0.8
    assert np.isclose(metrics["macro_f1"], 11 / 15)
    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["mcc"] == 0.5773502691896258

    aggregate = _aggregate_folds(
        pd.DataFrame(
            [
                {
                    "split": "scaffold_r0",
                    "fold": 0,
                    "model": "class_prior",
                    "representation": "none",
                    "candidate_index": 0,
                    "parameters": "{}",
                    "n": 2,
                    "n_positive": 1,
                    "n_negative": 1,
                    "positive_f1": 0.5,
                    "macro_f1": 0.5,
                    "precision": 0.5,
                    "recall": 0.5,
                    "balanced_accuracy": 0.5,
                    "mcc": 0.0,
                },
                {
                    "split": "scaffold_r0",
                    "fold": 1,
                    "model": "class_prior",
                    "representation": "none",
                    "candidate_index": 0,
                    "parameters": "{}",
                    "n": 2,
                    "n_positive": 1,
                    "n_negative": 1,
                    "positive_f1": 1.0,
                    "macro_f1": 0.9,
                    "precision": 1.0,
                    "recall": 1.0,
                    "balanced_accuracy": 1.0,
                    "mcc": 1.0,
                },
            ]
        )
    )
    assert aggregate.loc[0, "positive_f1_mean"] == 0.75
    assert aggregate.loc[0, "positive_f1_std"] > 0
    assert aggregate.loc[0, "n_folds"] == 2


def test_f1_pass_replays_only_completed_training_folds_and_checks_ids(
    tmp_path,
    monkeypatch,
):
    source_path, split_data = _create_f1_fixture(tmp_path)
    original_reader = f1_analysis._read_partition_labels

    def train_only_reader(path, positions):
        assert path == source_path
        assert set(positions).issubset(set(split_data["scaffold_r0"]["train"]))
        return original_reader(path, positions)

    monkeypatch.setattr(f1_analysis, "_read_partition_labels", train_only_reader)
    monkeypatch.setattr(
        f1_analysis,
        "make_estimator",
        lambda *args, **kwargs: DummyClassifier(strategy="prior"),
    )

    result = f1_analysis.run_f1_analysis(tmp_path)
    output_dir = result["output_dir"]
    predictions = pd.read_csv(output_dir / "f1_oof_predictions.csv")
    fold_metrics = pd.read_csv(output_dir / "f1_fold_metrics.csv")
    summary = pd.read_csv(output_dir / "f1_summary.csv")
    incomplete = pd.read_csv(output_dir / "f1_incomplete_candidates.csv")

    assert result["manifest"]["test_labels_or_rows_accessed"] is False
    assert result["manifest"]["alignment_verified"] is True
    assert len(predictions) == 5 * 2 * 40
    assert predictions["mol_id"].str.match(r"^herg_karim_\d{6}$").all()
    assert predictions.groupby(
        ["split", "model", "representation", "candidate_index"]
    )["mol_id"].nunique().eq(40).all()
    assert set(fold_metrics["threshold"]) == {0.5}
    assert len(fold_metrics) == 5 * 2 * 5
    assert (summary["n_folds"] == 5).all()
    assert set(incomplete["model"]) == {"logistic_regression"}
    assert (output_dir / "f1_comparison.png").is_file()
    assert (output_dir / "F1_BENCHMARK_REPORT.md").is_file()
    assert result["manifest"]["input_sha256"]["cv_trials"] == _sha256(
        tmp_path
        / "results"
        / "paper_replication"
        / "classical"
        / "grouped_cv"
        / "herg_karim"
        / "cv_trials.csv"
    )
