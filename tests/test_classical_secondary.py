import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qktox.classical_secondary as secondary


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_fixture(root: Path):
    source_path = root / "data" / "processed" / "herg.csv"
    source_path.parent.mkdir(parents=True)
    labels = [index % 2 for index in range(20)]
    pd.DataFrame({"label": labels}).to_csv(source_path, index=False)
    split_path = root / "data" / "splits" / "herg_scaffold.json"
    split_path.parent.mkdir(parents=True)
    split = {
        f"scaffold_r{index}": {
            "train": list(range(10)),
            "val": list(range(10, 15)),
            "test": list(range(15, 20)),
            "test_novelty": [0.7] * 5,
        }
        for index in range(5)
    }
    split_path.write_text(json.dumps(split), encoding="utf-8")

    feature_dir = (
        root
        / "results"
        / "paper_replication"
        / "classical"
        / "features"
        / "herg"
        / "rdkit_test"
    )
    feature_dir.mkdir(parents=True)
    metadata_path = feature_dir / "molecule_metadata.csv"
    metadata = pd.DataFrame(
        {
            "mol_id": [f"herg_{index:06d}" for index in range(20)],
            "smiles": ["CCO"] * 20,
            "scaffold": [f"scaffold_{index}" for index in range(20)],
        }
    )
    metadata.to_csv(metadata_path, index=False)
    arrays_path = feature_dir / "feature_arrays.npz"
    np.savez_compressed(
        arrays_path,
        mol_ids=metadata["mol_id"].to_numpy(dtype=str),
        ecfp4_2048=np.zeros((20, 2048), dtype=np.uint8),
        rdkit_2d=np.zeros((20, 3), dtype=np.float32),
        maccs_167=np.zeros((20, 167), dtype=np.uint8),
    )
    (feature_dir / "feature_manifest.json").write_text(
        json.dumps(
            {
                "input_sha256": {"processed_dataset": _sha256(source_path)},
                "output_sha256": {
                    "feature_arrays": _sha256(arrays_path),
                    "molecule_metadata": _sha256(metadata_path),
                },
                "row_count": 20,
            }
        ),
        encoding="utf-8",
    )

    models = {
        "logistic_regression": {"C": [1, 2, 3, 4, 5, 6], "l1_ratio": [0, 1]},
        "random_forest": {
            "n_estimators": [1, 2],
            "max_features": ["sqrt", 0.5],
            "min_samples_leaf": [1, 2, 4],
        },
        "extra_trees": {
            "n_estimators": [1, 2],
            "max_features": ["sqrt", 0.5],
            "min_samples_leaf": [1, 2, 4],
        },
        "lightgbm": {
            "n_estimators": [1, 2],
            "num_leaves": [15, 31],
            "learning_rate": [0.03, 0.05, 0.1],
        },
        "rbf_svm": {"C": [1, 2, 3, 4, 5, 6], "gamma": ["scale", "auto"]},
        "tanimoto_svm": {
            "C": [0.03, 0.1, 0.3, 1, 3, 10],
            "class_weight": [None, "balanced"],
        },
        "mlp": {
            "hidden_layer_sizes": [[64], [128], [64, 32], [128, 64]],
            "alpha": [0.0001, 0.001, 0.01],
        },
    }
    config_path = root / "configs" / "classical_benchmark.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset_key": "herg_karim",
                "feature_dir": "unused",
                "seed": 42,
                "pilot": {"n_splits": 5},
                "candidate_budget_per_model_representation_split": 12,
                "representations": {
                    "primary": [
                        "ecfp4_2048",
                        "rdkit_2d",
                        "maccs_167",
                        "ecfp4_rdkit_2d",
                    ]
                },
                "models": models,
            }
        ),
        encoding="utf-8",
    )


def test_secondary_selector_completes_frozen_scope_with_train_only_cv(
    tmp_path,
    monkeypatch,
):
    _write_fixture(tmp_path)

    def fake_score_regular_candidate(
        *,
        split_name,
        model_name,
        representation,
        candidate_index,
        params,
        folds,
        attempt_id,
        **kwargs,
    ):
        return (
            {
                "split": split_name,
                "model": model_name,
                "representation": representation,
                "candidate_index": candidate_index,
                "parameters": json.dumps(params),
                "fold_count": len(folds),
                "mean_cv_auroc": 0.5,
                "std_cv_auroc": 0.0,
                "fit_seconds": 0.0,
                "kernel_seconds": 0.0,
                "attempt_id": attempt_id,
            },
            [],
        )

    def fake_score_tanimoto_candidates(
        *,
        split_name,
        candidates,
        folds,
        seed,
        attempt_id,
        **kwargs,
    ):
        return (
            [
                {
                    "split": split_name,
                    "model": "tanimoto_svm",
                    "representation": "ecfp4_2048",
                    "candidate_index": index,
                    "parameters": json.dumps(params),
                    "fold_count": len(folds),
                    "mean_cv_auroc": 0.5,
                    "std_cv_auroc": 0.0,
                    "fit_seconds": 0.0,
                    "kernel_seconds": 0.0,
                    "attempt_id": attempt_id,
                }
                for index, params in enumerate(candidates)
            ],
            [],
        )

    monkeypatch.setattr(
        secondary,
        "_score_regular_candidate",
        fake_score_regular_candidate,
    )
    monkeypatch.setattr(
        secondary,
        "_score_tanimoto_candidates",
        fake_score_tanimoto_candidates,
    )
    monkeypatch.setattr(secondary, "_git_commit", lambda root: "test-commit")

    result = secondary.run_secondary_grouped_cv(tmp_path, "herg")

    assert result["manifest"]["status"] == "completed"
    assert result["manifest"]["completed_candidates"] == 1500
    assert result["manifest"]["completed_class_prior_splits"] == 5
    assert result["manifest"]["validation_or_test_rows_used"] is False
    selected = json.loads(
        (result["output_dir"] / "selected_configs.json").read_text(encoding="utf-8")
    )
    assert len(selected["selected"]) == 5
