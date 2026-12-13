import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qktox.benchmark_datasets import SPLIT_NAMES, load_dataset_config


def _write_minimal_inputs(root: Path):
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "classical_benchmark.yaml").write_text(
        yaml.safe_dump(
            {
                "dataset_key": "herg_karim",
                "feature_dir": "unused",
                "candidate_budget_per_model_representation_split": 12,
            }
        ),
        encoding="utf-8",
    )
    split_dir = root / "data" / "splits"
    split_dir.mkdir(parents=True)
    split = {
        name: {"train": [], "val": [], "test": [], "test_novelty": []}
        for name in SPLIT_NAMES
    }
    (split_dir / "herg_scaffold.json").write_text(
        json.dumps(split),
        encoding="utf-8",
    )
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
    (feature_dir / "feature_manifest.json").write_text("{}", encoding="utf-8")
    return feature_dir


def test_secondary_dataset_config_uses_its_frozen_inputs_and_feature_store(tmp_path):
    feature_dir = _write_minimal_inputs(tmp_path)

    config, config_path = load_dataset_config(tmp_path, "herg")

    assert config_path == tmp_path.resolve() / "configs" / "classical_benchmark.yaml"
    assert config["dataset_key"] == "herg"
    assert config["processed_file"] == "data/processed/herg.csv"
    assert config["split_file"] == "data/splits/herg_scaffold.json"
    assert config["feature_dir"] == feature_dir.relative_to(tmp_path).as_posix()
    assert config["split_names"] == list(SPLIT_NAMES)


def test_secondary_dataset_config_rejects_ambiguous_feature_stores(tmp_path):
    feature_dir = _write_minimal_inputs(tmp_path)
    second = feature_dir.parent / "another"
    second.mkdir()
    (second / "feature_manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one verified feature store"):
        load_dataset_config(tmp_path, "herg")
