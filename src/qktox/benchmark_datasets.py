"""Resolve the shared classical-benchmark settings for frozen datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


DATASET_KEYS = ("herg_karim", "herg", "dili")
SPLIT_NAMES = tuple(f"scaffold_r{index}" for index in range(5))


def load_dataset_config(root: Path, dataset_key: str) -> tuple[dict[str, Any], Path]:
    """Load common model settings and resolve frozen dataset-specific inputs."""
    root = root.resolve()
    if dataset_key not in DATASET_KEYS:
        raise ValueError(f"Unsupported benchmark dataset: {dataset_key}")
    config_path = root / "configs" / "classical_benchmark.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid benchmark configuration: {config_path}")

    if dataset_key == "herg_karim":
        feature_dir = Path(config["feature_dir"])
    else:
        feature_parent = (
            root
            / "results"
            / "paper_replication"
            / "classical"
            / "features"
            / dataset_key
        )
        feature_dirs = sorted(
            path
            for path in feature_parent.iterdir()
            if path.is_dir() and (path / "feature_manifest.json").is_file()
        ) if feature_parent.is_dir() else []
        if len(feature_dirs) != 1:
            raise ValueError(
                f"Expected exactly one verified feature store for {dataset_key}; "
                f"found {len(feature_dirs)}"
            )
        feature_dir = feature_dirs[0].relative_to(root)

    config["dataset_key"] = dataset_key
    config["processed_file"] = f"data/processed/{dataset_key}.csv"
    config["split_file"] = f"data/splits/{dataset_key}_scaffold.json"
    config["feature_dir"] = feature_dir.as_posix()
    config["split_names"] = list(SPLIT_NAMES)

    split_path = root / config["split_file"]
    if not split_path.is_file():
        raise FileNotFoundError(f"Frozen split file does not exist: {split_path}")
    split_data = json.loads(split_path.read_text(encoding="utf-8-sig"))
    if set(split_data) != set(SPLIT_NAMES):
        raise ValueError(f"{dataset_key} does not contain the five frozen scaffold splits")
    for split_name in SPLIT_NAMES:
        split = split_data[split_name]
        if not {"train", "val", "test", "test_novelty"}.issubset(split):
            raise ValueError(f"{dataset_key}/{split_name} has an incomplete split schema")
        if len(split["test"]) != len(split["test_novelty"]):
            raise ValueError(f"{dataset_key}/{split_name} novelty values are misaligned")
    return config, config_path
