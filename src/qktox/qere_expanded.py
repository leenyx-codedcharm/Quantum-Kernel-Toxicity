"""Leakage-safe feature and cohort preparation for the expanded QERE-hERG pilot."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .qere_herg import fit_train_only_projection, sha256_file


COHORT_SIZES = (256, 512, 1024, "full")
REPRESENTATIONS = (
    "ecfp4_2048",
    "rdkit_2d_14",
    "ecfp4_rdkit_2d_14",
)


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _unicode_array(values: Any) -> np.ndarray:
    raw = [str(value) for value in np.asarray(values).tolist()]
    width = max([len(value) for value in raw], default=1)
    return np.asarray(raw, dtype=f"U{width}")


def load_expanded_inputs(root: Path) -> dict[str, Any]:
    """Load all 10,824 cached rows and verify IDs and source checksums."""
    root = root.resolve()
    processed = root / "data" / "processed" / "herg_karim.csv"
    split_path = root / "data" / "splits" / "herg_karim_scaffold.json"
    feature_dir = root / "data" / "processed" / "features" / "hERG_Karim"
    fingerprint_path = feature_dir / "ecfp4_2048.npz"
    descriptors_path = feature_dir / "rdkit_descriptors.csv"
    metadata_path = feature_dir / "molecule_metadata.csv"
    manifest_path = feature_dir / "feature_manifest.json"
    required = (
        processed,
        split_path,
        fingerprint_path,
        descriptors_path,
        metadata_path,
        manifest_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expanded QERE inputs: {missing}")

    feature_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if feature_manifest["input_sha256"]["curated_dataset"] != sha256_file(processed):
        raise ValueError("ECFP4/RDKit cache was generated from a different curated dataset")
    if feature_manifest["input_sha256"]["frozen_splits"] != sha256_file(split_path):
        raise ValueError("ECFP4/RDKit cache was generated from different frozen splits")

    processed_frame = pd.read_csv(
        processed,
        usecols=["smiles", "inchikey", "scaffold", "label"],
    )
    if len(processed_frame) != 10824:
        raise ValueError("Processed hERG-Karim cache must contain 10,824 rows")
    expected_ids = np.asarray(
        [f"herg_karim_{index:06d}" for index in range(len(processed_frame))],
        dtype=str,
    )

    metadata = pd.read_csv(metadata_path, usecols=["mol_id"])
    if metadata["mol_id"].tolist() != expected_ids.tolist():
        raise ValueError("Feature molecule metadata IDs are misaligned")

    with np.load(fingerprint_path, allow_pickle=False) as archive:
        fingerprints = np.asarray(archive["fingerprints"], dtype=np.uint8)
        fingerprint_ids = archive["mol_ids"].astype(str)
    if fingerprint_ids.tolist() != expected_ids.tolist():
        raise ValueError("ECFP4 molecule IDs are misaligned")
    if fingerprints.shape != (10824, 2048):
        raise ValueError("ECFP4 cache has an unexpected shape")

    descriptor_names = tuple(feature_manifest["descriptor_names"])
    if len(descriptor_names) != 14:
        raise ValueError("Expanded experiment requires exactly 14 RDKit descriptors")
    descriptors = pd.read_csv(
        descriptors_path,
        usecols=["mol_id", *descriptor_names],
    )
    if descriptors["mol_id"].tolist() != expected_ids.tolist():
        raise ValueError("RDKit descriptor molecule IDs are misaligned")
    descriptor_values = descriptors[list(descriptor_names)].to_numpy(dtype=np.float64)
    if not np.isfinite(descriptor_values).all():
        raise ValueError("RDKit descriptor cache contains missing or infinite values")

    combined = np.hstack(
        (fingerprints.astype(np.float64), descriptor_values)
    )
    return {
        "processed": processed,
        "split_path": split_path,
        "fingerprint_path": fingerprint_path,
        "descriptors_path": descriptors_path,
        "metadata_path": metadata_path,
        "manifest_path": manifest_path,
        "feature_manifest": feature_manifest,
        "mol_ids": expected_ids,
        "smiles": processed_frame["smiles"].astype(str).to_numpy(),
        "scaffold": processed_frame["scaffold"].astype(str).to_numpy(),
        "ecfp4": fingerprints,
        "rdkit": descriptor_values,
        "combined": combined,
        "descriptor_names": descriptor_names,
    }


def read_selected_labels(source: Path, positions: list[int]) -> np.ndarray:
    positions = [int(position) for position in positions]
    if not positions or len(positions) != len(set(positions)):
        raise ValueError("Training positions must be unique")
    selected = set(positions)

    def skip_unselected(line_number: int) -> bool:
        return line_number > 0 and line_number - 1 not in selected

    frame = pd.read_csv(
        source,
        usecols=["label"],
        dtype={"label": "int8"},
        skiprows=skip_unselected,
    )
    sorted_positions = sorted(positions)
    if len(frame) != len(sorted_positions):
        raise ValueError("A requested label position is missing")
    labels_by_position = dict(
        zip(sorted_positions, frame["label"].to_numpy(dtype=np.int8))
    )
    labels = np.asarray(
        [labels_by_position[position] for position in positions],
        dtype=np.int8,
    )
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Labels must be binary 0/1")
    return labels


def build_training_cohorts(
    train_positions: list[int],
    seed: int,
) -> dict[str, np.ndarray]:
    train_positions = sorted([int(position) for position in train_positions])
    if len(train_positions) != 7790:
        raise ValueError("scaffold_r0 must contain exactly 7,790 training rows")
    rng = np.random.default_rng(seed)
    full_positions = np.asarray(train_positions, dtype=np.int64)
    cohort_256 = np.sort(
        rng.choice(full_positions, size=256, replace=False).astype(np.int64)
    )
    remaining_512 = np.setdiff1d(full_positions, cohort_256)
    extra_512 = np.sort(
        rng.choice(remaining_512, size=256, replace=False).astype(np.int64)
    )
    cohort_512 = np.sort(np.concatenate((cohort_256, extra_512)))
    remaining_1024 = np.setdiff1d(full_positions, cohort_512)
    extra_1024 = np.sort(
        rng.choice(remaining_1024, size=512, replace=False).astype(np.int64)
    )
    cohort_1024 = np.sort(np.concatenate((cohort_512, extra_1024)))
    cohorts: dict[str, np.ndarray] = {}
    cohorts["256"] = cohort_256
    cohorts["512"] = cohort_512
    cohorts["1024"] = cohort_1024
    cohorts["full"] = np.asarray(train_positions, dtype=np.int64)
    return cohorts


def prepare_expanded_features(
    root: Path,
    seed: int = 20261119,
) -> dict[str, Any]:
    data = load_expanded_inputs(root)
    split_path = data["split_path"]
    splits = json.loads(split_path.read_text(encoding="utf-8-sig"))
    split = splits["scaffold_r0"]
    train_positions = [int(position) for position in split["train"]]
    validation_positions = [int(position) for position in split["val"]]
    if set(train_positions) & set(validation_positions):
        raise ValueError("scaffold_r0 training and validation IDs overlap")
    if len(validation_positions) != 869:
        raise ValueError("scaffold_r0 validation partition must contain 869 rows")

    cohorts = build_training_cohorts(train_positions, seed)
    output_dir = root / "experiments" / "qere_herg" / "expanded_v1"
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    validation_labels = read_selected_labels(
        data["processed"],
        validation_positions,
    )
    validation_record = {
        "mol_id": data["mol_ids"][validation_positions],
        "row_index": np.asarray(validation_positions, dtype=np.int64),
        "smiles": data["smiles"][validation_positions],
        "y": validation_labels,
    }
    np.savez_compressed(
        data_dir / "scaffold_r0_validation.npz",
        mol_id=validation_record["mol_id"],
        row_index=validation_record["row_index"],
        smiles=_unicode_array(validation_record["smiles"]),
        y=validation_record["y"],
    )

    cohort_manifests: dict[str, Any] = {}
    feature_arrays = {
        "ecfp4_2048": data["ecfp4"],
        "rdkit_2d_14": data["rdkit"],
        "ecfp4_rdkit_2d_14": data["combined"],
    }
    for cohort_name, positions in cohorts.items():
        train_labels = read_selected_labels(data["processed"], positions.tolist())
        archive_arrays: dict[str, np.ndarray] = {
            "train_mol_id": data["mol_ids"][positions],
            "train_row_index": positions,
            "train_smiles": _unicode_array(data["smiles"][positions]),
            "train_y": train_labels,
            "validation_mol_id": validation_record["mol_id"],
            "validation_row_index": validation_record["row_index"],
            "validation_smiles": _unicode_array(
                validation_record["smiles"]
            ),
            "validation_y": validation_record["y"],
        }
        projection_manifest: dict[str, Any] = {}
        for representation in REPRESENTATIONS:
            x_train_full = feature_arrays[representation][positions]
            x_validation_full = feature_arrays[representation][validation_positions]
            archive_arrays[f"train__{representation}"] = x_train_full
            archive_arrays[f"validation__{representation}"] = x_validation_full
            for method in ("pca", "anova"):
                for dimension in (4, 8):
                    train_projected, validation_projected, details = (
                        fit_train_only_projection(
                            x_train_full,
                            x_validation_full,
                            train_labels,
                            dimension,
                            method=method,
                        )
                    )
                    key = f"{representation}__{method}__{dimension}d"
                    archive_arrays[f"train__{key}"] = train_projected.astype(
                        np.float32
                    )
                    archive_arrays[f"validation__{key}"] = (
                        validation_projected.astype(np.float32)
                    )
                    projection_manifest[key] = {
                        "representation": representation,
                        "method": method,
                        "dimension": dimension,
                        "fit_rows": len(positions),
                        "fit_partition": "train",
                        "fit_molecule_ids_sha256": hashlib.sha256(
                            "\n".join(
                                data["mol_ids"][positions].tolist()
                            ).encode("utf-8")
                        ).hexdigest(),
                        "selected_feature_indices": details.get(
                            "selected_feature_indices"
                        ),
                        "explained_variance_ratio": details.get(
                            "explained_variance_ratio"
                        ),
                    }
        archive_path = data_dir / f"cohort_{cohort_name}_scaffold_r0.npz"
        _atomic_savez(archive_path, archive_arrays)
        cohort_manifests[cohort_name] = {
            "train_molecule_count": int(len(positions)),
            "validation_molecule_count": 869,
            "archive": str(archive_path.relative_to(root).as_posix()),
            "archive_sha256": sha256_file(archive_path),
            "train_mol_ids_sha256": hashlib.sha256(
                "\n".join(data["mol_ids"][positions].tolist()).encode("utf-8")
            ).hexdigest(),
            "validation_mol_ids_sha256": hashlib.sha256(
                "\n".join(validation_record["mol_id"].tolist()).encode("utf-8")
            ).hexdigest(),
            "projected_features": projection_manifest,
        }

    manifest = {
        "status": "expanded_feature_preparation_complete",
        "dataset": "herg_karim",
        "split": "scaffold_r0",
        "molecule_count_verified": 10824,
        "train_partition_count": 7790,
        "validation_partition_count": 869,
        "test_labels_loaded": False,
        "test_features_loaded": False,
        "representations": list(REPRESENTATIONS),
        "rdkit_descriptor_names": list(data["descriptor_names"]),
        "cohorts": cohort_manifests,
        "input_sha256": {
            "processed_dataset": sha256_file(data["processed"]),
            "frozen_splits": sha256_file(data["split_path"]),
            "fingerprints": sha256_file(data["fingerprint_path"]),
            "rdkit_descriptors": sha256_file(data["descriptors_path"]),
            "molecule_metadata": sha256_file(data["metadata_path"]),
            "feature_manifest": sha256_file(data["manifest_path"]),
        },
        "seed": int(seed),
        "nested_subsets": True,
        "train_validation_overlap": False,
        "fixed_threshold": 0.5,
    }
    manifest_path = output_dir / "expanded_feature_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": output_dir,
        "manifest": manifest,
        "manifest_path": manifest_path,
    }
