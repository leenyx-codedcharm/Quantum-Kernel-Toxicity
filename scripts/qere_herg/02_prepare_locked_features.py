"""Prepare matched, training-only low-dimensional QERE pilot features."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qere_herg import (  # noqa: E402
    fit_train_only_projection,
    load_locked_pilot_inputs,
    sha256_file,
)


def run() -> Path:
    config_path = ROOT / "experiments/qere_herg/configs/qere_herg.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pilot = config["pilot"]
    feature_config = config["features"]
    output_dir = ROOT / config["feature_output_dir"]
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing prepared pilot features: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_locked_pilot_inputs(ROOT, config)
    train = data["partitions"]["train"]
    validation = data["partitions"]["val"]
    arrays: dict[str, np.ndarray] = {
        "train_mol_id": train["mol_id"],
        "validation_mol_id": validation["mol_id"],
        "train_smiles": np.asarray(train["smiles"], dtype=str),
        "validation_smiles": np.asarray(validation["smiles"], dtype=str),
        "train_y": train["y"],
        "validation_y": validation["y"],
        "train_row_index": train["row_index"],
        "validation_row_index": validation["row_index"],
        "train_ecfp4_2048": train["features"]["ecfp4_2048"].astype(np.uint8),
        "validation_ecfp4_2048": validation["features"]["ecfp4_2048"].astype(
            np.uint8
        ),
    }
    transform_manifest: dict[str, dict[str, object]] = {}
    for representation in feature_config["representations"]:
        x_train = train["features"][representation]
        x_validation = validation["features"][representation]
        for method in feature_config["projection_methods"]:
            for dimension in feature_config["dimensions"]:
                train_projected, validation_projected, details = (
                    fit_train_only_projection(
                        x_train,
                        x_validation,
                        train["y"],
                        int(dimension),
                        method=method,
                    )
                )
                key = f"{representation}__{method}__{dimension}d"
                arrays[f"train__{key}"] = train_projected.astype(np.float32)
                arrays[f"validation__{key}"] = validation_projected.astype(
                    np.float32
                )
                transform_manifest[key] = {
                    "representation": representation,
                    "method": method,
                    "dimension": int(dimension),
                    "fit_partition": "train",
                    "fit_molecule_ids_sha256": hashlib.sha256(
                        "\n".join(train["mol_id"]).encode("utf-8")
                    )
                    .hexdigest(),
                    "fit_molecule_count": len(train["y"]),
                    "training_shape": list(train_projected.shape),
                    "validation_shape": list(validation_projected.shape),
                    "explained_variance_ratio": details.get(
                        "explained_variance_ratio"
                    ),
                    "selected_feature_indices": details.get(
                        "selected_feature_indices"
                    ),
                    "imputer_statistics": details["imputer_statistics"],
                    "scaler_mean": details.get("scaler_mean"),
                    "scaler_scale": details.get("scaler_scale"),
                    "pca_components": details.get("components"),
                }

    archive_path = output_dir / "locked_train_validation_features.npz"
    np.savez_compressed(archive_path, **arrays)
    manifest = {
        "status": "locked_train_validation_features_prepared",
        "dataset_key": data["dataset_key"],
        "split": data["split"],
        "test_labels_loaded": False,
        "test_feature_rows_written": False,
        "test_feature_values_used_for_fit_or_evaluation": False,
        "all_row_cached_feature_arrays_opened_for_alignment": True,
        "train_molecule_count": len(train["mol_id"]),
        "validation_molecule_count": len(validation["mol_id"]),
        "train_label_counts": {
            str(label): int(count)
            for label, count in zip(
                *np.unique(train["y"], return_counts=True)
            )
        },
        "validation_label_counts": {
            str(label): int(count)
            for label, count in zip(
                *np.unique(validation["y"], return_counts=True)
            )
        },
        "ecfp4": {
            "bits": 2048,
            "radius": 2,
            "method": "cached ECFP4 (Morgan) fingerprint; no regeneration",
        },
        "rdkit_descriptor_names": data["descriptor_names"],
        "legacy_feature_rdkit_version": data["feature_source_rdkit"],
        "pilot_config": {
            "seed": int(config["seed"]),
            "epochs": int(pilot["epochs"]),
            "batch_size": int(pilot["batch_size"]),
            "f1_report_threshold": float(pilot["f1_report_threshold"]),
            "quantum": config["quantum"],
            "kernel_pilot": config["kernel_pilot"],
        },
        "projected_features": transform_manifest,
        "input_sha256": data["input_sha256"],
        "output_files": {
            "feature_archive": archive_path.name,
            "feature_archive_sha256": sha256_file(archive_path),
        },
    }
    manifest_path = output_dir / "feature_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared features: {archive_path}")
    print(f"Manifest: {manifest_path}")
    print(
        f"Rows: train={len(train['mol_id'])}, "
        f"validation={len(validation['mol_id'])}; "
        f"projection sets={len(transform_manifest)}"
    )
    return archive_path


if __name__ == "__main__":
    run()
