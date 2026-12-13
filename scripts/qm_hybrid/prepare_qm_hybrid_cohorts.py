from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.qm_qrc import MolecularFeatureFusion, QM_FEATURE_COLUMNS

FEATURE_DIR = ROOT / "data/processed/features/hERG_Karim"
QM_DIR = ROOT / "results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_recovery"
PLAN_PATH = ROOT / "results/quantum_benchmarks/herg_karim/qm_qrc/qm_descriptor_coverage_5splits_1024/coverage_plan.json"
DATA_PATH = ROOT / "data/processed/herg_karim.csv"
OUT = ROOT / "results/quantum_benchmarks/herg_karim/qm_hybrid_v1/cohorts"

SIZES = [64, 128, 256, 512, 1024]
OUTPUT_DIMENSIONS = 4


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_id(value) -> str:
    if isinstance(value, (int, np.integer)):
        return f"herg_karim_{int(value):06d}"
    value = str(value)
    if value.isdigit():
        return f"herg_karim_{int(value):06d}"
    return value


def json_write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    print("Loading frozen research inputs...", flush=True)

    processed = pd.read_csv(DATA_PATH)
    rdkit = pd.read_csv(FEATURE_DIR / "rdkit_descriptors.csv")
    metadata = pd.read_csv(FEATURE_DIR / "molecule_metadata.csv")
    qm = pd.read_csv(QM_DIR / "consolidated_candidate.csv")

    with np.load(FEATURE_DIR / "ecfp4_2048.npz", allow_pickle=False) as z:
        fingerprints = z["fingerprints"].copy()
        fingerprint_ids = z["mol_ids"].astype(str).tolist()

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    splits = plan["coverage_plan"]["splits"]

    expected_ids = [
        f"herg_karim_{i:06d}" for i in range(len(processed))
    ]

    # Verify complete structural feature alignment.
    assert fingerprint_ids == expected_ids
    assert rdkit["mol_id"].astype(str).tolist() == expected_ids
    assert metadata["mol_id"].astype(str).tolist() == expected_ids
    assert fingerprints.shape == (len(processed), 2048)
    assert np.isin(fingerprints, [0, 1]).all()

    # Verify unique QM identities.
    qm["mol_id"] = qm["mol_id"].astype(str)
    assert qm["mol_id"].is_unique

    qm = qm.set_index("mol_id", verify_integrity=True)

    rdkit_columns = [
        c for c in rdkit.columns if c != "mol_id"
    ]

    assert len(rdkit_columns) == 14
    assert set(QM_FEATURE_COLUMNS).issubset(qm.columns)

    if not np.isfinite(
        qm[list(QM_FEATURE_COLUMNS)].to_numpy(dtype=float)
    ).all():
        raise ValueError("QM descriptors contain non-finite values.")

    fingerprint_lookup = {
        mol_id: i for i, mol_id in enumerate(fingerprint_ids)
    }

    rdkit_values = rdkit[rdkit_columns].to_numpy(dtype=np.float64)
    label_values = processed["label"].to_numpy(dtype=np.int8)
    smiles_values = processed["smiles"].astype(str).tolist()

    def batch(ids):
        indices = np.array([
            int(mol_id.rsplit("_", 1)[1]) for mol_id in ids
        ], dtype=int)

        checksums = [
            sha256_text(smiles_values[i]) for i in indices
        ]

        fp = fingerprints[
            [fingerprint_lookup[mol_id] for mol_id in ids]
        ]

        rd = rdkit_values[indices]

        qm_rows = qm.reindex(ids)

        if qm_rows[list(QM_FEATURE_COLUMNS)].isna().any().any():
            raise ValueError("Incomplete QM cohort supplied to batch().")

        qm_checksums = qm_rows["smiles_sha256"].astype(str).tolist()

        if checksums != qm_checksums:
            raise ValueError("QM/SMILES checksum alignment failed.")

        qmv = qm_rows[list(QM_FEATURE_COLUMNS)].to_numpy(
            dtype=np.float64
        )

        return {
            "molecule_ids": ids,
            "structure_checksums": checksums,
            "ecfp4": fp,
            "rdkit_descriptors": rd,
            "qm_molecule_ids": ids,
            "qm_structure_checksums": qm_checksums,
            "qm_descriptors": qmv,
            "labels": label_values[indices],
        }

    OUT.mkdir(parents=True, exist_ok=True)

    cohort_count = 0
    total_training = 0
    total_validation = 0
    total_test = 0

    for split_name, split in sorted(splits.items()):
        print(f"\n{split_name}", flush=True)

        val_requested = [
            normalize_id(x) for x in split["val"]
        ]
        test_requested = [
            normalize_id(x) for x in split["test"]
        ]

        for size in SIZES:
            train_requested = [
                normalize_id(x)
                for x in split["train_samples"][str(size)]
            ]

            # Same complete-case IDs for structural and QM comparisons.
            train_ids = [
                x for x in train_requested if x in qm.index
            ]
            val_ids = [
                x for x in val_requested if x in qm.index
            ]
            test_ids = [
                x for x in test_requested if x in qm.index
            ]

            if not train_ids or not val_ids or not test_ids:
                raise ValueError(f"Empty cohort: {split_name}, {size}")

            train_set = set(train_ids)
            val_set = set(val_ids)
            test_set = set(test_ids)

            if train_set & val_set or train_set & test_set or val_set & test_set:
                raise ValueError(f"Partition overlap: {split_name}, {size}")

            train = batch(train_ids)
            val = batch(val_ids)
            test = batch(test_ids)

            for part in [train, val]:
                if set(np.unique(part["labels"])) != {0, 1}:
                    raise ValueError(
                        f"Both classes required: {split_name}, {size}"
                    )

            # Independent train-only preprocessing for each representation.
            fusion_struct = MolecularFeatureFusion(
                "ecfp4_rdkit", OUTPUT_DIMENSIONS
            )

            X_struct_train = fusion_struct.fit(
                partition="train",
                molecule_ids=train["molecule_ids"],
                structure_checksums=train["structure_checksums"],
                ecfp4=train["ecfp4"],
                rdkit_descriptors=train["rdkit_descriptors"],
            )

            X_struct_val = fusion_struct.transform(
                partition="val",
                molecule_ids=val["molecule_ids"],
                structure_checksums=val["structure_checksums"],
                ecfp4=val["ecfp4"],
                rdkit_descriptors=val["rdkit_descriptors"],
            )

            X_struct_test = fusion_struct.transform(
                partition="test",
                molecule_ids=test["molecule_ids"],
                structure_checksums=test["structure_checksums"],
                ecfp4=test["ecfp4"],
                rdkit_descriptors=test["rdkit_descriptors"],
            )

            fusion_qm = MolecularFeatureFusion(
                "ecfp4_rdkit_qm", OUTPUT_DIMENSIONS
            )

            X_qm_train = fusion_qm.fit(
                partition="train",
                molecule_ids=train["molecule_ids"],
                structure_checksums=train["structure_checksums"],
                ecfp4=train["ecfp4"],
                rdkit_descriptors=train["rdkit_descriptors"],
                qm_molecule_ids=train["qm_molecule_ids"],
                qm_structure_checksums=train["qm_structure_checksums"],
                qm_descriptors=train["qm_descriptors"],
            )

            X_qm_val = fusion_qm.transform(
                partition="val",
                molecule_ids=val["molecule_ids"],
                structure_checksums=val["structure_checksums"],
                ecfp4=val["ecfp4"],
                rdkit_descriptors=val["rdkit_descriptors"],
                qm_molecule_ids=val["qm_molecule_ids"],
                qm_structure_checksums=val["qm_structure_checksums"],
                qm_descriptors=val["qm_descriptors"],
            )

            X_qm_test = fusion_qm.transform(
                partition="test",
                molecule_ids=test["molecule_ids"],
                structure_checksums=test["structure_checksums"],
                ecfp4=test["ecfp4"],
                rdkit_descriptors=test["rdkit_descriptors"],
                qm_molecule_ids=test["qm_molecule_ids"],
                qm_structure_checksums=test["qm_structure_checksums"],
                qm_descriptors=test["qm_descriptors"],
            )

            arrays = {
                "X_struct_train": X_struct_train,
                "X_struct_val": X_struct_val,
                "X_struct_test": X_struct_test,
                "X_qm_train": X_qm_train,
                "X_qm_val": X_qm_val,
                "X_qm_test": X_qm_test,
                "y_train": train["labels"],
                "y_val": val["labels"],
                "ids_train": np.asarray(train_ids),
                "ids_val": np.asarray(val_ids),
                "ids_test": np.asarray(test_ids),
                "struct_scaler_mean": fusion_struct.preprocessing_parameters["scaler_mean"],
                "struct_scaler_scale": fusion_struct.preprocessing_parameters["scaler_scale"],
                "struct_pca_mean": fusion_struct.preprocessing_parameters["pca_mean"],
                "struct_pca_components": fusion_struct.preprocessing_parameters["pca_components"],
                "qm_scaler_mean": fusion_qm.preprocessing_parameters["scaler_mean"],
                "qm_scaler_scale": fusion_qm.preprocessing_parameters["scaler_scale"],
                "qm_pca_mean": fusion_qm.preprocessing_parameters["pca_mean"],
                "qm_pca_components": fusion_qm.preprocessing_parameters["pca_components"],
            }

            # Test labels are deliberately not saved in this preparation archive.
            directory = OUT / split_name / f"train_{size}"
            directory.mkdir(parents=True, exist_ok=True)

            np.savez_compressed(directory / "features.npz", **arrays)

            manifest = {
                "status": "features_prepared_test_labels_not_loaded",
                "dataset": "herg_karim",
                "split": split_name,
                "requested_training_size": size,
                "effective_training_size": len(train_ids),
                "validation_size": len(val_ids),
                "test_size": len(test_ids),
                "qm_missing_training": len(train_requested) - len(train_ids),
                "qm_missing_validation": len(val_requested) - len(val_ids),
                "qm_missing_test": len(test_requested) - len(test_ids),
                "training_class_counts": {
                    "negative": int((train["labels"] == 0).sum()),
                    "positive": int((train["labels"] == 1).sum()),
                },
                "validation_class_counts": {
                    "negative": int((val["labels"] == 0).sum()),
                    "positive": int((val["labels"] == 1).sum()),
                },
                "structural_fusion": fusion_struct.configuration(),
                "qm_fusion": fusion_qm.configuration(),
                "feature_dimensions": {
                    "structural": 4,
                    "qm_enhanced": 4,
                },
                "test_labels_accessed": False,
                "test_labels_saved": False,
                "qm_features": list(QM_FEATURE_COLUMNS),
            }

            json_write(directory / "cohort_manifest.json", manifest)

            cohort_count += 1
            total_training += len(train_ids)
            total_validation += len(val_ids)
            total_test += len(test_ids)

            print(
                f"  {size}: train={len(train_ids)}, "
                f"val={len(val_ids)}, test={len(test_ids)} "
                f"| QM missing={manifest['qm_missing_training']}/"
                f"{manifest['qm_missing_validation']}/"
                f"{manifest['qm_missing_test']}",
                flush=True,
            )

    summary = {
        "status": "feature_preparation_completed",
        "dataset": "herg_karim",
        "cohorts": cohort_count,
        "scaffolds": list(sorted(splits)),
        "training_sizes": SIZES,
        "output_dimensions": OUTPUT_DIMENSIONS,
        "total_effective_training_rows_across_cohorts": total_training,
        "total_validation_rows_across_cohorts": total_validation,
        "total_test_feature_rows_across_cohorts": total_test,
        "test_labels_accessed": False,
        "test_labels_saved": False,
        "preprocessing_fit_partition": "train_only",
    }

    json_write(OUT / "preparation_manifest.json", summary)

    print("\n===== PREPARATION COMPLETE =====")
    print(json.dumps(summary, indent=2))
    print("Output:", OUT)


if __name__ == "__main__":
    main()
