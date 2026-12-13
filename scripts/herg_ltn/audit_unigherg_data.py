"""Audit the authors' processed UnihERG_DB table and all published feature artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_utils import (
    DATA_ROOT,
    PUBLISHED_SOURCE_COUNTS,
    RESULTS_ROOT,
    compare_metadata,
    inspect_npz_without_unpickling,
    inspect_parquet,
    map_published_labels,
    morgan_fingerprints,
    molecule_identity,
    sha256_file,
    write_json,
)


def _csv_feature_audit(
    path: Path,
    expected_rows: int,
    expected_dimensions: int,
    expected_first_column: list[int],
    expected_smiles: list[str] | None = None,
    expected_labels: list[int] | None = None,
) -> dict[str, object]:
    frame = pd.read_csv(path)
    first_column_matches = frame.iloc[:, 0].astype(int).tolist() == expected_first_column
    features = frame.iloc[:, 1:]
    binary_features = bool(features.isin([0, 1]).all().all())
    row_count_matches = len(frame) == expected_rows
    dimension_matches = features.shape[1] == expected_dimensions
    exact_morgan_match = None
    if expected_smiles is not None and row_count_matches and dimension_matches:
        expected = morgan_fingerprints(expected_smiles)
        actual = features.to_numpy(dtype=np.uint8, copy=False)
        exact_morgan_match = bool(np.array_equal(expected, actual))
    labels_match = None
    if expected_labels is not None:
        labels_match = frame.iloc[:, 0].astype(int).tolist() == expected_labels
    return {
        "file": str(path.relative_to(DATA_ROOT)),
        "rows": len(frame),
        "features": features.shape[1],
        "first_column": str(frame.columns[0]),
        "row_or_label_alignment": first_column_matches if expected_labels is None else labels_match,
        "expected_index_sequence": expected_labels is None,
        "binary_values": binary_features,
        "row_count_matches": row_count_matches,
        "dimension_matches": dimension_matches,
        "exact_morgan_values_match_source_smiles": exact_morgan_match,
    }


def run_audit(data_root: Path = DATA_ROOT, results_root: Path = RESULTS_ROOT) -> dict[str, object]:
    audit_dir = results_root / "dataset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_root / "raw" / "final-herg.csv"
    split_path = data_root / "raw" / "final-herg-split.csv"
    raw = pd.read_csv(raw_path, dtype={"id": "string", "std_smiles": "string", "classes": "string"})
    split = pd.read_csv(
        split_path,
        dtype={
            "id": "string",
            "std_smiles": "string",
            "classes": "int64",
            "train_test_split": "int64",
            "cv_fold": "int64",
        },
    )
    if not raw[["id", "std_smiles"]].fillna("").equals(split[["id", "std_smiles"]].fillna("")):
        raise ValueError("final-herg-split.csv does not preserve source table row order/identity")
    expected_split_labels = map_published_labels(raw["classes"])
    if not expected_split_labels.equals(split["classes"].astype("int8")):
        raise ValueError("The supplied split file labels do not align with final-herg.csv")

    labels = map_published_labels(raw["classes"])
    class_counts = labels.value_counts().sort_index()
    source_id_mask = raw["id"].eq("CHEMBL240").fillna(False)
    identifiable = raw.loc[source_id_mask].copy()
    unattributed = raw.loc[~source_id_mask].copy()
    source_rows = []
    for source_name, (positive, negative) in PUBLISHED_SOURCE_COUNTS.items():
        if source_name == "ChEMBL":
            actual_rows = int(source_id_mask.sum())
            actual_positive = int((identifiable["classes"] == "blocks").sum())
            actual_negative = int((identifiable["classes"] == "non-blocks").sum())
            verified = actual_rows == positive + negative and (actual_positive, actual_negative) == (positive, negative)
            evidence = "id == CHEMBL240; observed label counts"
        else:
            actual_rows = None
            actual_positive = None
            actual_negative = None
            verified = False
            evidence = "Per-row source attribution is absent from the published processed table"
        source_rows.append(
            {
                "source": source_name,
                "published_blockers": positive,
                "published_non_blockers": negative,
                "published_total": positive + negative,
                "observed_blockers": actual_positive,
                "observed_non_blockers": actual_negative,
                "observed_total": actual_rows,
                "counts_independently_verified": verified,
                "evidence": evidence,
            }
        )
    source_rows.append(
        {
            "source": "unattributed_non_CHEMBL240",
            "published_blockers": None,
            "published_non_blockers": None,
            "published_total": None,
            "observed_blockers": int((unattributed["classes"] == "blocks").sum()),
            "observed_non_blockers": int((unattributed["classes"] == "non-blocks").sum()),
            "observed_total": len(unattributed),
            "counts_independently_verified": False,
            "evidence": "Includes remaining records; cannot assign among five other source databases",
        }
    )
    pd.DataFrame(source_rows).to_csv(audit_dir / "source_counts.csv", index=False)

    quality_rows = [
        ("rows", len(raw)),
        ("blockers", int((labels == 1).sum())),
        ("non_blockers", int((labels == 0).sum())),
        ("missing_source_id", int(raw["id"].isna().sum())),
        ("missing_smiles", int(raw["std_smiles"].isna().sum())),
        ("blank_smiles", int(raw["std_smiles"].fillna("").str.strip().eq("").sum())),
        ("missing_class", int(raw["classes"].isna().sum())),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("duplicate_smiles", int(raw["std_smiles"].duplicated().sum())),
        ("invalid_smiles", 0),
        ("duplicate_inchikey_groups", 0),
        ("rows_in_duplicate_inchikey_groups", 0),
        ("duplicate_inchikey_excess_records", 0),
        ("inchikey_label_conflict_groups", 0),
        ("unique_source_ids_including_missing", int(raw["id"].nunique(dropna=False))),
        ("CHEMBL240_id_rows", int(source_id_mask.sum())),
        ("rows_without_identifiable_source", int((~source_id_mask).sum())),
        ("rows_with_IC50_measurement", 0),
        ("rows_with_record_level_source_field", 0),
    ]
    identity_rows = [
        molecule_identity(smiles)
        for smiles in raw["std_smiles"].tolist()
    ]
    identity_frame = pd.DataFrame(identity_rows)
    quality_rows[quality_rows.index(("invalid_smiles", 0))] = (
        "invalid_smiles",
        int((~identity_frame["valid"]).sum()),
    )
    duplicate_inchikey_mask = identity_frame["inchikey"].duplicated(keep=False)
    duplicate_inchikey_groups = identity_frame.loc[duplicate_inchikey_mask, "inchikey"].nunique()
    quality_rows[quality_rows.index(("duplicate_inchikey_groups", 0))] = (
        "duplicate_inchikey_groups",
        int(duplicate_inchikey_groups),
    )
    quality_rows[quality_rows.index(("rows_in_duplicate_inchikey_groups", 0))] = (
        "rows_in_duplicate_inchikey_groups",
        int(duplicate_inchikey_mask.sum()),
    )
    quality_rows[quality_rows.index(("duplicate_inchikey_excess_records", 0))] = (
        "duplicate_inchikey_excess_records",
        int(len(raw) - identity_frame["inchikey"].nunique()),
    )
    label_conflicts = (
        pd.DataFrame({"inchikey": identity_frame["inchikey"], "label": labels})
        .dropna(subset=["inchikey"])
        .groupby("inchikey")["label"]
        .nunique()
        .gt(1)
    )
    quality_rows[quality_rows.index(("inchikey_label_conflict_groups", 0))] = (
        "inchikey_label_conflict_groups",
        int(label_conflicts.sum()),
    )
    results_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(quality_rows, columns=["metric", "value"]).to_csv(
        audit_dir / "dataset_quality.csv", index=False
    )

    split_rows = []
    for split_value, group in split.groupby("train_test_split", sort=True):
        split_rows.append(
            {
                "train_test_split_value": int(split_value),
                "rows": len(group),
                "blockers": int((group["classes"] == 1).sum()),
                "non_blockers": int((group["classes"] == 0).sum()),
                "fraction": len(group) / len(split),
            }
        )
    split_audit = pd.DataFrame(split_rows)
    split_audit.to_csv(audit_dir / "supplied_split.csv", index=False)

    smiles = raw["std_smiles"].tolist()
    feature_audits = [
        _csv_feature_audit(
            data_root / "processed" / "Morgan-unichemdb.csv",
            len(raw),
            2048,
            list(range(len(raw))),
            expected_smiles=smiles,
        ),
        _csv_feature_audit(
            data_root / "processed" / "CDK-unichemdb.csv",
            len(raw),
            1024,
            list(range(len(raw))),
        ),
    ]

    parquet_audits = []
    source_split = split.copy()
    main_parquets = [
        ("herg-gemini-embedding.parquet", 768),
        ("herg-llama-embedding.parquet", 2048),
        ("uniherg_db-deepseek-qwen1_5b-embedding.parquet", 1536),
    ]
    main_fields = ["id", "std_smiles", "classes", "train_test_split", "cv_fold"]
    for filename, dimension in main_parquets:
        path = data_root / "processed" / filename
        details = inspect_parquet(path, main_fields)
        match = compare_metadata(
            details["metadata"],
            source_split,
            [(field, field) for field in main_fields],
        )
        parquet_audits.append(
            {
                "file": filename,
                "rows": details["rows"],
                "vector_column": details["vector_column"],
                "vector_dimension": details["vector_dimension"],
                "expected_dimension": dimension,
                "vector_nulls": details["vector_nulls"],
                "vector_value_nulls": details["vector_value_nulls"],
                "finite_vectors": details["finite_vectors"],
                "metadata_alignment": match,
            }
        )
    for record in parquet_audits:
        feature_audits.append(
            {
                "file": f"processed/{record['file']}",
                "rows": record["rows"],
                "features": record["vector_dimension"],
                "first_column": record["vector_column"],
                "row_or_label_alignment": record["metadata_alignment"]["mismatch_rows"] == 0,
                "expected_index_sequence": False,
                "binary_values": None,
                "row_count_matches": record["rows"] == len(raw),
                "dimension_matches": record["vector_dimension"] == record["expected_dimension"],
                "exact_morgan_values_match_source_smiles": None,
            }
        )

    mmb_path = data_root / "processed" / "herg_uniherg_db_mmb_emb.npy"
    mmb = np.load(mmb_path, mmap_mode="r", allow_pickle=False)
    mmb_audit = {
        "file": mmb_path.name,
        "shape": list(mmb.shape),
        "dtype": str(mmb.dtype),
        "finite_values": bool(np.isfinite(mmb).all()),
        "identity_alignment_verified": False,
        "note": "The standalone array has no molecule IDs or row-alignment manifest.",
    }
    feature_audits.append(
        {
            "file": f"processed/{mmb_path.name}",
            "rows": int(mmb.shape[0]),
            "features": int(mmb.shape[1]) if mmb.ndim == 2 else None,
            "first_column": None,
            "row_or_label_alignment": False,
            "expected_index_sequence": False,
            "binary_values": None,
            "row_count_matches": mmb.ndim == 2 and mmb.shape[0] == len(raw),
            "dimension_matches": mmb.ndim == 2 and mmb.shape[1] == 512,
            "exact_morgan_values_match_source_smiles": None,
        }
    )
    pd.DataFrame(feature_audits).to_csv(
        audit_dir / "feature_alignment.csv", index=False
    )

    npz_audits = []
    for filename in ("herg_mmb_emb_external_test.npz", "herg_mmb_emb_h70.npz"):
        npz_audits.append(
            {
                "file": filename,
                "members": inspect_npz_without_unpickling(data_root / "external" / filename),
                "note": "Object-array payloads were not unpickled; only NPY headers were inspected.",
            }
        )

    inventory = json.loads(
        (data_root / "manifests" / "data_card_inventory.json").read_text(encoding="utf-8")
    )
    checksum_rows = []
    for artifact in inventory["files"]:
        path = data_root / artifact["local_directory"] / artifact["name"]
        if not path.is_file():
            raise FileNotFoundError(f"Data-card artifact is missing: {path}")
        checksum_rows.append(
            {
                "path": str(path.relative_to(data_root)),
                "file_id": artifact["file_id"],
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    pd.DataFrame(checksum_rows).to_csv(
        data_root / "manifests" / "artifact_checksums.csv", index=False
    )

    summary = {
        "dataset_rows": len(raw),
        "published_rows": 20409,
        "row_count_matches_publication": len(raw) == 20409,
        "class_counts": {
            "blockers": int(class_counts.get(1, 0)),
            "non_blockers": int(class_counts.get(0, 0)),
        },
        "published_class_counts": {
            "blockers": 9826,
            "non_blockers": 10583,
        },
        "published_class_counts_match": int((labels == 1).sum()) == 9826
        and int((labels == 0).sum()) == 10583,
        "source_attribution": {
            "CHEMBL240_group_rows": int(source_id_mask.sum()),
            "unattributed_rows": int((~source_id_mask).sum()),
            "per_row_source_name_available": False,
        },
        "ic50_values_available": False,
        "raw_source_measurements_available": False,
        "split_values": {
            str(key): int(value)
            for key, value in split["train_test_split"].value_counts().sort_index().items()
        },
        "split_fraction": {
            str(key): round(float(value / len(split)), 8)
            for key, value in split["train_test_split"].value_counts().sort_index().items()
        },
        "split_matches_paper_90_10": False,
        "split_fold_counts": {
            str(key): int(value) for key, value in split["cv_fold"].value_counts().sort_index().items()
        },
        "morgan_feature_audit": feature_audits[0],
        "parquet_audits": parquet_audits,
        "mmb_array_audit": mmb_audit,
        "npz_header_audits": npz_audits,
        "artifact_count": len(checksum_rows),
        "source_counts_independently_reconciled": False,
        "classification": "processed-table reconstruction; not raw-source reconstruction",
    }
    write_json(audit_dir / "unigherg_dataset_audit.json", summary)
    return summary


def main() -> None:
    summary = run_audit()
    print(
        "UnihERG_DB audit: "
        f"{summary['dataset_rows']} rows, "
        f"{summary['class_counts']['blockers']} blockers, "
        f"{summary['class_counts']['non_blockers']} non-blockers"
    )
    if not summary["row_count_matches_publication"] or not summary["published_class_counts_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
