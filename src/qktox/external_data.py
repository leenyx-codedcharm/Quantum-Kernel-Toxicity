"""Load and resolve local external validation records without changing sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .curate import standardise


EXTERNAL_FILES = {
    "karim_external_test1": (
        Path("experiments/herg_ltn_replication/data/external/external_test_set_pos.csv"),
        "smiles",
        "ACTIVITY",
    ),
    "herg70": (
        Path("experiments/herg_ltn_replication/data/external/eval_set_herg_70.csv"),
        "SMILES",
        None,
    ),
    "dilirank2": (
        Path("data/raw/dilirank2.csv"),
        "Drug",
        "Y",
    ),
}


def prepare_unique_parent_records(
    frame: pd.DataFrame,
    *,
    dataset_key: str,
    smiles_column: str,
    labels: list[int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize source SMILES and retain one row per consistent parent key."""
    if smiles_column not in frame.columns:
        raise ValueError(f"Missing external SMILES column: {smiles_column}")
    if len(frame) != len(labels):
        raise ValueError("External labels must align with source rows")
    if not set(labels).issubset({0, 1}):
        raise ValueError("External labels must be binary 0/1")

    valid_rows = []
    invalid_rows = []
    for source_row, (smiles_value, label) in enumerate(
        zip(frame[smiles_column].tolist(), labels, strict=True)
    ):
        source_smiles = "" if pd.isna(smiles_value) else str(smiles_value)
        standardized_smiles, inchikey, _ = standardise(source_smiles)
        if standardized_smiles is None:
            invalid_rows.append(
                {
                    "mol_id": f"{dataset_key}_{source_row:06d}",
                    "source_row": source_row,
                    "source_smiles": source_smiles,
                    "y_true": int(label),
                    "standardization_error": inchikey,
                }
            )
            continue
        valid_rows.append(
            {
                "mol_id": f"{dataset_key}_{source_row:06d}",
                "source_row": source_row,
                "source_smiles": source_smiles,
                "smiles": standardized_smiles,
                "y_true": int(label),
                "inchikey": inchikey,
                "parent_key": inchikey.split("-")[0],
            }
        )

    valid = pd.DataFrame(
        valid_rows,
        columns=(
            "mol_id",
            "source_row",
            "source_smiles",
            "smiles",
            "y_true",
            "inchikey",
            "parent_key",
        ),
    )
    kept_rows = []
    conflicting_groups = 0
    duplicate_groups = 0
    consistent_duplicate_groups = 0
    for _, group in valid.groupby("parent_key", sort=False, dropna=False):
        if len(group) > 1:
            duplicate_groups += 1
        if group["y_true"].nunique() > 1:
            conflicting_groups += 1
            continue
        if len(group) > 1:
            consistent_duplicate_groups += 1
        first = group.iloc[0].copy()
        first["source_record_count"] = len(group)
        kept_rows.append(first)

    unique = pd.DataFrame(
        kept_rows,
        columns=(
            "mol_id",
            "source_row",
            "source_smiles",
            "smiles",
            "y_true",
            "inchikey",
            "parent_key",
            "source_record_count",
        ),
    ).reset_index(drop=True)
    if not unique.empty:
        unique["source_row"] = unique["source_row"].astype("int64")
        unique["y_true"] = unique["y_true"].astype("int8")
        unique["source_record_count"] = unique["source_record_count"].astype("int64")

    audit = {
        "source_rows": int(len(frame)),
        "source_positive_rows": int(sum(labels)),
        "source_negative_rows": int(len(labels) - sum(labels)),
        "invalid_smiles_rows": int(len(invalid_rows)),
        "valid_smiles_rows": int(len(valid)),
        "unique_parent_groups_before_conflict_removal": int(valid["parent_key"].nunique()),
        "duplicate_parent_groups": duplicate_groups,
        "consistent_duplicate_parent_groups": consistent_duplicate_groups,
        "conflicting_parent_groups_excluded": conflicting_groups,
        "unique_consistent_parent_rows": int(len(unique)),
        "unique_positive_parents": int(unique["y_true"].sum()) if len(unique) else 0,
        "unique_negative_parents": (
            int(len(unique) - unique["y_true"].sum()) if len(unique) else 0
        ),
        "invalid_rows": invalid_rows,
    }
    return unique, audit


def load_external_parent_records(
    root: Path,
    dataset_key: str,
    label_rule: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one audited local external table under its declared label rule."""
    if dataset_key not in EXTERNAL_FILES:
        raise ValueError(f"Unsupported external dataset: {dataset_key}")
    relative_path, smiles_column, label_column = EXTERNAL_FILES[dataset_key]
    source_path = root / relative_path
    if not source_path.is_file():
        raise FileNotFoundError(f"External source file does not exist: {source_path}")
    source = pd.read_csv(source_path)
    if dataset_key == "herg70":
        if source["pIC50"].isna().any():
            raise ValueError("hERG-70 has missing pIC50 values")
        pic50 = pd.to_numeric(source["pIC50"], errors="raise")
        if label_rule == "provided_ge_5":
            labels = (pic50 >= 5).astype("int8").tolist()
        elif label_rule == "strict_gt_5":
            labels = (pic50 > 5).astype("int8").tolist()
        else:
            raise ValueError("hERG-70 requires label_rule='provided_ge_5' or 'strict_gt_5'")
    else:
        if label_rule not in (None, "source"):
            raise ValueError(f"{dataset_key} uses its source labels")
        if label_column is None or source[label_column].isna().any():
            raise ValueError(f"{dataset_key} has missing source labels")
        numeric_labels = pd.to_numeric(source[label_column], errors="raise")
        if not numeric_labels.isin([0, 1]).all():
            raise ValueError(f"{dataset_key} source labels must be binary 0/1")
        labels = numeric_labels.astype("int8").tolist()

    records, audit = prepare_unique_parent_records(
        source,
        dataset_key=dataset_key,
        smiles_column=smiles_column,
        labels=labels,
    )
    audit.update(
        {
            "dataset": dataset_key,
            "label_rule": label_rule or "source",
            "source_file": relative_path.as_posix(),
            "source_sha256": _sha256_file(source_path),
        }
    )
    return records, audit


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
